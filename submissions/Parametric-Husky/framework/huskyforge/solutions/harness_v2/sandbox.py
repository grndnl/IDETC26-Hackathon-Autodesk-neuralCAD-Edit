from __future__ import annotations

import os
import resource
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time
import json
from pathlib import Path
from typing import Any

from .contracts import ExecutionResult
from .hashing import file_manifest, sha256_file


_CADQUERY_PACKAGE_ALLOWLIST = (
    "OCP",
    "cadquery",
    "cadquery_ocp",
    "cadquery_ocp.libs",
    "cadquery_ocp_proxy",
    "casadi",
    "ezdxf",
    "fontTools",
    "multimethod",
    "nlopt",
    "numpy",
    "numpy.libs",
    "pyparsing",
    "runtype",
    "typing_extensions.py",
    "vtk.py",
    "vtkmodules",
)

_ARIAL_COMPATIBLE_FONT_CANDIDATES = (
    Path("/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf"),
    Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
)

_FONTCONFIG_TEXT = """<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "urn:fontconfig:fonts.dtd">
<fontconfig>
  <dir>/opt/fonts</dir>
  <cachedir>/tmp/fontconfig-cache</cachedir>
  <alias binding="same">
    <family>Arial</family>
    <prefer><family>Liberation Sans</family></prefer>
  </alias>
</fontconfig>
"""


class SandboxUnavailable(RuntimeError):
    pass


class BubblewrapCadSandbox:
    """Execute generated CadQuery code with no host network or workspace view.

    The outer ``unshare -Urn`` creates a user-owned network namespace with no
    interfaces or routes.  Bubblewrap then constructs a minimal filesystem and
    PID namespace without attempting its blocked loopback configuration.
    """

    def __init__(
        self,
        *,
        timeout_seconds: int = 75,
        cpu_seconds: int = 60,
        memory_bytes: int = 4 * 1024**3,
        max_file_bytes: int = 128 * 1024**2,
        max_processes: int = 64,
        max_log_bytes: int = 512 * 1024,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.cpu_seconds = cpu_seconds
        self.memory_bytes = memory_bytes
        self.max_file_bytes = max_file_bytes
        self.max_processes = max_processes
        self.max_log_bytes = max_log_bytes
        self.bwrap = shutil.which("bwrap")
        self.unshare = shutil.which("unshare")
        if not self.bwrap or not self.unshare:
            raise SandboxUnavailable("Both bwrap and unshare are required")

        self.runtime_root = Path(sys.base_prefix).resolve()
        self.venv_root = Path(sys.prefix).resolve()
        if self.runtime_root == self.venv_root:
            raise SandboxUnavailable("Run the controller from the project virtual environment")
        purelib = Path(sysconfig.get_paths()["purelib"]).resolve()
        try:
            purelib_relative = purelib.relative_to(self.venv_root)
        except ValueError as error:
            raise SandboxUnavailable("Python site-packages is outside the active virtual environment") from error
        self.purelib = purelib
        self.sandbox_pythonpath = Path("/opt/site-packages")
        version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        self.runtime_python = self.runtime_root / "bin" / version
        self.runtime_stdlib = self.runtime_root / "lib" / version
        self.runtime_libpython = (
            self.runtime_root
            / "lib"
            / f"libpython{sys.version_info.major}.{sys.version_info.minor}.so.1.0"
        )
        self.sandbox_python = f"/runtime/bin/{version}"
        if not self.runtime_python.is_file():
            raise SandboxUnavailable(f"Python runtime executable not found: {version}")
        if not self.runtime_stdlib.is_dir() or not self.runtime_libpython.is_file():
            raise SandboxUnavailable("Python standard library or shared library is unavailable")

        self.package_mounts: tuple[tuple[Path, Path], ...] = tuple(
            (self.purelib / name, self.sandbox_pythonpath / name)
            for name in _CADQUERY_PACKAGE_ALLOWLIST
        )
        missing = [str(source) for source, _ in self.package_mounts if not source.exists()]
        if missing:
            raise SandboxUnavailable(f"Required sandbox dependencies are missing: {missing}")

        self.arial_compatible_font = next(
            (
                path.resolve()
                for path in _ARIAL_COMPATIBLE_FONT_CANDIDATES
                if path.is_file()
            ),
            None,
        )

        sysconfig_name = getattr(sysconfig, "_get_sysconfigdata_name")()
        self.sysconfig_source = self.runtime_stdlib / f"{sysconfig_name}.py"
        self.sysconfig_target = Path(f"/runtime/lib/{version}/{sysconfig_name}.py")
        if not self.sysconfig_source.is_file():
            raise SandboxUnavailable("Python sysconfig data source is unavailable")

        cache_targets: list[Path] = []
        runtime_site_packages = self.runtime_stdlib / "site-packages"
        for cache in self.runtime_stdlib.rglob("__pycache__"):
            if runtime_site_packages == cache or runtime_site_packages in cache.parents:
                continue
            cache_targets.append(Path(f"/runtime/lib/{version}") / cache.relative_to(self.runtime_stdlib))
        for source, target in self.package_mounts:
            if not source.is_dir():
                continue
            cache_targets.extend(
                target / cache.relative_to(source)
                for cache in source.rglob("__pycache__")
            )
        self.cache_targets = tuple(sorted(set(cache_targets), key=str))
        self.runner_path = Path(__file__).with_name("_sandbox_runner.py").resolve()
        # Fault-tolerant blending, exposed to generated code inside the sandbox.
        # OpenCASCADE refuses a whole fillet when one edge cannot take it; this
        # lets generated code recover the edges that can.
        self.helper_path = Path(__file__).with_name("blend.py").resolve()
        self.solutions_package = Path(__file__).resolve().parents[1]
        self.postprocess_bundle_root: Path | None = None
        self.postprocess_bundle_manifest: dict[str, str] | None = None

    def _write_fontconfig(self, directory: Path) -> Path | None:
        if self.arial_compatible_font is None:
            return None
        path = directory / "fonts.conf"
        path.write_text(_FONTCONFIG_TEXT, encoding="utf-8")
        return path

    def _font_mount_arguments(self, fontconfig_file: Path | None) -> list[str]:
        if fontconfig_file is None or self.arial_compatible_font is None:
            return []
        return [
            "--dir",
            "/opt/fontconfig",
            "--dir",
            "/opt/fonts",
            "--ro-bind",
            str(fontconfig_file),
            "/opt/fontconfig/fonts.conf",
            "--ro-bind",
            str(self.arial_compatible_font),
            "/opt/fonts/LiberationSans-Regular.ttf",
        ]

    @staticmethod
    def _font_environment_arguments(fontconfig_file: Path | None) -> list[str]:
        if fontconfig_file is None:
            return []
        return [
            "--setenv",
            "FONTCONFIG_FILE",
            "/opt/fontconfig/fonts.conf",
            "--setenv",
            "FONTCONFIG_PATH",
            "/opt/fontconfig",
        ]

    def _font_asset_report(self) -> dict[str, Any]:
        if self.arial_compatible_font is None:
            return {"available": False, "requested_family": "Arial"}
        return {
            "available": True,
            "requested_family": "Arial",
            "resolved_family": "Liberation Sans",
            "sha256": sha256_file(self.arial_compatible_font),
            "sandbox_path": "/opt/fonts/LiberationSans-Regular.ttf",
        }

    def configure_postprocess_code_bundle(
        self, bundle_root: str | Path, expected_manifest: dict[str, str]
    ) -> None:
        root = Path(bundle_root).resolve(strict=True)
        if file_manifest(root) != expected_manifest:
            raise SandboxUnavailable("Frozen postprocess code bundle hash mismatch")
        solutions = root / "solutions"
        if not (solutions / "harness_v2" / "_candidate_worker.py").is_file():
            raise SandboxUnavailable("Frozen postprocess code bundle is incomplete")
        self.postprocess_bundle_root = root
        self.postprocess_bundle_manifest = dict(expected_manifest)
        self.runner_path = solutions / "harness_v2" / "_sandbox_runner.py"

    def _limits(self) -> None:
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (self.cpu_seconds, self.cpu_seconds + 2))
        resource.setrlimit(resource.RLIMIT_AS, (self.memory_bytes, self.memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (self.max_file_bytes, self.max_file_bytes))
        # RLIMIT_NPROC is intentionally installed by the mounted Python worker
        # after unshare+bubblewrap have created their namespaces.  Applying it
        # here would count every host task owned by this shared real UID and can
        # prevent the namespace launcher itself from cloning, even though the
        # sandbox has not started any process.  The worker lowers both the soft
        # and hard limits before any provider-authored function executes.
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    def _command(
        self,
        *,
        source_step: Path,
        runner_file: Path,
        helper_file: Path,
        generated_file: Path,
        sanitized_sysconfig: Path,
        fontconfig_file: Path | None,
        output_dir: Path,
    ) -> list[str]:
        command = [
            self.unshare,
            "-Urn",
            self.bwrap,
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--hostname",
            "cad-sandbox",
            "--die-with-parent",
            "--new-session",
            "--as-pid-1",
            "--cap-drop",
            "ALL",
            "--dir",
            "/usr",
            "--ro-bind",
            "/usr/lib64",
            "/usr/lib64",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--dir",
            "/runtime",
            "--dir",
            "/runtime/bin",
            "--dir",
            "/runtime/lib",
            "--ro-bind",
            str(self.runtime_python),
            self.sandbox_python,
            "--ro-bind",
            str(self.runtime_libpython),
            f"/runtime/lib/{self.runtime_libpython.name}",
            "--ro-bind",
            str(self.runtime_stdlib),
            f"/runtime/lib/{self.runtime_stdlib.name}",
            "--tmpfs",
            f"/runtime/lib/{self.runtime_stdlib.name}/site-packages",
            "--ro-bind",
            str(sanitized_sysconfig),
            str(self.sysconfig_target),
            "--dir",
            "/opt",
            "--dir",
            str(self.sandbox_pythonpath),
        ]
        command.extend(self._font_mount_arguments(fontconfig_file))
        for source, target in self.package_mounts:
            command.extend(("--ro-bind", str(source), str(target)))
        # Host-created bytecode embeds absolute compilation paths.  Mask it so
        # imports compile read-only source under canonical sandbox paths.
        for target in self.cache_targets:
            command.extend(("--tmpfs", str(target)))
        command.extend(
            [
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--tmpfs",
            "/work",
            "--dir",
            "/app",
            "--dir",
            "/input",
            "--dir",
            "/output",
            "--ro-bind",
            str(runner_file),
            "/app/runner.py",
            "--ro-bind",
            str(helper_file),
            "/app/cad_helpers.py",
            "--ro-bind",
            str(generated_file),
            "/app/generated.py",
            "--ro-bind",
            str(source_step),
            "/input/source.step",
            "--bind",
            str(output_dir),
            "/output",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/runtime/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "PYTHONNOUSERSITE",
            "1",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "PYTHONPATH",
            str(self.sandbox_pythonpath),
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
            "--setenv",
            "MKL_NUM_THREADS",
            "1",
            "--setenv",
            "NUMEXPR_NUM_THREADS",
            "1",
            "--setenv",
            "NEURALCAD_MAX_PROCESSES",
            str(self.max_processes),
            ]
        )
        command.extend(self._font_environment_arguments(fontconfig_file))
        command.extend(
            [
            "--setenv",
            "LC_ALL",
            "C.UTF-8",
            self.sandbox_python,
            "/app/runner.py",
            ]
        )
        return command

    def execute(self, code: str, source_step: str | Path, output_dir: str | Path) -> ExecutionResult:
        if (
            self.postprocess_bundle_root is not None
            and file_manifest(self.postprocess_bundle_root) != self.postprocess_bundle_manifest
        ):
            raise SandboxUnavailable("Frozen generated-code runner bundle changed after registration")
        source = Path(source_step).resolve(strict=True)
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        source_hash_before = sha256_file(source)
        staged_hash_before: str | None = None
        staged_hash_after: str | None = None

        with tempfile.TemporaryDirectory(prefix="cad-sandbox-controller-") as temp_name:
            temp = Path(temp_name)
            staged_source = temp / "source.step"
            staged_runner = temp / "runner.py"
            staged_helpers = temp / "cad_helpers.py"
            generated = temp / "generated.py"
            sanitized_sysconfig = temp / "sysconfigdata.py"
            fontconfig_file = self._write_fontconfig(temp)
            anonymous_output = temp / "output"
            shutil.copy2(source, staged_source)
            staged_hash_before = sha256_file(staged_source)
            shutil.copy2(self.runner_path, staged_runner)
            shutil.copy2(self.helper_path, staged_helpers)
            generated.write_text(code, encoding="utf-8")
            sysconfig_text = self.sysconfig_source.read_text(encoding="utf-8")
            sysconfig_text = sysconfig_text.replace(str(self.runtime_root), "/runtime")
            if str(Path.home()) in sysconfig_text or str(self.venv_root) in sysconfig_text:
                raise SandboxUnavailable("Sanitized Python sysconfig still contains a host identity path")
            sanitized_sysconfig.write_text(sysconfig_text, encoding="utf-8")
            anonymous_output.mkdir(mode=0o700)
            stdout_path = temp / "stdout.log"
            stderr_path = temp / "stderr.log"
            command = self._command(
                source_step=staged_source,
                runner_file=staged_runner,
                helper_file=staged_helpers,
                generated_file=generated,
                sanitized_sysconfig=sanitized_sysconfig,
                fontconfig_file=fontconfig_file,
                output_dir=anonymous_output,
            )
            started = time.monotonic()
            timed_out = False
            with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"},
                    preexec_fn=self._limits,
                )
                try:
                    return_code = process.wait(timeout=self.timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    return_code = process.wait(timeout=10)
            duration = time.monotonic() - started
            stdout = stdout_path.read_bytes()[: self.max_log_bytes].decode("utf-8", errors="replace")
            stderr = stderr_path.read_bytes()[: self.max_log_bytes].decode("utf-8", errors="replace")

            copied_bytes = 0
            for artifact in sorted(anonymous_output.rglob("*")):
                if artifact.is_symlink():
                    stderr += f"\nRejected sandbox symlink artifact: {artifact.name}"
                    continue
                if not artifact.is_file():
                    continue
                relative = artifact.relative_to(anonymous_output)
                if relative.as_posix() != "candidate.step":
                    return_code = 92
                    stderr += f"\nRejected unexpected generated-code artifact: {relative.as_posix()}"
                    continue
                copied_bytes += artifact.stat().st_size
                if copied_bytes > self.max_file_bytes:
                    return_code = 91
                    stderr += "\nSandbox artifacts exceeded the controller copy budget."
                    break
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(artifact, destination)

            # Hash the exact file mounted at /input/source.step while the
            # anonymous staging directory still exists.  Hashing only the
            # original host source would not prove that the mounted copy stayed
            # immutable.
            staged_hash_after = sha256_file(staged_source)

        source_hash_after = sha256_file(source)
        staged_source_immutable = (
            staged_hash_before is not None
            and staged_hash_after is not None
            and staged_hash_before == source_hash_before
            and staged_hash_after == staged_hash_before
        )
        host_source_immutable = source_hash_before == source_hash_after
        report: dict[str, Any] = {
            "filesystem_isolation": "bubblewrap_minimal_mounts",
            "network_isolation": "outer_unshare_user_network_namespace_no_routes",
            "process_metadata_isolation": "proc_not_mounted+bwrap_as_pid_1",
            "host_path_isolation": "anonymous_controller_staging",
            "host_identity_isolation": "fixed_uts_hostname+sanitized_runtime_paths",
            "dependency_mount": "cadquery_allowlist_without_host_bytecode_or_project_metadata",
            "font_asset": self._font_asset_report(),
            "environment": "cleared",
            "source_mount": "/input/source.step:read_only",
            "output_mount": "/output:read_write",
            "host_source_sha256_before": source_hash_before,
            "host_source_sha256_after": source_hash_after,
            "staged_source_sha256_before": staged_hash_before,
            "staged_source_sha256_after": staged_hash_after,
            "host_source_immutable": host_source_immutable,
            "staged_source_immutable": staged_source_immutable,
            "source_immutable": host_source_immutable and staged_source_immutable,
            "limits": {
                "wall_seconds": self.timeout_seconds,
                "cpu_seconds": self.cpu_seconds,
                "memory_bytes": self.memory_bytes,
                "max_file_bytes": self.max_file_bytes,
                "max_processes": self.max_processes,
                "max_log_bytes": self.max_log_bytes,
            },
        }
        if not (host_source_immutable and staged_source_immutable):
            return_code = 90
            stderr += "\nController detected source or mounted-copy hash mutation."
        return ExecutionResult(
            return_code=return_code,
            timed_out=timed_out,
            duration_seconds=duration,
            stdout=stdout,
            stderr=stderr,
            command_kind="unshare+bubblewrap",
            sandbox_report=report,
        )

    def postprocess_candidate(
        self,
        *,
        source_step: str | Path,
        candidate_step: str | Path,
        roundtrip_reference_step: str | Path,
        execution: ExecutionResult,
        execution_started_epoch: float,
        expected_source_sha256: str,
        instruction: str,
        output_dir: str | Path,
        starter_views: tuple[str, ...],
        image_size: int,
        request_assertions: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        """Parse and validate candidate geometry outside the provider process."""

        source = Path(source_step).resolve(strict=True)
        candidate = Path(candidate_step).resolve(strict=True)
        roundtrip = Path(roundtrip_reference_step).resolve(strict=True)
        output = Path(output_dir).resolve()
        source_hash_before = sha256_file(source)
        candidate_hash_before = sha256_file(candidate)
        roundtrip_hash_before = sha256_file(roundtrip)
        staged_hashes_before: dict[str, str] = {}
        staged_hashes_after: dict[str, str] = {}

        with tempfile.TemporaryDirectory(prefix="cad-postprocess-controller-") as temp_name:
            temp = Path(temp_name)
            staged_input = temp / "input"
            staged_output = temp / "output"
            staged_app = temp / "app"
            staged_solutions = staged_app / "solutions"
            staged_harness = staged_solutions / "harness_v2"
            staged_input.mkdir()
            staged_output.mkdir()
            staged_harness.mkdir(parents=True)
            shutil.copy2(source, staged_input / "source.step")
            shutil.copy2(candidate, staged_input / "candidate.step")
            shutil.copy2(roundtrip, staged_input / "roundtrip.step")
            staged_hashes_before = {
                name: sha256_file(staged_input / name)
                for name in ("source.step", "candidate.step", "roundtrip.step")
            }
            if self.postprocess_bundle_root is not None:
                if file_manifest(self.postprocess_bundle_root) != self.postprocess_bundle_manifest:
                    raise SandboxUnavailable("Frozen postprocess code bundle changed after registration")
                source_solutions = self.postprocess_bundle_root / "solutions"
            else:
                source_solutions = self.solutions_package
            shutil.copy2(source_solutions / "__init__.py", staged_solutions / "__init__.py")
            for module in source_solutions.joinpath("harness_v2").glob("*.py"):
                shutil.copy2(module, staged_harness / module.name)
            (staged_input / "execution.json").write_text(
                json.dumps(
                    {
                        "return_code": execution.return_code,
                        "timed_out": execution.timed_out,
                        "duration_seconds": execution.duration_seconds,
                        "stdout": execution.stdout,
                        "stderr": execution.stderr,
                        "command_kind": execution.command_kind,
                        "sandbox_report": execution.sandbox_report,
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            (staged_input / "request.json").write_text(
                json.dumps(
                    {
                        "execution_started_epoch": execution_started_epoch,
                        "expected_source_sha256": expected_source_sha256,
                        "instruction": instruction,
                        "starter_views": list(starter_views),
                        "image_size": image_size,
                        "request_assertions": request_assertions,
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            sanitized_sysconfig = temp / "sysconfigdata.py"
            fontconfig_file = self._write_fontconfig(temp)
            sysconfig_text = self.sysconfig_source.read_text(encoding="utf-8")
            sysconfig_text = sysconfig_text.replace(str(self.runtime_root), "/runtime")
            if str(Path.home()) in sysconfig_text or str(self.venv_root) in sysconfig_text:
                raise SandboxUnavailable("Sanitized Python sysconfig still contains a host identity path")
            sanitized_sysconfig.write_text(sysconfig_text, encoding="utf-8")

            command = [
                self.unshare,
                "-Urn",
                self.bwrap,
                "--unshare-pid",
                "--unshare-ipc",
                "--unshare-uts",
                "--hostname",
                "cad-validator",
                "--die-with-parent",
                "--new-session",
                "--as-pid-1",
                "--cap-drop",
                "ALL",
                "--dir",
                "/usr",
                "--ro-bind",
                "/usr/lib64",
                "/usr/lib64",
                "--symlink",
                "usr/lib64",
                "/lib64",
                "--dir",
                "/runtime",
                "--dir",
                "/runtime/bin",
                "--dir",
                "/runtime/lib",
                "--ro-bind",
                str(self.runtime_python),
                self.sandbox_python,
                "--ro-bind",
                str(self.runtime_libpython),
                f"/runtime/lib/{self.runtime_libpython.name}",
                "--ro-bind",
                str(self.runtime_stdlib),
                f"/runtime/lib/{self.runtime_stdlib.name}",
                "--tmpfs",
                f"/runtime/lib/{self.runtime_stdlib.name}/site-packages",
                "--ro-bind",
                str(sanitized_sysconfig),
                str(self.sysconfig_target),
                "--dir",
                "/opt",
                "--dir",
                str(self.sandbox_pythonpath),
            ]
            command.extend(self._font_mount_arguments(fontconfig_file))
            for package_source, target in self.package_mounts:
                command.extend(("--ro-bind", str(package_source), str(target)))
            for target in self.cache_targets:
                command.extend(("--tmpfs", str(target)))
            command.extend(
                [
                    "--dev",
                    "/dev",
                    "--tmpfs",
                    "/tmp",
                    "--dir",
                    "/app",
                    "--ro-bind",
                    str(staged_solutions),
                    "/app/solutions",
                    "--ro-bind",
                    str(staged_input),
                    "/input",
                    "--bind",
                    str(staged_output),
                    "/output",
                    "--chdir",
                    "/tmp",
                    "--clearenv",
                    "--setenv",
                    "PATH",
                    "/runtime/bin",
                    "--setenv",
                    "HOME",
                    "/tmp",
                    "--setenv",
                    "PYTHONNOUSERSITE",
                    "1",
                    "--setenv",
                    "PYTHONDONTWRITEBYTECODE",
                    "1",
                    "--setenv",
                    "PYTHONPATH",
                    f"/app:{self.sandbox_pythonpath}",
                    "--setenv",
                    "OPENBLAS_NUM_THREADS",
                    "1",
                    "--setenv",
                    "OMP_NUM_THREADS",
                    "1",
                    "--setenv",
                    "MKL_NUM_THREADS",
                    "1",
                    "--setenv",
                    "NUMEXPR_NUM_THREADS",
                    "1",
                    "--setenv",
                    "NEURALCAD_MAX_PROCESSES",
                    str(self.max_processes),
                ]
            )
            command.extend(self._font_environment_arguments(fontconfig_file))
            command.extend(
                [
                    "--setenv",
                    "LC_ALL",
                    "C.UTF-8",
                    self.sandbox_python,
                    "-m",
                    "solutions.harness_v2._candidate_worker",
                ]
            )
            stdout_path = temp / "stdout.log"
            stderr_path = temp / "stderr.log"
            started = time.monotonic()
            timed_out = False
            with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    env={"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"},
                    preexec_fn=self._limits,
                )
                try:
                    return_code = process.wait(timeout=self.timeout_seconds)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    return_code = process.wait(timeout=10)
            duration = time.monotonic() - started
            stdout = stdout_path.read_bytes()[: self.max_log_bytes].decode("utf-8", errors="replace")
            stderr = stderr_path.read_bytes()[: self.max_log_bytes].decode("utf-8", errors="replace")
            copied_bytes = 0
            allowed_outputs = {
                "candidate.stl",
                "validation.json",
                "postprocess_summary.json",
            }
            for artifact in sorted(staged_output.rglob("*")):
                if artifact.is_symlink():
                    return_code = 92
                    stderr += f"\nRejected postprocess symlink artifact: {artifact.name}"
                    continue
                if not artifact.is_file():
                    continue
                relative = artifact.relative_to(staged_output)
                if relative.as_posix() not in allowed_outputs:
                    return_code = 92
                    stderr += f"\nRejected unexpected postprocess artifact: {relative.as_posix()}"
                    continue
                copied_bytes += artifact.stat().st_size
                if copied_bytes > self.max_file_bytes:
                    return_code = 91
                    stderr += "\nPostprocess artifacts exceeded the controller copy budget."
                    break
                destination = output / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(artifact, destination)
            staged_hashes_after = {
                name: sha256_file(staged_input / name)
                for name in ("source.step", "candidate.step", "roundtrip.step")
            }

        source_hash_after = sha256_file(source)
        candidate_hash_after = sha256_file(candidate)
        roundtrip_hash_after = sha256_file(roundtrip)
        host_inputs_immutable = (
            source_hash_before == source_hash_after
            and candidate_hash_before == candidate_hash_after
            and roundtrip_hash_before == roundtrip_hash_after
        )
        expected_staged = {
            "source.step": source_hash_before,
            "candidate.step": candidate_hash_before,
            "roundtrip.step": roundtrip_hash_before,
        }
        staged_inputs_immutable = (
            staged_hashes_before == expected_staged
            and staged_hashes_after == staged_hashes_before
        )
        inputs_immutable = host_inputs_immutable and staged_inputs_immutable
        if not inputs_immutable:
            return_code = 90
            stderr += "\nController detected trusted-worker input mutation."
        return ExecutionResult(
            return_code=return_code,
            timed_out=timed_out,
            duration_seconds=duration,
            stdout=stdout,
            stderr=stderr,
            command_kind="unshare+bubblewrap:trusted-candidate-postprocess",
            sandbox_report={
                "filesystem_isolation": "bubblewrap_minimal_mounts",
                "network_isolation": "outer_unshare_user_network_namespace_no_routes",
                "environment": "cleared",
                "font_asset": self._font_asset_report(),
                "hostname": "cad-validator",
                "untrusted_candidate_parsed_out_of_process": True,
                "inputs_immutable": inputs_immutable,
                "host_inputs_immutable": host_inputs_immutable,
                "staged_inputs_immutable": staged_inputs_immutable,
                "staged_sha256_before": staged_hashes_before,
                "staged_sha256_after": staged_hashes_after,
                "source_sha256": source_hash_after,
                "candidate_sha256": candidate_hash_after,
                "roundtrip_sha256": roundtrip_hash_after,
                "limits": {
                    "wall_seconds": self.timeout_seconds,
                    "cpu_seconds": self.cpu_seconds,
                    "memory_bytes": self.memory_bytes,
                    "max_file_bytes": self.max_file_bytes,
                    "max_processes": self.max_processes,
                    "max_log_bytes": self.max_log_bytes,
                },
            },
        )
