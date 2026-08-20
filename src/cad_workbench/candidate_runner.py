"""Fresh-process entry point for one model-authored CadQuery candidate."""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

import cadquery as cq
from cadquery import exporters

from .inference_sandbox import (
    InferenceSandboxPolicy,
    install_process_read_boundary,
)
from .process_safety import install_resource_limits


def _is_inside(path_value: object, writable_root: Path) -> bool:
    if isinstance(path_value, int):
        return False
    try:
        path = Path(os.fsdecode(path_value)).resolve()
    except (TypeError, ValueError, OSError):
        return False
    return path.is_relative_to(writable_root)


def _install_candidate_audit_policy(writable_root: Path) -> None:
    """Deny ordinary Python writes outside the detached trial directory.

    This is an integrity guard, not a replacement for an OS sandbox. The parent
    still supplies only a copied input and validates a fresh exported STEP.
    """

    root = writable_root.resolve()
    write_flags = (
        os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
    )
    single_path_mutations = {
        "os.chdir",
        "os.chmod",
        "os.chown",
        "os.mkdir",
        "os.remove",
        "os.rmdir",
        "os.truncate",
        "os.unlink",
    }
    dual_path_mutations = {"os.link", "os.rename", "os.replace", "os.symlink"}

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event == "open":
            path, mode, flags = args[:3]
            mode_writes = isinstance(mode, str) and any(
                marker in mode for marker in ("w", "a", "x", "+")
            )
            flag_writes = isinstance(flags, int) and bool(flags & write_flags)
            if (mode_writes or flag_writes) and not _is_inside(path, root):
                raise PermissionError(
                    f"candidate write outside trial directory is blocked: {path}"
                )
        elif event in single_path_mutations:
            if not args or not _is_inside(args[0], root):
                raise PermissionError(
                    f"candidate filesystem mutation is blocked: {event}"
                )
        elif event in dual_path_mutations:
            if len(args) < 2 or not all(
                _is_inside(path, root) for path in args[:2]
            ):
                raise PermissionError(
                    f"candidate filesystem mutation is blocked: {event}"
                )
        elif event in {
            "os.exec",
            "os.posix_spawn",
            "os.spawn",
            "os.system",
            "subprocess.Popen",
        }:
            raise PermissionError("candidate process creation is blocked")
        elif event.startswith("socket.") and event not in {"socket.__new__"}:
            raise PermissionError("candidate network access is blocked")
        elif event.startswith("ctypes."):
            raise PermissionError("candidate native-library access is blocked")

    sys.addaudithook(audit)


def _write_result(path: Path, data: dict[str, object]) -> None:
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _export_candidate(result: object, candidate_step: Path) -> None:
    if result is None:
        raise ValueError("my_cad_function returned None")
    if isinstance(result, cq.Assembly):
        result.save(str(candidate_step))
        return
    shape = result.val() if hasattr(result, "val") else result
    exporters.export(shape, str(candidate_step), exportType="STEP")


def run(request_path: Path) -> int:
    install_resource_limits()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    source_path = Path(request["source_path"])
    result_path = Path(request["result_path"])
    candidate_step = Path(request["candidate_step"])
    policy_data = request.get("sandbox_policy")
    if policy_data is not None:
        policy = InferenceSandboxPolicy.from_data(policy_data)
        install_process_read_boundary(policy)
    _install_candidate_audit_policy(Path(request["trial_dir"]))
    try:
        source = source_path.read_text(encoding="utf-8")
        namespace = {
            "__builtins__": __builtins__,
            "cq": cq,
            "cadquery": cq,
            "exporters": exporters,
        }
        exec(compile(source, str(source_path), "exec"), namespace)
        function = namespace.get("my_cad_function")
        if not callable(function):
            raise ValueError("source does not define callable my_cad_function")
        function_args = {
            "input_file": request["input_step"],
            "output_dir": request["trial_dir"],
        }
        candidate = function(function_args)
    except BaseException as error:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_code": "candidate_exception",
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        return 1

    try:
        _export_candidate(candidate, candidate_step)
    except BaseException as error:
        _write_result(
            result_path,
            {
                "ok": False,
                "error_code": "export_failure",
                "error_type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        return 1

    _write_result(
        result_path,
        {"ok": True, "candidate_step": str(candidate_step)},
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1:
        print("usage: python -m src.cad_workbench.candidate_runner REQUEST.json")
        return 2
    return run(Path(arguments[0]).resolve())


if __name__ == "__main__":
    raise SystemExit(main())
