"""Shared subprocess boundary for Autodesk standard-view rendering."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from .contracts import CameraState, ShapeSummary, WorkbenchFailure
from .process_safety import terminate_process_group
from .render_runner import VIEW_DIRECTIONS

_MAX_CAPTURED_OUTPUT_CHARS = 200_000
_PROCESS_SHUTDOWN_SECONDS = 5.0


def union_shape_summary(summaries: tuple[ShapeSummary, ...]) -> ShapeSummary:
    """Return a framing-only summary spanning every supplied shape."""

    if not summaries:
        raise ValueError("at least one shape summary is required")
    bounds = (
        min(item.bounds[0] for item in summaries),
        min(item.bounds[1] for item in summaries),
        min(item.bounds[2] for item in summaries),
        max(item.bounds[3] for item in summaries),
        max(item.bounds[4] for item in summaries),
        max(item.bounds[5] for item in summaries),
    )
    center = tuple((bounds[index] + bounds[index + 3]) / 2.0 for index in range(3))
    return ShapeSummary(
        body_count=sum(item.body_count for item in summaries),
        solid_count=sum(item.solid_count for item in summaries),
        face_count=sum(item.face_count for item in summaries),
        edge_count=sum(item.edge_count for item in summaries),
        vertex_count=sum(item.vertex_count for item in summaries),
        volume=sum(item.volume for item in summaries),
        center=center,
        bounds=bounds,
    )


def standard_camera(
    summary: ShapeSummary, size: tuple[int, int], view: str
) -> CameraState:
    """Construct one deterministic Autodesk standard-view camera."""

    try:
        outward = VIEW_DIRECTIONS[view]
    except KeyError as error:
        raise WorkbenchFailure(
            "unknown_view",
            "view is not an Autodesk standard view",
            details={"view": view, "available": sorted(VIEW_DIRECTIONS)},
        ) from error
    magnitude = math.sqrt(sum(value * value for value in outward))
    unit = tuple(value / magnitude for value in outward)
    span = (
        summary.bounds[3] - summary.bounds[0],
        summary.bounds[4] - summary.bounds[1],
        summary.bounds[5] - summary.bounds[2],
    )
    diagonal = math.sqrt(sum(value * value for value in span))
    distance = max(diagonal * 2.5, 10.0)
    position = tuple(
        summary.center[index] + unit[index] * distance for index in range(3)
    )
    up = (0.0, 1.0, 0.0) if abs(outward[2]) > 0.9 else (0.0, 0.0, 1.0)
    return CameraState(
        projection="orthographic",
        position=position,
        direction=tuple(-value for value in unit),
        up=up,
        target=summary.center,
        scale=max(span) * 0.65 if max(span) > 0 else 1.0,
        width=int(size[0]),
        height=int(size[1]),
    )


def _validate_png(path: Path, expected_size: tuple[int, int], failure_code: str) -> None:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path).convert("RGB") as image:
            if image.size != expected_size:
                raise ValueError(f"expected {expected_size}, got {image.size}")
            if not any(low < high for low, high in image.getextrema()):
                raise ValueError("renderer produced a uniform image")
    except Exception as error:
        raise WorkbenchFailure(
            failure_code,
            f"renderer produced an invalid PNG: {type(error).__name__}: {error}",
            details={"image_path": str(path)},
        ) from error


def _is_display_connection_failure(stderr: str) -> bool:
    lowered = stderr.lower()
    return any(
        marker in lowered
        for marker in (
            "aspect_displayconnectiondefinitionerror",
            "can not connect to server",
            "cannot connect to server",
            "could not connect to display",
        )
    )


def _fresh_display_retry_reason(returncode: int, stderr: str) -> str | None:
    if returncode == 0:
        return None
    if _is_display_connection_failure(stderr):
        return "display_connection_failure"
    if returncode < 0:
        return "renderer_signal_death"
    if not stderr.strip():
        return "nonzero_exit_without_diagnostics"
    return None


def _should_retry_with_fresh_display(returncode: int, stderr: str) -> bool:
    """Return whether one isolated-display retry can disambiguate infrastructure."""

    return _fresh_display_retry_reason(int(returncode), str(stderr)) is not None


def _bounded_output(value: object) -> tuple[str, bool, int]:
    text = str(value or "")
    original_length = len(text)
    if original_length <= _MAX_CAPTURED_OUTPUT_CHARS:
        return text, False, original_length
    marker = "\n...[renderer output truncated; tail retained]...\n"
    retained = _MAX_CAPTURED_OUTPUT_CHARS - len(marker)
    return marker + text[-retained:], True, original_length


def _format_attempt_output(attempts: list[tuple[str, object]], attribute: str) -> str:
    if len(attempts) == 1:
        combined = str(getattr(attempts[0][1], attribute, ""))
    else:
        combined = "".join(
            f"[{label}]\n{getattr(completed, attribute, '')}\n"
            for label, completed in attempts
        )
    return _bounded_output(combined)[0]


def _run_process_group(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    capture_output: bool,
    text: bool,
    timeout: float,
    check: bool,
):
    """Run one renderer in a dedicated, forcibly reclaimable process group."""

    if not capture_output or not text or check:
        raise ValueError("renderer process contract requires captured text and check=False")
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    cleanup_failed = False
    stdout = ""
    stderr = ""
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        terminate_process_group(process.pid, force=False)
        try:
            stdout, stderr = process.communicate(timeout=_PROCESS_SHUTDOWN_SECONDS)
        except subprocess.TimeoutExpired:
            terminate_process_group(process.pid, force=True)
            try:
                stdout, stderr = process.communicate(
                    timeout=_PROCESS_SHUTDOWN_SECONDS
                )
            except subprocess.TimeoutExpired:
                cleanup_failed = True
    cleanup_failed = cleanup_failed or process.poll() is None
    return SimpleNamespace(
        args=command,
        returncode=process.returncode if process.returncode is not None else -9,
        stdout=stdout or "",
        stderr=stderr or "",
        timed_out=timed_out,
        cleanup_failed=cleanup_failed,
        elapsed_seconds=max(0.0, time.monotonic() - started),
    )


def _persist_render_attempts(
    attempts: list[tuple[str, object]],
    attempt_records: list[dict[str, object]],
    *,
    stdout_path: Path,
    stderr_path: Path,
) -> Path:
    stdout_path.write_text(
        _format_attempt_output(attempts, "stdout"), encoding="utf-8"
    )
    stderr_path.write_text(
        _format_attempt_output(attempts, "stderr"), encoding="utf-8"
    )
    attempts_path = stdout_path.with_suffix(".attempts.json")
    attempts_path.write_text(
        json.dumps(
            {
                "attempts": attempt_records,
                "fresh_display_retry_count": max(0, len(attempt_records) - 1),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return attempts_path


def _run_render_request(
    command: list[str],
    *,
    repository_root: Path,
    environment: dict[str, str],
    timeout_seconds: float,
    stdout_path: Path,
    stderr_path: Path,
    failure_code: str,
):
    attempts: list[tuple[str, object]] = []
    attempt_records: list[dict[str, object]] = []
    completed = _run_process_group(
        command,
        cwd=repository_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    attempts.append(("inherited display attempt", completed))
    retry_reason = (
        None
        if getattr(completed, "timed_out", False)
        else _fresh_display_retry_reason(
            int(completed.returncode), str(completed.stderr)
        )
    )
    attempt_records.append(
        _render_attempt_record(
            label="inherited display attempt",
            completed=completed,
            display=environment.get("DISPLAY"),
            retry_reason=retry_reason,
            timeout_seconds=timeout_seconds,
        )
    )
    if retry_reason is not None:
        xvfb_run = shutil.which("xvfb-run", path=environment.get("PATH"))
        if xvfb_run is not None:
            retry_environment = dict(environment)
            retry_environment.pop("DISPLAY", None)
            retry_environment.pop("XAUTHORITY", None)
            completed = _run_process_group(
                [xvfb_run, "-a", *command],
                cwd=repository_root,
                env=retry_environment,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            attempts.append(("fresh Xvfb retry", completed))
            attempt_records.append(
                _render_attempt_record(
                    label="fresh Xvfb retry",
                    completed=completed,
                    display=None,
                    retry_reason=None,
                    fresh_display=True,
                    timeout_seconds=timeout_seconds,
                )
            )
    attempts_path = _persist_render_attempts(
        attempts,
        attempt_records,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
    )
    timed_out = any(bool(item.get("timed_out")) for item in attempt_records)
    cleanup_failed = any(
        bool(item.get("cleanup_failed")) for item in attempt_records
    )
    if cleanup_failed:
        raise WorkbenchFailure(
            failure_code,
            "renderer process group survived forced termination",
            details={"attempts_path": str(attempts_path)},
        )
    if timed_out:
        raise WorkbenchFailure(
            failure_code,
            "rendering exceeded its time limit",
            details={
                "attempts_path": str(attempts_path),
                "timeout_seconds": float(timeout_seconds),
            },
        )
    return completed


def _render_attempt_record(
    *,
    label: str,
    completed: object,
    display: str | None,
    retry_reason: str | None,
    fresh_display: bool = False,
    timeout_seconds: float | None = None,
) -> dict[str, object]:
    stdout, stdout_truncated, stdout_length = _bounded_output(
        getattr(completed, "stdout", "")
    )
    stderr, stderr_truncated, stderr_length = _bounded_output(
        getattr(completed, "stderr", "")
    )
    return {
        "display": display,
        "fresh_display": fresh_display,
        "label": label,
        "cleanup_failed": bool(getattr(completed, "cleanup_failed", False)),
        "elapsed_seconds": float(getattr(completed, "elapsed_seconds", 0.0)),
        "returncode": int(getattr(completed, "returncode", 1)),
        "retry_eligible": retry_reason is not None,
        "retry_reason": retry_reason,
        "stderr_length": stderr_length,
        "stderr_preview": stderr[-2000:],
        "stderr_truncated": stderr_truncated,
        "stdout_length": stdout_length,
        "stdout_truncated": stdout_truncated,
        "timed_out": bool(getattr(completed, "timed_out", False)),
        "timeout_seconds": timeout_seconds,
    }


def render_step_views(
    step_path: Path,
    output_dir: Path,
    *,
    views: tuple[str, ...],
    size: tuple[int, int],
    python_executable: Path,
    timeout_seconds: float,
    failure_code: str,
) -> dict[str, Path]:
    """Render named views with the repository's existing AIS runner."""

    repository_root = Path(__file__).resolve().parents[2]
    request_path = output_dir / "render_request.json"
    request_path.write_text(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "size": list(size),
                "step_path": str(step_path),
                "views": list(views),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    environment = {
        key: os.environ[key]
        for key in (
            "DISPLAY",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            "PATH",
            "XAUTHORITY",
        )
        if key in os.environ
    }
    environment["PYTHONPATH"] = str(repository_root)
    completed = _run_render_request(
        [
            str(Path(python_executable).expanduser().absolute()),
            "-m",
            "src.cad_workbench.render_runner",
            str(request_path),
        ],
        repository_root=repository_root,
        environment=environment,
        timeout_seconds=timeout_seconds,
        stdout_path=output_dir / "render_stdout.txt",
        stderr_path=output_dir / "render_stderr.txt",
        failure_code=failure_code,
    )
    if completed.returncode != 0:
        raise WorkbenchFailure(
            failure_code,
            "rendering subprocess failed",
            details={
                "returncode": completed.returncode,
                "stderr": completed.stderr[-2000:],
            },
        )
    paths = {name: output_dir / f"tmp_{name}.png" for name in views}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise WorkbenchFailure(
            failure_code,
            "renderer did not produce every requested view",
            details={"missing_views": missing},
        )
    for path in paths.values():
        _validate_png(path, (int(size[0]), int(size[1])), failure_code)
    return paths


def render_step_cameras(
    step_path: Path,
    outputs: Mapping[str, tuple[Path, CameraState]],
    *,
    python_executable: Path,
    timeout_seconds: float,
    failure_code: str,
) -> dict[str, Path]:
    """Render explicit cameras for one STEP in one existing AIS subprocess."""
    if not outputs:
        raise ValueError("at least one explicit camera output is required")
    normalized: dict[str, tuple[Path, CameraState]] = {}
    for name, value in outputs.items():
        if not isinstance(name, str) or not name:
            raise ValueError("explicit camera output names must be non-empty text")
        output_path, camera = value
        path = Path(output_path).expanduser().absolute()
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized[name] = (path, camera)

    repository_root = Path(__file__).resolve().parents[2]
    first_output = next(iter(normalized.values()))[0]
    if len(normalized) == 1:
        request_path = first_output.with_suffix(".request.json")
        stdout_path = first_output.with_suffix(".stdout.txt")
        stderr_path = first_output.with_suffix(".stderr.txt")
    else:
        request_path = first_output.parent / "render_batch.request.json"
        stdout_path = first_output.parent / "render_batch.stdout.txt"
        stderr_path = first_output.parent / "render_batch.stderr.txt"
    request_path.write_text(
        json.dumps(
            {
                "scenes": [
                    {
                        "camera": asdict(camera),
                        "highlights": [],
                        "marks": {},
                        "name": name,
                        "output_path": str(output_path),
                    }
                    for name, (output_path, camera) in normalized.items()
                ],
                "step_path": str(Path(step_path).expanduser().absolute()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    environment = {
        key: os.environ[key]
        for key in (
            "DISPLAY",
            "LANG",
            "LC_ALL",
            "LD_LIBRARY_PATH",
            "PATH",
            "XAUTHORITY",
        )
        if key in os.environ
    }
    environment["PYTHONPATH"] = str(repository_root)
    completed = _run_render_request(
        [
            str(Path(python_executable).expanduser().absolute()),
            "-m",
            "src.cad_workbench.render_runner",
            str(request_path),
        ],
        repository_root=repository_root,
        environment=environment,
        timeout_seconds=timeout_seconds,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        failure_code=failure_code,
    )
    if completed.returncode != 0:
        raise WorkbenchFailure(
            failure_code,
            "rendering subprocess failed",
            details={
                "returncode": completed.returncode,
                "stderr": completed.stderr[-2000:],
            },
        )
    paths = {name: value[0] for name, value in normalized.items()}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise WorkbenchFailure(
            failure_code,
            "renderer did not produce every requested comparison image",
            details={"missing_outputs": missing},
        )
    for name, path in paths.items():
        camera = normalized[name][1]
        _validate_png(path, (camera.width, camera.height), failure_code)
    return paths


def render_step_camera(
    step_path: Path,
    output_path: Path,
    *,
    camera: CameraState,
    python_executable: Path,
    timeout_seconds: float,
    failure_code: str,
) -> Path:
    """Render one STEP using an explicit camera through the existing AIS runner."""
    return render_step_cameras(
        step_path,
        {"image": (output_path, camera)},
        python_executable=python_executable,
        timeout_seconds=timeout_seconds,
        failure_code=failure_code,
    )["image"]
