"""Static, secret-free worker for parsing and validating an untrusted candidate."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import resource
from pathlib import Path

from .candidate_store import atomic_json_write
from .contracts import ExecutionResult, jsonable
from .renderer import export_stl
from .validators import validate_candidate


def _install_socket_seccomp() -> None:
    """Deny socket creation in the trusted geometry worker as defense in depth."""

    library = ctypes.CDLL("libseccomp.so.2")
    library.seccomp_init.argtypes = [ctypes.c_uint32]
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    library.seccomp_rule_add.restype = ctypes.c_int
    library.seccomp_load.argtypes = [ctypes.c_void_p]
    library.seccomp_load.restype = ctypes.c_int
    library.seccomp_release.argtypes = [ctypes.c_void_p]
    library.seccomp_release.restype = None

    context = library.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError("seccomp_init failed")
    try:
        deny = 0x00050000 | errno.EPERM
        for syscall_name in (b"socket", b"socketpair"):
            syscall = library.seccomp_syscall_resolve_name(syscall_name)
            if syscall < 0:
                raise RuntimeError(
                    f"seccomp could not resolve {syscall_name.decode('ascii')}"
                )
            result = library.seccomp_rule_add(context, deny, syscall, 0)
            if result != 0:
                raise RuntimeError(f"seccomp_rule_add failed with {result}")
        result = library.seccomp_load(context)
        if result != 0:
            raise RuntimeError(f"seccomp_load failed with {result}")
    finally:
        library.seccomp_release(context)


def main() -> int:
    process_limit = int(os.environ["NEURALCAD_MAX_PROCESSES"])
    if process_limit <= 0:
        raise ValueError("NEURALCAD_MAX_PROCESSES must be positive")
    resource.setrlimit(
        resource.RLIMIT_NPROC,
        (process_limit, process_limit),
    )
    _install_socket_seccomp()
    input_dir = Path("/input")
    output_dir = Path("/output")
    request = json.loads((input_dir / "request.json").read_text(encoding="utf-8"))
    execution = ExecutionResult(
        **json.loads((input_dir / "execution.json").read_text(encoding="utf-8"))
    )
    source = input_dir / "source.step"
    candidate = input_dir / "candidate.step"
    roundtrip = input_dir / "roundtrip.step"
    views = tuple(request["starter_views"])
    image_size = int(request["image_size"])
    derivation_error: str | None = None

    if candidate.is_file() and candidate.stat().st_size > 0:
        try:
            export_stl(candidate, output_dir / "candidate.stl")
        except Exception as error:
            derivation_error = f"{type(error).__name__}: {error}"

    validation = validate_candidate(
        source_step=source,
        candidate_step=candidate,
        execution=execution,
        execution_started_epoch=float(request["execution_started_epoch"]),
        expected_source_sha256=request["expected_source_sha256"],
        instruction=request["instruction"],
        roundtrip_reference_step=roundtrip,
        derived_artifacts=[output_dir / "candidate.stl"],
        request_assertions=request.get("request_assertions"),
    )
    validation_dict = jsonable(validation)
    if derivation_error:
        validation_dict.setdefault("issues", []).append(
            f"Isolated trusted derivation failed: {derivation_error}"
        )
    atomic_json_write(output_dir / "validation.json", validation_dict)
    atomic_json_write(
        output_dir / "postprocess_summary.json",
        {
            "schema_version": "isolated-candidate-postprocess-0.1",
            "derivation_error": derivation_error,
            "views": list(views),
            "candidate_rendering": "deferred_in_vertical_slice_0.1",
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
