"""Static entrypoint mounted read-only inside the generated-code sandbox."""

from __future__ import annotations

import ctypes
import errno
import json
import math
import os
import resource
import sys
import traceback
from pathlib import Path

import cadquery as cq
import numpy


def _install_socket_seccomp() -> None:
    """Deny socket creation even inside the already route-less net namespace."""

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

    context = library.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("seccomp_init failed")
    try:
        deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO(EPERM)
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


def _shape_for_export(result):
    if isinstance(result, cq.Assembly):
        return result
    if isinstance(result, cq.Workplane):
        values = result.vals()
        if not values:
            raise ValueError("my_cad_function returned an empty Workplane")
        if len(values) == 1:
            return values[0]
        return cq.Compound.makeCompound(values)
    if isinstance(result, cq.Shape):
        return result
    if hasattr(result, "wrapped"):
        return result
    raise TypeError(f"Unsupported result type: {type(result).__name__}")


def main() -> int:
    process_limit = int(os.environ["NEURALCAD_MAX_PROCESSES"])
    if process_limit <= 0:
        raise ValueError("NEURALCAD_MAX_PROCESSES must be positive")
    resource.setrlimit(
        resource.RLIMIT_NPROC,
        (process_limit, process_limit),
    )
    _install_socket_seccomp()
    generated_path = Path("/app/generated.py")
    output_dir = Path("/output")
    source_path = Path("/input/source.step")
    partial_path = output_dir / "candidate.partial.step"
    final_path = output_dir / "candidate.step"

    try:
        # Fault-tolerant blend helpers, mounted read-only beside the runner.
        helper_namespace: dict = {"cq": cq, "cadquery": cq, "math": math, "__name__": "cad_helpers"}
        helper_path = Path("/app/cad_helpers.py")
        if helper_path.is_file():
            exec(compile(helper_path.read_text(encoding="utf-8"), str(helper_path), "exec"), helper_namespace)

        source = generated_path.read_text(encoding="utf-8")
        # math and numpy are pre-bound alongside cadquery.  Generated code
        # routinely uses `math.pi` or `np.array` without importing them, and
        # burning a whole repair attempt on a NameError teaches the model
        # nothing about the geometry.
        namespace = {
            "__builtins__": __builtins__,
            "__name__": "generated_cad_edit",
            "cq": cq,
            "cadquery": cq,
            "math": math,
            "np": numpy,
            "numpy": numpy,
            "robust_fillet": helper_namespace.get("robust_fillet"),
            "robust_chamfer": helper_namespace.get("robust_chamfer"),
            "blend_edges": helper_namespace.get("blend_edges"),
        }
        exec(compile(source, str(generated_path), "exec"), namespace)
        function = namespace.get("my_cad_function")
        if not callable(function):
            raise ValueError("Generated code does not define callable my_cad_function")

        result = function(
            {
                "input_file": str(source_path),
                "output_dir": str(output_dir),
            }
        )
        exportable = _shape_for_export(result)
        if isinstance(exportable, cq.Assembly):
            exportable.save(str(partial_path))
        else:
            cq.exporters.export(exportable, str(partial_path), exportType="STEP")
        if not partial_path.exists() or partial_path.stat().st_size == 0:
            raise RuntimeError("CadQuery export produced no STEP artifact")
        os.replace(partial_path, final_path)
        print(json.dumps({"event": "sandbox_export", "status": "ok", "bytes": final_path.stat().st_size}))
        return 0
    except BaseException as error:
        print(
            json.dumps(
                {
                    "event": "sandbox_export",
                    "status": "error",
                    "error_type": type(error).__name__,
                    "message": str(error)[:2000],
                }
            ),
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return 2
    finally:
        if partial_path.exists():
            partial_path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
