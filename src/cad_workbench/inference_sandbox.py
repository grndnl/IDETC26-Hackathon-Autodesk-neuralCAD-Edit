"""Linux process confinement for model-authored inference code.

Threat boundary: model-produced Python is untrusted and must not read downloaded
reference edits, evaluator artifacts, credentials, or sibling runs.  Landlock is
the filesystem security boundary; Python audit hooks additionally deny ordinary
network and child-process APIs.  Callers must install the policy in a fresh
process after trusted imports and before evaluating model-authored source.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import sys
import sysconfig
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38

_ACCESS_EXECUTE = 1 << 0
_ACCESS_WRITE_FILE = 1 << 1
_ACCESS_READ_FILE = 1 << 2
_ACCESS_READ_DIR = 1 << 3
_ACCESS_REMOVE_DIR = 1 << 4
_ACCESS_REMOVE_FILE = 1 << 5
_ACCESS_MAKE_CHAR = 1 << 6
_ACCESS_MAKE_DIR = 1 << 7
_ACCESS_MAKE_REG = 1 << 8
_ACCESS_MAKE_SOCK = 1 << 9
_ACCESS_MAKE_FIFO = 1 << 10
_ACCESS_MAKE_BLOCK = 1 << 11
_ACCESS_MAKE_SYM = 1 << 12
_ACCESS_REFER = 1 << 13
_ACCESS_TRUNCATE = 1 << 14
_ACCESS_IOCTL_DEV = 1 << 15

_ABI1_ACCESS = (
    _ACCESS_EXECUTE
    | _ACCESS_WRITE_FILE
    | _ACCESS_READ_FILE
    | _ACCESS_READ_DIR
    | _ACCESS_REMOVE_DIR
    | _ACCESS_REMOVE_FILE
    | _ACCESS_MAKE_CHAR
    | _ACCESS_MAKE_DIR
    | _ACCESS_MAKE_REG
    | _ACCESS_MAKE_SOCK
    | _ACCESS_MAKE_FIFO
    | _ACCESS_MAKE_BLOCK
    | _ACCESS_MAKE_SYM
)
_READ_ACCESS = _ACCESS_EXECUTE | _ACCESS_READ_FILE | _ACCESS_READ_DIR

_SYSCALLS = {
    "x86_64": (444, 445, 446),
    "amd64": (444, 445, 446),
    "aarch64": (444, 445, 446),
    "arm64": (444, 445, 446),
    "riscv64": (444, 445, 446),
}

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.syscall.restype = ctypes.c_long
_LIBC.prctl.restype = ctypes.c_int

_SCMP_ACT_ALLOW = 0x7FFF0000
_SCMP_ACT_ERRNO = 0x00050000
_SCMP_CMP_MASKED_EQ = 7
_CLONE_THREAD = 0x00010000
_NATIVE_NETWORK_SYSCALLS = (
    "socket",
    "socketpair",
    "connect",
    "bind",
    "listen",
    "accept",
    "accept4",
    "sendto",
    "sendmsg",
    "sendmmsg",
    "recvfrom",
    "recvmsg",
    "recvmmsg",
    "shutdown",
)
_NATIVE_PROCESS_SYSCALLS = (
    "fork",
    "vfork",
    "execve",
    "execveat",
)


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


class _ScmpArgCmp(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


def _resolved_roots(name: str, roots: tuple[Path, ...]) -> tuple[Path, ...]:
    if type(roots) is not tuple:
        raise ValueError(f"{name} must be a tuple")
    resolved: list[Path] = []
    for raw in roots:
        if not isinstance(raw, Path):
            raise ValueError(f"{name} entries must be Path objects")
        path = raw.resolve()
        if not path.exists():
            raise ValueError(f"{name} entry does not exist: {path}")
        if path not in resolved:
            resolved.append(path)
    return tuple(resolved)


def _intersects(first: Path, second: Path) -> bool:
    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


@dataclass(frozen=True, slots=True)
class InferenceSandboxPolicy:
    """Immutable allowlist for one inference subprocess."""

    readable_roots: tuple[Path, ...]
    writable_roots: tuple[Path, ...]
    denied_roots: tuple[Path, ...]
    network: bool = False
    child_processes: bool = False

    def __post_init__(self) -> None:
        readable = _resolved_roots("readable_roots", self.readable_roots)
        writable = _resolved_roots("writable_roots", self.writable_roots)
        denied = _resolved_roots("denied_roots", self.denied_roots)
        if not readable:
            raise ValueError("readable_roots cannot be empty")
        for path in writable:
            if not path.is_dir():
                raise ValueError("writable_roots entries must be directories")
            if not any(path == root or path.is_relative_to(root) for root in readable):
                raise ValueError("every writable root must be inside a readable root")
        overlap = [
            (allowed, blocked)
            for allowed in (*readable, *writable)
            for blocked in denied
            if _intersects(allowed, blocked)
        ]
        if overlap:
            raise ValueError(
                "readable/writable and denied roots overlap: "
                + ", ".join(f"{left} <> {right}" for left, right in overlap)
            )
        object.__setattr__(self, "readable_roots", readable)
        object.__setattr__(self, "writable_roots", writable)
        object.__setattr__(self, "denied_roots", denied)

    def to_data(self) -> dict[str, object]:
        return {
            "readable_roots": [str(path) for path in self.readable_roots],
            "writable_roots": [str(path) for path in self.writable_roots],
            "denied_roots": [str(path) for path in self.denied_roots],
            "network": self.network,
            "child_processes": self.child_processes,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "InferenceSandboxPolicy":
        if not isinstance(data, Mapping):
            raise ValueError("sandbox policy data must be an object")

        def paths(name: str) -> tuple[Path, ...]:
            values = data.get(name)
            if not isinstance(values, list) or not all(
                isinstance(value, str) for value in values
            ):
                raise ValueError(f"sandbox policy {name} must be a string list")
            return tuple(Path(value) for value in values)

        network = data.get("network", False)
        child_processes = data.get("child_processes", False)
        if type(network) is not bool or type(child_processes) is not bool:
            raise ValueError("sandbox process permissions must be booleans")
        return cls(
            readable_roots=paths("readable_roots"),
            writable_roots=paths("writable_roots"),
            denied_roots=paths("denied_roots"),
            network=network,
            child_processes=child_processes,
        )

    def with_writable_roots(
        self, writable_roots: tuple[Path, ...]
    ) -> "InferenceSandboxPolicy":
        return InferenceSandboxPolicy(
            readable_roots=self.readable_roots,
            writable_roots=writable_roots,
            denied_roots=self.denied_roots,
            network=self.network,
            child_processes=self.child_processes,
        )


def build_inference_sandbox_policy(
    case_root: Path,
    *,
    writable_roots: tuple[Path, ...],
    denied_roots: tuple[Path, ...],
    additional_readable_roots: tuple[Path, ...] = (),
) -> InferenceSandboxPolicy:
    """Build the minimal runtime allowlist used by the workbench subprocesses."""

    runtime_candidates = [
        Path(value)
        for key, value in sysconfig.get_paths().items()
        if key in {"stdlib", "platstdlib", "purelib", "platlib"}
    ]
    runtime_candidates.extend((Path("/lib"), Path("/usr/lib")))
    repository_src = Path(__file__).resolve().parents[1]
    readable_candidates = [
        Path(case_root),
        repository_src,
        *runtime_candidates,
        *additional_readable_roots,
    ]
    readable = tuple(
        dict.fromkeys(path.resolve() for path in readable_candidates if path.exists())
    )
    denied = tuple(
        dict.fromkeys(Path(path).resolve() for path in denied_roots if Path(path).exists())
    )
    return InferenceSandboxPolicy(
        readable_roots=readable,
        writable_roots=writable_roots,
        denied_roots=denied,
        network=False,
        child_processes=False,
    )


def _syscall_numbers() -> tuple[int, int, int] | None:
    return _SYSCALLS.get(platform.machine().lower())


def _landlock_abi() -> tuple[int | None, int | None]:
    numbers = _syscall_numbers()
    if numbers is None or platform.system() != "Linux":
        return None, errno.ENOSYS
    ctypes.set_errno(0)
    result = _LIBC.syscall(
        numbers[0],
        ctypes.c_void_p(),
        ctypes.c_size_t(0),
        ctypes.c_uint(_LANDLOCK_CREATE_RULESET_VERSION),
    )
    if result < 0:
        return None, ctypes.get_errno()
    return int(result), None


def verify_sandbox_support() -> dict[str, object]:
    """Return a side-effect-free Landlock filesystem capability report."""

    abi, error_number = _landlock_abi()
    seccomp_available = _seccomp_library() is not None
    return {
        "supported": abi is not None and abi >= 1 and seccomp_available,
        "abi_version": abi,
        "filesystem_read_restriction": abi is not None and abi >= 1,
        "native_api_restriction": seccomp_available,
        "error_number": error_number,
        "platform": platform.system(),
        "machine": platform.machine(),
    }


def _seccomp_library():
    try:
        library = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    except OSError:
        return None
    library.seccomp_init.argtypes = (ctypes.c_uint32,)
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    library.seccomp_syscall_resolve_name.restype = ctypes.c_int
    library.seccomp_rule_add.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    )
    library.seccomp_rule_add.restype = ctypes.c_int
    library.seccomp_rule_add_array.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_ScmpArgCmp),
    )
    library.seccomp_rule_add_array.restype = ctypes.c_int
    library.seccomp_load.argtypes = (ctypes.c_void_p,)
    library.seccomp_load.restype = ctypes.c_int
    library.seccomp_release.argtypes = (ctypes.c_void_p,)
    library.seccomp_release.restype = None
    return library


def _install_native_api_guards(policy: InferenceSandboxPolicy) -> None:
    """Deny native network/process syscalls beneath Python audit hooks."""

    names: list[str] = []
    if not policy.network:
        names.extend(_NATIVE_NETWORK_SYSCALLS)
    if not policy.child_processes:
        names.extend(_NATIVE_PROCESS_SYSCALLS)
    if not names:
        return
    library = _seccomp_library()
    if library is None:
        raise RuntimeError("libseccomp is required for native inference isolation")
    context = library.seccomp_init(_SCMP_ACT_ALLOW)
    if not context:
        raise RuntimeError("seccomp_init failed")
    try:
        action = _SCMP_ACT_ERRNO | errno.EPERM
        for name in names:
            syscall_number = library.seccomp_syscall_resolve_name(name.encode("ascii"))
            if syscall_number < 0:
                continue
            result = library.seccomp_rule_add(context, action, syscall_number, 0)
            if result != 0:
                raise OSError(-result, f"seccomp_rule_add({name}) failed")
        if not policy.child_processes:
            # Linux pthreads use clone too. Deny only clones that do not join the
            # caller's thread group so OCC may retain its internal worker pool.
            clone_number = library.seccomp_syscall_resolve_name(b"clone")
            if clone_number >= 0:
                process_clone = _ScmpArgCmp(
                    arg=0,
                    op=_SCMP_CMP_MASKED_EQ,
                    datum_a=_CLONE_THREAD,
                    datum_b=0,
                )
                result = library.seccomp_rule_add_array(
                    context,
                    action,
                    clone_number,
                    1,
                    ctypes.pointer(process_clone),
                )
                if result != 0:
                    raise OSError(-result, "seccomp_rule_add_array(clone) failed")
            clone3_number = library.seccomp_syscall_resolve_name(b"clone3")
            if clone3_number >= 0:
                # Seccomp cannot inspect clone3's pointed-to flags. ENOSYS makes
                # libc fall back to clone, where CLONE_THREAD can be filtered.
                result = library.seccomp_rule_add(
                    context,
                    _SCMP_ACT_ERRNO | errno.ENOSYS,
                    clone3_number,
                    0,
                )
                if result != 0:
                    raise OSError(-result, "seccomp_rule_add(clone3) failed")
        result = library.seccomp_load(context)
        if result != 0:
            raise OSError(-result, "seccomp_load failed")
    finally:
        library.seccomp_release(context)


def _handled_access(abi: int) -> int:
    access = _ABI1_ACCESS
    if abi >= 2:
        access |= _ACCESS_REFER
    if abi >= 3:
        access |= _ACCESS_TRUNCATE
    if abi >= 5:
        access |= _ACCESS_IOCTL_DEV
    return access


def _raise_oserror(operation: str) -> None:
    error_number = ctypes.get_errno()
    raise OSError(error_number, f"{operation} failed: {os.strerror(error_number)}")


def _add_path_rule(ruleset_fd: int, path: Path, allowed_access: int) -> None:
    assert _syscall_numbers() is not None
    flags = os.O_PATH | os.O_CLOEXEC
    parent_fd = os.open(path, flags)
    try:
        permitted = allowed_access
        if path.is_file():
            permitted &= _ACCESS_EXECUTE | _ACCESS_WRITE_FILE | _ACCESS_READ_FILE | _ACCESS_TRUNCATE
        attribute = _PathBeneathAttr(permitted, parent_fd)
        ctypes.set_errno(0)
        result = _LIBC.syscall(
            _syscall_numbers()[1],
            ctypes.c_int(ruleset_fd),
            ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
            ctypes.byref(attribute),
            ctypes.c_uint(0),
        )
        if result < 0:
            _raise_oserror(f"landlock_add_rule({path})")
    finally:
        os.close(parent_fd)


def _install_process_api_guards(policy: InferenceSandboxPolicy) -> None:
    def audit(event: str, args: tuple[object, ...]) -> None:
        if not policy.network and event.startswith("socket."):
            raise PermissionError("inference network access is blocked")
        if not policy.child_processes and (
            event in {
                "os.exec",
                "os.fork",
                "os.forkpty",
                "os.posix_spawn",
                "os.spawn",
                "os.system",
                "subprocess.Popen",
            }
            or event.startswith("os.exec")
            or event.startswith("os.spawn")
        ):
            raise PermissionError("inference child-process creation is blocked")

    sys.addaudithook(audit)


def install_process_read_boundary(policy: InferenceSandboxPolicy) -> None:
    """Irreversibly confine the calling thread and its future children."""

    if not isinstance(policy, InferenceSandboxPolicy):
        raise TypeError("policy must be an InferenceSandboxPolicy")
    abi, error_number = _landlock_abi()
    if abi is None:
        raise RuntimeError(
            f"Landlock filesystem restriction is unavailable (errno={error_number})"
        )
    numbers = _syscall_numbers()
    assert numbers is not None
    handled = _handled_access(abi)
    ruleset_attribute = _RulesetAttr(handled)
    ctypes.set_errno(0)
    ruleset_fd = _LIBC.syscall(
        numbers[0],
        ctypes.byref(ruleset_attribute),
        ctypes.sizeof(ruleset_attribute),
        ctypes.c_uint(0),
    )
    if ruleset_fd < 0:
        _raise_oserror("landlock_create_ruleset")
    try:
        for path in policy.readable_roots:
            _add_path_rule(int(ruleset_fd), path, _READ_ACCESS)
        for path in policy.writable_roots:
            _add_path_rule(int(ruleset_fd), path, handled)
        ctypes.set_errno(0)
        if _LIBC.prctl(
            _PR_SET_NO_NEW_PRIVS,
            ctypes.c_ulong(1),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
            ctypes.c_ulong(0),
        ) != 0:
            _raise_oserror("prctl(PR_SET_NO_NEW_PRIVS)")
        ctypes.set_errno(0)
        if _LIBC.syscall(numbers[2], ctypes.c_int(ruleset_fd), ctypes.c_uint(0)) < 0:
            _raise_oserror("landlock_restrict_self")
    finally:
        os.close(int(ruleset_fd))
    _install_native_api_guards(policy)
    _install_process_api_guards(policy)
