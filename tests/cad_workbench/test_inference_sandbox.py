from __future__ import annotations

import importlib
import ctypes
import multiprocessing
import os
import socket
import subprocess
import sysconfig
import tempfile
import unittest
from pathlib import Path

from src.cad_workbench.inference_sandbox import (
    InferenceSandboxPolicy,
    install_process_read_boundary,
    verify_sandbox_support,
)


def _probe(policy: InferenceSandboxPolicy, paths: dict[str, str], connection) -> None:
    denied_dir_fd = os.open(paths["denied_dir"], os.O_RDONLY | os.O_DIRECTORY)
    install_process_read_boundary(policy)

    def raw_socket() -> int:
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.socket(socket.AF_INET, socket.SOCK_STREAM, 0)
        if result < 0:
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number))
        os.close(result)
        return result

    def raw_fork() -> int:
        libc = ctypes.CDLL(None, use_errno=True)
        result = libc.fork()
        if result == 0:
            os._exit(0)
        if result < 0:
            error_number = ctypes.get_errno()
            raise OSError(error_number, os.strerror(error_number))
        os.waitpid(result, 0)
        return result

    def attempt(name: str, action) -> tuple[str, str]:
        try:
            value = action()
        except BaseException as error:
            return name, type(error).__name__
        return name, str(value)

    results = dict(
        [
            attempt("allowed_read", lambda: Path(paths["allowed"]).read_text()),
            attempt("denied_read", lambda: Path(paths["denied"]).read_text()),
            attempt("symlink_read", lambda: Path(paths["symlink"]).read_text()),
            attempt(
                "parent_traversal",
                lambda: Path(paths["parent_traversal"]).read_text(),
            ),
            attempt(
                "proc_fd_read",
                lambda: Path(
                    f"/proc/self/fd/{denied_dir_fd}/{Path(paths['denied']).name}"
                ).read_text(),
            ),
            attempt(
                "allowed_write",
                lambda: Path(paths["allowed_write"]).write_text("written"),
            ),
            attempt(
                "denied_write",
                lambda: Path(paths["denied_write"]).write_text("blocked"),
            ),
            attempt("native_import", lambda: importlib.import_module("_sqlite3")),
            attempt(
                "network",
                lambda: socket.socket().connect(("127.0.0.1", 9)),
            ),
            attempt(
                "child_process",
                lambda: subprocess.run(
                    ["/bin/true"], check=False, capture_output=True
                ).returncode,
            ),
            attempt("native_network", raw_socket),
            attempt("native_fork", raw_fork),
        ]
    )
    os.close(denied_dir_fd)
    connection.send(results)
    connection.close()


class InferenceSandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.allowed = self.root / "case"
        self.writable = self.allowed / "work"
        self.denied = self.root / "targets"
        self.allowed.mkdir()
        self.writable.mkdir()
        self.denied.mkdir()
        (self.allowed / "input.step").write_text("start", encoding="utf-8")
        (self.denied / "human.step").write_text("target", encoding="utf-8")
        (self.allowed / "target-link").symlink_to(self.denied / "human.step")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _policy(self) -> InferenceSandboxPolicy:
        runtime_roots = tuple(
            path
            for path in (
                Path(sysconfig.get_paths()["stdlib"]),
                Path("/lib"),
                Path("/usr/lib"),
            )
            if path.exists()
        )
        return InferenceSandboxPolicy(
            readable_roots=(self.allowed, *runtime_roots),
            writable_roots=(self.writable,),
            denied_roots=(self.denied,),
            network=False,
            child_processes=False,
        )

    def test_capability_probe_reports_kernel_abi(self) -> None:
        support = verify_sandbox_support()

        self.assertTrue(support["supported"])
        self.assertGreaterEqual(support["abi_version"], 1)
        self.assertTrue(support["filesystem_read_restriction"])

    def test_policy_denies_target_paths_and_escape_routes(self) -> None:
        parent, child = multiprocessing.get_context("spawn").Pipe(duplex=False)
        paths = {
            "allowed": str(self.allowed / "input.step"),
            "denied": str(self.denied / "human.step"),
            "denied_dir": str(self.denied),
            "symlink": str(self.allowed / "target-link"),
            "parent_traversal": str(
                self.allowed / ".." / "targets" / "human.step"
            ),
            "allowed_write": str(self.writable / "created.txt"),
            "denied_write": str(self.allowed / "outside-work.txt"),
        }
        process = multiprocessing.get_context("spawn").Process(
            target=_probe,
            args=(self._policy(), paths, child),
        )
        process.start()
        child.close()
        results = parent.recv()
        process.join(10)

        self.assertEqual(process.exitcode, 0)
        self.assertEqual(results["allowed_read"], "start")
        for name in (
            "denied_read",
            "symlink_read",
            "parent_traversal",
            "proc_fd_read",
            "denied_write",
            "network",
            "child_process",
            "native_network",
            "native_fork",
        ):
            with self.subTest(name=name):
                self.assertEqual(results[name], "PermissionError")
        self.assertNotEqual(results["allowed_write"], "PermissionError")
        self.assertNotEqual(results["native_import"], "PermissionError")

    def test_policy_rejects_readable_and_denied_overlap(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlap"):
            InferenceSandboxPolicy(
                readable_roots=(self.root,),
                writable_roots=(self.writable,),
                denied_roots=(self.denied,),
            )

    def test_writable_root_must_be_readable(self) -> None:
        with self.assertRaisesRegex(ValueError, "writable"):
            InferenceSandboxPolicy(
                readable_roots=(self.allowed,),
                writable_roots=(self.denied,),
                denied_roots=(),
            )


if __name__ == "__main__":
    unittest.main()
