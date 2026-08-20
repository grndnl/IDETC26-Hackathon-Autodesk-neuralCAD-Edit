"""Shared ownership record for a live interactive CAD workbench."""

from __future__ import annotations

from dataclasses import dataclass

from .context import WorkbenchService
from .controller import WorkbenchController
from .worker import PersistentWorker


@dataclass(slots=True)
class WorkbenchRuntime:
    controller: WorkbenchController
    service: WorkbenchService
    worker: PersistentWorker

    def restart_worker(self, *, reason: str) -> str:
        """Terminate the current worker, then recreate an empty persistent kernel."""

        if not isinstance(reason, str) or not reason:
            raise ValueError("worker restart reason must be a non-empty string")
        previous = self.worker
        old_kernel_id = previous.kernel_id
        old_pid = previous.pid
        previous.shutdown()
        replacement = PersistentWorker(
            previous.case_root,
            self.service,
            response_timeout_seconds=previous.response_timeout_seconds,
            sandbox_policy=previous.sandbox_policy,
        ).start()
        self.worker = replacement
        self.controller.store.append_event(
            {
                "kind": "worker_restarted",
                "reason": reason,
                "old_kernel_id": old_kernel_id,
                "old_pid": old_pid,
                "new_kernel_id": replacement.kernel_id,
                "new_pid": replacement.pid,
                "namespace_lost": True,
            }
        )
        return replacement.kernel_id
