"""Durable in-flight claims, so two processes cannot generate the same request.

The E40 launch produced two processes per shard for shards 2-5, so 22 requests
were generated twice -- roughly a dollar of duplicate provider calls.  It was
detected only because a coverage check reported 61 outputs for 48 requests
(register E19b).  Nothing in the pipeline recorded that a request was already
being worked on, so nothing could refuse the second worker.

Separately, ``--shard i/N`` slices the task list by position while the task list
comes from an unsorted cursor (register B12b).  Position-based division is only
safe when every process sees the same order.  :func:`stable_task_order` makes
that explicit rather than incidental.

The design follows DeepSeek Harness's separation of persistence from checkpoint
policy: the store records the fact, and a distinct policy chooses the barrier.
Here the barrier is "before any provider call", because that is where money and
duplicate work start.

A claim is advisory across machines -- it records a PID on a host and cannot see
another host's process table.  It is authoritative for the case that actually
bit us, which is concurrent shards on one box.

Known limitations
-----------------
- A claim records a PID on a host and cannot inspect another host's process
  table, so it is advisory across machines and authoritative only for the case
  that actually bit us: concurrent shards on one box (register E19b).
- Releasing on exit means a killed worker frees its claim, which is what makes
  retries possible but also means the store cannot answer "was this request
  ever attempted". That evidence belongs to the ledger and the attempt
  directory.
- The store records execution intent, not exactly-once side effects. A process
  killed between the provider call and the attempt write leaves spend with no
  artifact.
"""

from __future__ import annotations

import json
import os
import socket
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

CLAIM_SCHEMA_VERSION = "claim-1.0"


class ClaimConflict(RuntimeError):
    """Another live process holds the claim for this request."""


def stable_task_order(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Impose a total order on the task list before it is sliced.

    ``resolve_tasks`` iterates a database cursor with no ordering guarantee.
    Sharding by list position across concurrent processes is correct only if
    every process observes the same sequence, so sort by the one field that is
    unique and stable.

    :param tasks: task records carrying ``request_id``.
    :returns: the same records, ordered by request id.
    """

    return sorted(tasks, key=lambda task: str(task["request_id"]))


def _process_alive(pid: int) -> bool:
    """Whether a PID is currently running and therefore still owns its claim."""

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        # Owned by another user: it exists, so treat the claim as live.
        return True
    return True


class ClaimStore:
    """Filesystem-backed claims for one run's request set."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, request_id: str) -> Path:
        # Request ids are opaque and may contain separators; keep them out of
        # the path structure rather than trusting their shape.
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(request_id))
        return self.directory / f"{safe}.claim.json"

    def inspect(self, request_id: str) -> dict[str, Any] | None:
        """Return the recorded claim for a request, or ``None``."""

        path = self._path(request_id)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            # A torn write is not a live claim; report it as absent so the
            # request can be reclaimed rather than stranded forever.
            return None

    @contextmanager
    def claim(self, request_id: str, *, user_id: str, force: bool = False) -> Iterator[Path]:
        """Hold an exclusive claim on one request for the duration of the block.

        The claim file is created with ``O_EXCL`` so two processes racing on the
        same request cannot both believe they won.  A claim whose owning process
        has exited is stale and is reclaimed, because the alternative is that one
        crash strands a request for every later run.

        :param request_id: the request being worked on.
        :param user_id: the arm/user id recorded for provenance.
        :param force: reclaim even a live claim; for single-operator recovery.
        :raises ClaimConflict: when a live process already holds the claim.
        """

        path = self._path(request_id)
        record = {
            "schema_version": CLAIM_SCHEMA_VERSION,
            "request_id": str(request_id),
            "user_id": user_id,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "claimed_at": time.time(),
        }
        payload = json.dumps(record, sort_keys=True) + "\n"

        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            existing = self.inspect(request_id) or {}
            owner = int(existing.get("pid", -1))
            same_host = existing.get("host") == record["host"]
            live = same_host and owner > 0 and _process_alive(owner)
            if live and not force:
                raise ClaimConflict(
                    f"request {request_id} is already claimed by pid {owner} on "
                    f"{existing.get('host')} for user {existing.get('user_id')!r}; "
                    f"refusing to duplicate the work (register E19b). "
                    f"Pass force=True only after confirming that process is gone."
                )
            path.unlink(missing_ok=True)
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)

        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        try:
            yield path
        finally:
            # Release even on failure: a crashed attempt should be retryable,
            # and the durable evidence of what happened lives in the ledger and
            # the attempt directory, not in this file.
            path.unlink(missing_ok=True)

    def coverage(self, expected: set[str]) -> dict[str, Any]:
        """Report leftover claims against the request set that should have run.

        A leftover claim after a completed run means a worker died mid-request.
        E19b was caught by exactly this kind of count mismatch, several hours
        after the money was spent.
        """

        stale = sorted(
            str(p.name).removesuffix(".claim.json") for p in self.directory.glob("*.claim.json")
        )
        return {
            "expected": len(expected),
            "outstanding_claims": len(stale),
            "outstanding": stale,
        }
