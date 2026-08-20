"""Immutable on-disk snapshot graph and append-only event artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

from .contracts import (
    SnapshotRecord,
    TaskSpec,
    ValidationReport,
    WorkbenchFailure,
)
from .shape_backend import (
    inspect_step,
    is_structurally_acceptable,
    structural_regressions,
    verify_step_exportable,
    write_normalized_step,
)


def _canonical_json(data: object) -> str:
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _write_new_text(path: Path, text: str) -> None:
    if path.exists():
        raise WorkbenchFailure(
            "artifact_exists",
            "refusing to overwrite an existing artifact",
            details={"path": str(path)},
        )
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _snapshot_data(record: SnapshotRecord) -> dict[str, object]:
    return {
        "snapshot_id": record.snapshot_id,
        "task_id": record.task_id,
        "step_path": str(record.step_path),
        "parent_snapshot_id": record.parent_snapshot_id,
        "producer_trial_id": record.producer_trial_id,
        "summary": record.summary.to_data(),
        "validation": record.validation.to_data(),
        "intent_revision_id": record.intent_revision_id,
        "intent_hypothesis_id": record.intent_hypothesis_id,
        "question_revision_id": record.question_revision_id,
    }


class SnapshotStore:
    """Parent-owned immutable snapshot storage for one task."""

    def __init__(
        self,
        task: TaskSpec,
        root: Path,
        snapshots: dict[str, SnapshotRecord],
        current_snapshot_id: str,
    ) -> None:
        self.task = task
        self.root = root
        self._snapshots = snapshots
        self._current_snapshot_id = current_snapshot_id
        self._snapshot_sequence = len(snapshots) - 1
        self._event_sequence = 1
        self._events_path = self.root / "events.jsonl"
        self._events_content = self._events_path.read_bytes()
        self._events_sha256 = hashlib.sha256(self._events_content).hexdigest()
        self._snapshot_hashes: dict[str, tuple[str, str]] = {}
        for snapshot_id, record in snapshots.items():
            record_path = record.step_path.parent / "record.json"
            self._snapshot_hashes[snapshot_id] = (
                _sha256(record.step_path),
                _sha256(record_path),
            )

    @classmethod
    def initialize(cls, task: TaskSpec, case_root: Path) -> "SnapshotStore":
        root = Path(case_root).resolve()
        if root.exists():
            existing = {path.name for path in root.iterdir()}
            if existing != {"case_state.json"}:
                raise WorkbenchFailure(
                    "artifact_exists",
                    "case artifact root already exists",
                    details={"path": str(root)},
                )
        else:
            root.mkdir(parents=True)

        _write_new_text(
            root / "manifest.json",
            _canonical_json({"schema_version": 1, "task": task.to_data()}),
        )

        summary, validation = inspect_step(task.start_step)
        if not is_structurally_acceptable(validation):
            raise WorkbenchFailure(
                "invalid_brep",
                "starting STEP is not usable by the CAD kernel",
                details={"issues": list(validation.issues)},
            )
        verify_step_exportable(task.start_step)

        (root / "snapshots" / "s-000000").mkdir(parents=True)
        (root / "trials").mkdir()
        (root / "renders").mkdir()
        (root / "reviews").mkdir()
        (root / "critic").mkdir()
        (root / "intent" / "revisions").mkdir(parents=True)
        (root / "intent" / "invalid").mkdir()
        (root / "executions").mkdir()
        (root / "final").mkdir()
        start_path = root / "snapshots" / "s-000000" / "shape.step"
        write_normalized_step(
            task.start_step,
            start_path,
            baseline_validation=validation,
        )
        initial = SnapshotRecord(
            snapshot_id="s-000000",
            task_id=task.task_id,
            step_path=start_path,
            parent_snapshot_id=None,
            producer_trial_id=None,
            summary=summary,
            validation=validation,
        )
        _write_new_text(
            root / "snapshots" / "s-000000" / "record.json",
            _canonical_json(_snapshot_data(initial)),
        )
        _write_new_text(
            root / "events.jsonl",
            json.dumps(
                {
                    "event_sequence": 0,
                    "kind": "snapshot_initialized",
                    "snapshot_id": initial.snapshot_id,
                    "task_id": task.task_id,
                    "inherited_structural_warning": not validation.is_valid,
                    "brep_issue_counts": dict(validation.brep_issue_counts),
                },
                sort_keys=True,
            )
            + "\n",
        )
        return cls(task, root, {initial.snapshot_id: initial}, initial.snapshot_id)

    @property
    def current(self) -> SnapshotRecord:
        return self.snapshot(self._current_snapshot_id)

    @property
    def snapshots(self) -> tuple[SnapshotRecord, ...]:
        return tuple(self.snapshot(snapshot_id) for snapshot_id in self._snapshots)

    def snapshot(self, snapshot_id: str) -> SnapshotRecord:
        try:
            record = self._snapshots[snapshot_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_snapshot",
                "snapshot ID is not present in this task",
                details={"snapshot_id": snapshot_id},
            ) from error
        expected_step, expected_record = self._snapshot_hashes[snapshot_id]
        record_path = record.step_path.parent / "record.json"
        actual_step = _sha256_or_failure(record.step_path, snapshot_id)
        actual_record = _sha256_or_failure(record_path, snapshot_id)
        if (actual_step, actual_record) != (expected_step, expected_record):
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered snapshot artifacts changed after creation",
                details={
                    "snapshot_id": snapshot_id,
                    "expected_step_sha256": expected_step,
                    "actual_step_sha256": actual_step,
                    "expected_record_sha256": expected_record,
                    "actual_record_sha256": actual_record,
                },
            )
        return record

    def accept_step(
        self,
        candidate_step: Path,
        *,
        parent_snapshot_id: str,
        producer_trial_id: str,
        intent_revision_id: str | None = None,
        intent_hypothesis_id: str | None = None,
        question_revision_id: str | None = None,
    ) -> SnapshotRecord:
        self.snapshot(parent_snapshot_id)
        summary, validation = inspect_step(candidate_step)
        regressions = self.structural_regressions(validation)
        if not self.is_structurally_acceptable(validation):
            raise WorkbenchFailure(
                "invalid_brep",
                "candidate STEP introduced a structural regression",
                details={
                    "issues": list(validation.issues),
                    "structural_regressions": regressions,
                },
            )

        self._snapshot_sequence += 1
        snapshot_id = f"s-{self._snapshot_sequence:06d}"
        snapshot_dir = self.root / "snapshots" / snapshot_id
        snapshot_dir.mkdir()
        step_path = snapshot_dir / "shape.step"
        write_normalized_step(
            Path(candidate_step),
            step_path,
            baseline_validation=self.start_validation,
        )
        record = SnapshotRecord(
            snapshot_id=snapshot_id,
            task_id=self.task.task_id,
            step_path=step_path,
            parent_snapshot_id=parent_snapshot_id,
            producer_trial_id=producer_trial_id,
            summary=summary,
            validation=validation,
            intent_revision_id=intent_revision_id,
            intent_hypothesis_id=intent_hypothesis_id,
            question_revision_id=question_revision_id,
        )
        _write_new_text(
            snapshot_dir / "record.json",
            _canonical_json(_snapshot_data(record)),
        )
        try:
            self.append_event(
                {
                    "kind": "snapshot_accepted",
                    "snapshot_id": snapshot_id,
                    "parent_snapshot_id": parent_snapshot_id,
                    "producer_trial_id": producer_trial_id,
                }
            )
        except BaseException:
            shutil.rmtree(snapshot_dir, ignore_errors=True)
            self._snapshot_sequence -= 1
            raise
        self._snapshots[snapshot_id] = record
        self._snapshot_hashes[snapshot_id] = (
            _sha256(step_path),
            _sha256(snapshot_dir / "record.json"),
        )
        self._current_snapshot_id = snapshot_id
        return record

    @property
    def start_validation(self) -> ValidationReport:
        return self._snapshots["s-000000"].validation

    def structural_regressions(
        self, validation: ValidationReport
    ) -> dict[str, dict[str, int]]:
        return structural_regressions(validation, self.start_validation)

    def is_structurally_acceptable(
        self, validation: ValidationReport
    ) -> bool:
        return is_structurally_acceptable(validation, self.start_validation)

    def checkout(self, snapshot_id: str) -> SnapshotRecord:
        record = self.snapshot(snapshot_id)
        self._current_snapshot_id = snapshot_id
        self.append_event({"kind": "snapshot_checked_out", "snapshot_id": snapshot_id})
        return record

    @property
    def next_event_sequence(self) -> int:
        return self._event_sequence

    def append_event(self, event: dict[str, object]) -> int:
        actual = _sha256_or_failure(self._events_path, "event-log")
        if actual != self._events_sha256:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "parent event log changed outside the append-only store",
                details={
                    "expected_sha256": self._events_sha256,
                    "actual_sha256": actual,
                },
            )
        sequence = self._event_sequence
        data = {**event, "event_sequence": sequence}
        line = (json.dumps(data, sort_keys=True) + "\n").encode("utf-8")
        new_content = self._events_content + line
        temporary = self._events_path.with_name(".events.jsonl.tmp")
        temporary.write_bytes(new_content)
        os.replace(temporary, self._events_path)
        self._events_content = new_content
        self._events_sha256 = hashlib.sha256(new_content).hexdigest()
        self._event_sequence += 1
        return sequence


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_or_failure(path: Path, snapshot_id: str) -> str:
    try:
        return _sha256(path)
    except OSError as error:
        raise WorkbenchFailure(
            "evidence_integrity_error",
            "registered snapshot artifact is missing or unreadable",
            details={"snapshot_id": snapshot_id, "path": str(path)},
        ) from error
