"""Immutable, same-camera evidence for detached CAD trial alternatives."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from .artifacts import SnapshotStore
from .contracts import TrialComparisonRecord, WorkbenchFailure
from .render_runner import VIEW_DIRECTIONS
from .rendering import render_step_camera, standard_camera, union_shape_summary
from .reviews import shape_delta
from .trials import TrialExecutor


class TrialComparisonStore:
    def __init__(
        self,
        store: SnapshotStore,
        trials: TrialExecutor,
        *,
        python_executable: Path,
        render_size: tuple[int, int],
        timeout_seconds: float = 120.0,
    ) -> None:
        self.store = store
        self.trials = trials
        # Preserve a virtual-environment launcher rather than resolving its
        # symlink to the bare bundled interpreter.
        self.python_executable = Path(python_executable).expanduser().absolute()
        self.render_size = render_size
        self.timeout_seconds = timeout_seconds
        self.root = store.root / "comparisons"
        self.root.mkdir(exist_ok=True)
        self._sequence = 0
        self._records: dict[str, TrialComparisonRecord] = {}
        self._cache: dict[str, str] = {}

    def compare(
        self, trial_ids: Sequence[str], *, views: Sequence[str]
    ) -> TrialComparisonRecord:
        if isinstance(trial_ids, (str, bytes)) or not all(
            isinstance(item, str) and item for item in trial_ids
        ):
            raise WorkbenchFailure(
                "invalid_trial_comparison",
                "trial_ids must contain non-empty trial ID strings",
            )
        if isinstance(views, (str, bytes)) or not all(
            isinstance(item, str) and item for item in views
        ):
            raise WorkbenchFailure(
                "invalid_trial_comparison",
                "views must contain non-empty Autodesk view names",
            )
        ids = tuple(trial_ids)
        view_names = tuple(views)
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise WorkbenchFailure(
                "invalid_trial_comparison",
                "comparison requires at least two distinct trial IDs",
            )
        if not view_names or len(set(view_names)) != len(view_names):
            raise WorkbenchFailure(
                "invalid_trial_comparison",
                "comparison views must be a non-empty list of distinct names",
            )
        unknown_views = [name for name in view_names if name not in VIEW_DIRECTIONS]
        if unknown_views:
            raise WorkbenchFailure(
                "unknown_view",
                "comparison view is not an Autodesk standard view",
                details={
                    "views": unknown_views,
                    "available": sorted(VIEW_DIRECTIONS),
                },
            )
        trials = tuple(self.trials.trial(trial_id) for trial_id in ids)
        for trial in trials:
            if (
                not trial.is_keepable
                or trial.candidate_step is None
                or trial.summary is None
                or trial.validation is None
            ):
                raise WorkbenchFailure(
                    "trial_not_reviewable",
                    "only validated trials can be compared",
                    details={"trial_id": trial.trial_id, "status": trial.status},
                )
        base_ids = {trial.base_snapshot_id for trial in trials}
        if len(base_ids) != 1:
            raise WorkbenchFailure(
                "invalid_trial_comparison",
                "compared trials must share one base snapshot",
                details={"base_snapshot_ids": sorted(base_ids)},
            )

        source_step_sha256: list[str] = []
        for trial in trials:
            assert trial.candidate_step is not None
            actual = hashlib.sha256(trial.candidate_step.read_bytes()).hexdigest()
            if trial.candidate_sha256 is not None and actual != trial.candidate_sha256:
                raise WorkbenchFailure(
                    "trial_integrity_error",
                    "trial STEP changed after validation",
                    details={"trial_id": trial.trial_id},
                )
            source_step_sha256.append(actual)
        key_payload = {
            "layout_version": "trial-comparison-v2",
            "source_kinds": ["trial" for _ in trials],
            "source_ids": list(ids),
            "source_step_sha256": source_step_sha256,
            "framing_source_ids": [next(iter(base_ids)), *ids],
            "ordered_views": list(view_names),
            "highlights": [],
            "resolution": list(self.render_size),
        }
        cache_key = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest()
        cached_id = self._cache.get(cache_key)
        if cached_id is not None:
            return self.record(cached_id)

        evidence_id = f"cmp-{self._sequence:06d}"
        comparison_root = self.root / evidence_id
        comparison_root.mkdir()
        self._sequence += 1
        base = self.store.snapshot(next(iter(base_ids)))
        framing = union_shape_summary(
            (base.summary, *(trial.summary for trial in trials if trial.summary is not None))
        )
        cameras = {
            view: standard_camera(framing, self.render_size, view)
            for view in view_names
        }
        entries: list[dict[str, object]] = []
        for trial in trials:
            assert trial.candidate_step is not None
            assert trial.summary is not None
            assert trial.validation is not None
            trial_root = comparison_root / trial.trial_id
            trial_root.mkdir()
            renders: list[dict[str, object]] = []
            for view in view_names:
                output_path = trial_root / f"{view}.png"
                render_step_camera(
                    trial.candidate_step,
                    output_path,
                    camera=cameras[view],
                    python_executable=self.python_executable,
                    timeout_seconds=self.timeout_seconds,
                    failure_code="trial_comparison_failure",
                )
                image_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
                renders.append(
                    {
                        "view_name": view,
                        "image_path": str(output_path),
                        "image_sha256": image_sha256,
                        "camera": asdict(cameras[view]),
                    }
                )
            entries.append(
                {
                    "trial_id": trial.trial_id,
                    "label": trial.label,
                    "base_snapshot_id": trial.base_snapshot_id,
                    "summary": trial.summary.to_data(),
                    "validation": trial.validation.to_data(),
                    "delta": shape_delta(base.summary, trial.summary),
                    "renders": renders,
                }
            )
        artifact: dict[str, object] = {
            "schema_version": 1,
            "layout_version": "trial-comparison-v2",
            "evidence_id": evidence_id,
            "base_snapshot_id": base.snapshot_id,
            "trial_ids": list(ids),
            "source_step_sha256": source_step_sha256,
            "views": list(view_names),
            "framing_bounds": list(framing.bounds),
            "entries": entries,
        }
        content = json.dumps(
            artifact, indent=2, sort_keys=True, ensure_ascii=False
        ) + "\n"
        path = comparison_root / "record.json"
        path.write_text(content, encoding="utf-8")
        record = TrialComparisonRecord(
            evidence_id=evidence_id,
            path=path,
            content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            artifact=artifact,
        )
        self._records[evidence_id] = record
        self._cache[cache_key] = evidence_id
        self.store.append_event(
            {
                "kind": "trial_comparison_created",
                "evidence_id": evidence_id,
                "base_snapshot_id": base.snapshot_id,
                "trial_ids": list(ids),
                "views": list(view_names),
            }
        )
        return record

    def record(self, evidence_id: str) -> TrialComparisonRecord:
        try:
            record = self._records[evidence_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_evidence",
                "trial comparison evidence is not registered in this task",
                details={"evidence_id": evidence_id},
            ) from error
        try:
            actual = hashlib.sha256(record.path.read_bytes()).hexdigest()
        except OSError as error:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered trial comparison is missing or unreadable",
                details={"evidence_id": evidence_id},
            ) from error
        if actual != record.content_sha256:
            raise WorkbenchFailure(
                "evidence_integrity_error",
                "registered trial comparison changed after creation",
                details={
                    "evidence_id": evidence_id,
                    "expected_sha256": record.content_sha256,
                    "actual_sha256": actual,
                },
            )
        for entry in record.artifact.get("entries", []):
            for render in entry.get("renders", []):
                image_path = Path(render["image_path"])
                try:
                    image_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
                except OSError as error:
                    raise WorkbenchFailure(
                        "evidence_integrity_error",
                        "registered trial comparison image is missing or unreadable",
                        details={
                            "evidence_id": evidence_id,
                            "image_path": str(image_path),
                        },
                    ) from error
                if image_sha256 != render.get("image_sha256"):
                    raise WorkbenchFailure(
                        "evidence_integrity_error",
                        "registered trial comparison image changed after creation",
                        details={
                            "evidence_id": evidence_id,
                            "image_path": str(image_path),
                            "expected_sha256": render.get("image_sha256"),
                            "actual_sha256": image_sha256,
                        },
                    )
        return record
