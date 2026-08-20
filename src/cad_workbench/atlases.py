"""Immutable seven-view atlases rendered through the existing Autodesk AIS path."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

from PIL import Image, ImageDraw

from .artifacts import SnapshotStore
from .contracts import AtlasRecord, ShapeSummary, TrialRecord, WorkbenchFailure
from .rendering import render_step_cameras, standard_camera, union_shape_summary
from .review_sources import BoundReviewSource
from .shape_backend import inspect_step
from .trials import TrialExecutor

STANDARD_ATLAS_VIEWS = (
    "toprightiso",
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
)


class AtlasStore:
    """Create and verify role-neutral standard-view evidence."""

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
        self.python_executable = Path(python_executable).expanduser().absolute()
        self.render_size = (int(render_size[0]), int(render_size[1]))
        self.timeout_seconds = float(timeout_seconds)
        self.root = store.root / "atlases"
        self.root.mkdir(exist_ok=True)
        self._sequence = 0
        self._records: dict[str, AtlasRecord] = {}
        self._cache: dict[str, str] = {}

    def render_snapshot(
        self,
        snapshot_id: str,
        *,
        framing_snapshot_ids: Sequence[str] = (),
        before_render: Callable[[int], None] | None = None,
    ) -> AtlasRecord:
        source = self.store.snapshot(snapshot_id)
        framing = [source]
        for identifier in framing_snapshot_ids:
            candidate = self.store.snapshot(identifier)
            if candidate.snapshot_id not in {item.snapshot_id for item in framing}:
                framing.append(candidate)
        return self._render(
            source_kind="snapshot",
            source_id=source.snapshot_id,
            step_path=source.step_path,
            summary=source.summary,
            framing_ids=[item.snapshot_id for item in framing],
            framing_summaries=tuple(item.summary for item in framing),
            before_render=before_render,
        )

    def render_trial(
        self,
        trial_id: str,
        *,
        framing_trial_ids: Sequence[str] = (),
        before_render: Callable[[int], None] | None = None,
    ) -> AtlasRecord:
        source = self._reviewable_trial(trial_id)
        framing = [source]
        for identifier in framing_trial_ids:
            candidate = self._reviewable_trial(identifier)
            if candidate.trial_id not in {item.trial_id for item in framing}:
                framing.append(candidate)
        assert source.candidate_step is not None and source.summary is not None
        return self._render(
            source_kind="trial",
            source_id=source.trial_id,
            step_path=source.candidate_step,
            summary=source.summary,
            framing_ids=[item.trial_id for item in framing],
            framing_summaries=tuple(item.summary for item in framing if item.summary),
            before_render=before_render,
        )

    def render_snapshot_comparison(
        self,
        snapshot_ids: Sequence[str],
        *,
        before_render: Callable[[int], None] | None = None,
    ) -> tuple[AtlasRecord, ...]:
        ids = _distinct_ids(snapshot_ids, "snapshot")
        return tuple(
            self.render_snapshot(
                identifier,
                framing_snapshot_ids=ids,
                before_render=before_render,
            )
            for identifier in ids
        )

    def render_trial_comparison(
        self,
        trial_ids: Sequence[str],
        *,
        before_render: Callable[[int], None] | None = None,
    ) -> tuple[AtlasRecord, ...]:
        ids = _distinct_ids(trial_ids, "trial")
        return tuple(
            self.render_trial(
                identifier,
                framing_trial_ids=ids,
                before_render=before_render,
            )
            for identifier in ids
        )

    def render_bound_source(
        self,
        source: BoundReviewSource,
        *,
        framing_sources: Sequence[BoundReviewSource],
        before_render: Callable[[int], None] | None = None,
    ) -> AtlasRecord:
        """Render a snapshot or detached trial with one shared review frame."""
        ordered: list[BoundReviewSource] = []
        seen: set[str] = set()
        for item in (source, *framing_sources):
            item.verify()
            if item.bound_id not in seen:
                ordered.append(item)
                seen.add(item.bound_id)
        summaries = tuple(inspect_step(item.step_path)[0] for item in ordered)
        return self._render(
            source_kind=source.source_kind.lower(),
            source_id=source.source_id,
            step_path=source.step_path,
            summary=summaries[0],
            framing_ids=[item.bound_id for item in ordered],
            framing_summaries=summaries,
            before_render=before_render,
            display_label=(
                f"slot {source.role}"
                if source.role in {"A", "B"}
                else "candidate"
                if source.role == "CANDIDATE" and source.source_kind == "TRIAL"
                else source.bound_id
            ),
        )

    def record(self, evidence_id: str) -> AtlasRecord:
        try:
            record = self._records[evidence_id]
        except KeyError as error:
            raise WorkbenchFailure(
                "unknown_evidence",
                "atlas evidence is not registered in this task",
                details={"evidence_id": evidence_id},
            ) from error
        _verify_hash(record.path, record.content_sha256, evidence_id)
        _verify_hash(record.atlas_path, record.atlas_sha256, evidence_id)
        for render in record.artifact.get("renders", []):
            if not isinstance(render, dict):
                raise WorkbenchFailure("evidence_integrity_error", "atlas render is malformed")
            _verify_hash(
                Path(str(render["image_path"])),
                str(render["image_sha256"]),
                evidence_id,
            )
        return record

    def _reviewable_trial(self, trial_id: str) -> TrialRecord:
        trial = self.trials.trial(trial_id)
        if (
            not trial.is_keepable
            or trial.candidate_step is None
            or trial.summary is None
            or trial.validation is None
        ):
            raise WorkbenchFailure(
                "trial_not_reviewable",
                "only validated trials can be rendered as an atlas",
                details={"trial_id": trial_id, "status": trial.status},
            )
        return trial

    def _render(
        self,
        *,
        source_kind: str,
        source_id: str,
        step_path: Path,
        summary: ShapeSummary,
        framing_ids: list[str],
        framing_summaries: tuple[ShapeSummary, ...],
        before_render: Callable[[int], None] | None,
        display_label: str | None = None,
    ) -> AtlasRecord:
        framing = union_shape_summary(framing_summaries)
        source_sha256 = hashlib.sha256(step_path.read_bytes()).hexdigest()
        key_payload = {
            "layout_version": "standard-atlas-v2",
            "source_kind": source_kind,
            "source_id": source_id,
            "source_sha256": source_sha256,
            "framing_source_ids": framing_ids,
            "views": list(STANDARD_ATLAS_VIEWS),
            "render_size": list(self.render_size),
            "framing_bounds": list(framing.bounds),
            "highlights": [],
        }
        cache_key = hashlib.sha256(_canonical(key_payload).encode("utf-8")).hexdigest()
        cached_id = self._cache.get(cache_key)
        if cached_id is not None:
            return self.record(cached_id)
        if before_render is not None:
            before_render(len(STANDARD_ATLAS_VIEWS))

        evidence_id = f"a-{self._sequence:06d}"
        artifact_root = self.root / evidence_id
        artifact_root.mkdir()
        try:
            cameras = {
                view: standard_camera(framing, self.render_size, view)
                for view in STANDARD_ATLAS_VIEWS
            }
            requested_outputs = {
                view: (artifact_root / f"{view}.png", cameras[view])
                for view in STANDARD_ATLAS_VIEWS
            }
            rendered_paths = render_step_cameras(
                step_path,
                requested_outputs,
                python_executable=self.python_executable,
                timeout_seconds=self.timeout_seconds,
                failure_code="atlas_render_failure",
            )
            renders: list[dict[str, object]] = []
            image_paths: list[Path] = []
            for view in STANDARD_ATLAS_VIEWS:
                image_path = rendered_paths[view]
                image_paths.append(image_path)
                renders.append(
                    {
                        "view_name": view,
                        "image_path": str(image_path),
                        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        "camera": asdict(cameras[view]),
                    }
                )
            atlas_path = artifact_root / "atlas.png"
            _compose_atlas(image_paths, atlas_path, display_label or source_id)
            atlas_sha256 = hashlib.sha256(atlas_path.read_bytes()).hexdigest()
            artifact: dict[str, object] = {
                "schema_version": 1,
                "evidence_id": evidence_id,
                "source_kind": source_kind,
                "source_id": source_id,
                "source_step_sha256": source_sha256,
                "source_summary": summary.to_data(),
                "views": list(STANDARD_ATLAS_VIEWS),
                "framing_source_ids": framing_ids,
                "framing_bounds": list(framing.bounds),
                "matched_framing": len(framing_ids) > 1,
                "atlas_path": str(atlas_path),
                "atlas_sha256": atlas_sha256,
                "renders": renders,
            }
            content = _canonical(artifact)
            path = artifact_root / "record.json"
            path.write_text(content, encoding="utf-8")
            record = AtlasRecord(
                evidence_id=evidence_id,
                path=path,
                content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                atlas_path=atlas_path,
                atlas_sha256=atlas_sha256,
                artifact=artifact,
            )
        except BaseException as error:
            failure = {
                "schema_version": 1,
                "evidence_id": evidence_id,
                "status": "RENDER_FAILED",
                "source_kind": source_kind,
                "source_id": source_id,
                "source_step_sha256": source_sha256,
                "framing_source_ids": framing_ids,
                "error_type": type(error).__name__,
                "error": str(error)[:4000],
            }
            with (artifact_root / "failure.json").open("x", encoding="utf-8") as stream:
                json.dump(failure, stream, indent=2, sort_keys=True)
                stream.write("\n")
            self._sequence += 1
            self.store.append_event(
                {
                    "kind": "atlas_failed",
                    "evidence_id": evidence_id,
                    "source_kind": source_kind,
                    "source_id": source_id,
                    "error_type": type(error).__name__,
                }
            )
            raise
        self._sequence += 1
        self._records[evidence_id] = record
        self._cache[cache_key] = evidence_id
        self.store.append_event(
            {
                "kind": "atlas_created",
                "evidence_id": evidence_id,
                "source_kind": source_kind,
                "source_id": source_id,
                "framing_source_ids": framing_ids,
            }
        )
        return record


def _compose_atlas(image_paths: Sequence[Path], output_path: Path, source_id: str) -> None:
    images: list[Image.Image] = []
    try:
        for path in image_paths:
            images.append(Image.open(path).convert("RGB"))
        width, height = images[0].size
        canvas = Image.new("RGB", (width * 4, height * 2), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (view, image) in enumerate(zip(STANDARD_ATLAS_VIEWS, images)):
            x = (index % 4) * width
            y = (index // 4) * height
            canvas.paste(image, (x, y))
            draw.rectangle((x, y, x + min(width, 110), y + 13), fill="white")
            draw.text((x + 3, y + 2), view, fill="black")
        legend_x, legend_y = 3 * width, height
        draw.text((legend_x + 4, legend_y + 4), source_id, fill="black")
        draw.text((legend_x + 4, legend_y + 17), "X red  Y green  Z blue", fill="black")
        canvas.save(output_path)
    finally:
        for image in images:
            image.close()


def _distinct_ids(values: Sequence[str], kind: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not all(
        isinstance(item, str) and item for item in values
    ):
        raise WorkbenchFailure(
            "invalid_atlas_comparison", f"{kind} IDs must be non-empty strings"
        )
    ids = tuple(values)
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise WorkbenchFailure(
            "invalid_atlas_comparison",
            f"matched atlas comparison requires distinct {kind} IDs",
        )
    return ids


def _verify_hash(path: Path, expected: str, evidence_id: str) -> None:
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise WorkbenchFailure(
            "evidence_integrity_error",
            "registered atlas artifact is missing or unreadable",
            details={"evidence_id": evidence_id, "path": str(path)},
        ) from error
    if actual != expected:
        raise WorkbenchFailure(
            "evidence_integrity_error",
            "registered atlas artifact changed after creation",
            details={
                "evidence_id": evidence_id,
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
            },
        )


def _canonical(value: object) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
