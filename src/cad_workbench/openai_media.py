"""Build registry-bound multimodal observations for the Responses API."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from .context import WorkbenchService
from .contracts import WorkbenchFailure

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class RenderAttachmentBuilder:
    def __init__(self, service: WorkbenchService) -> None:
        self.service = service
        self.renders_root = (service.controller.store.root / "renders").resolve()
        self.reviews_root = (service.controller.store.root / "reviews").resolve()
        self.comparisons_root = (
            service.controller.store.root / "comparisons"
        ).resolve()
        self.atlases_root = (service.controller.store.root / "atlases").resolve()

    def for_atlas_ids(self, atlas_ids: tuple[str, ...]) -> list[dict[str, object]]:
        parts: list[dict[str, object]] = []
        seen: set[str] = set()
        for atlas_id in atlas_ids:
            if atlas_id in seen:
                continue
            seen.add(atlas_id)
            record = self.service.controller.atlases.record(atlas_id)
            image_path = record.atlas_path.resolve(strict=True)
            if not image_path.is_relative_to(self.atlases_root):
                raise WorkbenchFailure(
                    "unauthorized_atlas_path",
                    "registered atlas resolves outside this case atlas directory",
                    details={"evidence_id": atlas_id},
                )
            image = image_path.read_bytes()
            if hashlib.sha256(image).hexdigest() != record.atlas_sha256:
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered atlas image changed before attachment",
                    details={"evidence_id": atlas_id},
                )
            if not image.startswith(_PNG_SIGNATURE):
                raise WorkbenchFailure(
                    "invalid_atlas",
                    "registered atlas is not a PNG image",
                    details={"evidence_id": atlas_id},
                )
            metadata = {
                "evidence_id": atlas_id,
                "source_kind": record.artifact.get("source_kind"),
                "source_id": record.artifact.get("source_id"),
                "views": record.artifact.get("views"),
                "framing_source_ids": record.artifact.get("framing_source_ids"),
                "framing_bounds": record.artifact.get("framing_bounds"),
                "matched_framing": record.artifact.get("matched_framing"),
            }
            parts.extend(
                [
                    {
                        "type": "input_text",
                        "text": "Seven-view Autodesk CAD atlas:\n"
                        + json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                    },
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,"
                        + base64.b64encode(image).decode("ascii"),
                    },
                ]
            )
        return parts

    def for_anonymous_atlases(
        self, slot_atlas_ids: tuple[tuple[str, str], ...]
    ) -> list[dict[str, object]]:
        """Attach matched atlases without leaking persistent source identities."""
        parts: list[dict[str, object]] = []
        seen_slots: set[str] = set()
        for slot, atlas_id in slot_atlas_ids:
            if slot in seen_slots or slot not in {"START", "A", "B", "CANDIDATE"}:
                raise WorkbenchFailure(
                    "invalid_anonymous_atlas", "anonymous atlas slots are invalid"
                )
            seen_slots.add(slot)
            record = self.service.controller.atlases.record(atlas_id)
            image_path = record.atlas_path.resolve(strict=True)
            if not image_path.is_relative_to(self.atlases_root):
                raise WorkbenchFailure(
                    "unauthorized_atlas_path",
                    "registered atlas resolves outside this case atlas directory",
                )
            image = image_path.read_bytes()
            if (
                hashlib.sha256(image).hexdigest() != record.atlas_sha256
                or not image.startswith(_PNG_SIGNATURE)
            ):
                raise WorkbenchFailure(
                    "evidence_integrity_error",
                    "registered anonymous atlas failed integrity",
                )
            metadata = {
                "slot": slot,
                "views": record.artifact.get("views"),
                "framing_bounds": record.artifact.get("framing_bounds"),
                "matched_framing": record.artifact.get("matched_framing"),
                "atlas_sha256": record.atlas_sha256,
            }
            parts.extend(
                [
                    {
                        "type": "input_text",
                        "text": "Anonymous matched CAD atlas:\n"
                        + json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                    },
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,"
                        + base64.b64encode(image).decode("ascii"),
                    },
                ]
            )
        return parts

    def for_render_ids(self, render_ids: tuple[str, ...]) -> list[dict[str, object]]:
        parts: list[dict[str, object]] = []
        seen: set[str] = set()
        for render_id in render_ids:
            if render_id in seen:
                continue
            seen.add(render_id)
            record = self.service.viewport.render_record(render_id)
            try:
                image_path = record.image_path.resolve(strict=True)
            except FileNotFoundError as error:
                raise WorkbenchFailure(
                    "missing_render",
                    "registered render image does not exist",
                    details={"render_id": render_id},
                ) from error
            if not image_path.is_relative_to(self.renders_root):
                raise WorkbenchFailure(
                    "unauthorized_render_path",
                    "registered render resolves outside this case render directory",
                    details={"render_id": render_id},
                )
            image = image_path.read_bytes()
            if not image.startswith(_PNG_SIGNATURE):
                raise WorkbenchFailure(
                    "invalid_render",
                    "registered render is not a PNG image",
                    details={"render_id": render_id},
                )
            metadata = {
                "render_id": record.render_id,
                "snapshot_id": record.snapshot_id,
                "camera": asdict(record.camera),
                "marks": {
                    label: asdict(handle) for label, handle in record.marks.items()
                },
            }
            parts.extend(
                [
                    {
                        "type": "input_text",
                        "text": "CAD render observation:\n"
                        + json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                    },
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,"
                        + base64.b64encode(image).decode("ascii"),
                    },
                ]
            )
        return parts

    def for_review_ids(self, review_ids: tuple[str, ...]) -> list[dict[str, object]]:
        parts: list[dict[str, object]] = []
        seen: set[str] = set()
        for review_id in review_ids:
            if review_id in seen:
                continue
            seen.add(review_id)
            record = self.service.controller.reviewer.review_record(review_id)
            try:
                image_path = record.image_path.resolve(strict=True)
            except FileNotFoundError as error:
                raise WorkbenchFailure(
                    "missing_review",
                    "registered trial review image does not exist",
                    details={"review_id": review_id},
                ) from error
            if not image_path.is_relative_to(self.reviews_root):
                raise WorkbenchFailure(
                    "unauthorized_review_path",
                    "registered review resolves outside this case review directory",
                    details={"review_id": review_id},
                )
            image = image_path.read_bytes()
            if not image.startswith(_PNG_SIGNATURE):
                raise WorkbenchFailure(
                    "invalid_review",
                    "registered trial review is not a PNG image",
                    details={"review_id": review_id},
                )
            metadata = record.to_data()
            metadata.pop("image_path", None)
            parts.extend(
                [
                    {
                        "type": "input_text",
                        "text": "Detached CAD candidate review:\n"
                        + json.dumps(metadata, sort_keys=True, separators=(",", ":")),
                    },
                    {
                        "type": "input_image",
                        "image_url": "data:image/png;base64,"
                        + base64.b64encode(image).decode("ascii"),
                    },
                ]
            )
        return parts

    def for_comparison_ids(
        self, comparison_ids: tuple[str, ...]
    ) -> list[dict[str, object]]:
        parts: list[dict[str, object]] = []
        seen: set[str] = set()
        for comparison_id in comparison_ids:
            if comparison_id in seen:
                continue
            seen.add(comparison_id)
            artifact = self.service.controller.comparisons.record(
                comparison_id
            ).to_data()
            entries = artifact.get("entries")
            if not isinstance(entries, list):
                raise WorkbenchFailure(
                    "invalid_comparison", "comparison entries are malformed"
                )
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(
                    entry.get("renders"), list
                ):
                    raise WorkbenchFailure(
                        "invalid_comparison", "comparison entry is malformed"
                    )
                for render in entry["renders"]:
                    if not isinstance(render, dict):
                        raise WorkbenchFailure(
                            "invalid_comparison", "comparison render is malformed"
                        )
                    try:
                        image_path = Path(str(render["image_path"])).resolve(strict=True)
                    except FileNotFoundError as error:
                        raise WorkbenchFailure(
                            "missing_comparison_render",
                            "registered comparison image does not exist",
                            details={"evidence_id": comparison_id},
                        ) from error
                    if not image_path.is_relative_to(self.comparisons_root):
                        raise WorkbenchFailure(
                            "unauthorized_comparison_path",
                            "registered comparison image resolves outside this case",
                            details={"evidence_id": comparison_id},
                        )
                    image = image_path.read_bytes()
                    image_sha256 = hashlib.sha256(image).hexdigest()
                    if image_sha256 != render.get("image_sha256"):
                        raise WorkbenchFailure(
                            "evidence_integrity_error",
                            "registered comparison image changed before attachment",
                            details={"evidence_id": comparison_id},
                        )
                    if not image.startswith(_PNG_SIGNATURE):
                        raise WorkbenchFailure(
                            "invalid_comparison",
                            "registered comparison image is not PNG",
                            details={"evidence_id": comparison_id},
                        )
                    metadata = {
                        "evidence_id": comparison_id,
                        "base_snapshot_id": artifact.get("base_snapshot_id"),
                        "trial_id": entry.get("trial_id"),
                        "label": entry.get("label"),
                        "delta": entry.get("delta"),
                        "view_name": render.get("view_name"),
                        "camera": render.get("camera"),
                    }
                    parts.extend(
                        [
                            {
                                "type": "input_text",
                                "text": "Detached CAD trial comparison:\n"
                                + json.dumps(
                                    metadata,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                            },
                            {
                                "type": "input_image",
                                "image_url": "data:image/png;base64,"
                                + base64.b64encode(image).decode("ascii"),
                            },
                        ]
                    )
        return parts

    def for_anonymous_comparison(
        self,
        comparison_id: str,
        *,
        slot_by_trial_id: dict[str, str],
    ) -> list[dict[str, object]]:
        """Attach same-camera trial views labeled only by ephemeral slots."""
        artifact = self.service.controller.comparisons.record(
            comparison_id
        ).to_data()
        entries = artifact.get("entries")
        if not isinstance(entries, list):
            raise WorkbenchFailure(
                "invalid_comparison", "comparison entries are malformed"
            )
        parts: list[dict[str, object]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise WorkbenchFailure(
                    "invalid_comparison", "comparison entry is malformed"
                )
            trial_id = entry.get("trial_id")
            slot = slot_by_trial_id.get(str(trial_id))
            if slot not in {"A", "B"}:
                raise WorkbenchFailure(
                    "invalid_anonymous_comparison",
                    "comparison trial has no ephemeral slot",
                )
            renders = entry.get("renders")
            if not isinstance(renders, list):
                raise WorkbenchFailure(
                    "invalid_comparison", "comparison renders are malformed"
                )
            for render in renders:
                if not isinstance(render, dict):
                    raise WorkbenchFailure(
                        "invalid_comparison", "comparison render is malformed"
                    )
                image_path = Path(str(render.get("image_path"))).resolve(strict=True)
                if not image_path.is_relative_to(self.comparisons_root):
                    raise WorkbenchFailure(
                        "unauthorized_comparison_path",
                        "comparison image resolves outside this case",
                    )
                image = image_path.read_bytes()
                if (
                    hashlib.sha256(image).hexdigest() != render.get("image_sha256")
                    or not image.startswith(_PNG_SIGNATURE)
                ):
                    raise WorkbenchFailure(
                        "evidence_integrity_error",
                        "anonymous comparison image failed integrity",
                    )
                metadata = {
                    "slot": slot,
                    "delta": entry.get("delta"),
                    "view_name": render.get("view_name"),
                    "camera": render.get("camera"),
                    "image_sha256": render.get("image_sha256"),
                }
                parts.extend(
                    [
                        {
                            "type": "input_text",
                            "text": "Anonymous same-camera CAD comparison:\n"
                            + json.dumps(
                                metadata, sort_keys=True, separators=(",", ":")
                            ),
                        },
                        {
                            "type": "input_image",
                            "image_url": "data:image/png;base64,"
                            + base64.b64encode(image).decode("ascii"),
                        },
                    ]
                )
        return parts
