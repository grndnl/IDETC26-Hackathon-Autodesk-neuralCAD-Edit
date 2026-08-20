#!/usr/bin/env python3
"""Verify one rendered Public-48 review board.

Checks that every asset referenced by ``summary.json`` and by ``index.html``
exists, that every recorded sha256 matches the bytes on disk, that each
displayed source/candidate pair shares one camera matrix, that every claimed
changed-region zoom shares one camera matrix too and records matching matrix
fingerprints for both of its images, that a card without a zoom says why on the
page, that every card records the content fingerprint of the candidate it
displays and carries it on the page so a stale verdict can be invalidated, that
no image exceeds the 3-marker cap, and that ground-truth imagery appears only
when the board was built with ``--with-reference``.

The page carries the reviewer's own inline tools (verdict radios, comments,
localStorage persistence), so an inline ``<script>`` is expected; a script or
stylesheet loaded from anywhere else is still a failure.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

MAX_MARKERS_PER_IMAGE = 3
IMAGE_SRC = re.compile(r'<img[^>]+src="([^"]+)"')
SCRIPT_TAG = re.compile(r"<script[^>]*>", re.IGNORECASE)
REFERENCE_KEYS = (
    "reference",
    "reference_source",
    "reference_zoom",
    "reference_zoom_source",
)
VOID_ELEMENTS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "source",
        "track",
        "wbr",
    }
)


class _MarkupAudit(HTMLParser):
    """Report unbalanced or crossed tags in a self-contained page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, tuple[int, int]]] = []
        self.faults: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag not in VOID_ELEMENTS:
            self.stack.append((tag, self.getpos()))

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID_ELEMENTS:
            return
        if not self.stack:
            self.faults.append(f"</{tag}> closes nothing at {self.getpos()}")
            return
        opened, position = self.stack.pop()
        if opened != tag:
            self.faults.append(
                f"</{tag}> at {self.getpos()} closes <{opened}> opened at {position}"
            )


def markup_faults(document: str) -> list[str]:
    """Return every unbalanced-tag fault found in one HTML document."""

    audit = _MarkupAudit()
    audit.feed(document)
    audit.close()
    return audit.faults + [
        f"<{tag}> opened at {position} is never closed" for tag, position in audit.stack
    ]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    report = verify_board(args.board.resolve())
    print(json.dumps(report, indent=2, sort_keys=True))


def verify_board(board_dir: Path) -> dict[str, Any]:
    """Raise on the first inconsistency, otherwise return a coverage report."""

    board_dir = board_dir.resolve()
    summary_path = board_dir / "summary.json"
    index_path = board_dir / "index.html"
    _require(summary_path.is_file(), f"Missing {summary_path}")
    _require(index_path.is_file(), f"Missing {index_path}")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _require(isinstance(summary, dict), "summary.json must be a JSON object")

    recorded_index_sha = summary.get("index_html_sha256")
    actual_index_sha = _sha256(index_path)
    _require(
        recorded_index_sha == actual_index_sha,
        f"index.html sha256 mismatch: recorded {recorded_index_sha}, "
        f"actual {actual_index_sha}",
    )

    assets = summary.get("assets")
    _require(bool(isinstance(assets, list) and assets), "summary.json lists no assets")
    listed: set[str] = set()
    for entry in assets:
        _require(isinstance(entry, dict), "Each asset record must be an object")
        relative = entry.get("path")
        _require(
            bool(isinstance(relative, str) and relative), "Asset record needs a path"
        )
        _require(
            not relative.startswith("/") and ".." not in Path(relative).parts,
            f"Asset path must stay inside the board: {relative}",
        )
        path = board_dir / relative
        _require(path.is_file(), f"Referenced asset does not exist: {relative}")
        actual = _sha256(path)
        _require(
            actual == entry.get("sha256"),
            f"Asset sha256 mismatch for {relative}: recorded "
            f"{entry.get('sha256')}, actual {actual}",
        )
        _require(
            int(entry.get("bytes", -1)) == path.stat().st_size,
            f"Asset byte count mismatch for {relative}",
        )
        listed.add(relative)

    on_disk = {
        path.relative_to(board_dir).as_posix()
        for path in (board_dir / "assets").rglob("*")
        if path.is_file()
    }
    missing_records = sorted(on_disk - listed)
    _require(
        not missing_records,
        f"Files under assets/ are not recorded in summary.json: {missing_records}",
    )

    document = index_path.read_text(encoding="utf-8")
    referenced = sorted(set(IMAGE_SRC.findall(document)))
    _require(bool(referenced), "index.html references no images")
    for source in referenced:
        _require(
            not source.startswith(("http://", "https://", "//", "data:")),
            f"index.html must not load remote or inline-encoded images: {source}",
        )
        _require(
            source in listed,
            f"index.html references an unrecorded asset: {source}",
        )
    _require(
        "<link" not in document.lower(),
        "index.html must not link external stylesheets",
    )
    for tag in SCRIPT_TAG.findall(document):
        _require(
            "src=" not in tag.lower(),
            f"index.html must not load an external script: {tag}",
        )
    unbalanced = markup_faults(document)
    _require(not unbalanced, f"index.html markup is not well formed: {unbalanced[:5]}")

    cards = summary.get("cards")
    _require(bool(isinstance(cards, list) and cards), "summary.json lists no cards")
    with_reference = bool(summary.get("with_reference"))
    matched = 0
    pairs = 0
    zooms = 0
    zooms_unavailable = 0
    sub_voxel = 0
    provenance: dict[str, int] = {}
    fingerprints: set[str] = set()
    for card in cards:
        _require(isinstance(card, dict), "Each card record must be an object")
        label = f"card {card.get('index')} ({card.get('request_id')})"
        instruction = card.get("instruction")
        _require(
            bool(isinstance(instruction, str) and instruction.strip()),
            f"{label} has no verbatim instruction",
        )
        _require(
            html.escape(instruction) in document,
            f"{label} instruction text is not present verbatim in index.html",
        )
        fingerprint = card.get("candidate_fingerprint")
        _require(
            bool(isinstance(fingerprint, str) and fingerprint.strip()),
            f"{label} records no candidate fingerprint",
        )
        _require(
            f'data-fingerprint="{html.escape(str(fingerprint))}"' in document,
            f"{label} candidate fingerprint is not carried on the page",
        )
        fingerprints.add(str(fingerprint))
        images = card.get("images") or {}
        _require(isinstance(images, dict), f"{label} images must be an object")
        for key, relative in images.items():
            _require(
                relative in listed,
                f"{label} image {key} is not a recorded asset: {relative}",
            )
            if key in REFERENCE_KEYS:
                _require(
                    with_reference,
                    f"{label} carries ground-truth imagery without --with-reference",
                )
        markers = card.get("markers_drawn") or {}
        for key, count in markers.items():
            _require(
                isinstance(count, int) and 0 <= count <= MAX_MARKERS_PER_IMAGE,
                f"{label} image {key} draws {count} markers, cap is "
                f"{MAX_MARKERS_PER_IMAGE}",
            )
        camera = card.get("camera") or {}
        provenance[str(camera.get("provenance"))] = (
            provenance.get(str(camera.get("provenance")), 0) + 1
        )
        if images.get("pair_source") and images.get("pair_candidate"):
            pairs += 1
            _require(
                camera.get("matched") is True,
                f"{label} source and candidate do not share a camera matrix",
            )
            _require(
                bool(camera.get("orientation_sha256"))
                and bool(camera.get("projection_sha256")),
                f"{label} pair has no recorded camera matrix fingerprints",
            )
            matched += 1
        if images.get("reference") and images.get("reference_source"):
            _require(
                "post-hoc human reference" in document.lower(),
                f"{label} reference imagery is not labelled post-hoc",
            )
        produced, unavailable, below = _verify_changed_region(
            card, label, listed, document, with_reference=with_reference
        )
        zooms += produced
        zooms_unavailable += unavailable
        sub_voxel += below

    if not with_reference:
        _require(
            "post-hoc human reference" not in document.lower(),
            "A board built without --with-reference must not show a human reference",
        )

    return {
        "board_dir": str(board_dir),
        "cards": len(cards),
        "assets_verified": len(listed),
        "images_referenced": len(referenced),
        "matched_pairs": matched,
        "pairs_expected": pairs,
        "zoom_pairs": zooms,
        "zoom_unavailable": zooms_unavailable,
        "sub_voxel_changes": sub_voxel,
        "camera_provenance_counts": provenance,
        "candidate_fingerprints": len(fingerprints),
        "with_reference": with_reference,
        "index_html_sha256": actual_index_sha,
        "ok": True,
    }


def _verify_changed_region(
    card: dict[str, Any],
    label: str,
    listed: set[str],
    document: str,
    *,
    with_reference: bool,
) -> tuple[int, int, int]:
    """Check one card's changed-region callouts and zoom pairs.

    A card that claims a zoom must record two published images and matching
    camera matrix fingerprints for both of them; a card without a zoom must say
    why on the page.  Returns ``(zooms, unavailable, sub-voxel callouts)``.
    """

    regions = card.get("changed_region") or {}
    _require(isinstance(regions, dict), f"{label} changed_region must be an object")
    produced = 0
    unavailable = 0
    below = 0
    for kind in sorted(regions):
        comparison = regions[kind]
        if comparison is None:
            continue
        _require(
            isinstance(comparison, dict),
            f"{label} changed_region.{kind} must be an object",
        )
        callout = comparison.get("callout")
        if isinstance(callout, dict):
            _require(
                isinstance(callout.get("voxel_mm"), (int, float))
                and float(callout["voxel_mm"]) > 0.0,
                f"{label} {kind} callout has no metric voxel size",
            )
            _require(
                isinstance(callout.get("below_metric_resolution"), bool),
                f"{label} {kind} callout does not classify metric resolution",
            )
            if callout["below_metric_resolution"]:
                below += 1
        zoom = comparison.get("zoom")
        if zoom is None:
            continue
        _require(isinstance(zoom, dict), f"{label} {kind} zoom must be an object")
        zoom_images = zoom.get("images") or {}
        _require(
            isinstance(zoom_images, dict),
            f"{label} {kind} zoom images must be an object",
        )
        reason = zoom.get("reason")
        _require(
            bool(isinstance(reason, str) and reason.strip()),
            f"{label} {kind} zoom records no reason",
        )
        if not zoom.get("produced"):
            unavailable += 1
            _require(
                not zoom_images,
                f"{label} {kind} zoom records images while claiming none was produced",
            )
            _require(
                html.escape(str(reason)) in document,
                f"{label} {kind} zoom is absent and the card does not say why",
            )
            continue
        produced += 1
        _require(
            sorted(zoom_images) == ["other", "source"],
            f"{label} {kind} zoom claims a pair but records {sorted(zoom_images)}",
        )
        for key, relative in zoom_images.items():
            _require(
                relative in listed,
                f"{label} {kind} zoom image {key} is not a recorded asset: {relative}",
            )
            _require(
                relative in card.get("images", {}).values(),
                f"{label} {kind} zoom image {key} is not one of the card's images",
            )
            if kind == "reference":
                _require(
                    with_reference,
                    f"{label} shows a ground-truth zoom without --with-reference",
                )
        camera = zoom.get("camera") or {}
        _require(
            isinstance(camera, dict), f"{label} {kind} zoom camera must be an object"
        )
        _require(
            camera.get("matched") is True,
            f"{label} {kind} zoom images do not share a camera matrix",
        )
        orientation = camera.get("source_orientation_sha256")
        projection = camera.get("source_projection_sha256")
        _require(
            bool(orientation) and bool(projection),
            f"{label} {kind} zoom has no recorded camera matrix fingerprints",
        )
        _require(
            orientation == camera.get("other_orientation_sha256"),
            f"{label} {kind} zoom images used different orientation matrices",
        )
        _require(
            projection == camera.get("other_projection_sha256"),
            f"{label} {kind} zoom images used different projection matrices",
        )
        _require(
            camera.get("orientation_sha256") == orientation
            and camera.get("projection_sha256") == projection,
            f"{label} {kind} zoom fingerprints disagree with the pair it recorded",
        )
        crop = zoom.get("crop_px")
        _require(
            isinstance(crop, list)
            and len(crop) == 4
            and all(isinstance(value, int) for value in crop),
            f"{label} {kind} zoom records no pixel window",
        )
        render_px = zoom.get("render_px")
        _require(
            isinstance(render_px, int) and 0 < int(crop[2]) <= render_px,
            f"{label} {kind} zoom window {crop} does not fit its {render_px} px render",
        )
    return produced, unavailable, below


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
