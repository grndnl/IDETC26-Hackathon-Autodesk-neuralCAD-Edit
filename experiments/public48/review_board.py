#!/usr/bin/env python3
"""Human review board for one Public-48 portfolio run.

The board answers exactly one question per request: does the harness candidate
satisfy the verbatim user request?  Every card therefore carries the request
text immediately before its visuals, a source/candidate image pair rendered
through one shared OpenCascade camera matrix, and the decision record that
produced the candidate.

Camera policy (never keyword-driven):

``known_target``
    The winning route reported executed target handles.  Those handles seed a
    :class:`CandidateTargetGroup` and the cameras come from
    ``focused_views.target_camera_set``.
``geometry_diff``
    No executed target handles exist (script and passthrough routes).  Source
    and candidate are tessellated and compared with a nearest-neighbour test;
    the source features covering the changed points seed the same
    ``target_camera_set`` call.
``no_change``
    Source and candidate geometry are indistinguishable.  The card says so and
    falls back to the canonical isometric camera.

Every card also carries a **changed-region callout**: the measured volume,
solid, and face deltas, where the change is, how big it is against one metric
voxel, and a zoomed source/candidate pair cropped from one matched camera.
Public-48 edits are routinely far smaller than the parts they sit on - request
#13 removes 0.425 mm3 (0.0013%) from a 138.8 mm part - so a whole-part view
alone cannot support an accept/reject judgement.  See
``experiments/public48/changed_region.py``.

Ground-truth geometry is opened only behind ``--with-reference`` and is always
labelled as a post-hoc human reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from experiments.public48 import changed_region as cr
from experiments.public48 import review_history as rh
from experiments.public48.review_html import render_html, verdict_storage_key
from experiments.public48.review_records import (
    DIFF_RELATIVE_THRESHOLD,
    DIFF_TESSELLATION_TOLERANCE_MM,
    MAX_CAMERA_ATTEMPTS,
    MAX_DIFF_HANDLES,
    MAX_MARKERS_PER_IMAGE,
    RENDER_SIZE_PX,
    ROUTE_ORDER,
    VISIBLE_CHANGE_PIXEL_FRACTION,
    CameraProvenance,
    CardVisuals,
    CaseRecord,
    ChangeSummary,
    Renderer,
    TrialRow,
    bbox_extent,
    integer_value,
)

__all__ = [
    "CameraProvenance",
    "CardVisuals",
    "CaseRecord",
    "ChangeSummary",
    "Renderer",
    "TrialRow",
    "build_board",
    "collect_cases",
    "geometry_change",
    "main",
    "rank_cameras",
    "render_case",
    "render_html",
    "verdict_storage_key",
]

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "experiments/public48_strategy/status_ledger.json"

# Every matched pair opens three X display connections that OpenCascade never
# closes.  Measured on this machine: a single process dies with an X IO error
# after 104 pairs (312 scenes), which a 48-card board with zoom pairs exceeds
# part way through.  Rendering a few cards per short-lived worker process hands
# those connections back on exit.
RENDER_CARDS_PER_PROCESS = 6


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--with-reference",
        action="store_true",
        help=(
            "Open the ground-truth human edit and render it as a clearly "
            "labelled post-hoc reference. Default off."
        ),
    )
    parser.add_argument(
        "--only-index",
        type=int,
        action="append",
        default=None,
        help="Restrict the board to these ledger indices (repeatable).",
    )
    parser.add_argument(
        "--verdict-key",
        default=None,
        help=(
            "localStorage key for the reviewer's verdicts and comments. Default "
            "is derived from the run directory name, which means a new run "
            "directory starts from nothing; pass one stable key when the same "
            "requests are reviewed round after round."
        ),
    )
    parser.add_argument(
        "--prior-reviews",
        type=Path,
        default=rh.DEFAULT_PRIOR_REVIEWS,
        help=(
            "Human verdict export to surface on each card as earlier feedback "
            "on a previous round's candidate. Missing file is not an error."
        ),
    )
    parser.add_argument(
        "--no-prior-reviews",
        action="store_true",
        help="Do not read any earlier human review file.",
    )
    parser.add_argument(
        "--rounds-root",
        type=Path,
        default=None,
        help=(
            "Directory holding the argus5_r<N> round directories whose "
            "scores/scores.json files build the per-case round history. "
            "Default experiments/public48/artifacts."
        ),
    )
    parser.add_argument(
        "--no-round-history",
        action="store_true",
        help="Do not read any scored round and omit the history table.",
    )
    parser.add_argument(
        "--cards-per-process",
        type=int,
        default=RENDER_CARDS_PER_PROCESS,
        help=(
            "Recycle the renderer process after this many cards so OpenCascade "
            "cannot exhaust the X server's client slots. 0 renders in process."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    payload = build_board(
        args.run_dir.resolve(),
        args.out.resolve(),
        with_reference=bool(args.with_reference),
        only_index=tuple(args.only_index) if args.only_index else None,
        cards_per_process=int(args.cards_per_process),
        verdict_key=args.verdict_key,
        prior_reviews_path=None if args.no_prior_reviews else args.prior_reviews,
        rounds_root=args.rounds_root,
        with_round_history=not args.no_round_history,
    )
    print(Path(payload["board_dir"]) / "index.html")
    print(
        json.dumps(
            {
                "cards": payload["totals"]["cards"],
                "camera_provenance_counts": payload["totals"][
                    "camera_provenance_counts"
                ],
                "winning_route_counts": payload["totals"]["winning_route_counts"],
                "visual_verdict_counts": payload["totals"]["visual_verdict_counts"],
                "render_errors": len(payload["render_errors"]),
                "verdict_storage_key": payload["verdict_storage_key"],
                "prior_reviews_shown": payload["prior_reviews_shown"],
                "rounds_on_board": payload["rounds_on_board"],
            },
            sort_keys=True,
        )
    )


# --------------------------------------------------------------------------- #
# Board assembly
# --------------------------------------------------------------------------- #


def build_board(
    run_dir: Path,
    out_dir: Path,
    *,
    with_reference: bool = False,
    only_index: Sequence[int] | None = None,
    renderer: Renderer | None = None,
    cards_per_process: int = RENDER_CARDS_PER_PROCESS,
    verdict_key: str | None = None,
    prior_reviews_path: Path | None = None,
    rounds_root: Path | None = None,
    with_round_history: bool = True,
) -> dict[str, Any]:
    """Collect one run, render its evidence, and emit ``index.html``.

    ``verdict_key`` pins the browser storage key so an iterative loop keeps one
    set of human verdicts and comments across many run directories.
    ``prior_reviews_path`` surfaces the human's earlier verdicts as feedback on
    a *previous* round's candidate, and the round history is read from the
    scored ``argus5_r<N>`` directories under ``rounds_root``.  All three are
    optional and none of them opens ground-truth geometry.
    """

    run_dir = run_dir.resolve()
    out_dir = out_dir.resolve()
    if not (run_dir / "cases").is_dir():
        raise FileNotFoundError(f"No cases directory under {run_dir}")

    records = collect_cases(run_dir)
    if only_index:
        wanted = set(int(value) for value in only_index)
        records = [record for record in records if record.index in wanted]
    if not records:
        raise ValueError(f"No reviewable cases found under {run_dir}")

    references = _reference_steps(records) if with_reference else {}

    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "assets").mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_render"

    visuals = _render_all(
        records,
        references,
        out_dir,
        work_dir,
        renderer,
        cards_per_process,
    )
    shutil.rmtree(work_dir, ignore_errors=True)

    run_summary = _read_optional(run_dir / "summary.json")
    progress = _read_optional(run_dir / "progress.json")
    totals = _totals(records, visuals, run_summary or progress)

    prior_reviews = rh.load_prior_reviews(prior_reviews_path)
    rounds = rh.discover_rounds(rounds_root) if with_round_history else []
    histories = rh.case_histories((record.index for record in records), rounds)
    storage_key = verdict_key or verdict_storage_key(run_dir)
    # The reviewer's verdict is a judgement about this candidate's geometry, so
    # the page invalidates it on a content change, never on a new run name.
    fingerprints = {
        record.index: rh.candidate_fingerprint(record.candidate_step)
        for record in records
    }

    document = render_html(
        records,
        visuals,
        totals=totals,
        run_dir=run_dir,
        with_reference=with_reference,
        verdict_key=storage_key,
        prior_reviews=prior_reviews,
        histories=histories,
        fingerprints=fingerprints,
    )
    index_path = out_dir / "index.html"
    index_path.write_text(document, encoding="utf-8")

    payload: dict[str, Any] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "board_dir": str(out_dir),
        "run_dir": str(run_dir),
        "with_reference": with_reference,
        "ground_truth_opened": with_reference,
        "verdict_storage_key": storage_key,
        "prior_reviews_path": (
            str(prior_reviews_path) if prior_reviews_path is not None else None
        ),
        "prior_reviews_shown": sum(
            1 for record in records if record.index in prior_reviews
        ),
        "rounds_on_board": [
            {"label": entry.label, "number": entry.number, "condition": entry.condition}
            for entry in rounds
            if any(record.index in entry.rows for record in records)
        ],
        "case_regressions": {
            f"{index:02d}": list(history.regressions())
            for index, history in sorted(histories.items())
            if history.regressions()
        },
        "max_markers_per_image": MAX_MARKERS_PER_IMAGE,
        "index_html": "index.html",
        "index_html_sha256": _sha256(index_path),
        "totals": totals,
        "assets": _asset_records(out_dir),
        "cards": [
            {
                **_card_record(record, rendered),
                "candidate_fingerprint": fingerprints[record.index],
            }
            for record, rendered in zip(records, visuals, strict=True)
        ],
        "render_errors": [
            {"index": record.index, "request_id": record.request_id, "error": message}
            for record, rendered in zip(records, visuals, strict=True)
            for message in rendered.errors
        ],
    }
    _write_json(out_dir / "summary.json", payload)
    return payload


def _render_all(
    records: Sequence[CaseRecord],
    references: dict[str, Path],
    out_dir: Path,
    work_dir: Path,
    renderer: Renderer | None,
    cards_per_process: int,
) -> list[CardVisuals]:
    """Render every card, recycling the renderer process every few cards.

    A custom renderer (the tests') is not picklable and needs no X server, so
    it stays in this process.  The real renderer is driven from a short-lived
    worker so OpenCascade's leaked X display connections are returned to the
    server before the board runs out of client slots.
    """

    if renderer is not None or cards_per_process <= 0:
        render = renderer if renderer is not None else render_case
        return [
            _render_one(render, record, out_dir, work_dir, references)
            for record in records
        ]
    visuals: list[CardVisuals] = []
    for start in range(0, len(records), cards_per_process):
        visuals.extend(
            _render_chunk(
                records[start : start + cards_per_process],
                references,
                out_dir,
                work_dir,
            )
        )
    return visuals


def _render_chunk(
    chunk: Sequence[CaseRecord],
    references: dict[str, Path],
    out_dir: Path,
    work_dir: Path,
) -> list[CardVisuals]:
    """Render one chunk in a worker process, restarting it if it dies."""

    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415
    from concurrent.futures.process import BrokenProcessPool  # noqa: PLC0415

    visuals: list[CardVisuals] = []
    index = 0
    while index < len(chunk):
        with ProcessPoolExecutor(max_workers=1) as pool:
            while index < len(chunk):
                future = pool.submit(
                    _render_one, None, chunk[index], out_dir, work_dir, references
                )
                try:
                    visuals.append(future.result())
                except BrokenProcessPool as exc:
                    visuals.append(
                        CardVisuals(
                            camera_provenance="render_failed",
                            camera_policy=(
                                "the renderer process died before this card "
                                "produced a camera"
                            ),
                            errors=(f"renderer process died: {exc}",),
                        )
                    )
                    index += 1
                    break
                index += 1
    return visuals


def _render_one(
    renderer: Renderer | None,
    record: CaseRecord,
    out_dir: Path,
    work_dir: Path,
    references: dict[str, Path],
) -> CardVisuals:
    """Render one card; a failure becomes card evidence rather than an abort."""

    render = renderer if renderer is not None else render_case
    try:
        return render(
            record,
            out_dir,
            work_dir / _slug(record),
            references.get(record.request_id),
        )
    except Exception as exc:  # noqa: BLE001 - a render failure is board evidence
        return CardVisuals(
            camera_provenance="render_failed",
            camera_policy="rendering raised before a camera was chosen",
            errors=(f"{type(exc).__name__}: {exc}",),
        )


def collect_cases(run_dir: Path) -> list[CaseRecord]:
    """Read every case directory in ledger index order."""

    ledger = _load_ledger()
    records: list[CaseRecord] = []
    for case_dir in sorted((run_dir / "cases").iterdir()):
        if not case_dir.is_dir():
            continue
        records.append(_case_record(case_dir, ledger))
    records.sort(key=lambda record: (record.index, record.request_id))
    return records


def _case_record(case_dir: Path, ledger: dict[str, dict[str, Any]]) -> CaseRecord:
    summary = _read_optional(case_dir / "case_summary.json")
    run_dir = _latest_run_dir(case_dir)
    portfolio = _read_optional(run_dir / "portfolio.json") if run_dir else {}
    cache_dir, snapshot_path, snapshot = _observation_cache(case_dir)

    request_id = str(summary.get("request_id") or "")
    if not request_id:
        request_id = _request_id_from_dir(case_dir, ledger)
    ledger_row = ledger.get(request_id, {})

    notes: list[str] = []
    if not summary:
        notes.append(
            "No case_summary.json: this request has not completed in this run. "
            "The request text and index come from the Public-48 status ledger."
        )

    source_step = _existing_path(summary.get("source_step"))
    if source_step is None and snapshot:
        source_step = _existing_path(snapshot.get("source_path"))

    candidate_step = _existing_path(summary.get("candidate_step"))
    if candidate_step is None and run_dir is not None:
        fallback = run_dir / "candidate.step"
        candidate_step = fallback if fallback.is_file() else None

    trials = _trial_rows(summary, portfolio)
    winning_route = summary.get("selected_route") or portfolio.get("selected_route")
    winner = next(
        (row for row in trials if row.route == winning_route),
        None,
    )
    index = (
        integer_value(summary.get("index"))
        or integer_value(ledger_row.get("index"))
        or 0
    )
    instruction = str(
        summary.get("instruction") or ledger_row.get("instruction") or ""
    ).strip()
    if not instruction:
        instruction = "(request text unavailable: not in the run or the ledger)"
        notes.append("The verbatim request text could not be recovered.")

    return CaseRecord(
        index=index,
        request_id=request_id or case_dir.name,
        title=str(summary.get("title") or ledger_row.get("title") or case_dir.name),
        instruction=instruction,
        batch=_optional_str(summary.get("batch") or ledger_row.get("batch")),
        difficulty=_optional_str(summary.get("difficulty")),
        status=str(summary.get("status") or "incomplete"),
        case_dir=case_dir,
        run_dir=run_dir,
        source_step=source_step,
        candidate_step=candidate_step,
        snapshot_path=snapshot_path,
        observation_cache_dir=cache_dir,
        winning_route=_optional_str(winning_route),
        disposition=_optional_str(summary.get("candidate_disposition")),
        selection_rule=_optional_str(summary.get("selection_rule")),
        deciding_rule=_optional_str(portfolio.get("deciding_rule")),
        causal_class=_optional_str(summary.get("causal_class")),
        failure_stage=_optional_str(summary.get("failure_stage")),
        error=_optional_str(summary.get("error")),
        verdict=winner.verdict if winner else "unknown",
        evidence=winner.evidence if winner else None,
        source_similarity=winner.source_similarity if winner else None,
        executed_target_handles=_executed_target_handles(run_dir, winning_route),
        model_calls={
            key: integer_value(value)
            for key, value in (summary.get("model_calls") or {}).items()
        },
        trials=trials,
        notes=tuple(notes),
    )


def _trial_rows(
    summary: dict[str, Any], portfolio: dict[str, Any]
) -> tuple[TrialRow, ...]:
    by_route: dict[str, dict[str, Any]] = {}
    for entry in summary.get("route_trials") or ():
        if isinstance(entry, dict) and isinstance(entry.get("route"), str):
            by_route.setdefault(entry["route"], {}).update(entry)
    for entry in portfolio.get("trials") or ():
        if isinstance(entry, dict) and isinstance(entry.get("route"), str):
            by_route.setdefault(entry["route"], {}).update(
                {key: value for key, value in entry.items() if key != "result"}
            )
    for entry in portfolio.get("ranking") or ():
        if isinstance(entry, dict) and isinstance(entry.get("route"), str):
            by_route.setdefault(entry["route"], {}).update(entry)

    rows: list[TrialRow] = []
    for route, merged in by_route.items():
        obligations = merged.get("obligations")
        predicates = merged.get("predicates")
        rows.append(
            TrialRow(
                route=route,
                status=str(merged.get("status") or "unknown"),
                disposition=str(merged.get("disposition") or "none"),
                verdict=str(
                    merged.get("verdict") or merged.get("visual_verdict") or "unknown"
                ),
                evidence=_optional_str(merged.get("visual_evidence")),
                source_similarity=_float_or_none(merged.get("source_similarity")),
                failure_stage=_optional_str(merged.get("failure_stage")),
                error=_optional_str(merged.get("error")),
                rank=_integer_or_none(merged.get("rank")),
                retained=_bool_or_none(merged.get("retained")),
                drop_reason=_optional_str(merged.get("drop_reason")),
                winner=bool(merged.get("winner")),
                winner_decided_by=_optional_str(merged.get("winner_decided_by")),
                obligations=_ratio_text(
                    obligations if isinstance(obligations, dict) else merged,
                    "executed",
                    "total",
                    "obligation_executed",
                    "obligation_total",
                ),
                predicates=_ratio_text(
                    predicates if isinstance(predicates, dict) else merged,
                    "hard_passed",
                    "hard_total",
                    "hard_predicates_passed",
                    "hard_predicates_total",
                ),
                model_calls=integer_value(merged.get("model_calls")),
                input_tokens=integer_value(merged.get("input_tokens")),
                output_tokens=integer_value(merged.get("output_tokens")),
                duration_ms=integer_value(merged.get("duration_ms")),
                candidate_step=_optional_str(merged.get("candidate_step")),
            )
        )
    rows.sort(
        key=lambda row: (
            ROUTE_ORDER.index(row.route)
            if row.route in ROUTE_ORDER
            else len(ROUTE_ORDER),
            row.route,
        )
    )
    return tuple(rows)


def _executed_target_handles(
    run_dir: Path | None, winning_route: Any
) -> tuple[str, ...]:
    """Return the winning route's executed target handles, if any exist."""

    if run_dir is None or not isinstance(winning_route, str):
        return ()
    result = _read_optional(run_dir / "routes" / winning_route / "result.json")
    execution = result.get("execution")
    if not isinstance(execution, dict):
        return ()
    handles: list[str] = []
    for step in execution.get("steps") or ():
        if not isinstance(step, dict):
            continue
        for handle in step.get("applied_target_handles") or ():
            if isinstance(handle, str) and handle not in handles:
                handles.append(handle)
    return tuple(handles)


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def render_case(
    record: CaseRecord,
    board_dir: Path,
    work_dir: Path,
    reference_step: Path | None,
) -> CardVisuals:
    """Render the context image and the matched source/candidate pair."""

    from src.harnesses.neuralcad.grounded_views import (  # noqa: PLC0415
        build_matched_view_pair,
        canonical_camera_set,
    )
    from src.harnesses.neuralcad.models import EditTask, SceneSnapshot  # noqa: PLC0415

    visuals = CardVisuals()
    errors: list[str] = []
    if record.source_step is None or not record.source_step.is_file():
        visuals.errors = ("Source STEP is unavailable; nothing can be rendered.",)
        visuals.camera_policy = "no source geometry"
        return visuals
    if record.snapshot_path is None:
        visuals.errors = (
            "No cached observation snapshot; the matched renderer needs one.",
        )
        visuals.camera_policy = "no source snapshot"
        return visuals

    snapshot = SceneSnapshot.model_validate_json(
        record.snapshot_path.read_text(encoding="utf-8")
    )
    task = EditTask(
        request_id=record.request_id,
        instruction=record.instruction,
        step_path=record.source_step,
    )
    slug = _slug(record)
    asset_dir = board_dir / "assets" / slug
    asset_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    change: ChangeSummary | None = None
    if record.candidate_step is not None and record.candidate_step.is_file():
        try:
            change = geometry_change(record.source_step, record.candidate_step)
        except Exception as exc:  # noqa: BLE001 - a diff failure is board evidence
            errors.append(f"geometry diff failed: {type(exc).__name__}: {exc}")
    visuals.change = change

    cameras, provenance, policy, handles = rank_cameras(
        task,
        snapshot,
        record.executed_target_handles,
        change,
    )
    camera = cameras[0]
    visuals.camera_provenance = provenance
    visuals.camera_policy = policy
    visuals.diff_handles = handles

    context_relative, context_policy = _context_image(record, asset_dir, board_dir)
    visuals.context_image = context_relative
    visuals.context_policy = context_policy

    candidate_camera_record: Any | None = None
    reference_camera_record: Any | None = None
    if record.candidate_step is not None and record.candidate_step.is_file():
        camera, pair, difference, tried = _best_visible_pair(
            task,
            snapshot,
            record.candidate_step,
            cameras,
            work_dir,
            expect_change=bool(change is not None and change.changed),
        )
        visuals.cameras_tried = tried
        visuals.pixel_difference = difference
        visuals.change_visible = difference >= VISIBLE_CHANGE_PIXEL_FRACTION
        visuals.pair_source = _publish(
            Path(pair.source_path), asset_dir / "pair_source.png", board_dir
        )
        visuals.pair_candidate = _publish(
            Path(pair.candidate_path), asset_dir / "pair_candidate.png", board_dir
        )
        visuals.cameras_match = (
            pair.source_camera.orientation_matrix
            == pair.candidate_camera.orientation_matrix
            and pair.source_camera.projection_matrix
            == pair.candidate_camera.projection_matrix
        )
        candidate_camera_record = pair.source_camera
        visuals.orientation_sha256 = _matrix_sha256(
            pair.source_camera.orientation_matrix
        )
        visuals.projection_sha256 = _matrix_sha256(pair.source_camera.projection_matrix)
        if visuals.context_image is None:
            visuals.context_image = _publish(
                Path(pair.source_path), asset_dir / "context.png", board_dir
            )
            visuals.context_policy = f"source geometry rendered at camera {camera.name}"
    else:
        errors.append("No candidate STEP was published for this request.")
        if visuals.context_image is None:
            pair = build_matched_view_pair(
                task,
                snapshot,
                record.source_step,
                canonical_camera_set()[0],
                work_dir / "context",
                width=RENDER_SIZE_PX,
                height=RENDER_SIZE_PX,
            )
            visuals.context_image = _publish(
                Path(pair.source_path), asset_dir / "context.png", board_dir
            )
            visuals.context_policy = "canonical toprightiso (source rendered alone)"

    visuals.camera_name = camera.name
    if reference_step is not None and reference_step.is_file():
        reference_pair = build_matched_view_pair(
            task,
            snapshot,
            reference_step,
            camera,
            work_dir / "reference",
            width=RENDER_SIZE_PX,
            height=RENDER_SIZE_PX,
        )
        reference_camera_record = reference_pair.source_camera
        visuals.reference_source = _publish(
            Path(reference_pair.source_path),
            asset_dir / "reference_source.png",
            board_dir,
        )
        visuals.reference_image = _publish(
            Path(reference_pair.candidate_path), asset_dir / "reference.png", board_dir
        )
        visuals.reference_camera_note = (
            f"camera {camera.name}, fitted over source and reference together; "
            "this pair shares its own matrices and is fitted separately from the "
            "source/candidate pair above"
        )

    _attach_changed_region(
        record,
        visuals,
        task=task,
        snapshot=snapshot,
        ranked_cameras=cameras,
        candidate_camera=camera,
        candidate_camera_record=candidate_camera_record,
        reference_step=reference_step,
        reference_camera_record=reference_camera_record,
        asset_dir=asset_dir,
        board_dir=board_dir,
        work_dir=work_dir,
        errors=errors,
    )

    visuals.errors = tuple(errors)
    return visuals


# --------------------------------------------------------------------------- #
# Changed-region callout and zoom
# --------------------------------------------------------------------------- #


def _attach_changed_region(
    record: CaseRecord,
    visuals: CardVisuals,
    *,
    task: Any,
    snapshot: Any,
    ranked_cameras: Sequence[Any],
    candidate_camera: Any,
    candidate_camera_record: Any | None,
    reference_step: Path | None,
    reference_camera_record: Any | None,
    asset_dir: Path,
    board_dir: Path,
    work_dir: Path,
    errors: list[str],
) -> None:
    """Measure the changed region twice and render a zoom for each comparison.

    The callout is always produced, including when nothing changed, because a
    reviewer needs to be told that in words rather than shown two identical
    pictures.  Failures are recorded as card evidence, never swallowed.
    """

    if record.source_step is None or not record.source_step.is_file():
        return
    try:
        _measure_changed_region(
            record,
            visuals,
            task=task,
            snapshot=snapshot,
            ranked_cameras=ranked_cameras,
            candidate_camera=candidate_camera,
            candidate_camera_record=candidate_camera_record,
            reference_step=reference_step,
            reference_camera_record=reference_camera_record,
            asset_dir=asset_dir,
            board_dir=board_dir,
            work_dir=work_dir,
            errors=errors,
        )
    finally:
        cr.clear_caches()


def _measure_changed_region(
    record: CaseRecord,
    visuals: CardVisuals,
    *,
    task: Any,
    snapshot: Any,
    ranked_cameras: Sequence[Any],
    candidate_camera: Any,
    candidate_camera_record: Any | None,
    reference_step: Path | None,
    reference_camera_record: Any | None,
    asset_dir: Path,
    board_dir: Path,
    work_dir: Path,
    errors: list[str],
) -> None:
    """One card's two comparisons; see :func:`_attach_changed_region`."""

    assert record.source_step is not None
    try:
        source_facts = cr.shape_facts(record.source_step)
        reference_facts = (
            cr.shape_facts(reference_step)
            if reference_step is not None and reference_step.is_file()
            else None
        )
        voxel_mm, voxel_basis = cr.metric_voxel(source_facts, reference_facts)
    except Exception as exc:  # noqa: BLE001 - a measurement failure is evidence
        errors.append(f"changed-region measurement failed: {type(exc).__name__}: {exc}")
        return

    if record.candidate_step is not None and record.candidate_step.is_file():
        try:
            callout, zoom = _compare(
                "candidate",
                task=task,
                snapshot=snapshot,
                source_step=record.source_step,
                other_step=record.candidate_step,
                source_facts=source_facts,
                voxel_mm=voxel_mm,
                voxel_basis=voxel_basis,
                base_camera=candidate_camera,
                base_record=candidate_camera_record,
                fallback_cameras=ranked_cameras,
                work_dir=work_dir / "zoom_candidate",
            )
        except Exception as exc:  # noqa: BLE001 - a zoom failure is card evidence
            errors.append(f"candidate callout failed: {type(exc).__name__}: {exc}")
        else:
            visuals.candidate_callout = callout
            visuals.candidate_zoom = zoom
            if zoom.produced and zoom.source_path and zoom.other_path:
                visuals.zoom_source = _publish(
                    zoom.source_path, asset_dir / "zoom_source.png", board_dir
                )
                visuals.zoom_candidate = _publish(
                    zoom.other_path, asset_dir / "zoom_candidate.png", board_dir
                )

    if reference_step is not None and reference_step.is_file():
        try:
            callout, zoom = _compare(
                "reference",
                task=task,
                snapshot=snapshot,
                source_step=record.source_step,
                other_step=reference_step,
                source_facts=source_facts,
                voxel_mm=voxel_mm,
                voxel_basis=voxel_basis,
                base_camera=candidate_camera,
                base_record=reference_camera_record,
                fallback_cameras=None,
                work_dir=work_dir / "zoom_reference",
            )
        except Exception as exc:  # noqa: BLE001 - a zoom failure is card evidence
            errors.append(f"reference callout failed: {type(exc).__name__}: {exc}")
        else:
            visuals.reference_callout = callout
            visuals.reference_zoom = zoom
            if zoom.produced and zoom.source_path and zoom.other_path:
                visuals.reference_zoom_source = _publish(
                    zoom.source_path, asset_dir / "reference_zoom_source.png", board_dir
                )
                visuals.reference_zoom_image = _publish(
                    zoom.other_path, asset_dir / "reference_zoom.png", board_dir
                )


def _compare(
    kind: cr.ComparisonKind,
    *,
    task: Any,
    snapshot: Any,
    source_step: Path,
    other_step: Path,
    source_facts: cr.ShapeFacts,
    voxel_mm: float,
    voxel_basis: str,
    base_camera: Any,
    base_record: Any | None,
    fallback_cameras: Sequence[Any] | None,
    work_dir: Path,
) -> tuple[cr.ChangeCallout, cr.ZoomPair]:
    """Numeric callout plus zoomed pair for one source/other comparison."""

    other_facts = cr.shape_facts(other_step)
    region = cr.region_diff(source_step, other_step, voxel_mm=voxel_mm)
    callout = cr.build_callout(
        kind,
        source_facts,
        other_facts,
        region,
        voxel_mm=voxel_mm,
        voxel_basis=voxel_basis,
    )
    box = cr.padded_box(region, source_facts, voxel_mm=voxel_mm)
    if box is None:
        return callout, cr.ZoomPair(
            kind=kind,
            produced=False,
            reason=(
                "no changed region was found, so there is nothing to frame; the "
                "whole-part pair above is the whole visual evidence"
            ),
        )
    cameras, records = _zoom_cameras(
        task, snapshot, base_camera, base_record, region, fallback_cameras
    )
    zoom = cr.render_zoom_pair(
        kind,
        task,
        snapshot,
        other_step,
        cameras,
        box,
        work_dir,
        known_camera_records=records,
    )
    return callout, zoom


def _zoom_cameras(
    task: Any,
    snapshot: Any,
    base_camera: Any,
    base_record: Any | None,
    region: cr.RegionDiff,
    fallback_cameras: Sequence[Any] | None,
) -> tuple[tuple[Any, ...], tuple[Any | None, ...]]:
    """The zoom camera family: the card's camera first, one alternative after.

    Both come from the harness camera families through :func:`rank_cameras`;
    the zoom never invents a direction of its own.  ``base_record`` lets the
    renderer skip a probe render for the first camera because the board already
    rendered that exact camera at the same size.
    """

    cameras: list[Any] = [base_camera]
    records: list[Any | None] = [base_record]
    ranked = fallback_cameras
    if ranked is None:
        try:
            ranked, _, _, _ = rank_cameras(
                task, snapshot, (), _region_change_summary(region)
            )
        except Exception:  # noqa: BLE001 - fall back to the card's own camera
            ranked = ()
    for camera in ranked or ():
        if camera.name != base_camera.name:
            cameras.append(camera)
            records.append(None)
            break
    return tuple(cameras), tuple(records)


def _region_change_summary(region: cr.RegionDiff) -> ChangeSummary:
    """Adapt a changed region to the camera ranker's ``ChangeSummary`` input."""

    return ChangeSummary(
        changed=region.changed,
        threshold_mm=region.detection_threshold_mm or region.metric_threshold_mm,
        source_points=region.region_sample_points,
        candidate_points=region.region_sample_points,
        removed_points=region.changed_points,
        added_points=region.changed_points,
        bbox_min_mm=region.bbox_min_mm,
        bbox_max_mm=region.bbox_max_mm,
        centroid_mm=region.centroid_mm,
    )


def rank_cameras(
    task: Any,
    snapshot: Any,
    executed_target_handles: Sequence[str],
    change: ChangeSummary | None,
) -> tuple[tuple[Any, ...], CameraProvenance, str, tuple[str, ...]]:
    """Order the harness camera family for this case; never pick a view by keyword."""

    from src.harnesses.neuralcad.focused_views import target_camera_set  # noqa: PLC0415
    from src.harnesses.neuralcad.grounded_views import (  # noqa: PLC0415
        canonical_camera_set,
    )

    if executed_target_handles:
        group = _target_group(snapshot, tuple(executed_target_handles), "executed")
        if group is not None:
            return (
                _ordered_cameras(target_camera_set(task, (group,)), change),
                "known_target",
                (
                    "focused_views.target_camera_set over the winning route's "
                    f"{len(executed_target_handles)} executed target handle(s)"
                ),
                tuple(executed_target_handles),
            )

    if change is not None and change.changed:
        handles = _changed_region_handles(snapshot, change)
        group = _target_group(snapshot, handles, "changed region") if handles else None
        if group is not None:
            return (
                _ordered_cameras(target_camera_set(task, (group,)), change),
                "geometry_diff",
                (
                    "focused_views.target_camera_set over the "
                    f"{len(handles)} source feature(s) covering the changed region "
                    "found by the source/candidate nearest-neighbour diff"
                ),
                handles,
            )

    provenance: CameraProvenance = "no_change" if change is not None else "unavailable"
    policy = (
        "canonical toprightiso: source and candidate geometry are indistinguishable"
        if provenance == "no_change"
        else "canonical toprightiso: no candidate geometry to diff"
    )
    return canonical_camera_set()[:1], provenance, policy, ()


def _best_visible_pair(
    task: Any,
    snapshot: Any,
    candidate_step: Path,
    cameras: Sequence[Any],
    work_dir: Path,
    *,
    expect_change: bool,
) -> tuple[Any, Any, float, tuple[str, ...]]:
    """Render down the ranked cameras until the measured edit is actually visible.

    Every camera comes from the harness camera family chosen above; this only
    decides which of them the reviewer is shown, using the rendered pixels
    rather than the request wording.
    """

    from src.harnesses.neuralcad.grounded_views import (  # noqa: PLC0415
        build_matched_view_pair,
    )

    attempts = (
        list(cameras[:MAX_CAMERA_ATTEMPTS]) if expect_change else list(cameras[:1])
    )
    tried: list[str] = []
    best: tuple[Any, Any, float] | None = None
    for index, camera in enumerate(attempts):
        pair = build_matched_view_pair(
            task,
            snapshot,
            candidate_step,
            camera,
            work_dir / f"pair_{index:02d}",
            width=RENDER_SIZE_PX,
            height=RENDER_SIZE_PX,
        )
        difference = _pixel_difference(
            Path(pair.source_path), Path(pair.candidate_path)
        )
        tried.append(camera.name)
        if best is None or difference > best[2]:
            best = (camera, pair, difference)
        if difference >= VISIBLE_CHANGE_PIXEL_FRACTION:
            break
    if best is None:
        raise RuntimeError("No camera was available for the matched pair")
    return best[0], best[1], best[2], tuple(tried)


def _pixel_difference(left: Path, right: Path) -> float:
    """Fraction of pixels that differ between two same-size renders."""

    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    with Image.open(left) as first, Image.open(right) as second:
        one = np.asarray(first.convert("RGB"), dtype=np.int16)
        two = np.asarray(second.convert("RGB"), dtype=np.int16)
    if one.shape != two.shape:
        return 1.0
    differing = np.any(np.abs(one - two) > 8, axis=-1)
    return float(differing.mean())


def _target_group(snapshot: Any, handles: tuple[str, ...], why: str) -> Any | None:
    from src.harnesses.neuralcad.models import (  # noqa: PLC0415
        CandidateTargetGroup,
        Operation,
    )

    known = {feature.handle for feature in snapshot.features}
    selected = tuple(handle for handle in handles if handle in known)
    if not selected:
        return None
    kinds = {handle.partition(":")[0] for handle in selected}
    if len(kinds) != 1:
        return None
    kind = next(iter(kinds))
    if kind not in {"solid", "face", "edge"}:
        return None
    try:
        return CandidateTargetGroup(
            group_id="TG01",
            source_sha256=snapshot.source_sha256,
            member_kind=kind,
            member_handles=selected,
            marker_handles=selected[:MAX_DIFF_HANDLES],
            compatible_operations=(Operation.PYTHON_FALLBACK,),
            semantic_summary=f"Review camera seed derived from the {why}.",
        )
    except Exception:  # noqa: BLE001 - an unusable group falls back to canonical
        return None


def _ordered_cameras(
    cameras: Sequence[Any], change: ChangeSummary | None
) -> tuple[Any, ...]:
    """Order harness cameras by how much of the changed region each can expose.

    The directions always come from the harness camera families; this only
    orders them.  Without a changed region the repository's own matched-review
    preference (oblique first, then sequence order) applies.
    """

    ordered = sorted(cameras, key=lambda camera: camera.sequence_index)
    if change is None or not change.changed or change.centroid_mm is None:
        return tuple(
            sorted(
                ordered,
                key=lambda camera: (
                    0 if "oblique" in camera.name else 1,
                    camera.sequence_index,
                ),
            )
        )
    extent = bbox_extent(change)
    centroid = change.centroid_mm

    def score(camera: Any) -> tuple[float, float, int]:
        direction = _unit(camera.eye_offset_direction_xyz)
        along = sum((extent[axis] * direction[axis]) ** 2 for axis in range(3))
        total = sum(value * value for value in extent)
        perpendicular = max(total - along, 0.0)
        depth = sum(centroid[axis] * direction[axis] for axis in range(3))
        return (round(perpendicular, 4), round(depth, 4), -camera.sequence_index)

    return tuple(sorted(ordered, key=score, reverse=True))


def geometry_change(source_step: Path, candidate_step: Path) -> ChangeSummary:
    """Diff tessellated source and candidate geometry without opening any target."""

    import numpy as np  # noqa: PLC0415
    from scipy.spatial import KDTree  # noqa: PLC0415

    source_points = _tessellated_points(source_step)
    candidate_points = _tessellated_points(candidate_step)
    if source_points.size == 0 or candidate_points.size == 0:
        raise ValueError("Tessellation produced no points")

    span = source_points.max(axis=0) - source_points.min(axis=0)
    diagonal = float(np.linalg.norm(span))
    threshold = max(DIFF_RELATIVE_THRESHOLD * diagonal, 1e-6)

    source_tree = KDTree(source_points)
    candidate_tree = KDTree(candidate_points)
    source_distance, _ = candidate_tree.query(source_points)
    candidate_distance, _ = source_tree.query(candidate_points)
    removed = source_points[source_distance > threshold]
    added = candidate_points[candidate_distance > threshold]
    changed = np.vstack([removed, added]) if len(removed) or len(added) else None

    if changed is None or len(changed) == 0:
        return ChangeSummary(
            changed=False,
            threshold_mm=threshold,
            source_points=int(len(source_points)),
            candidate_points=int(len(candidate_points)),
            removed_points=0,
            added_points=0,
            bbox_min_mm=None,
            bbox_max_mm=None,
            centroid_mm=None,
        )
    return ChangeSummary(
        changed=True,
        threshold_mm=threshold,
        source_points=int(len(source_points)),
        candidate_points=int(len(candidate_points)),
        removed_points=int(len(removed)),
        added_points=int(len(added)),
        bbox_min_mm=_vector(changed.min(axis=0)),
        bbox_max_mm=_vector(changed.max(axis=0)),
        centroid_mm=_vector(changed.mean(axis=0)),
    )


def _tessellated_points(step_path: Path) -> Any:
    """Tessellated vertices, shared with the changed-region measurement."""

    return cr.tessellation(step_path, DIFF_TESSELLATION_TOLERANCE_MM)[0]


def _changed_region_handles(snapshot: Any, change: ChangeSummary) -> tuple[str, ...]:
    """Rank source features by how much of the changed region their box covers."""

    if change.bbox_min_mm is None or change.bbox_max_mm is None:
        return ()
    low = change.bbox_min_mm
    high = change.bbox_max_mm
    scored: list[tuple[float, int, str]] = []
    for order, feature in enumerate(snapshot.features):
        size = getattr(feature, "bbox_size_xyz_mm", None)
        center = getattr(feature, "center_xyz_mm", None)
        if size is None or center is None:
            continue
        overlap = 1.0
        for axis in range(3):
            half = float(size[axis]) / 2.0
            feature_low = float(center[axis]) - half
            feature_high = float(center[axis]) + half
            span = min(feature_high, high[axis]) - max(feature_low, low[axis])
            if span <= 0.0:
                overlap = 0.0
                break
            overlap *= span
        if overlap > 0.0:
            scored.append((overlap, -order, feature.handle))
    if not scored:
        return ()
    scored.sort(reverse=True)
    best = scored[0][0]
    kind = scored[0][2].partition(":")[0]
    selected = [
        handle
        for overlap, _, handle in scored
        if handle.partition(":")[0] == kind and overlap >= 0.2 * best
    ]
    return tuple(selected[:MAX_DIFF_HANDLES])


def _context_image(
    record: CaseRecord, asset_dir: Path, board_dir: Path
) -> tuple[str | None, str]:
    """Reuse the run's cached marker-free canonical isometric render if valid."""

    cache_dir = record.observation_cache_dir
    if cache_dir is None:
        return None, "unavailable"
    packet = _read_optional(cache_dir / "canonical_views.json")
    if packet.get("marker_mode") != "none":
        return None, "unavailable"
    for view in packet.get("views") or ():
        if not isinstance(view, dict):
            continue
        spec = ((view.get("camera") or {}).get("spec")) or {}
        if spec.get("name") != "toprightiso":
            continue
        plain = Path(str(view.get("plain_path") or ""))
        if not plain.is_file():
            plain = cache_dir / "canonical" / "00_toprightiso.png"
        if not plain.is_file():
            return None, "unavailable"
        if _sha256(plain) != view.get("plain_sha256"):
            return None, "unavailable"
        return (
            _publish(plain, asset_dir / "context.png", board_dir),
            "canonical toprightiso from the run's cached observation, marker_mode=none",
        )
    return None, "unavailable"


def _reference_steps(records: Sequence[CaseRecord]) -> dict[str, Path]:
    """Open ground truth only when the caller asked for a post-hoc reference."""

    from experiments.public48.cases import load_cases  # noqa: PLC0415

    wanted = {record.request_id for record in records}
    output: dict[str, Path] = {}
    for case in load_cases():
        if case.request_id in wanted and case.gt_step is not None:
            output[case.request_id] = case.gt_step
    return output


# --------------------------------------------------------------------------- #
# Summary payload
# --------------------------------------------------------------------------- #


def _totals(
    records: Sequence[CaseRecord],
    visuals: Sequence[CardVisuals],
    run_summary: dict[str, Any],
) -> dict[str, Any]:
    routes: dict[str, int] = {}
    verdicts: dict[str, int] = {}
    provenance: dict[str, int] = {}
    tokens = {"input_tokens": 0, "output_tokens": 0, "count": 0}
    for record in records:
        routes[record.winning_route or "none"] = (
            routes.get(record.winning_route or "none", 0) + 1
        )
        verdicts[record.verdict] = verdicts.get(record.verdict, 0) + 1
        for key in tokens:
            tokens[key] += integer_value(record.model_calls.get(key))
    for rendered in visuals:
        provenance[rendered.camera_provenance] = (
            provenance.get(rendered.camera_provenance, 0) + 1
        )
    summary_tokens = run_summary.get("model_calls")
    if isinstance(summary_tokens, dict):
        tokens = {
            key: integer_value(summary_tokens.get(key, tokens.get(key)))
            for key in ("input_tokens", "output_tokens", "count")
        }
    return {
        "cards": len(records),
        "condition": run_summary.get("condition"),
        "winning_route_counts": routes,
        "visual_verdict_counts": verdicts,
        "camera_provenance_counts": provenance,
        "model_cost_usd": _model_cost(run_summary),
        "model_tokens": tokens,
        "cameras_matched": sum(
            1 for rendered in visuals if rendered.cameras_match is True
        ),
        "cameras_mismatched": sum(
            1 for rendered in visuals if rendered.cameras_match is False
        ),
        "zoom_pairs": sum(1 for zoom in _zooms(visuals) if zoom.produced),
        "zoom_unavailable": sum(1 for zoom in _zooms(visuals) if not zoom.produced),
        "sub_voxel_changes": sum(
            1 for callout in _callouts(visuals) if callout.below_metric_resolution
        ),
        "metric_blind_changes": sum(
            1 for callout in _callouts(visuals) if callout.metric_blind
        ),
        "callouts": len(list(_callouts(visuals))),
    }


def _zooms(visuals: Sequence[CardVisuals]) -> list[cr.ZoomPair]:
    return [
        zoom
        for rendered in visuals
        for zoom in (rendered.candidate_zoom, rendered.reference_zoom)
        if zoom is not None
    ]


def _callouts(visuals: Sequence[CardVisuals]) -> list[cr.ChangeCallout]:
    return [
        callout
        for rendered in visuals
        for callout in (rendered.candidate_callout, rendered.reference_callout)
        if callout is not None
    ]


def _model_cost(run_summary: dict[str, Any]) -> float | None:
    for key in ("model_cost_usd", "total_cost_usd", "cost_usd", "cost"):
        value = run_summary.get(key)
        number = _float_or_none(value)
        if number is not None:
            return number
    calls = run_summary.get("model_calls")
    if isinstance(calls, dict):
        for key in ("cost_usd", "cost", "cost_estimate"):
            number = _float_or_none(calls.get(key))
            if number is not None:
                return number
    return None


def _card_record(record: CaseRecord, visuals: CardVisuals) -> dict[str, Any]:
    images = {
        "context": visuals.context_image,
        "pair_source": visuals.pair_source,
        "pair_candidate": visuals.pair_candidate,
        "zoom_source": visuals.zoom_source,
        "zoom_candidate": visuals.zoom_candidate,
        "reference_source": visuals.reference_source,
        "reference": visuals.reference_image,
        "reference_zoom_source": visuals.reference_zoom_source,
        "reference_zoom": visuals.reference_zoom_image,
    }
    change = visuals.change
    return {
        "index": record.index,
        "request_id": record.request_id,
        "title": record.title,
        "instruction": record.instruction,
        "batch": record.batch,
        "difficulty": record.difficulty,
        "status": record.status,
        "winning_route": record.winning_route,
        "disposition": record.disposition,
        "deciding_rule": record.selection_rule or record.deciding_rule,
        "visual_verdict": record.verdict,
        "visual_evidence": record.evidence,
        "source_similarity": record.source_similarity,
        "camera": {
            "name": visuals.camera_name,
            "provenance": visuals.camera_provenance,
            "policy": visuals.camera_policy,
            "matched": visuals.cameras_match,
            "orientation_sha256": visuals.orientation_sha256,
            "projection_sha256": visuals.projection_sha256,
            "seed_handles": list(visuals.diff_handles),
        },
        "geometry_change": (
            None
            if change is None
            else {
                "changed": change.changed,
                "threshold_mm": change.threshold_mm,
                "source_points": change.source_points,
                "candidate_points": change.candidate_points,
                "added_points": change.added_points,
                "removed_points": change.removed_points,
                "bbox_min_mm": list(change.bbox_min_mm) if change.bbox_min_mm else None,
                "bbox_max_mm": list(change.bbox_max_mm) if change.bbox_max_mm else None,
                "centroid_mm": list(change.centroid_mm) if change.centroid_mm else None,
            }
        ),
        "changed_region": {
            "candidate": _comparison_record(
                visuals.candidate_callout,
                visuals.candidate_zoom,
                visuals.zoom_source,
                visuals.zoom_candidate,
            ),
            "reference": _comparison_record(
                visuals.reference_callout,
                visuals.reference_zoom,
                visuals.reference_zoom_source,
                visuals.reference_zoom_image,
            ),
        },
        "pixel_difference": visuals.pixel_difference,
        "change_visible": visuals.change_visible,
        "cameras_tried": list(visuals.cameras_tried),
        "images": {key: value for key, value in images.items() if value},
        "markers_drawn": {
            key: visuals.markers_drawn for key, value in images.items() if value
        },
        "route_trials": [
            {
                "route": trial.route,
                "status": trial.status,
                "disposition": trial.disposition,
                "verdict": trial.verdict,
                "rank": trial.rank,
                "drop_reason": trial.drop_reason,
                "source_similarity": trial.source_similarity,
                "failure_stage": trial.failure_stage,
                "error": trial.error,
            }
            for trial in record.trials
        ],
        "render_errors": list(visuals.errors),
        "notes": list(record.notes),
    }


def _comparison_record(
    callout: cr.ChangeCallout | None,
    zoom: cr.ZoomPair | None,
    source_image: str | None,
    other_image: str | None,
) -> dict[str, Any] | None:
    """One comparison's callout numbers and zoom provenance, or ``None``."""

    if callout is None and zoom is None:
        return None
    region = callout.region if callout is not None else None
    return {
        "callout": None
        if callout is None
        else {
            "kind": callout.kind,
            "source_volume_mm3": callout.source.volume_mm3,
            "other_volume_mm3": callout.other.volume_mm3,
            "volume_delta_mm3": callout.volume_delta_mm3,
            "volume_delta_percent": callout.volume_delta_percent,
            "source_solids": callout.source.solid_count,
            "other_solids": callout.other.solid_count,
            "solid_delta": callout.solid_delta,
            "source_faces": callout.source.face_count,
            "other_faces": callout.other.face_count,
            "face_delta": callout.face_delta,
            "source_diagonal_mm": callout.source.diagonal_mm,
            "voxel_mm": callout.voxel_mm,
            "voxel_volume_mm3": callout.voxel_volume_mm3,
            "voxel_basis": callout.voxel_basis,
            "volume_sub_voxel": callout.volume_sub_voxel,
            "thickness_sub_voxel": callout.thickness_sub_voxel,
            "metric_blind": callout.metric_blind,
            "below_metric_resolution": callout.below_metric_resolution,
            "region_fraction_of_diagonal": callout.region_fraction_of_diagonal,
            "headline": callout.headline,
            "detail": callout.detail,
        },
        "region": None
        if region is None
        else {
            "changed": region.changed,
            "metric_threshold_mm": region.metric_threshold_mm,
            "metric_changed_points": region.metric_changed_points,
            "metric_sample_points": region.metric_sample_points,
            "detection_threshold_mm": region.detection_threshold_mm,
            "ladder_steps": region.ladder_steps,
            "ladder_floor_mm": region.ladder_floor_mm,
            "region_sample_points": region.region_sample_points,
            "changed_points": region.changed_points,
            "clusters_kept": region.clusters_kept,
            "clusters_dropped": region.clusters_dropped,
            "bbox_min_mm": list(region.bbox_min_mm) if region.bbox_min_mm else None,
            "bbox_max_mm": list(region.bbox_max_mm) if region.bbox_max_mm else None,
            "centroid_mm": list(region.centroid_mm) if region.centroid_mm else None,
            "extent_mm": list(region.extent_mm) if region.extent_mm else None,
            "diagonal_mm": region.diagonal_mm,
            "note": region.note,
        },
        "zoom": None
        if zoom is None
        else {
            "produced": zoom.produced,
            "reason": zoom.reason,
            "images": {
                key: value
                for key, value in (
                    ("source", source_image),
                    ("other", other_image),
                )
                if value
            },
            "camera": {
                "name": zoom.camera_name,
                "matched": zoom.matched,
                "orientation_sha256": zoom.source_orientation_sha256,
                "projection_sha256": zoom.source_projection_sha256,
                "source_orientation_sha256": zoom.source_orientation_sha256,
                "other_orientation_sha256": zoom.other_orientation_sha256,
                "source_projection_sha256": zoom.source_projection_sha256,
                "other_projection_sha256": zoom.other_projection_sha256,
                "cameras_tried": list(zoom.cameras_tried),
            },
            "render_px": zoom.render_px,
            "crop_px": list(zoom.crop_px) if zoom.crop_px else None,
            "magnification": zoom.magnification,
            "pixel_difference": zoom.pixel_difference,
            "box_min_mm": list(zoom.box_min_mm) if zoom.box_min_mm else None,
            "box_max_mm": list(zoom.box_max_mm) if zoom.box_max_mm else None,
        },
    }


def _asset_records(out_dir: Path) -> list[dict[str, Any]]:
    assets_root = out_dir / "assets"
    output: list[dict[str, Any]] = []
    for path in sorted(assets_root.rglob("*")):
        if path.is_file():
            output.append(
                {
                    "path": path.relative_to(out_dir).as_posix(),
                    "sha256": _sha256(path),
                    "bytes": path.stat().st_size,
                }
            )
    return output


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _publish(source: Path, destination: Path, board_dir: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    return destination.relative_to(board_dir).as_posix()


def _slug(record: CaseRecord) -> str:
    safe = "".join(
        character if character.isalnum() else "-" for character in record.request_id
    )[:48]
    return f"{record.index:02d}-{safe}"


def _latest_run_dir(case_dir: Path) -> Path | None:
    runs = sorted(path for path in case_dir.glob("run_*") if path.is_dir())
    return runs[-1] if runs else None


def _observation_cache(
    case_dir: Path,
) -> tuple[Path | None, Path | None, dict[str, Any]]:
    # Request decomposition moves the cache: a single-step case writes
    # ``<case>/_observation_cache``, but a decomposed one writes
    # ``<case>/run_01/request_steps/_observation_cache`` and puts *two* snapshots
    # there -- the request's own source, and each later step's input, which is
    # the previous step's candidate. Globbing only the case root made every
    # decomposed case render as "No cached observation snapshot", and taking the
    # last match would show a mid-edit intermediate as the "source" image.
    candidates = sorted(case_dir.glob("**/_observation_cache/*/*/snapshot.json"))
    if not candidates:
        return None, None, {}
    resolved_case = case_dir.resolve()

    def _is_original_source(path: Path) -> bool:
        source = _read_optional(path).get("source_path")
        if not isinstance(source, str) or not source:
            return False
        try:
            return resolved_case not in Path(source).resolve().parents
        except OSError:  # pragma: no cover - unresolvable path
            return False

    snapshot_path = next(
        (path for path in candidates if _is_original_source(path)),
        candidates[-1],
    )
    return snapshot_path.parent, snapshot_path, _read_optional(snapshot_path)


def _request_id_from_dir(case_dir: Path, ledger: dict[str, dict[str, Any]]) -> str:
    name = case_dir.name
    for request_id in ledger:
        safe = "".join(
            character if character.isalnum() else "-" for character in request_id
        )
        if name.endswith(safe):
            return request_id
    return name


def _load_ledger() -> dict[str, dict[str, Any]]:
    value = _read_optional(LEDGER)
    records = value.get("records")
    if not isinstance(records, list):
        return {}
    return {
        str(record["request_id"]): record
        for record in records
        if isinstance(record, dict) and isinstance(record.get("request_id"), str)
    }


def _existing_path(value: Any) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_file() else None


def _unit(vector: Sequence[float]) -> tuple[float, float, float]:
    length = sum(float(value) ** 2 for value in vector) ** 0.5
    if length < 1e-12:
        return (0.0, 0.0, 1.0)
    return (
        float(vector[0]) / length,
        float(vector[1]) / length,
        float(vector[2]) / length,
    )


def _vector(values: Any) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _matrix_sha256(matrix: Sequence[Sequence[float]]) -> str:
    payload = json.dumps(
        [[float(value) for value in row] for row in matrix], sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ratio_text(
    source: dict[str, Any], numerator: str, denominator: str, *fallbacks: str
) -> str:
    top = source.get(numerator)
    bottom = source.get(denominator)
    if top is None and fallbacks:
        top = source.get(fallbacks[0])
    if bottom is None and len(fallbacks) > 1:
        bottom = source.get(fallbacks[1])
    return f"{integer_value(top)}/{integer_value(bottom)}"


def _read_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _bool_or_none(value: Any) -> bool | None:
    return bool(value) if isinstance(value, bool) else None


def _integer_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


if __name__ == "__main__":
    main()
