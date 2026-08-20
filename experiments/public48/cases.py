"""Canonical source, request, and reference metadata for Public-48."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import pandas as pd

from src.utils.db import DatabaseManager
from src.utils.process_config import load_config

Batch = Literal["A", "B", "C", "D"]

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments/bottleneck_study/batches"
DATA = ROOT / "data/edit_192_external"
LEDGER = ROOT / "experiments/public48_strategy/status_ledger.json"
CONFIG = ROOT / "src/config/edit_192_external.json"


@dataclass(frozen=True, slots=True)
class Case:
    """One canonically ordered Public-48 edit request."""

    request_id: str
    batch: Batch
    difficulty: str
    index: int
    instruction: str
    source_step: Path
    source_stl_rel: str
    gt_step: Path | None
    gt_stl_rel: str | None
    title: str


def load_cases() -> list[Case]:
    """Load and cross-check the canonical 48 edit requests."""

    ledger_by_request = _load_ledger()
    database = DatabaseManager(load_config(str(CONFIG)))
    cases: list[Case] = []
    try:
        for batch_value in ("A", "B", "C", "D"):
            batch = batch_value
            cases.extend(_load_batch(batch, ledger_by_request, database))
    finally:
        database.close_connection()

    cases.sort(key=lambda case: case.index)
    if len(cases) != 48:
        raise ValueError(
            f"Public-48 must contain exactly 48 requests, got {len(cases)}"
        )
    request_ids = {case.request_id for case in cases}
    if len(request_ids) != 48 or request_ids != set(ledger_by_request):
        raise ValueError("Public-48 request IDs do not match the status ledger")
    if [case.index for case in cases] != list(range(1, 49)):
        raise ValueError("Public-48 ledger indices must be exactly 1..48")
    return cases


def _load_batch(
    batch: Batch,
    ledger_by_request: dict[str, dict[str, Any]],
    database: DatabaseManager,
) -> list[Case]:
    csv_rows = pd.read_csv(STUDY / f"batch_{batch}.csv")
    frames = pd.read_parquet(STUDY / f"batch_{batch}.parquet")
    frame_by_request = {str(row["request"]): row for _, row in frames.iterrows()}
    output: list[Case] = []
    for _, row in csv_rows.iterrows():
        request_id = str(row["request_id"])
        frame = frame_by_request.get(request_id)
        if frame is None:
            raise LookupError(f"Batch {batch} parquet is missing {request_id}")
        source_rel = next(
            (
                value
                for value in _flatten(frame["brep_start_path"])
                if value.endswith(".step")
            ),
            None,
        )
        if source_rel is None:
            raise LookupError(f"No source STEP in batch parquet for {request_id}")
        source_step = (DATA / source_rel).resolve()
        if not source_step.is_file():
            raise FileNotFoundError(source_step)

        request = database.requests.find_one({"_id": request_id})
        if not request:
            raise LookupError(f"Database is missing request {request_id}")
        difficulty = str(row["difficulty"])
        instruction = str(row["text"])
        _cross_check_request(
            request_id=request_id,
            batch=batch,
            difficulty=difficulty,
            instruction=instruction,
            source_rel=source_rel,
            request=request,
            database=database,
        )

        source_brep = database.breps.find_one({"_id": request.get("brep_start")})
        source_stl_rel = _brep_path(source_brep, "stl")
        if source_stl_rel is None:
            raise LookupError(f"Database source BREP has no STL for {request_id}")
        if not (DATA / source_stl_rel).is_file():
            raise FileNotFoundError(DATA / source_stl_rel)

        gt_step, gt_stl_rel = _ground_truth_paths(request, database)
        ledger = ledger_by_request.get(request_id)
        if ledger is None:
            raise LookupError(f"Status ledger is missing {request_id}")
        if str(ledger.get("batch")) != batch:
            raise ValueError(f"Status ledger batch mismatch for {request_id}")
        output.append(
            Case(
                request_id=request_id,
                batch=batch,
                difficulty=difficulty,
                index=int(ledger["index"]),
                instruction=instruction,
                source_step=source_step,
                source_stl_rel=source_stl_rel,
                gt_step=gt_step,
                gt_stl_rel=gt_stl_rel,
                title=str(ledger["title"]),
            )
        )
    if len(output) != 12:
        raise ValueError(f"Batch {batch} must contain exactly 12 requests")
    return output


def _cross_check_request(
    *,
    request_id: str,
    batch: Batch,
    difficulty: str,
    instruction: str,
    source_rel: str,
    request: dict[str, Any],
    database: DatabaseManager,
) -> None:
    if request.get("request_type") != "edit":
        raise ValueError(f"Database request {request_id} is not an edit")
    if str(request.get("difficulty")) != difficulty:
        raise ValueError(f"Batch {batch} difficulty mismatch for {request_id}")
    if str(request.get("text")) != instruction:
        raise ValueError(f"Batch {batch} instruction mismatch for {request_id}")
    source_brep = database.breps.find_one({"_id": request.get("brep_start")})
    database_source_rel = _brep_path(source_brep, "step")
    if database_source_rel != source_rel:
        raise ValueError(f"Batch {batch} source STEP mismatch for {request_id}")


def _ground_truth_paths(
    request: dict[str, Any], database: DatabaseManager
) -> tuple[Path | None, str | None]:
    edit = database.edits.find_one(
        {"request": request["_id"], "user": request.get("user")}
    )
    if not edit:
        return None, None
    brep = database.breps.find_one({"_id": edit.get("brep_end")})
    step_rel = _brep_path(brep, "step")
    stl_rel = _brep_path(brep, "stl")
    step_path = (DATA / step_rel).resolve() if step_rel is not None else None
    if step_path is not None and not step_path.is_file():
        raise FileNotFoundError(step_path)
    if stl_rel is not None and not (DATA / stl_rel).is_file():
        raise FileNotFoundError(DATA / stl_rel)
    return step_path, stl_rel


def _brep_path(brep: dict[str, Any] | None, key: str) -> str | None:
    if not brep:
        return None
    raw = brep.get(key)
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list) and raw:
        return str(raw[0])
    return None


def _flatten(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif hasattr(value, "tolist"):
        yield from _flatten(value.tolist())
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _flatten(item)


def _load_ledger() -> dict[str, dict[str, Any]]:
    value = json.loads(LEDGER.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("records"), list):
        raise TypeError(f"Expected a records object in {LEDGER}")
    records = value["records"]
    output = {
        str(record["request_id"]): record
        for record in records
        if isinstance(record, dict)
    }
    if len(records) != 48 or len(output) != 48:
        raise ValueError("Status ledger must contain 48 unique request records")
    return output
