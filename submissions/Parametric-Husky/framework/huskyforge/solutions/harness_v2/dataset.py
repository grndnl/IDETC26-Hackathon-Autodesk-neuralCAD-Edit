from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from mongita import MongitaClientDisk

from .candidate_store import atomic_json_write
from .contracts import TaskRecord
from .hashing import sha256_file, sha256_json, sha256_text
from .observer import load_shape


SMOKE_REQUEST_IDS = (
    "ZK22J6VYRKQ2RTFD_1758875163.609787",
    "4E22SJE7QVTSP2E3_1758737060.465216",
    "ZK22J6VYRKQ2RTFD_1758873912.731081",
    "3YH2WFSRM22W7DKT_1769773335.525203",
    "ZK22J6VYRKQ2RTFD_1758874422.1403751",
    "B7A2N74ZJBF9MZHU_1770167800.9857888",
)


def _flatten_paths(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if hasattr(value, "tolist"):
        return _flatten_paths(value.tolist())
    if isinstance(value, (list, tuple)):
        flattened: list[str] = []
        for item in value:
            flattened.extend(_flatten_paths(item))
        return flattened
    return []


def _step_path(row: pd.Series, dataset_root: Path) -> Path:
    choices = [path for path in _flatten_paths(row["brep_start_path"]) if Path(path).suffix.lower() in {".step", ".stp"}]
    if len(choices) != 1:
        raise ValueError(f"Expected exactly one STEP source, found {len(choices)}")
    resolved = (dataset_root / choices[0]).resolve(strict=True)
    if dataset_root.resolve() not in resolved.parents:
        raise ValueError("Source STEP resolves outside the dataset root")
    return resolved


def _source_fingerprint(step_path: Path) -> dict[str, Any]:
    shape = load_shape(step_path)
    box = shape.BoundingBox()
    dimensions = sorted([float(box.xlen), float(box.ylen), float(box.zlen)])
    diagonal = max(sum(value * value for value in dimensions) ** 0.5, 1e-12)
    normalized_dimensions = [round(value / diagonal, 6) for value in dimensions]
    volume = sum(max(0.0, float(solid.Volume())) for solid in shape.Solids())
    normalized_volume = round(volume / (diagonal**3), 7)
    surface_histogram: dict[str, int] = {}
    for face in shape.Faces():
        key = str(face.geomType())
        surface_histogram[key] = surface_histogram.get(key, 0) + 1
    return {
        "solids": len(shape.Solids()),
        "shells": len(shape.Shells()),
        "faces": len(shape.Faces()),
        "edges": len(shape.Edges()),
        "normalized_dimensions": normalized_dimensions,
        "normalized_volume": normalized_volume,
        "surface_histogram": dict(sorted(surface_histogram.items())),
    }


def _fingerprints_match(left: dict[str, Any], right: dict[str, Any]) -> bool:
    exact_keys = ("solids", "shells", "faces", "edges", "surface_histogram")
    if any(left[key] != right[key] for key in exact_keys):
        return False
    if abs(left["normalized_volume"] - right["normalized_volume"]) > 1e-5:
        return False
    return all(
        abs(a - b) <= 1e-5
        for a, b in zip(left["normalized_dimensions"], right["normalized_dimensions"], strict=True)
    )


class _UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def build_grouped_split(
    *,
    parquet_path: str | Path,
    dataset_root: str | Path,
    mongita_path: str | Path,
    db_name: str,
    output_path: str | Path,
    salt: str = "neuralcad-edit-2026-dev-holdout-v1",
) -> dict[str, Any]:
    """Freeze an intact source-design Dev/Holdout split without target geometry."""

    parquet = pd.read_parquet(
        parquet_path,
        columns=["request", "file_name", "brep_start_path"],
    )
    if len(parquet) != 48 or parquet["request"].nunique() != 48:
        raise ValueError("Expected the 48 unique text-edit requests")
    dataset = Path(dataset_root).resolve()
    client = MongitaClientDisk(str(mongita_path))
    database = client[db_name]
    request_docs = {doc["_id"]: doc for doc in database.requests.find({"request_type": "edit"})}
    if set(parquet["request"]) != set(request_docs):
        raise ValueError("Parquet and request database IDs do not match")

    rows: dict[str, dict[str, Any]] = {}
    fingerprints: dict[str, dict[str, Any]] = {}
    for _, row in parquet.iterrows():
        request_id = str(row["request"])
        source = _step_path(row, dataset)
        fingerprints[request_id] = _source_fingerprint(source)
        rows[request_id] = {
            "request_id": request_id,
            "file_name": str(row["file_name"]),
            "difficulty": request_docs[request_id].get("difficulty"),
            "source_sha256": sha256_file(source),
            "source_relative_path": source.relative_to(dataset).as_posix(),
            "source_fingerprint": fingerprints[request_id],
        }

    union = _UnionFind(rows)
    request_ids = sorted(rows)
    for left, right in itertools.combinations(request_ids, 2):
        if rows[left]["file_name"] == rows[right]["file_name"] or _fingerprints_match(
            fingerprints[left], fingerprints[right]
        ):
            union.union(left, right)

    connected: dict[str, list[str]] = {}
    for request_id in request_ids:
        connected.setdefault(union.find(request_id), []).append(request_id)
    groups: dict[str, dict[str, Any]] = {}
    request_to_group: dict[str, str] = {}
    for members in connected.values():
        design_names = sorted({rows[member]["file_name"] for member in members})
        group_id = "design_" + sha256_text("\n".join(design_names))[:12]
        groups[group_id] = {
            "group_id": group_id,
            "request_ids": sorted(members),
            "source_design_names": design_names,
            "task_count": len(members),
            "difficulties": sorted(rows[member]["difficulty"] for member in members),
        }
        for member in members:
            request_to_group[member] = group_id

    smoke_groups = {request_to_group[request_id] for request_id in SMOKE_REQUEST_IDS}
    eligible_holdout = sorted(set(groups) - smoke_groups)
    candidates: list[tuple[tuple[Any, ...], set[str]]] = []
    for count in range(len(eligible_holdout) + 1):
        for subset_tuple in itertools.combinations(eligible_holdout, count):
            subset = set(subset_tuple)
            task_count = sum(groups[group]["task_count"] for group in subset)
            stable_tiebreak = sha256_text(salt + "\n" + "\n".join(sorted(subset)))
            score = (abs(task_count - 15), abs(len(subset) - 5), stable_tiebreak)
            candidates.append((score, subset))
    _, holdout_groups = min(candidates, key=lambda item: item[0])
    dev_groups = set(groups) - holdout_groups

    requests_manifest: list[dict[str, Any]] = []
    for request_id in request_ids:
        group_id = request_to_group[request_id]
        split = "holdout" if group_id in holdout_groups else "development"
        requests_manifest.append(
            {
                **rows[request_id],
                "source_design_group": group_id,
                "split": split,
                "smoke": request_id in SMOKE_REQUEST_IDS,
            }
        )

    manifest = {
        "schema_version": "grouped-split-1.0",
        "salt_sha256": sha256_text(salt),
        "grouping_rule": {
            "same_file_name": True,
            "near_duplicate": "exact counts+surface histogram and <=1e-5 normalized dimension/volume deltas",
            "source_only": True,
        },
        "counts": {
            "total_tasks": len(requests_manifest),
            "total_groups": len(groups),
            "development_tasks": sum(item["split"] == "development" for item in requests_manifest),
            "development_groups": len(dev_groups),
            "holdout_tasks": sum(item["split"] == "holdout" for item in requests_manifest),
            "holdout_groups": len(holdout_groups),
            "smoke_tasks": len(SMOKE_REQUEST_IDS),
        },
        "smoke_request_ids": list(SMOKE_REQUEST_IDS),
        "development_group_ids": sorted(dev_groups),
        "holdout_group_ids": sorted(holdout_groups),
        "groups": [groups[key] for key in sorted(groups)],
        "requests": requests_manifest,
    }
    manifest["manifest_content_sha256"] = sha256_json(manifest)
    atomic_json_write(output_path, manifest)
    return manifest


def load_split_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    observed = manifest.pop("manifest_content_sha256", None)
    expected = sha256_json(manifest)
    manifest["manifest_content_sha256"] = observed
    if observed != expected:
        raise ValueError("Split manifest hash mismatch")
    return manifest


def load_task(
    *,
    request_id: str,
    parquet_path: str | Path,
    dataset_root: str | Path,
    split_manifest_path: str | Path,
    allow_holdout: bool = False,
) -> TaskRecord:
    manifest = load_split_manifest(split_manifest_path)
    split_row = next((row for row in manifest["requests"] if row["request_id"] == request_id), None)
    if split_row is None:
        raise KeyError(f"Request is absent from split manifest: {request_id}")
    if split_row["split"] == "holdout" and not allow_holdout:
        raise PermissionError("Holdout task access is sealed until the preregistered E72 run")
    # Project only generator-safe source columns.  Target paths, views and
    # benchmark traces never enter controller memory during an online run.
    selected = pd.read_parquet(
        parquet_path,
        columns=["request", "request_text", "brep_start_path"],
        filters=[("request", "==", request_id)],
    )
    if len(selected) != 1:
        raise ValueError(f"Expected one parquet row for request {request_id}, found {len(selected)}")
    row = selected.iloc[0]
    source = _step_path(row, Path(dataset_root).resolve())
    source_hash = sha256_file(source)
    if source_hash != split_row["source_sha256"]:
        raise ValueError("Source STEP hash differs from the frozen split manifest")
    instruction = str(row.get("request_text") or "").strip()
    if not instruction:
        raise ValueError("Task has no text instruction")
    return TaskRecord(
        request_id=request_id,
        instruction=instruction,
        source_step=source,
        source_sha256=source_hash,
        source_design_group=split_row["source_design_group"],
        split=split_row["split"],
        difficulty=split_row.get("difficulty"),
        no_op_allowed=False,
    )


def smoke_manifest(split_manifest_path: str | Path) -> dict[str, Any]:
    split = load_split_manifest(split_manifest_path)
    rows = {item["request_id"]: item for item in split["requests"]}
    smoke_rows = [rows[request_id] for request_id in SMOKE_REQUEST_IDS]
    if any(row["split"] != "development" for row in smoke_rows):
        raise ValueError("Every Smoke-6 source-design group must be in development")
    return {
        "schema_version": "smoke-manifest-1.0",
        "request_ids": list(SMOKE_REQUEST_IDS),
        "source_design_groups": sorted({row["source_design_group"] for row in smoke_rows}),
        "split_manifest_sha256": split["manifest_content_sha256"],
    }
