#!/usr/bin/env python3
"""Export canonical campaign results into a stable hackathon deliverable layout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from src.cad_workbench.attempts import AttemptRecord
from src.cad_workbench.finalizer import STANDARD_VIEWS


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _object(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def _copy_stable(source: Path, destination: Path) -> dict[str, object]:
    source_hash = _sha256(source)
    if destination.exists():
        if not destination.is_file() or _sha256(destination) != source_hash:
            raise RuntimeError(f"refusing to overwrite different bytes: {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
    return {
        "path": destination.as_posix(),
        "sha256": source_hash,
        "size_bytes": source.stat().st_size,
    }


@dataclass(frozen=True, slots=True)
class ExportManifest:
    schema_version: int
    source_collection: str
    cases: tuple[dict[str, object], ...]

    def to_data(self) -> dict[str, object]:
        value = asdict(self)
        value["cases"] = list(self.cases)
        return value


def _canonical_record(container: Path, request_id: str) -> AttemptRecord:
    canonical = _object(container / "canonical_attempt.json")
    if canonical.get("request_id") != request_id:
        raise RuntimeError(f"canonical request mismatch: {request_id}")
    attempt_id = canonical.get("attempt_id")
    if not isinstance(attempt_id, str):
        raise RuntimeError(f"canonical attempt missing: {request_id}")
    record = AttemptRecord.from_data(
        _object(container / "attempts" / attempt_id / "attempt.json")
    )
    if record.request_id != request_id or record.attempt_id != attempt_id:
        raise RuntimeError(f"canonical attempt identity mismatch: {request_id}")
    if Path(record.case_root).resolve() != (
        container / "attempts" / attempt_id / "case"
    ).resolve():
        raise RuntimeError(f"canonical case root mismatch: {request_id}")
    return record


def export_deliverables(
    collection_root: Path,
    output_root: Path,
    request_ids: list[str],
) -> ExportManifest:
    collection = Path(collection_root).resolve()
    output = Path(output_root).resolve()
    if output == collection or output.is_relative_to(collection):
        raise RuntimeError("deliverable output must be outside the campaign collection")
    if not request_ids or len(request_ids) != len(set(request_ids)):
        raise ValueError("request IDs must be non-empty and unique")
    case_records: list[dict[str, object]] = []
    for request_id in request_ids:
        container = collection / "cases" / request_id
        record = _canonical_record(container, request_id)
        case_root = Path(record.case_root)
        manifest = _object(case_root / "manifest.json")
        task = manifest.get("task")
        if not isinstance(task, dict) or task.get("task_id") != request_id:
            raise RuntimeError(f"case manifest identity mismatch: {request_id}")
        if record.state != "SUCCEEDED":
            case_records.append(
                {
                    "request_id": request_id,
                    "attempt_id": record.attempt_id,
                    "state": record.state,
                    "stop_reason": record.stop_reason,
                    "artifacts": None,
                }
            )
            continue
        packets = sorted((case_root / "final").glob("*/brep_end/*/workbench.json"))
        if len(packets) != 1:
            raise RuntimeError(
                f"successful case requires exactly one final packet: {request_id}"
            )
        packet_root = packets[0].parent
        workbench = _object(packets[0])
        artifacts = workbench.get("artifacts")
        declared = workbench.get("artifact_sha256")
        if (
            workbench.get("task_id") != request_id
            or not isinstance(artifacts, dict)
            or not isinstance(declared, dict)
        ):
            raise RuntimeError(f"final packet identity is invalid: {request_id}")
        step_name = artifacts.get("step")
        stl_name = artifacts.get("stl")
        views = artifacts.get("views")
        if (
            not isinstance(step_name, str)
            or not isinstance(stl_name, str)
            or not isinstance(views, dict)
            or set(views) != set(STANDARD_VIEWS)
        ):
            raise RuntimeError(f"final packet artifact set is incomplete: {request_id}")
        sources = {
            "step": packet_root / step_name,
            "stl": packet_root / stl_name,
            **{
                name: packet_root / str(views[name])
                for name in STANDARD_VIEWS
            },
        }
        for name, source in sources.items():
            if not source.is_file() or declared.get(name) != _sha256(source):
                raise RuntimeError(f"final packet hash mismatch: {request_id}.{name}")
        exported = {
            "step": _copy_stable(
                sources["step"], output / "cad" / request_id / "result.step"
            ),
            "stl": _copy_stable(
                sources["stl"], output / "cad" / request_id / "result.stl"
            ),
            "views": {
                name: _copy_stable(
                    sources[name],
                    output / "qualitative" / request_id / f"{name}.png",
                )
                for name in STANDARD_VIEWS
            },
        }
        case_records.append(
            {
                "request_id": request_id,
                "attempt_id": record.attempt_id,
                "state": record.state,
                "stop_reason": record.stop_reason,
                "artifacts": exported,
            }
        )
    manifest = ExportManifest(1, str(collection), tuple(case_records))
    manifest_path = output / "manifest.json"
    encoded = json.dumps(manifest.to_data(), indent=2, sort_keys=True) + "\n"
    if manifest_path.exists():
        if manifest_path.read_text(encoding="utf-8") != encoded:
            raise RuntimeError("refusing to overwrite a different export manifest")
    else:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = manifest_path.with_name(f".{manifest_path.name}.tmp")
        temporary.write_text(encoded, encoding="utf-8")
        os.replace(temporary, manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--request-id", action="append", required=True)
    args = parser.parse_args()
    manifest = export_deliverables(
        args.collection_root, args.output_root, args.request_id
    )
    print(json.dumps(manifest.to_data(), sort_keys=True))


if __name__ == "__main__":
    main()
