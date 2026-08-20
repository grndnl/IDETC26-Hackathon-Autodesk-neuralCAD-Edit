"""Small, explicit artifact recorder for harness experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    payload = json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def harness_code_sha256() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).parent
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class TraceRecorder:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir.resolve()
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise FileExistsError(
                f"Trace directory must be new or empty: {self.output_dir}"
            )
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_model(self, filename: str, value: BaseModel) -> Path:
        return self.write_json(filename, value.model_dump(mode="json"))

    def write_json(self, filename: str, value: Any) -> Path:
        path = self.output_dir / filename
        path.write_text(
            json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True),
            encoding="utf-8",
        )
        return path

    def write_raw(self, attempt: int, value: Any) -> Path:
        stem = f"attempt_{attempt:02d}_raw"
        if isinstance(value, str):
            path = self.output_dir / f"{stem}.txt"
            path.write_text(value, encoding="utf-8")
            return path
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        return self.write_json(f"{stem}.json", value)
