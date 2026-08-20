"""Fail-closed policy for fields admitted to model inference inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import re


INPUT_FIELD_POLICY_VERSION = "inference-fields-v1"

_ALLOWED = frozenset(
    {
        # Original benchmark row projection.
        "request",
        "request_text",
        "request_type",
        "file_name",
        "brep_start_path",
        "views",
        # Normalized task packet projection.
        "task_id",
        "source_name",
        "start_step",
        "permitted_views",
    }
)
_FORBIDDEN_PATTERN = re.compile(
    r"(?:human|reference|target|evaluator|metric|score|sibling|brep_end|edit_end)",
    re.IGNORECASE,
)


def allowed_inference_fields() -> frozenset[str]:
    return _ALLOWED


@dataclass(frozen=True, slots=True)
class InputFieldAudit:
    policy_version: str
    status: str
    present_fields: tuple[str, ...]
    forbidden_fields: tuple[str, ...]
    unknown_fields: tuple[str, ...]

    @property
    def allowed(self) -> bool:
        return self.status == "ALLOWED"

    def to_data(self) -> dict[str, object]:
        value = asdict(self)
        for name in ("present_fields", "forbidden_fields", "unknown_fields"):
            value[name] = list(value[name])
        return value


def audit_input_record(record: Mapping[str, object]) -> InputFieldAudit:
    if not isinstance(record, Mapping):
        raise TypeError("input record must be a mapping")
    present = tuple(sorted(str(name) for name in record))
    rejected = [name for name in present if name not in _ALLOWED]
    forbidden = tuple(name for name in rejected if _FORBIDDEN_PATTERN.search(name))
    unknown = tuple(name for name in rejected if name not in forbidden)
    return InputFieldAudit(
        policy_version=INPUT_FIELD_POLICY_VERSION,
        status="ALLOWED" if not rejected else "REJECTED",
        present_fields=present,
        forbidden_fields=forbidden,
        unknown_fields=unknown,
    )
