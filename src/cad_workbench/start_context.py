"""Immutable factual context shared by every model role for one CAD task.

This module parses STEP declarations and display/product metadata only.  It does
not classify topology, infer features, select entities, or interpret design
intent.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .contracts import TaskSpec, WorkbenchFailure
from .xcaf_metadata import inspect_start_xcaf


_PREFIX_FACTORS = {
    "$": 1.0,
    "EXA": 1e18,
    "PETA": 1e15,
    "TERA": 1e12,
    "GIGA": 1e9,
    "MEGA": 1e6,
    "KILO": 1e3,
    "HECTO": 1e2,
    "DECA": 1e1,
    "DECI": 1e-1,
    "CENTI": 1e-2,
    "MILLI": 1e-3,
    "MICRO": 1e-6,
    "NANO": 1e-9,
    "PICO": 1e-12,
    "FEMTO": 1e-15,
    "ATTO": 1e-18,
}


@dataclass(frozen=True, slots=True)
class UnitContext:
    length_name: str | None
    millimeters_per_model_unit: float | None
    angle_name: str | None
    solid_angle_name: str | None
    mass_name: str | None

    @property
    def has_authoritative_length_scale(self) -> bool:
        return self.millimeters_per_model_unit is not None

    def model_units_for_mm(self, value_mm: float) -> float:
        """Return a physical millimetre value in the loaded CadQuery/OCC kernel.

        OCC normalizes STEP length coordinates to millimetres during import.  The
        source STEP declaration remains useful provenance, but must not be
        applied a second time to edit parameters.
        """

        return float(value_mm)

    def to_agent_data(self) -> dict[str, object]:
        return {
            "geometry_backend": "CadQuery/OCC",
            "kernel_length_unit": "millimetre",
        }

    def to_provenance_data(self) -> dict[str, object]:
        """Return source declarations for private diagnostics and provenance."""

        return {
            "length": {
                "name": self.length_name,
                "millimeters_per_source_unit": self.millimeters_per_model_unit,
            },
            "angle": {"name": self.angle_name},
            "solid_angle": {"name": self.solid_angle_name},
            "mass": {"name": self.mass_name},
        }


@dataclass(frozen=True, slots=True)
class SharedStartContext:
    task_id: str
    request_text: str
    request_type: str
    source_name: str
    start_step: Path
    step_schema: tuple[str, ...]
    header: Mapping[str, object]
    units: UnitContext
    geometric_uncertainty: Mapping[str, object] | None
    materials: tuple[Mapping[str, object], ...]
    properties: tuple[Mapping[str, object], ...]
    products: tuple[Mapping[str, object], ...]
    colors: tuple[Mapping[str, object], ...]
    layers: tuple[Mapping[str, object], ...]
    occurrences: tuple[Mapping[str, object], ...]
    content_sha256: str
    size_bytes: int

    def to_agent_data(self) -> dict[str, object]:
        """Return JSON-safe facts while withholding bookkeeping hashes and sizes."""

        value = {
            "task_id": self.task_id,
            "request_text": self.request_text,
            "request_type": self.request_type,
            "starting_file": {
                "path": str(self.start_step),
                "source_name": self.source_name,
                "format": "STEP",
                "schema": list(self.step_schema),
                "header": dict(self.header),
                "read_only": True,
            },
            "runtime_conventions": self.units.to_agent_data(),
            "source_metadata": {
                "geometric_uncertainty": (
                    None
                    if self.geometric_uncertainty is None
                    else dict(self.geometric_uncertainty)
                ),
                "materials": [dict(item) for item in self.materials],
                "dimensionless_properties": [dict(item) for item in self.properties],
                "products": [dict(item) for item in self.products],
                "colors": [dict(item) for item in self.colors],
                "layers": [dict(item) for item in self.layers],
                "occurrences": [dict(item) for item in self.occurrences],
            },
            "semantic_geometry_preprocessing": False,
        }
        return json.loads(json.dumps(value, ensure_ascii=False))


def inspect_shared_start_context(
    task: TaskSpec, immutable_start_step: Path
) -> SharedStartContext:
    path = Path(immutable_start_step).resolve()
    try:
        payload = path.read_bytes()
    except OSError as error:
        raise WorkbenchFailure(
            "start_context_unavailable",
            "immutable starting STEP cannot be read",
            details={"path": str(path)},
        ) from error
    text = payload.decode("latin-1")
    if not text.lstrip().startswith("ISO-10303-21;"):
        raise WorkbenchFailure(
            "start_context_unavailable", "starting file is not an ISO-10303-21 STEP"
        )
    records = _step_records(text)
    units = _unit_context(records)
    occurrences = tuple(
        {
            "occurrence_id": item.occurrence_id,
            "parent_occurrence_id": item.parent_occurrence_id,
            "product_name": item.product_name,
            "label_name": item.label_name,
            "color_rgb": (
                None if item.color_rgb is None else list(item.color_rgb)
            ),
        }
        for item in inspect_start_xcaf(path)
    )
    return SharedStartContext(
        task_id=task.task_id,
        request_text=task.request_text,
        request_type=task.request_type,
        source_name=task.source_name,
        start_step=path,
        step_schema=_schemas(text),
        header=_header(text),
        units=units,
        geometric_uncertainty=_uncertainty(records, units),
        materials=_materials(records),
        properties=_properties(records),
        products=_products(records),
        colors=_colors(records),
        layers=_layers(records),
        occurrences=occurrences,
        content_sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
    )


def _step_records(text: str) -> dict[str, str]:
    return {
        identifier: body.strip()
        for identifier, body in re.findall(
            r"#([0-9]+)\s*=\s*(.*?);", text, flags=re.DOTALL
        )
    }


def _step_strings(text: str) -> list[str]:
    return [
        value.replace("''", "'")
        for value in re.findall(r"'((?:''|[^'])*)'", text)
    ]


def _schemas(text: str) -> tuple[str, ...]:
    match = re.search(
        r"FILE_SCHEMA\s*\(\s*\((.*?)\)\s*\)\s*;", text, flags=re.DOTALL
    )
    return () if match is None else tuple(_step_strings(match.group(1)))


def _header(text: str) -> dict[str, object]:
    match = re.search(r"FILE_NAME\s*\((.*?)\)\s*;", text, flags=re.DOTALL)
    if match is None:
        return {}
    values = _step_strings(match.group(1))
    if len(values) < 2:
        return {}
    result: dict[str, object] = {
        "declared_name": values[0],
        "timestamp": values[1],
    }
    if len(values) >= 3 and values[-3]:
        result["preprocessor_version"] = values[-3]
    if len(values) >= 2 and values[-2]:
        result["originating_system"] = values[-2]
    return result


def _si_unit(record: str) -> tuple[str, str] | None:
    match = re.search(
        r"SI_UNIT\(\s*(\$|\.[A-Z]+\.)\s*,\s*\.([A-Z]+)\.\s*\)", record
    )
    if match is None:
        return None
    prefix = match.group(1).strip(".")
    return prefix, match.group(2)


def _name_for_si(prefix: str, base: str) -> str:
    names = {
        ("MILLI", "METRE"): "millimetre",
        ("CENTI", "METRE"): "centimetre",
        ("$", "METRE"): "metre",
        ("$", "RADIAN"): "radian",
        ("$", "STERADIAN"): "steradian",
        ("KILO", "GRAM"): "kilogram",
        ("$", "GRAM"): "gram",
    }
    return names.get((prefix, base), f"{prefix.lower()} {base.lower()}".strip())


def _unit_context(records: Mapping[str, str]) -> UnitContext:
    assigned: list[str] = []
    for record in records.values():
        match = re.search(
            r"GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\s*\((.*?)\)\s*\)", record
        )
        if match is not None:
            assigned.extend(re.findall(r"#([0-9]+)", match.group(1)))
            break
    candidates = [records[item] for item in assigned if item in records]
    candidates.extend(record for record in records.values() if "MASS_UNIT" in record)
    found: dict[str, tuple[str, str]] = {}
    for record in candidates:
        parsed = _si_unit(record)
        if parsed is None:
            continue
        if "LENGTH_UNIT" in record:
            found.setdefault("length", parsed)
        elif "PLANE_ANGLE_UNIT" in record:
            found.setdefault("angle", parsed)
        elif "SOLID_ANGLE_UNIT" in record:
            found.setdefault("solid_angle", parsed)
        elif "MASS_UNIT" in record:
            found.setdefault("mass", parsed)
    length_name: str | None = None
    millimeters: float | None = None
    for item in assigned:
        record = records.get(item, "")
        if "LENGTH_UNIT" not in record:
            continue
        parsed = _si_unit(record)
        if parsed is not None and parsed[1] == "METRE" and parsed[0] in _PREFIX_FACTORS:
            length_name = _name_for_si(*parsed)
            millimeters = _PREFIX_FACTORS[parsed[0]] * 1000.0
            break
        converted = _conversion_based_length_unit(item, records)
        if converted is not None:
            length_name, millimeters = converted
            break
    return UnitContext(
        length_name=length_name,
        millimeters_per_model_unit=millimeters,
        angle_name=(
            None
            if found.get("angle") is None
            else _name_for_si(*found["angle"])
        ),
        solid_angle_name=(
            None
            if found.get("solid_angle") is None
            else _name_for_si(*found["solid_angle"])
        ),
        mass_name=(
            None if found.get("mass") is None else _name_for_si(*found["mass"])
        ),
    )


def _uncertainty(
    records: Mapping[str, str], units: UnitContext
) -> dict[str, object] | None:
    for record in records.values():
        match = re.search(
            r"UNCERTAINTY_MEASURE_WITH_UNIT\s*\(\s*LENGTH_MEASURE\s*\(\s*([-+0-9.Ee]+)\s*\)",
            record,
        )
        if match is None:
            continue
        value = float(match.group(1))
        scale = units.millimeters_per_model_unit
        if scale is None:
            return None
        return {
            "value": value * scale,
            "unit": "millimetre",
            "meaning": "source export tolerance",
        }
    return None


def _conversion_based_length_unit(
    record_id: str, records: Mapping[str, str]
) -> tuple[str, float] | None:
    record = records.get(record_id, "")
    match = re.search(
        r"CONVERSION_BASED_UNIT\(\s*'((?:''|[^'])+)'\s*,\s*#([0-9]+)\s*\)",
        record,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    scale = _length_measure_scale_mm(match.group(2), records, seen={record_id})
    if scale is None:
        return None
    return match.group(1).replace("''", "'"), scale


def _length_measure_scale_mm(
    record_id: str, records: Mapping[str, str], *, seen: set[str]
) -> float | None:
    if record_id in seen:
        return None
    seen.add(record_id)
    record = records.get(record_id, "")
    si = _si_unit(record)
    if si is not None and si[1] == "METRE" and si[0] in _PREFIX_FACTORS:
        return _PREFIX_FACTORS[si[0]] * 1000.0
    converted = re.search(
        r"CONVERSION_BASED_UNIT\(\s*'((?:''|[^'])+)'\s*,\s*#([0-9]+)\s*\)",
        record,
        flags=re.IGNORECASE,
    )
    if converted is not None:
        return _length_measure_scale_mm(converted.group(2), records, seen=seen)
    measure = re.search(
        r"LENGTH_MEASURE_WITH_UNIT\(\s*LENGTH_MEASURE\(\s*([-+0-9.Ee]+)\s*\)\s*,\s*#([0-9]+)",
        record,
        flags=re.IGNORECASE,
    )
    if measure is None:
        return None
    referenced_scale = _length_measure_scale_mm(
        measure.group(2), records, seen=seen
    )
    if referenced_scale is None:
        return None
    return float(measure.group(1)) * referenced_scale


def _materials(records: Mapping[str, str]) -> tuple[Mapping[str, object], ...]:
    result: list[Mapping[str, object]] = []
    for record in records.values():
        match = re.search(
            r"REPRESENTATION\s*\(\s*'material name'\s*,\s*\(\s*#([0-9]+)",
            record,
            flags=re.IGNORECASE,
        )
        if match is None:
            continue
        item = records.get(match.group(1), "")
        if "DESCRIPTIVE_REPRESENTATION_ITEM" not in item:
            continue
        values = _step_strings(item)
        if values and values[0] and {"name": values[0]} not in result:
            result.append({"name": values[0]})
    return tuple(result)


def _properties(records: Mapping[str, str]) -> tuple[Mapping[str, object], ...]:
    result: list[Mapping[str, object]] = []
    for record in records.values():
        match = re.search(
            r"MEASURE_REPRESENTATION_ITEM\s*\(\s*'([^']+)'\s*,\s*"
            r"POSITIVE_RATIO_MEASURE\s*\(\s*([-+0-9.Ee]+)\s*\)",
            record,
            flags=re.IGNORECASE,
        )
        if match is not None:
            result.append({"name": match.group(1), "value": float(match.group(2))})
    return tuple(result)


def _products(records: Mapping[str, str]) -> tuple[Mapping[str, object], ...]:
    result: list[Mapping[str, object]] = []
    for record in records.values():
        if not re.match(r"PRODUCT\s*\(", record):
            continue
        values = _step_strings(record)
        if len(values) >= 2:
            item = {"id": values[0], "name": values[1]}
            if item not in result:
                result.append(item)
    return tuple(result)


def _colors(records: Mapping[str, str]) -> tuple[Mapping[str, object], ...]:
    result: list[Mapping[str, object]] = []
    pattern = re.compile(
        r"COLOUR_RGB\s*\(\s*'((?:''|[^'])*)'\s*,\s*([-+0-9.Ee]+)\s*,\s*"
        r"([-+0-9.Ee]+)\s*,\s*([-+0-9.Ee]+)\s*\)"
    )
    for record in records.values():
        match = pattern.search(record)
        if match is not None:
            result.append(
                {
                    "name": match.group(1).replace("''", "'"),
                    "rgb": [float(match.group(index)) for index in (2, 3, 4)],
                }
            )
    return tuple(result)


def _layers(records: Mapping[str, str]) -> tuple[Mapping[str, object], ...]:
    result: list[Mapping[str, object]] = []
    for record in records.values():
        if not re.match(r"PRESENTATION_LAYER_ASSIGNMENT\s*\(", record):
            continue
        values = _step_strings(record)
        if len(values) >= 2:
            result.append({"name": values[0], "description": values[1]})
    return tuple(result)
