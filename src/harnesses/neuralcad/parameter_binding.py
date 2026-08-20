"""Bounded model-dialect normalization at the typed operation boundary."""

from __future__ import annotations

import math
from typing import Any

from pydantic import JsonValue

from .models import Operation, Vector3


class ParameterBindingError(ValueError):
    """A model-authored parameter cannot be converted without guessing."""


def bind_operation_parameters(
    operation: Operation,
    raw_parameters: dict[str, JsonValue],
) -> tuple[dict[str, JsonValue], tuple[str, ...]]:
    """Return the canonical executor dialect and an audit of exact rewrites."""

    parameters = dict(raw_parameters)
    rewrites: list[str] = []
    if operation == Operation.OFFSET_FACE:
        _move_alias(
            parameters,
            "distance_mm",
            ("signed distance_mm", "signed_distance_mm"),
            rewrites,
        )
    if operation in {
        Operation.BOOLEAN_ADD,
        Operation.BOOLEAN_CUT,
        Operation.BOOLEAN_INTERSECT,
    }:
        _move_alias(parameters, "tool", ("tool_primitive",), rewrites)

    primitive_key: str | None = None
    if operation == Operation.CREATE_PRIMITIVE:
        primitive_key = "primitive"
    elif (
        operation
        in {
            Operation.BOOLEAN_ADD,
            Operation.BOOLEAN_CUT,
            Operation.BOOLEAN_INTERSECT,
        }
        and "tool" in parameters
    ):
        primitive_key = "tool"
    if primitive_key is not None:
        raw_primitive = parameters.get(primitive_key)
        if not isinstance(raw_primitive, dict):
            raise ParameterBindingError(
                f"{primitive_key} must be a declared primitive object."
            )
        primitive, primitive_rewrites = _canonical_primitive(raw_primitive)
        parameters[primitive_key] = primitive
        rewrites.extend(f"{primitive_key}.{item}" for item in primitive_rewrites)
    return parameters, tuple(rewrites)


def _move_alias(
    parameters: dict[str, JsonValue],
    canonical: str,
    aliases: tuple[str, ...],
    rewrites: list[str],
) -> None:
    present = [alias for alias in aliases if alias in parameters]
    if canonical in parameters:
        for alias in present:
            if parameters[alias] != parameters[canonical]:
                raise ParameterBindingError(
                    f"Conflicting values for {canonical!r} and alias {alias!r}."
                )
            parameters.pop(alias)
            rewrites.append(f"removed duplicate alias {alias!r}")
        return
    if not present:
        return
    first = present[0]
    value = parameters.pop(first)
    for alias in present[1:]:
        if parameters.pop(alias) != value:
            raise ParameterBindingError(
                f"Conflicting aliases for canonical parameter {canonical!r}."
            )
    parameters[canonical] = value
    rewrites.append(f"{first!r} -> {canonical!r}")


def _canonical_primitive(
    raw: dict[str, Any],
) -> tuple[dict[str, JsonValue], tuple[str, ...]]:
    kind = raw.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        raise ParameterBindingError("primitive.kind must be a non-empty string.")
    kind = kind.strip().lower()
    dimensions = raw.get("dimensions", {})
    placement = raw.get("placement", {})
    if not isinstance(dimensions, dict):
        raise ParameterBindingError("primitive.dimensions must be an object.")
    if not isinstance(placement, dict):
        raise ParameterBindingError("primitive.placement must be an object.")
    combined = {**dimensions, **raw}
    rewrites: list[str] = []

    if kind == "box":
        size = _box_size(combined)
        minimum_raw = raw.get("min_xyz_mm")
        if minimum_raw is not None:
            minimum = _vector(minimum_raw, "primitive.min_xyz_mm")
        else:
            center = _vector(
                placement.get("center_xyz_mm"),
                "primitive.placement.center_xyz_mm",
            )
            minimum = tuple(center[index] - size[index] / 2.0 for index in range(3))
            rewrites.append("center placement -> min_xyz_mm")
        return (
            {
                "kind": "box",
                "min_xyz_mm": list(minimum),
                "size_xyz_mm": list(size),
            },
            tuple(rewrites),
        )

    if kind not in {"cylinder", "tube"}:
        raise ParameterBindingError(f"Unsupported primitive kind {kind!r}.")
    height = _positive(
        _first(combined, "height_mm", "length_mm"),
        "primitive.height_mm",
    )
    axis = _axis(raw, placement)
    start_raw = raw.get("start_xyz_mm")
    if start_raw is not None:
        start = _vector(start_raw, "primitive.start_xyz_mm")
    else:
        center = _vector(
            placement.get("center_xyz_mm"),
            "primitive.placement.center_xyz_mm",
        )
        start = tuple(center[index] - axis[index] * height / 2.0 for index in range(3))
        rewrites.append("center placement -> start_xyz_mm")

    if kind == "tube":
        radius = _radius(combined, "outer")
        inner = _radius(combined, "inner")
        if inner >= radius:
            raise ParameterBindingError(
                "primitive inner radius must be smaller than outer radius."
            )
        primitive: dict[str, JsonValue] = {
            "kind": "tube",
            "radius_mm": radius,
            "inner_radius_mm": inner,
            "height_mm": height,
            "start_xyz_mm": list(start),
            "axis_xyz": list(axis),
        }
    else:
        primitive = {
            "kind": "cylinder",
            "radius_mm": _radius(combined, None),
            "height_mm": height,
            "start_xyz_mm": list(start),
            "axis_xyz": list(axis),
        }
    if dimensions:
        rewrites.append("flattened dimensions")
    if placement:
        rewrites.append("flattened placement")
    return primitive, tuple(rewrites)


def _box_size(values: dict[str, Any]) -> Vector3:
    direct = values.get("size_xyz_mm")
    if direct is not None:
        vector = _vector(direct, "primitive.size_xyz_mm")
        if any(item <= 0.0 for item in vector):
            raise ParameterBindingError("primitive.size_xyz_mm must be positive.")
        return vector
    return (
        _positive(_first(values, "x_mm", "width_mm"), "primitive.x_mm"),
        _positive(_first(values, "y_mm", "height_mm"), "primitive.y_mm"),
        _positive(_first(values, "z_mm", "depth_mm"), "primitive.z_mm"),
    )


def _radius(values: dict[str, Any], prefix: str | None) -> float:
    radius_key = f"{prefix}_radius_mm" if prefix else "radius_mm"
    diameter_key = f"{prefix}_diameter_mm" if prefix else "diameter_mm"
    radius = values.get(radius_key)
    diameter = values.get(diameter_key)
    if radius is not None and diameter is not None:
        radius_value = _positive(radius, f"primitive.{radius_key}")
        diameter_value = _positive(diameter, f"primitive.{diameter_key}")
        if not math.isclose(radius_value * 2.0, diameter_value, abs_tol=1e-9):
            raise ParameterBindingError(
                f"primitive.{radius_key} conflicts with primitive.{diameter_key}."
            )
        return radius_value
    if radius is not None:
        return _positive(radius, f"primitive.{radius_key}")
    return _positive(diameter, f"primitive.{diameter_key}") / 2.0


def _axis(raw: dict[str, Any], placement: dict[str, Any]) -> Vector3:
    vector = placement.get(
        "axis_direction_xyz",
        placement.get("axis_xyz", raw.get("axis_xyz")),
    )
    if vector is not None:
        raw_vector = _vector(vector, "primitive.axis_xyz")
        length = math.sqrt(sum(item * item for item in raw_vector))
        if length < 1e-12:
            raise ParameterBindingError("primitive.axis_xyz must be non-zero.")
        return (
            raw_vector[0] / length,
            raw_vector[1] / length,
            raw_vector[2] / length,
        )
    axis = placement.get("axis", raw.get("axis"))
    by_name: dict[str, Vector3] = {
        "x": (1.0, 0.0, 0.0),
        "y": (0.0, 1.0, 0.0),
        "z": (0.0, 0.0, 1.0),
    }
    if isinstance(axis, str):
        axis_name = axis.lower().removeprefix("global_")
        if axis_name in by_name:
            return by_name[axis_name]
    return (0.0, 0.0, 1.0)


def _first(values: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in values:
            return values[name]
    return None


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParameterBindingError(f"{name} must be numeric.")
    number = float(value)
    if not math.isfinite(number):
        raise ParameterBindingError(f"{name} must be finite.")
    return number


def _positive(value: Any, name: str) -> float:
    number = _number(value, name)
    if number <= 0.0:
        raise ParameterBindingError(f"{name} must be positive.")
    return number


def _vector(value: Any, name: str) -> Vector3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ParameterBindingError(f"{name} must contain three numbers.")
    return (
        _number(value[0], f"{name}[0]"),
        _number(value[1], f"{name}[1]"),
        _number(value[2], f"{name}[2]"),
    )
