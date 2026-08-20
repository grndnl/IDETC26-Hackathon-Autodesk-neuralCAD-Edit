"""Controller-owned extraction of request-grounded semantic parameters.

Semantic plans reference ``request_param_*`` identifiers and never carry free
numbers or strings.  This module creates the corresponding immutable ledger
directly from request text, including exact character-span provenance.  It is
intentionally conservative: an unclassified literal is reported unresolved
instead of being assigned by positional order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Iterable

from .hashing import sha256_json, sha256_text


class ParameterRole(StrEnum):
    CHAMFER_DISTANCE = "chamfer_distance"
    DIAMETER = "diameter"
    RADIUS = "radius"
    WIDTH = "width"
    HEIGHT = "height"
    DEPTH = "depth"
    THICKNESS = "thickness"
    SPACING = "spacing"
    COUNT = "count"
    ANGLE = "angle"
    SCALE_FACTOR = "scale_factor"
    FILLET_RADIUS = "fillet_radius"
    PROFILE_WIDTH = "profile_width"
    PROFILE_HEIGHT = "profile_height"
    PROFILE_DEPTH = "profile_depth"
    CORNER_RADIUS = "corner_radius"
    PATTERN_COUNT = "pattern_count"
    PATTERN_SPACING = "pattern_spacing"
    PATTERN_ANGLE = "pattern_angle"
    DRAFT_ANGLE = "draft_angle"
    GROOVE_DEPTH = "groove_depth"
    RIB_THICKNESS = "rib_thickness"
    FONT_HEIGHT = "font_height"
    RAISED_HEIGHT = "raised_height"
    TEXT_VALUE = "text_value"
    FONT_NAME = "font_name"


class ParameterValueKind(StrEnum):
    LENGTH = "length"
    COUNT = "count"
    ANGLE = "angle"
    SCALE_FACTOR = "scale_factor"
    TEXT = "text"
    FONT = "font"


@dataclass(frozen=True)
class RequestParameter:
    parameter_id: str
    role: ParameterRole
    value_kind: ParameterValueKind
    canonical_value: str
    unit: str | None
    source_start: int
    source_end: int
    source_text: str


@dataclass(frozen=True)
class UnresolvedLiteral:
    source_start: int
    source_end: int
    source_text: str
    reason: str


@dataclass(frozen=True)
class ParameterExtraction:
    schema_version: str
    instruction_sha256: str
    parameters: tuple[RequestParameter, ...]
    unresolved_literals: tuple[UnresolvedLiteral, ...]

    @property
    def parameter_ids(self) -> frozenset[str]:
        return frozenset(item.parameter_id for item in self.parameters)

    @property
    def complete(self) -> bool:
        return not self.unresolved_literals


# A decimal comma is part of one literal.  In particular, the lookarounds and
# greedy decimal branch prevent ``0,5`` from degrading into the integer ``5``.
# Letters are deliberately *not* excluded by the boundaries: an otherwise
# unknown designation such as ``M3`` must fail closed rather than hiding its
# numeric literal from the request ledger.
_NUMBER_PATTERN = re.compile(
    r"(?<![\d.])"
    r"(?P<value>[+-]?(?:(?:\d+(?:[.,]\d+)?)|(?:[.,]\d+))"
    r"(?:[eE][+-]?\d+)?)"
    r"(?!\d)"
)
_LENGTH_UNIT_SUFFIX = re.compile(
    r"\s*(?P<unit>mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?)\b",
    re.IGNORECASE,
)
_ANGLE_UNIT_SUFFIX = re.compile(
    r"\s*(?P<unit>\N{DEGREE SIGN}|deg(?:ree)?s?\b)",
    re.IGNORECASE,
)
_PERCENT_SUFFIX = re.compile(r"\s*%")
_SCALE_X_SUFFIX = re.compile(r"\s*[x\N{MULTIPLICATION SIGN}](?!\w)", re.IGNORECASE)
_QUOTED_TEXT_PATTERNS = (
    re.compile(
        r"\btext\s+should\s+be\s+[\"\u201c](?P<value>[^\"\u201d]+)[\"\u201d]",
        re.IGNORECASE,
    ),
    re.compile(
        r"\btext\s+[\"\u201c](?P<value>[^\"\u201d]+)[\"\u201d]",
        re.IGNORECASE,
    ),
)


def _decimal(value: str) -> Decimal:
    normalized = value.replace(",", ".")
    try:
        parsed = Decimal(normalized)
    except InvalidOperation as error:
        raise ValueError("Request numeric literal is not decimal") from error
    if not parsed.is_finite():
        raise ValueError("Request numeric literal must be finite")
    return parsed


def _format_decimal(parsed: Decimal) -> str:
    normalized = format(parsed.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized


def _canonical_decimal(value: str, *, positive: bool = True) -> str:
    parsed = _decimal(value)
    if positive and parsed <= 0:
        raise ValueError("Request numeric literal must be positive")
    return _format_decimal(parsed)


def _canonical_length(value: str, unit: str) -> str:
    parsed = _decimal(value)
    if parsed <= 0:
        raise ValueError("Request length literal must be positive")
    if unit.lower().startswith("c"):
        parsed *= Decimal("10")
    return _format_decimal(parsed)


def _dimension_role(
    role: ParameterRole, neighborhood: str
) -> ParameterRole:
    """Refine a generic dimension only when local language is explicit."""

    if role == ParameterRole.RADIUS:
        if re.search(r"\b(?:fillet|round(?:ed|ing)?\s+edges?)\b", neighborhood):
            return ParameterRole.FILLET_RADIUS
        if re.search(
            r"\b(?:corner|rounded[- ]?rectang(?:le|ular)|round(?:ed)?\s+profile)\b",
            neighborhood,
        ):
            return ParameterRole.CORNER_RADIUS
    if role == ParameterRole.WIDTH and re.search(
        r"\b(?:profile|boss|opening|cutout|pocket|rectang(?:le|ular)|slot)\b",
        neighborhood,
    ):
        return ParameterRole.PROFILE_WIDTH
    if role == ParameterRole.HEIGHT:
        if re.search(r"\b(?:text|font|lettering|emboss)\b", neighborhood):
            return ParameterRole.FONT_HEIGHT
        if re.search(
            r"\b(?:profile|boss|opening|cutout|pocket|rectang(?:le|ular))\b",
            neighborhood,
        ):
            return ParameterRole.PROFILE_HEIGHT
        if re.search(
            r"\b(?:cylinder|cylindrical|pin|shaft|bore|axis|axial)\b",
            neighborhood,
        ):
            return ParameterRole.PROFILE_DEPTH
    if role == ParameterRole.DEPTH:
        if re.search(r"\bgroov(?:e|es|ed|ing)\b", neighborhood):
            return ParameterRole.GROOVE_DEPTH
        if re.search(
            r"\b(?:profile|boss|sweep|extrud(?:e|ed|ing|sion)|opening|cutout|pocket|cut|hole|bore|cylinder|pin|shaft|axis|axial)\b",
            neighborhood,
        ):
            return ParameterRole.PROFILE_DEPTH
    if role == ParameterRole.THICKNESS and re.search(
        r"\b(?:rib|ribs|support|gusset|gussets)\b", neighborhood
    ):
        return ParameterRole.RIB_THICKNESS
    if role == ParameterRole.SPACING and re.search(
        r"\b(?:pattern|array|repeat|copies|instances|equally|evenly|radial|linear)\b",
        neighborhood,
    ):
        return ParameterRole.PATTERN_SPACING
    return role


_DIMENSION_LABELS: tuple[tuple[str, ParameterRole], ...] = (
    (r"fillet\s+radius", ParameterRole.FILLET_RADIUS),
    (r"corner\s+radius", ParameterRole.CORNER_RADIUS),
    (r"profile\s+width", ParameterRole.PROFILE_WIDTH),
    (r"profile\s+height", ParameterRole.PROFILE_HEIGHT),
    (
        r"(?:profile|sweep|extrusion|pocket|cut)\s+depth",
        ParameterRole.PROFILE_DEPTH,
    ),
    (r"pattern\s+spacing", ParameterRole.PATTERN_SPACING),
    (r"diameter|dia\.?", ParameterRole.DIAMETER),
    (r"radius", ParameterRole.RADIUS),
    (r"width", ParameterRole.WIDTH),
    (r"height", ParameterRole.HEIGHT),
    (r"depth", ParameterRole.DEPTH),
    (r"(?:axial\s+)?length", ParameterRole.DEPTH),
    (r"thickness", ParameterRole.THICKNESS),
    (r"spacing", ParameterRole.SPACING),
)


def _classify_length(
    instruction: str, literal_start: int, literal_end: int
) -> ParameterRole | None:
    before = instruction[max(0, literal_start - 96) : literal_start].lower()
    after = instruction[literal_end : min(len(instruction), literal_end + 96)].lower()
    immediate_after = after.lstrip()
    neighborhood = before + " " + after

    # Engineering shorthand is unambiguous only when it is attached to an
    # equals sign.  Local feature words may further specialize an R dimension.
    if re.search(r"(?<!\w)r\s*=\s*$", before):
        return _dimension_role(ParameterRole.RADIUS, neighborhood)
    if re.search(r"(?<!\w)d\s*=\s*$", before) or re.search(r"[\u2300\u00f8]\s*$", before):
        return ParameterRole.DIAMETER

    # A label immediately before a literal is stronger than any nouns in the
    # following clause (important for "width 2 mm and height 3 mm").
    for pattern, role in _DIMENSION_LABELS:
        if re.search(rf"\b(?:{pattern})\s*(?:of|is|=|:|to|by)?\s*$", before):
            return _dimension_role(role, neighborhood)
    if re.search(r"\b(?:pitch|gap|distance|every)\s*(?:of|is|=|:|to)?\s*$", before):
        return _dimension_role(ParameterRole.SPACING, neighborhood)

    # Adjacent grammatical labels are stronger than general nearby nouns.
    if re.match(r"(?:raised|raise)\b", immediate_after):
        return ParameterRole.RAISED_HEIGHT
    if re.match(r"(?:groove|grooves)\b", immediate_after):
        return ParameterRole.GROOVE_DEPTH
    if re.match(r"(?:rib|ribs)\b", immediate_after):
        return ParameterRole.RIB_THICKNESS
    if re.match(r"(?:fillet|round(?:ing)?)\b", immediate_after):
        return ParameterRole.FILLET_RADIUS
    if re.match(r"chamfer\b", immediate_after):
        return ParameterRole.CHAMFER_DISTANCE
    if re.match(r"(?:wide|width)\b", immediate_after):
        return _dimension_role(ParameterRole.WIDTH, neighborhood)
    if re.match(r"(?:high|tall|height)\b", immediate_after):
        return _dimension_role(ParameterRole.HEIGHT, neighborhood)
    if re.match(r"(?:deep|depth|long|length)\b", immediate_after):
        return _dimension_role(ParameterRole.DEPTH, neighborhood)
    if re.match(r"(?:thick|thickness)\b", immediate_after):
        return _dimension_role(ParameterRole.THICKNESS, neighborhood)
    if re.match(r"(?:apart|spacing)\b", immediate_after):
        return _dimension_role(ParameterRole.SPACING, neighborhood)
    if re.match(r"(?:in\s+)?(?:diameter|dia\.?)\b", immediate_after):
        return ParameterRole.DIAMETER
    if re.match(r"radius\b", immediate_after):
        return _dimension_role(ParameterRole.RADIUS, neighborhood)

    # Finally accept an implicit legacy/contextual role only when exactly one
    # such intent is present.  This retains the original six-task behavior but
    # refuses multi-dimensional prose that lacks adjacent labels.
    candidates: list[ParameterRole] = []
    if re.search(r"\bchamfer\b", neighborhood):
        candidates.append(ParameterRole.CHAMFER_DISTANCE)
    if re.search(r"\bdiameter\b", neighborhood):
        candidates.append(ParameterRole.DIAMETER)
    if re.search(r"\bgroov(?:e|es|ed|ing)\b", neighborhood):
        candidates.append(ParameterRole.GROOVE_DEPTH)
    if re.search(r"\brib(?:s)?\b", neighborhood) or re.search(
        r"\bthick(?:ness)?\b", neighborhood
    ):
        candidates.append(
            _dimension_role(ParameterRole.THICKNESS, neighborhood)
        )
    if re.search(r"\braised\b", neighborhood):
        candidates.append(ParameterRole.RAISED_HEIGHT)
    if re.search(r"\b(?:text|font|arial)\b", neighborhood) and re.search(
        r"\bheight\b", neighborhood
    ):
        candidates.append(ParameterRole.FONT_HEIGHT)
    if re.search(r"\b(?:fillet|round(?:ed|ing)?\s+edges?)\b", neighborhood):
        candidates.append(ParameterRole.FILLET_RADIUS)
    unique = tuple(dict.fromkeys(candidates))
    return unique[0] if len(unique) == 1 else None


def _numeric_neighborhood(instruction: str, start: int, end: int) -> str:
    return instruction[max(0, start - 64) : min(len(instruction), end + 80)].lower()


def _count_role(instruction: str, start: int, end: int) -> ParameterRole | None:
    before = instruction[max(0, start - 48) : start].lower()
    after = instruction[end : min(len(instruction), end + 72)].lower()
    count_noun = (
        r"(?:holes?|slots?|ribs?|pins?|ports?|blades?|buttons?|features?|"
        r"copies|instances?|cutouts?|openings?|grooves?|teeth|arms|legs|times?)"
    )
    explicit = bool(
        re.match(
            rf"\s*(?:x\s*)?(?:(?:equal(?:ly)?|evenly|spaced|identical|additional|new)\s+)*{count_noun}\b",
            after,
        )
        or re.search(r"\b(?:count|quantity|number)(?:\s+of)?\s*(?:=|:|is)?\s*$", before)
        or (re.search(r"\brepeat\s*$", before) and re.match(r"\s*times?\b", after))
    )
    if not explicit:
        return None
    neighborhood = before + " " + after
    if re.search(
        r"\b(?:pattern|array|repeat|copies|instances|equally|evenly|radial|linear|around)\b",
        neighborhood,
    ):
        return ParameterRole.PATTERN_COUNT
    return ParameterRole.COUNT


def _angle_role(instruction: str, start: int, end: int) -> ParameterRole:
    before = instruction[max(0, start - 72) : start].lower()
    after = instruction[end : min(len(instruction), end + 32)].lower()
    if re.search(r"\bdraft(?:ed|ing)?(?:\s+angle)?\s*(?:of|is|=|:|to|by)?\s*$", before):
        return ParameterRole.DRAFT_ANGLE
    if re.search(
        r"\b(?:pattern|array|repeat|copies|instances|radial|around|intervals?|equally|evenly|spaced)\b",
        before + " " + after,
    ):
        return ParameterRole.PATTERN_ANGLE
    return ParameterRole.ANGLE


def _has_scale_context(instruction: str, start: int, end: int) -> bool:
    return re.search(
        r"\b(?:scale|scaled|scaling|rescale|resize|enlarge|shrink|size\s+factor)\b",
        _numeric_neighborhood(instruction, start, end),
    ) is not None


def _missing_unit_reason(instruction: str, start: int, end: int) -> str | None:
    before = instruction[max(0, start - 40) : start].lower()
    after = instruction[end : min(len(instruction), end + 40)].lower()
    dimension_words = (
        r"(?:diameter|radius|width|height|depth|thickness|spacing|wide|high|"
        r"tall|deep|thick|apart)"
    )
    if (
        re.search(r"(?<!\w)[rd]\s*=\s*$", before)
        or re.search(rf"\b{dimension_words}\s*(?:of|is|=|:|to|by)?\s*$", before)
        or re.match(rf"\s*{dimension_words}\b", after)
    ):
        return "length_unit_missing"
    if re.search(r"\bangle\s*(?:of|is|=|:|to|by)?\s*$", before):
        return "angle_unit_missing"
    return None


def _text_matches(
    instruction: str,
) -> list[tuple[ParameterRole, ParameterValueKind, str, int, int]]:
    matches: list[tuple[ParameterRole, ParameterValueKind, str, int, int]] = []
    occupied: list[tuple[int, int]] = []
    for pattern in _QUOTED_TEXT_PATTERNS:
        for match in pattern.finditer(instruction):
            span = match.span("value")
            if any(span[0] < end and span[1] > start for start, end in occupied):
                continue
            value = match.group("value").strip()
            if value:
                matches.append(
                    (
                        ParameterRole.TEXT_VALUE,
                        ParameterValueKind.TEXT,
                        value,
                        span[0],
                        span[1],
                    )
                )
                occupied.append(span)
    return matches


def _font_matches(
    instruction: str, known_fonts: Iterable[str]
) -> list[tuple[ParameterRole, ParameterValueKind, str, int, int]]:
    matches: list[tuple[ParameterRole, ParameterValueKind, str, int, int]] = []
    for font in sorted(set(known_fonts), key=lambda value: (-len(value), value.lower())):
        if not font or not font.strip():
            continue
        pattern = re.compile(rf"\b{re.escape(font.strip())}\b", re.IGNORECASE)
        for match in pattern.finditer(instruction):
            matches.append(
                (
                    ParameterRole.FONT_NAME,
                    ParameterValueKind.FONT,
                    font.strip(),
                    match.start(),
                    match.end(),
                )
            )
    return matches


def extract_request_parameters(
    instruction: str,
    *,
    known_fonts: Iterable[str] = ("Arial", "Liberation Sans"),
) -> ParameterExtraction:
    """Extract request literals without guessing a role from list position."""

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")

    resolved: list[
        tuple[ParameterRole, ParameterValueKind, str, str | None, int, int]
    ] = []
    unresolved: list[UnresolvedLiteral] = []
    text_matches = _text_matches(instruction)
    for role, kind, value, start, end in [
        *text_matches,
        *_font_matches(instruction, known_fonts),
    ]:
        resolved.append((role, kind, value, None, start, end))

    # Numeric literals inside a quoted text value are already role-bound by
    # that text parameter.  All remaining numeric literals take exactly one of
    # the typed paths below or become an unresolved ledger entry.
    text_spans = tuple((item[3], item[4]) for item in text_matches)
    for match in _NUMBER_PATTERN.finditer(instruction):
        number_start, number_end = match.span("value")
        if any(
            number_start >= span_start and number_end <= span_end
            for span_start, span_end in text_spans
        ):
            continue

        raw_value = match.group("value")
        suffix = instruction[number_end:]
        length_suffix = _LENGTH_UNIT_SUFFIX.match(suffix)
        angle_suffix = _ANGLE_UNIT_SUFFIX.match(suffix)
        percent_suffix = _PERCENT_SUFFIX.match(suffix)
        scale_x_suffix = _SCALE_X_SUFFIX.match(suffix)

        role: ParameterRole | None = None
        kind: ParameterValueKind | None = None
        canonical_value: str | None = None
        canonical_unit: str | None = None
        literal_end = number_end
        unresolved_reason: str | None = None

        try:
            if length_suffix is not None:
                literal_end = number_end + length_suffix.end()
                role = _classify_length(instruction, number_start, literal_end)
                if role is None:
                    unresolved_reason = "length_role_unresolved"
                else:
                    kind = ParameterValueKind.LENGTH
                    canonical_value = _canonical_length(
                        raw_value, length_suffix.group("unit")
                    )
                    canonical_unit = "mm"
            elif angle_suffix is not None:
                literal_end = number_end + angle_suffix.end()
                role = _angle_role(instruction, number_start, literal_end)
                kind = ParameterValueKind.ANGLE
                canonical_value = _canonical_decimal(raw_value, positive=False)
                canonical_unit = "deg"
            elif percent_suffix is not None:
                literal_end = number_end + percent_suffix.end()
                if _has_scale_context(instruction, number_start, literal_end):
                    role = ParameterRole.SCALE_FACTOR
                    kind = ParameterValueKind.SCALE_FACTOR
                    factor = _decimal(raw_value) / Decimal("100")
                    if factor <= 0:
                        raise ValueError("Scale factor must be positive")
                    canonical_value = _format_decimal(factor)
                else:
                    unresolved_reason = "numeric_role_unresolved"
            elif scale_x_suffix is not None and _has_scale_context(
                instruction, number_start, number_end + scale_x_suffix.end()
            ):
                literal_end = number_end + scale_x_suffix.end()
                role = ParameterRole.SCALE_FACTOR
                kind = ParameterValueKind.SCALE_FACTOR
                canonical_value = _canonical_decimal(raw_value)
            elif _has_scale_context(instruction, number_start, number_end):
                role = ParameterRole.SCALE_FACTOR
                kind = ParameterValueKind.SCALE_FACTOR
                canonical_value = _canonical_decimal(raw_value)
            else:
                role = _count_role(instruction, number_start, number_end)
                if role is not None:
                    parsed_count = _decimal(raw_value)
                    if parsed_count <= 0 or parsed_count != parsed_count.to_integral():
                        raise ValueError("Count must be a positive integer")
                    kind = ParameterValueKind.COUNT
                    canonical_value = _format_decimal(parsed_count)
                else:
                    unresolved_reason = _missing_unit_reason(
                        instruction, number_start, number_end
                    ) or "numeric_role_unresolved"
        except ValueError:
            unresolved_reason = (
                "count_value_invalid"
                if role in {ParameterRole.COUNT, ParameterRole.PATTERN_COUNT}
                else "numeric_value_invalid"
            )
            role = None
            kind = None
            canonical_value = None
            canonical_unit = None

        if role is None or kind is None or canonical_value is None:
            unresolved.append(
                UnresolvedLiteral(
                    source_start=number_start,
                    source_end=literal_end,
                    source_text=instruction[number_start:literal_end],
                    reason=unresolved_reason or "numeric_role_unresolved",
                )
            )
        else:
            resolved.append(
                (
                    role,
                    kind,
                    canonical_value,
                    canonical_unit,
                    number_start,
                    literal_end,
                )
            )

    # Source order is canonical.  Role/value break ties for defensive
    # determinism if two extractors intentionally point to the same span.
    resolved.sort(key=lambda item: (item[4], item[5], item[0].value, item[2]))
    parameters = tuple(
        RequestParameter(
            parameter_id=f"request_param_{index:03d}",
            role=role,
            value_kind=kind,
            canonical_value=value,
            unit=unit,
            source_start=start,
            source_end=end,
            source_text=instruction[start:end],
        )
        for index, (role, kind, value, unit, start, end) in enumerate(
            resolved, start=1
        )
    )
    return ParameterExtraction(
        schema_version="request-parameter-ledger-0.1",
        instruction_sha256=sha256_text(instruction),
        parameters=parameters,
        unresolved_literals=tuple(
            sorted(
                unresolved,
                key=lambda item: (item.source_start, item.source_end, item.reason),
            )
        ),
    )


def parameter_payload(value: RequestParameter) -> dict[str, Any]:
    return {
        "parameter_id": value.parameter_id,
        "role": value.role.value,
        "value_kind": value.value_kind.value,
        "canonical_value": value.canonical_value,
        "unit": value.unit,
        "source_span": [value.source_start, value.source_end],
        "source_text": value.source_text,
    }


def extraction_payload(value: ParameterExtraction) -> dict[str, Any]:
    return {
        "schema_version": value.schema_version,
        "instruction_sha256": value.instruction_sha256,
        "parameters": [parameter_payload(item) for item in value.parameters],
        "unresolved_literals": [
            {
                "source_span": [item.source_start, item.source_end],
                "source_text": item.source_text,
                "reason": item.reason,
            }
            for item in value.unresolved_literals
        ],
    }


def extraction_sha256(value: ParameterExtraction) -> str:
    return sha256_json(extraction_payload(value))


__all__ = [
    "ParameterExtraction",
    "ParameterRole",
    "ParameterValueKind",
    "RequestParameter",
    "UnresolvedLiteral",
    "extract_request_parameters",
    "extraction_payload",
    "extraction_sha256",
    "parameter_payload",
]
