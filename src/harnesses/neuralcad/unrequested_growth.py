"""Reject a candidate that leaves the source envelope with nothing asking it to.

Public-48 request 29 asked for the *round edges of a gear* to become straight
spur teeth.  The winning script extruded its new tooth band with
``both=True``, so the candidate reached 19.050 mm along the gear axis where the
source reaches 9.525 mm: **25.9% of the candidate's volume sat outside the
source's own axial extent**, on an axis the request never mentions.  The
ground-truth edit *removes* 176 mm3; ours added 24,605 mm3.  Nothing in the
harness noticed, and the cross-route reviewer passed it as ``applied`` while
describing the gear body as "unchanged" - the canonical views are axis-on, so
axial doubling is invisible in them.

Why this is not the magnitude ceiling that was already tried and dropped
----------------------------------------------------------------------
``experiments/public48/artifacts/candidate_table_v1/rejected_magnitude_ceiling.patch``
capped *how much* new material a candidate may contain, as a fraction of the
source volume.  Measured across all 48 requests it was **strictly negative on
Diff F1 at every setting**, because legitimate large growth is common here:
request 35's perimeter flange adds 347% of the part at Diff F1 0.9998, request
31's mirror-and-merge adds 100% at 0.9983, request 36 is a 10x scale.  A cap on
magnitude cannot separate those from request 29.

This module caps nothing.  It asks a different question - *did anything ask for
the part to get bigger at all?* - and treats the answer as binary.  A request
that adds, creates, mirrors, copies, scales, extends, or moves anything licenses
growth of any size; a request that only reshapes, removes, or reduces licenses
none.  The threshold that remains is therefore a **noise floor, not a magnitude
cap**, which is why it can be set from first principles instead of from scores.

The threshold
-------------
One voxel of the benchmark's own scoring grid: ``source bounding-box diagonal /
128``, the resolution :func:`src.utils.evals_diff._shared_voxel_frame` fixes for
every one of the three official metrics.  Growth below one voxel cannot register
as changed material in any of them, so it is not material by the only definition
this benchmark has.  Measured over all 122 published Public-48 candidates the
value lands in an empty band: the largest sub-threshold growth is 0.65 voxels
and the smallest supra-threshold growth is 1.28 voxels.

Warrant, not axis matching
--------------------------
The measurement is per axis - the rule fires on *material outside the source's
extent along one axis*, never on total volume - but the warrant is read from the
whole request and the whole plan rather than matched to that axis.  Nothing in
these plans names a coordinate axis, so an axis-matched warrant would have to be
inferred, and every inference of that kind can only invent a false rejection.  A
false rejection loses a whole request; a missed bad candidate loses one metric
on one request.

Routes with no obligation ledger
--------------------------------
The ``script`` route emits CadQuery source and carries no plan, no obligations,
and no contract - and it is the route that produced the doubled gear.  Treating
"no ledger" as "nothing named this growth" would reject it, and would also
reject request 11's covers (Diff F1 0.9987), request 31's mirror (0.9983),
request 22's lever (0.7979) and request 2's pin heads (0.7564), all of which are
script-route candidates that grow the box for good reasons.  So the ledger is a
*source* of warrant, never a precondition for one: warrants are a union over the
request text, the plan, and the contract, and a candidate with no ledger is
judged against the request text alone, which every route has.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, cast

from .models import BoundingBox, EditPlan, HarnessResult, Operation, Vector3

Axis = Literal["x", "y", "z"]

AXIS_NAMES: tuple[Axis, Axis, Axis] = ("x", "y", "z")

VOXEL_DIVISOR = 128
"""Voxels per source bounding-box diagonal in the benchmark's own metric.

Must track ``src.utils.evals_diff._shared_voxel_frame``'s ``voxel_divisor``
default, which every official metric uses and which
``src.utils.mesh_export.VOXEL_DIVISOR`` already mirrors for the same reason.
"""

GROWTH_TOLERANCE_VOXELS = 1.0
"""Growth below one scoring voxel is not material; see the module docstring."""


# Operations whose own semantics can place material where the source has none.
# ``python_fallback`` is included because an arbitrary script's reach cannot be
# read from the plan, and an unreadable plan must license rather than condemn.
_GROWTH_CAPABLE_OPERATIONS: frozenset[Operation] = frozenset(
    {
        Operation.ADD_COAXIAL_PIN,
        Operation.BOOLEAN_ADD,
        Operation.CONSTRUCT_AND_ATTACH,
        Operation.CONSTRUCT_FEATURE,
        Operation.CONSTRUCT_PERIMETER_FLANGE,
        Operation.COPY,
        Operation.CREATE_PRIMITIVE,
        Operation.EXTRUDE_PROFILE,
        Operation.LEVEL_REGION_TO_REFERENCE,
        Operation.MIRROR,
        Operation.OFFSET_FACE,
        Operation.PATTERN,
        Operation.PYTHON_FALLBACK,
        Operation.ROTATE,
        Operation.SCALE,
        Operation.SWEEP_PROFILE,
        Operation.TRANSLATE,
    }
)

# Wording that says, in the requester's or the planner's own words, that the
# answer occupies space the source does not.  Grouped by what each group claims,
# because the claim is the justification: a rule that licensed "convert" would
# license request 29 itself.  Absent from every group, deliberately: convert,
# change, replace, remove, delete, cut, reduce, shorten, shallower, round,
# fillet, chamfer - none of them says the part gets bigger.
_GROWTH_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # A duplicate is placed beside the original, so the pair spans more than one.
    # Requests 31 ("Mirror the part ... Merge"), 48 ("copy the real shape"),
    # 33 ("Multiply amount"), 32 ("another 7 instances").
    (
        "duplicates_the_part",
        re.compile(
            r"\b(?:mirror\w*|symmetr\w*|copy|copies|copied|copying|duplicat\w*"
            r"|multipl\w*|another|instance|instances|pattern|patterns)\b"
        ),
    ),
    # Request 36 "Scale the part 10x".
    (
        "scales_the_part",
        re.compile(r"\b(?:scale\w*|enlarg\w*|bigger|larger|grow\w*)\b"),
    ),
    # Request 22 "Prolong black lever ... by 5cm", 43 "taller by 0,5cm",
    # 3 "to increase its stifness".
    (
        "extends_a_dimension",
        re.compile(
            r"\b(?:prolong\w*|extend\w*|lengthen\w*|elongat\w*|longer|taller"
            r"|higher|deeper|thicker|wider|rais\w*|increas\w*)\b"
        ),
    ),
    # Requests 1, 2, 7, 9, 11, 12, 17, 20, 35, 37, 39, 41, 42, 45, 46: every
    # request that puts a new body, feature, or finish onto the part.
    (
        "adds_a_body_or_feature",
        re.compile(
            r"\b(?:add|adds|added|adding|attach\w*|append\w*|insert\w*|mount\w*"
            r"|creat\w*|design\w*|build\w*|construct\w*|introduc\w*|includ\w*"
            r"|put|place|places|placed|placing|join\w*|merg\w*|connect\w*"
            r"|fill|fills|filled|filling)\b"
        ),
    ),
    # Request 18 "Move the protruding surface"; moving material outward grows the
    # box without adding any.
    (
        "moves_material",
        re.compile(
            r"\b(?:move|moves|moved|moving|shift\w*|translat\w*|offset\w*"
            r"|reposition\w*|rotate\w*|slide\w*)\b"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class AxisGrowth:
    """How far one candidate reaches past the source along one axis."""

    axis: Axis
    below_mm: float
    above_mm: float
    voxels: float

    @property
    def growth_mm(self) -> float:
        """Largest single-sided overhang on this axis."""

        return max(self.below_mm, self.above_mm)

    def as_record(self) -> dict[str, object]:
        """Return the auditable form written into ``portfolio.json``."""

        return {
            "axis": self.axis,
            "below_mm": round(self.below_mm, 6),
            "above_mm": round(self.above_mm, 6),
            "voxels": round(self.voxels, 4),
        }


@dataclass(frozen=True, slots=True)
class GrowthAssessment:
    """Whether one candidate grew outside the source envelope unbidden."""

    measured: bool
    unwarranted: bool
    voxel_mm: float | None
    tolerance_mm: float | None
    axes: tuple[AxisGrowth, ...]
    warrant: str | None
    warrant_evidence: str
    warrant_source: str | None
    note: str

    def as_record(self) -> dict[str, object]:
        """Return the auditable form written into ``portfolio.json``."""

        return {
            "measured": self.measured,
            "unwarranted": self.unwarranted,
            "voxel_mm": None if self.voxel_mm is None else round(self.voxel_mm, 6),
            "tolerance_mm": (
                None if self.tolerance_mm is None else round(self.tolerance_mm, 6)
            ),
            "grown_axes": [axis.as_record() for axis in self.axes],
            "warrant": self.warrant,
            "warrant_evidence": self.warrant_evidence,
            "warrant_source": self.warrant_source,
            "note": self.note,
        }


_UNMEASURED = GrowthAssessment(
    measured=False,
    unwarranted=False,
    voxel_mm=None,
    tolerance_mm=None,
    axes=(),
    warrant=None,
    warrant_evidence="",
    warrant_source=None,
    note="no_source_or_candidate_geometry",
)


def growth_warrant(texts: Iterable[str | None]) -> tuple[str, str] | None:
    """Return the first ``(rule, evidence)`` in ``texts`` that licenses growth."""

    for raw in texts:
        if not raw or not raw.strip():
            continue
        text = " ".join(raw.split()).casefold()
        for rule, pattern in _GROWTH_CUES:
            match = pattern.search(text)
            if match is not None:
                return rule, match.group(0)
    return None


def plan_warrant(plan: EditPlan | None) -> tuple[str, str] | None:
    """Return the warrant a plan's own operations declare, if any."""

    if plan is None:
        return None
    for step in plan.steps:
        if step.operation in _GROWTH_CAPABLE_OPERATIONS:
            return "plan_declares_growth_capable_operation", step.operation.value
    return None


def plan_texts(result: HarnessResult | None) -> Iterator[str]:
    """Yield every obligation, criterion, and contract clause a route recorded."""

    if result is None:
        return
    plan = result.plan
    if plan is not None:
        yield plan.summary
        for obligation in plan.obligations:
            yield obligation.requirement
        yield from plan.success_criteria
        yield from plan.invariants
        for step in plan.steps:
            if step.note is not None:
                yield step.note
    contract = result.edit_contract
    if contract is not None:
        yield contract.objective
        yield from contract.hard_constraints
        yield from contract.assumptions


def axis_growth(
    source_bbox: BoundingBox,
    candidate_min: Vector3,
    candidate_max: Vector3,
    voxel_mm: float,
) -> tuple[AxisGrowth, ...]:
    """Measure per-axis overhang of a candidate box past the source box."""

    if voxel_mm <= 0.0 or not math.isfinite(voxel_mm):
        raise ValueError(f"Voxel edge must be positive, got {voxel_mm!r}")
    grown: list[AxisGrowth] = []
    for index, axis in enumerate(AXIS_NAMES):
        below = max(0.0, source_bbox.min_xyz_mm[index] - candidate_min[index])
        above = max(0.0, candidate_max[index] - source_bbox.max_xyz_mm[index])
        overhang = max(below, above)
        grown.append(
            AxisGrowth(
                axis=axis,
                below_mm=below,
                above_mm=above,
                voxels=overhang / voxel_mm,
            )
        )
    return tuple(grown)


def voxel_edge_mm(source_bbox: BoundingBox) -> float:
    """One scoring voxel for a source with this bounding box."""

    diagonal = math.sqrt(
        sum(
            (high - low) ** 2
            for low, high in zip(
                source_bbox.min_xyz_mm,
                source_bbox.max_xyz_mm,
                strict=True,
            )
        )
    )
    if not math.isfinite(diagonal) or diagonal <= 0.0:
        raise ValueError(f"Source bounding-box diagonal must be positive: {diagonal!r}")
    return diagonal / VOXEL_DIVISOR


def assess_growth(
    *,
    source_bbox: BoundingBox | None,
    candidate_step: str | Path | None,
    request_text: str | None,
    result: HarnessResult | None,
) -> GrowthAssessment:
    """Judge one produced candidate's departure from the source envelope.

    Fails open in every direction that is not a measurement: a missing snapshot,
    an unreadable candidate, or a degenerate source box yields ``measured =
    False`` and no rejection.
    """

    if source_bbox is None or candidate_step is None:
        return _UNMEASURED
    bounds = shape_bounds(str(Path(candidate_step)))
    if bounds is None:
        return _UNMEASURED
    try:
        voxel_mm = voxel_edge_mm(source_bbox)
    except ValueError:
        return _UNMEASURED
    tolerance_mm = voxel_mm * GROWTH_TOLERANCE_VOXELS
    measured = axis_growth(source_bbox, bounds[0], bounds[1], voxel_mm)
    grown = tuple(axis for axis in measured if axis.growth_mm > tolerance_mm)

    warrant = plan_warrant(result.plan if result is not None else None)
    warrant_source = "plan_operation" if warrant is not None else None
    if warrant is None:
        warrant = growth_warrant(plan_texts(result))
        warrant_source = "plan_text" if warrant is not None else None
    if warrant is None:
        warrant = growth_warrant((request_text,))
        warrant_source = "request_text" if warrant is not None else None

    if not grown:
        note = "within_scoring_voxel"
    elif warrant is not None:
        note = "growth_warranted"
    else:
        axes = ", ".join(
            f"{axis.axis}+{axis.growth_mm:.4f}mm ({axis.voxels:.2f} voxels)"
            for axis in grown
        )
        note = f"unwarranted_growth_on_{axes}"
    return GrowthAssessment(
        measured=True,
        unwarranted=bool(grown) and warrant is None,
        voxel_mm=voxel_mm,
        tolerance_mm=tolerance_mm,
        axes=grown,
        warrant=None if warrant is None else warrant[0],
        warrant_evidence="" if warrant is None else warrant[1],
        warrant_source=warrant_source,
        note=note,
    )


@lru_cache(maxsize=64)
def shape_bounds(step_path: str) -> tuple[Vector3, Vector3] | None:
    """Bounding box of one STEP file, measured with the observer's own kernel.

    Cached because a portfolio ranks the same published candidate once per
    request and the caller may re-rank offline; returns ``None`` rather than
    raising, since an unreadable candidate is a production failure the ranking
    already records elsewhere.
    """

    path = Path(step_path).expanduser()
    if not path.is_file():
        return None
    try:
        import cadquery as cq

        imported = cq.importers.importStep(str(path))
        shape = cast(
            "cq.Shape",
            imported.val() if hasattr(imported, "val") else imported,
        )
        box = shape.BoundingBox()
    except Exception:  # noqa: BLE001 - an unreadable candidate must fail open
        return None
    return (
        (float(box.xmin), float(box.ymin), float(box.zmin)),
        (float(box.xmax), float(box.ymax), float(box.zmax)),
    )


def summarize(assessments: Sequence[GrowthAssessment]) -> dict[str, int]:
    """Count measured, grown, and rejected candidates for a run-level report."""

    return {
        "measured": sum(1 for item in assessments if item.measured),
        "grown": sum(1 for item in assessments if item.axes),
        "unwarranted": sum(1 for item in assessments if item.unwarranted),
    }
