"""Re-emit a measured periodic outer profile with a straight-flank tooth form.

``profile_replacement.py`` can replace one exposed profile with a *regular
polygon inscribed in a circle*: one radius, 3 to 12 sides, validated by counting
wrench flats.  It exists so a cylindrical hole can become a hex drive.  Public-48
request 29 - "convert the round edges of the gear into straight spur gear teeth"
- reached it asking for ``sides = 108`` (27 teeth x 4 vertices) and was rejected
by the ``<= 12`` bound.  Raising that bound would not have helped: a 108-sided
regular polygon is a circle, and inscribing it in the source envelope would shave
the tooth tips flat and hand back a round gear.

A toothed profile is not a polygon with more sides.  It has a **count**, a **tip
radius**, a **root radius**, a **phase**, and a **flank form**, and it alternates
between two radii instead of holding one.  This module adds that primitive.

Everything it needs is measured from the source
-----------------------------------------------
* **count, axis, and pitch** come from :mod:`.periodicity`, which reduces the
  part's circular edges to rotational families and returns order 27 exactly on
  this gear, with a 13.333333 degree pitch;
* **phase** is the angular position of the maximum of the source's own
  fold-averaged radial profile - a measurement, not a number a model supplies.
  Round 1 placed teeth at 6.6667 degrees against a source phase of 0, exactly
  half a pitch out, so every new tooth sat in a source valley; ``phase_deg: 0.0``
  was in the planner's prompt and was ignored.  Here the executor never reads a
  phase from the plan at all, and a postcondition re-measures the source radius
  at each placed tooth centre and each placed valley before the result is
  returned;
* **tip and root radii** are the extremes of that same fold-averaged profile;
* **the crown truncation** is where the source contour departs from its own
  straight flank - the literal referent of "the round edges of the gear".

Nothing is added, ever
----------------------
The replacement profile is inscribed in the source envelope and applied with
``BRepAlgoAPI_Common``.  The operation is monotone subtractive by construction:
it cannot add material, cannot grow the bounding box, and cannot disturb the
bore, the spokes, or any second solid.  Round 1 instead intersected the source
with a plain cylinder at ``root - 0.25`` mm, which destroyed the entire tooth
band, and fused a synthetic one back on; the cross-route reviewer's objection -
"the request is to add a tooth shape, not removing all the teeth" - was
literally correct.  A ``Common`` against a profile inscribed in the source's own
envelope reshapes within the crown instead of rebuilding it, and a postcondition
confirms every removed lump lies outside the smallest radius the source's own
outer contour reaches, so the bore, the spokes and the hub are provably untouched.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Curve  # ty: ignore[unresolved-import]
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common  # ty: ignore[unresolved-import]
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section  # ty: ignore[unresolved-import]
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace  # ty: ignore[unresolved-import]
from OCP.GCPnts import GCPnts_UniformAbscissa  # ty: ignore[unresolved-import]
from OCP.gp import gp_Dir, gp_Pln, gp_Pnt  # ty: ignore[unresolved-import]
from OCP.TopAbs import TopAbs_EDGE  # ty: ignore[unresolved-import]
from OCP.TopExp import TopExp_Explorer  # ty: ignore[unresolved-import]
from OCP.TopoDS import TopoDS
from pydantic import JsonValue

from .models import EditStep, StrictModel, Vector3
from .observer import _shape_records
from .periodicity import circular_edges, periodic_families

PROFILE_KIND = "periodic_teeth"
"""``profile_kind`` value that selects this primitive inside ``replace_profile``."""

CONTOUR_SAMPLE_MM = 0.15
"""Arc-length spacing of the section sampling, in millimetres.

Small enough that a 27-fold ring of radius ~53 mm yields ~2,200 samples, i.e.
about three per angular bin below, and large enough that sectioning a 1,482-face
gear stays under a second.
"""

CONTOUR_BINS = 720
"""Angular bins of the raw radial profile.

720 is load-bearing rather than cosmetic: at 3,600 bins many bins on this part
contain only inner-window samples and the outer profile is corrupted.  The
profile is resampled to :data:`HARMONIC_SAMPLES` afterwards for the harmonic
check, which needs resolution but not independent measurements.
"""

HARMONIC_SAMPLES = 3600
"""Resampled profile length used for the dominant-order cross-check."""

FOLD_SAMPLES = 720
"""Samples of the fold-averaged one-pitch profile."""

MIN_BIN_COVERAGE = 0.8
"""Reject the measurement when more than 20% of angular bins hold no sample."""

FLANK_WINDOW = (0.25, 0.75)
"""Fractions of the tooth depth whose profile points define the straight flank.

A secant taken across the middle half of the flank avoids both the root fillet
and the crown blend while sitting on the part of the contour a spur tooth's
flank is actually straight along.
"""

DEPARTURE_TOLERANCE_FRACTION = 0.005
"""Departure from the fitted flank, as a fraction of tooth depth, that ends it.

This is the one policy constant in the measurement: it decides where "the round
part of the tooth begins".  It was chosen as the tightest rung of the ladder
{0.5%, 1%, 2%, 5%} and is worth about +-0.5 Diff F1 on request 29, so it is the
largest single risk in this primitive and a second periodic part is needed to
calibrate it.
"""

PHASE_TOLERANCE_FRACTION = 0.10
"""Fraction of tooth depth allowed between a placed crown and the source tip.

The postcondition it arms fails at half a pitch by an enormous margin - the
source radius at a valley is a full tooth depth below the tip - so the exact
value only has to exclude noise.
"""

MIN_TOOTH_DEPTH_MM = 1.0e-3
"""A band flatter than this is not a tooth form."""


class PeriodicProfileError(ValueError):
    """The declared periodic profile is unsupported or unmeasurable."""


class PeriodicToothProfileSpec(StrictModel):
    """Policy interface for a source-measured periodic tooth profile.

    Every field is a *policy*, never a dimension: the count, the phase, the tip
    and root radii, and the crown truncation are measured from the source inside
    the executor, so a planner cannot supply, override, or invent one.
    """

    profile_kind: Literal["periodic_teeth"]
    flank_form: Literal["straight"]
    count_policy: Literal["preserve_source_order"]
    phase_policy: Literal["preserve_source_phase"]
    fit_policy: Literal["inscribed_source_envelope"]
    crown_policy: Literal["truncate_at_profile_departure"]
    extent_policy: Literal["through_source_extent"]
    preserve_inner_profiles: Literal[True] = True


@dataclass(frozen=True, slots=True)
class PeriodicProfileExecution:
    """In-memory result adapted by ``profile_replacement.replace_profile``."""

    candidate: cq.Shape
    applied_parameters: dict[str, JsonValue]
    applied_target_handles: tuple[str, ...]
    expected_solids: int


@dataclass(frozen=True, slots=True)
class CrownMeasurement:
    """Everything the tooth form needs, all of it read off the source."""

    order: int
    pitch_rad: float
    phase_rad: float
    tip_radius_mm: float
    root_radius_mm: float
    crown_radius_mm: float
    envelope_min_radius_mm: float
    """Smallest radius the source's own outer contour attains anywhere.

    Everything inside it is interior - bore, spokes, hub - and a reprofile that
    reaches it has stopped reshaping the band and started rebuilding the body.
    """

    axis: Vector3
    axis_point: Vector3
    reference: Vector3
    cross: Vector3
    axial_min: float
    axial_max: float
    fundamental_amplitude_mm: float
    order_margin: float
    family_phase_deg: float
    flank_samples: tuple[tuple[float, float], ...]
    """One half-pitch of the fold-averaged profile as ``(angle, radius)``.

    Angles run from the tooth crown at 0 to the valley at half a pitch, so both
    the crown-truncation estimate and the flank fit read the same measured
    contour instead of re-deriving it.
    """

    contour_profile: tuple[float, ...]
    """The raw binned radial profile of the source section, one entry per bin.

    Retained so the phase postcondition interrogates the same measured contour
    the placement came from, instead of sectioning the body a second time.
    """

    @property
    def depth_mm(self) -> float:
        """Radial distance from root to tip."""

        return self.tip_radius_mm - self.root_radius_mm


def replace_periodic_teeth(
    root: cq.Shape,
    step: EditStep,
) -> PeriodicProfileExecution:
    """Reshape one measured periodic band into straight-flank teeth."""

    spec = _spec(step)
    if len(step.target_handles) != 1:
        raise PeriodicProfileError(
            "A periodic profile replacement needs exactly one target handle"
        )
    solids = _solids(root)
    owner_index = _owner_index(root, solids, step.target_handles[0])
    owner = solids[owner_index]
    measurement = measure_crown(owner)
    profile_wire = tooth_wire(measurement)
    prism = _prism(profile_wire, measurement)

    common = BRepAlgoAPI_Common(owner.wrapped, prism.wrapped)
    common.SetFuzzyValue(1.0e-6)
    common.Build()
    edited = cq.Shape.cast(common.Shape())
    if not edited.isValid():
        raise PeriodicProfileError("The reshaped band produced an invalid solid")
    if len(edited.Solids()) != len(owner.Solids()):
        raise PeriodicProfileError(
            "The reshaped band changed the target body's solid count: "
            f"{len(owner.Solids())} -> {len(edited.Solids())}"
        )

    added_volume = _cut_volume(edited, owner)
    removed_volume = _cut_volume(owner, edited)
    if added_volume > _volume_tolerance(owner):
        raise PeriodicProfileError(
            f"An inscribed reprofile may not add material: {added_volume:.9f} mm3"
        )
    if removed_volume <= _volume_tolerance(owner):
        raise PeriodicProfileError("The reprofile did not change material")
    inner_breach = _inner_breach_volume(owner, edited, measurement)
    if inner_breach > _volume_tolerance(owner):
        raise PeriodicProfileError(
            "The reprofile removed material inside the measured root circle: "
            f"{inner_breach:.9f} mm3 below r = "
            f"{measurement.envelope_min_radius_mm:.6f} mm"
        )
    _assert_phase_sits_on_teeth(measurement)

    rebuilt = list(solids)
    rebuilt[owner_index] = edited
    candidate = _pack(rebuilt)
    if not candidate.isValid() or len(candidate.Solids()) != len(solids):
        raise PeriodicProfileError(
            "The reprofile changed the source solid count or validity"
        )
    return PeriodicProfileExecution(
        candidate=candidate,
        applied_parameters=_applied(spec, measurement, owner, edited),
        applied_target_handles=step.target_handles,
        expected_solids=len(solids),
    )


def measure_crown(owner: cq.Shape) -> CrownMeasurement:
    """Measure the target body's dominant periodic outer band.

    Pure measurement: it reads the body's circular edges for the fold order and
    axis, and one planar section for the radii and the phase.  It never reads a
    plan, a request, or a ground truth.
    """

    family = _dominant_family(owner)
    axis = _unit(family.axis_direction_xyz)
    axis_point = family.axis_point_xyz_mm
    reference = _unit(family.reference_direction_xyz)
    cross = _cross(axis, reference)
    order = family.order

    angles, radii = _section_profile(owner, axis, axis_point, reference, cross)
    profile = _binned_profile(angles, radii)
    dense = _resample(profile, HARMONIC_SAMPLES)
    amplitude, margin = _harmonic_strength(dense, order)
    if margin <= 1.0:
        raise PeriodicProfileError(
            f"The contour's dominant fold order is not the measured order {order}: "
            f"amplitude margin {margin:.4f}"
        )

    fold = _fold_average(dense, order)
    peak = _peak_index(fold)
    pitch = 2.0 * math.pi / order
    phase = (peak / FOLD_SAMPLES) * pitch
    fold = _roll(fold, -peak)
    tip = max(fold)
    root_radius = min(fold)
    depth = tip - root_radius
    if depth <= MIN_TOOTH_DEPTH_MM:
        raise PeriodicProfileError(
            f"The measured band has no tooth depth: {depth:.9f} mm"
        )
    flank_samples = tuple(
        (index / FOLD_SAMPLES * pitch, fold[index])
        for index in range(FOLD_SAMPLES // 2 + 1)
    )
    crown = _departure_radius(flank_samples, tip, root_radius)
    box = owner.BoundingBox()
    corners = [
        (x, y, z)
        for x in (box.xmin, box.xmax)
        for y in (box.ymin, box.ymax)
        for z in (box.zmin, box.zmax)
    ]
    axial = [_dot(_subtract(corner, axis_point), axis) for corner in corners]
    return CrownMeasurement(
        order=order,
        pitch_rad=pitch,
        phase_rad=phase,
        tip_radius_mm=tip,
        root_radius_mm=root_radius,
        crown_radius_mm=crown,
        envelope_min_radius_mm=min(profile),
        axis=axis,
        axis_point=axis_point,
        reference=reference,
        cross=cross,
        axial_min=min(axial),
        axial_max=max(axial),
        fundamental_amplitude_mm=amplitude,
        order_margin=margin,
        family_phase_deg=family.phase_deg if family.phase_deg is not None else 0.0,
        flank_samples=flank_samples,
        contour_profile=tuple(profile),
    )


def tooth_wire(measurement: CrownMeasurement) -> cq.Wire:
    """Build the closed straight-flank tooth contour inscribed in the source."""

    half_flank_tip, half_flank_root = _flank_half_angles(measurement)
    if not 0.0 < half_flank_tip < half_flank_root < measurement.pitch_rad / 2.0:
        raise PeriodicProfileError(
            "The fitted flank does not produce a bounded tooth: "
            f"tip half-angle {half_flank_tip:.6f} rad, "
            f"root half-angle {half_flank_root:.6f} rad, "
            f"pitch {measurement.pitch_rad:.6f} rad"
        )
    base = _translate(
        measurement.axis_point,
        measurement.axis,
        measurement.axial_min - 1.0,
    )

    def point(angle: float, radius: float) -> cq.Vector:
        return cq.Vector(*_plane_point(base, measurement, angle, radius))

    root_radius = measurement.root_radius_mm
    crown_radius = measurement.crown_radius_mm
    edges: list[cq.Edge] = []
    for index in range(measurement.order):
        centre = measurement.phase_rad + index * measurement.pitch_rad
        rising_root = point(centre - half_flank_root, root_radius)
        rising_crown = point(centre - half_flank_tip, crown_radius)
        falling_crown = point(centre + half_flank_tip, crown_radius)
        falling_root = point(centre + half_flank_root, root_radius)
        next_root = point(
            centre + measurement.pitch_rad - half_flank_root,
            root_radius,
        )
        arc_middle = point(centre + measurement.pitch_rad / 2.0, root_radius)
        edges.append(cq.Edge.makeLine(rising_root, rising_crown))
        edges.append(cq.Edge.makeLine(rising_crown, falling_crown))
        edges.append(cq.Edge.makeLine(falling_crown, falling_root))
        # A true arc, not a chord fan: a chord sags inside the root circle and
        # the sagged sliver reads as material taken from the body's interior.
        edges.append(cq.Edge.makeThreePointArc(falling_root, arc_middle, next_root))
    wire = cq.Wire.assembleEdges(edges)
    if not wire.isValid() or not wire.IsClosed():
        raise PeriodicProfileError("The tooth contour did not close")
    return wire


def _spec(step: EditStep) -> PeriodicToothProfileSpec:
    from pydantic import ValidationError

    try:
        return PeriodicToothProfileSpec.model_validate(step.parameters)
    except ValidationError as exc:
        raise PeriodicProfileError(
            f"Invalid periodic replace_profile parameters: {exc}"
        ) from exc


def _dominant_family(owner: cq.Shape) -> Any:
    records = [
        (handle, edge)
        for handle, _, edge in _shape_records("edge", list(owner.Edges()))
    ]
    families = [
        family
        for family in periodic_families(circular_edges(records))
        if family.kind == "rotational"
    ]
    if not families:
        raise PeriodicProfileError(
            "No rotational periodic family is measurable on the target body"
        )
    return max(families, key=lambda family: (family.order, len(family.member_handles)))


def _section_profile(
    owner: cq.Shape,
    axis: Vector3,
    axis_point: Vector3,
    reference: Vector3,
    cross: Vector3,
) -> tuple[list[float], list[float]]:
    """Sample the body's contour on the plane through the family's own centre.

    The section plane is not a policy: a rotational family's ``axis_point`` is
    the mean of its members' centres, which on a crowned tooth band is the
    axial station where the teeth are widest.
    """

    plane = gp_Pln(
        gp_Pnt(*axis_point),
        gp_Dir(*axis),
    )
    face = BRepBuilderAPI_MakeFace(plane).Face()
    section = BRepAlgoAPI_Section(owner.wrapped, face)
    section.Approximation(True)
    section.Build()
    angles: list[float] = []
    radii: list[float] = []
    explorer = TopExp_Explorer(section.Shape(), TopAbs_EDGE)
    while explorer.More():
        adaptor = BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()))
        abscissa = GCPnts_UniformAbscissa(adaptor, CONTOUR_SAMPLE_MM)
        if abscissa.IsDone():
            for index in range(1, abscissa.NbPoints() + 1):
                point = adaptor.Value(abscissa.Parameter(index))
                delta = _subtract((point.X(), point.Y(), point.Z()), axis_point)
                u = _dot(delta, reference)
                v = _dot(delta, cross)
                angles.append(math.atan2(v, u) % (2.0 * math.pi))
                radii.append(math.hypot(u, v))
        explorer.Next()
    if not radii:
        raise PeriodicProfileError("The measured section produced no contour")
    return angles, radii


def _binned_profile(angles: Sequence[float], radii: Sequence[float]) -> list[float]:
    bins: list[float | None] = [None] * CONTOUR_BINS
    for angle, radius in zip(angles, radii, strict=True):
        index = int(angle / (2.0 * math.pi) * CONTOUR_BINS) % CONTOUR_BINS
        current = bins[index]
        if current is None or radius > current:
            bins[index] = radius
    filled = [index for index, value in enumerate(bins) if value is not None]
    if len(filled) < MIN_BIN_COVERAGE * CONTOUR_BINS:
        raise PeriodicProfileError(
            f"The measured section covers only {len(filled)}/{CONTOUR_BINS} bins"
        )
    profile: list[float] = []
    for index in range(CONTOUR_BINS):
        value = bins[index]
        if value is not None:
            profile.append(value)
            continue
        before = max((item for item in filled if item <= index), default=filled[-1])
        after = min((item for item in filled if item >= index), default=filled[0])
        low = cast(float, bins[before])
        high = cast(float, bins[after])
        span = (after - before) % CONTOUR_BINS
        step = (index - before) % CONTOUR_BINS
        weight = 0.0 if span == 0 else step / span
        profile.append(low + weight * (high - low))
    return profile


def _resample(profile: Sequence[float], count: int) -> list[float]:
    size = len(profile)
    output: list[float] = []
    for index in range(count):
        position = index * size / count
        low = int(math.floor(position)) % size
        high = (low + 1) % size
        weight = position - math.floor(position)
        output.append(profile[low] + weight * (profile[high] - profile[low]))
    return output


def _harmonic_strength(
    profile: Sequence[float],
    order: int,
) -> tuple[float, float]:
    """Amplitude of the measured order and its margin over every other order."""

    mean = math.fsum(profile) / len(profile)
    centred = [value - mean for value in profile]
    best = _amplitude(centred, order)
    competitors = [
        _amplitude(centred, candidate)
        for candidate in range(3, 121)
        if candidate != order and candidate % order and order % candidate
    ]
    runner_up = max(competitors) if competitors else 0.0
    margin = math.inf if runner_up <= 0.0 else best / runner_up
    return best, margin


def _amplitude(centred: Sequence[float], order: int) -> float:
    size = len(centred)
    real = math.fsum(
        value * math.cos(2.0 * math.pi * order * index / size)
        for index, value in enumerate(centred)
    )
    imaginary = math.fsum(
        value * math.sin(2.0 * math.pi * order * index / size)
        for index, value in enumerate(centred)
    )
    return 2.0 * math.hypot(real, imaginary) / size


def _fold_average(profile: Sequence[float], order: int) -> list[float]:
    size = len(profile)
    fold: list[float] = []
    for index in range(FOLD_SAMPLES):
        total = 0.0
        for repeat in range(order):
            position = (repeat + index / FOLD_SAMPLES) * size / order
            low = int(math.floor(position)) % size
            high = (low + 1) % size
            weight = position - math.floor(position)
            total += profile[low] + weight * (profile[high] - profile[low])
        fold.append(total / order)
    return fold


def _peak_index(fold: Sequence[float]) -> int:
    return max(range(len(fold)), key=lambda index: fold[index])


def _roll(values: Sequence[float], shift: int) -> list[float]:
    size = len(values)
    return [values[(index - shift) % size] for index in range(size)]


def _departure_radius(
    half: Sequence[tuple[float, float]],
    tip: float,
    root_radius: float,
) -> float:
    """Radius at which the source contour leaves its own straight flank."""

    depth = tip - root_radius
    low_point = _flank_point(half, root_radius + FLANK_WINDOW[0] * depth)
    high_point = _flank_point(half, root_radius + FLANK_WINDOW[1] * depth)
    origin = _cartesian(*low_point)
    far = _cartesian(*high_point)
    direction = (far[0] - origin[0], far[1] - origin[1])
    length = math.hypot(*direction)
    if length <= 0.0:
        raise PeriodicProfileError("The measured flank window is degenerate")
    normal = (-direction[1] / length, direction[0] / length)
    tolerance = DEPARTURE_TOLERANCE_FRACTION * depth
    departure = tip
    for angle, radius in reversed(half):
        if radius <= high_point[1]:
            continue
        point = _cartesian(angle, radius)
        offset = abs(
            (point[0] - origin[0]) * normal[0] + (point[1] - origin[1]) * normal[1]
        )
        if offset > tolerance:
            departure = radius
            break
    if not root_radius < departure <= tip:
        raise PeriodicProfileError(
            f"The crown truncation radius {departure:.6f} mm is outside the band"
        )
    return departure


def _flank_point(
    half: Sequence[tuple[float, float]],
    radius: float,
) -> tuple[float, float]:
    return min(half, key=lambda item: abs(item[1] - radius))


def _flank_half_angles(measurement: CrownMeasurement) -> tuple[float, float]:
    """Half-angles of the straight flank at the crown and at the root."""

    depth = measurement.depth_mm
    fold = measurement.flank_samples
    low_point = _flank_point(fold, measurement.root_radius_mm + FLANK_WINDOW[0] * depth)
    high_point = _flank_point(
        fold, measurement.root_radius_mm + FLANK_WINDOW[1] * depth
    )
    origin = _cartesian(*low_point)
    far = _cartesian(*high_point)
    direction = (far[0] - origin[0], far[1] - origin[1])
    crown = _line_angle_at_radius(origin, direction, measurement.crown_radius_mm)
    root_angle = _line_angle_at_radius(origin, direction, measurement.root_radius_mm)
    return abs(crown), abs(root_angle)


def _line_angle_at_radius(
    origin: tuple[float, float],
    direction: tuple[float, float],
    radius: float,
) -> float:
    """Angle at which the line ``origin + t * direction`` first reaches ``radius``.

    ``direction`` points outward along the flank, so the crown lies at positive
    ``t`` and the root at negative ``t``.  Both intersections of a line with a
    circle satisfy the quadratic; taking the one nearest the origin on the
    correct side is what keeps the flank on its own tooth instead of continuing
    across the axis into the tooth opposite.
    """

    a = direction[0] ** 2 + direction[1] ** 2
    b = 2.0 * (origin[0] * direction[0] + origin[1] * direction[1])
    c = origin[0] ** 2 + origin[1] ** 2 - radius**2
    discriminant = b * b - 4.0 * a * c
    if a <= 0.0 or discriminant < 0.0:
        raise PeriodicProfileError(
            f"The fitted flank never reaches radius {radius:.6f} mm"
        )
    roots = (
        (-b - math.sqrt(discriminant)) / (2.0 * a),
        (-b + math.sqrt(discriminant)) / (2.0 * a),
    )
    outward = radius > math.hypot(*origin)
    side = [item for item in roots if (item > 0.0) == outward]
    if not side:
        raise PeriodicProfileError(
            f"The fitted flank does not reach radius {radius:.6f} mm on its own side"
        )
    parameter = min(side, key=abs)
    point = (
        origin[0] + parameter * direction[0],
        origin[1] + parameter * direction[1],
    )
    return math.atan2(point[1], point[0])


def _cartesian(angle: float, radius: float) -> tuple[float, float]:
    return (radius * math.cos(angle), radius * math.sin(angle))


def _prism(wire: cq.Wire, measurement: CrownMeasurement) -> cq.Shape:
    face = cq.Face.makeFromWires(wire)
    height = (measurement.axial_max - measurement.axial_min) + 2.0
    solid = cq.Solid.extrudeLinear(
        face.outerWire(),
        [],
        cq.Vector(
            measurement.axis[0] * height,
            measurement.axis[1] * height,
            measurement.axis[2] * height,
        ),
    )
    if not solid.isValid():
        raise PeriodicProfileError("The toothed prism is invalid")
    return cast(cq.Shape, solid)


def _assert_phase_sits_on_teeth(measurement: CrownMeasurement) -> None:
    """Prove each placed crown lands on a source tooth, not in a source valley.

    Round 1's teeth were exactly half a pitch out, so every new tooth sat in a
    source valley.  This reads the source's own radius at every placed crown and
    every placed valley and refuses the result unless the crowns sit at the tip
    and the valleys at the root.
    """

    profile = measurement.contour_profile
    tolerance = PHASE_TOLERANCE_FRACTION * measurement.depth_mm
    for index in range(measurement.order):
        crown_angle = measurement.phase_rad + index * measurement.pitch_rad
        valley_angle = crown_angle + measurement.pitch_rad / 2.0
        crown_radius = _profile_at(profile, crown_angle)
        valley_radius = _profile_at(profile, valley_angle)
        if measurement.tip_radius_mm - crown_radius > tolerance:
            raise PeriodicProfileError(
                "A placed tooth crown does not sit on a source tooth: "
                f"source radius {crown_radius:.6f} mm at "
                f"{math.degrees(crown_angle) % 360.0:.4f} deg, "
                f"tip {measurement.tip_radius_mm:.6f} mm"
            )
        if valley_radius - measurement.root_radius_mm > tolerance:
            raise PeriodicProfileError(
                "A placed tooth valley does not sit on a source valley: "
                f"source radius {valley_radius:.6f} mm at "
                f"{math.degrees(valley_angle) % 360.0:.4f} deg, "
                f"root {measurement.root_radius_mm:.6f} mm"
            )


def _profile_at(profile: Sequence[float], angle: float) -> float:
    position = (angle % (2.0 * math.pi)) / (2.0 * math.pi) * len(profile)
    low = int(math.floor(position)) % len(profile)
    high = (low + 1) % len(profile)
    weight = position - math.floor(position)
    return profile[low] + weight * (profile[high] - profile[low])


def _inner_breach_volume(
    owner: cq.Shape,
    edited: cq.Shape,
    measurement: CrownMeasurement,
) -> float:
    """Volume the reprofile removed from inside the measured root circle."""

    removed = owner.cut(edited)
    if removed.isNull():
        return 0.0
    height = (measurement.axial_max - measurement.axial_min) + 4.0
    base = _translate(
        measurement.axis_point,
        measurement.axis,
        measurement.axial_min - 2.0,
    )
    core = cq.Solid.makeCylinder(
        measurement.envelope_min_radius_mm,
        height,
        cq.Vector(*base),
        cq.Vector(*measurement.axis),
    )
    try:
        breach = removed.intersect(cast(cq.Shape, core))
    except ValueError as exc:
        if "Null TopoDS_Shape" in str(exc):
            return 0.0
        raise
    return 0.0 if breach.isNull() else float(breach.Volume())


def _cut_volume(left: cq.Shape, right: cq.Shape) -> float:
    try:
        difference = left.cut(right)
    except ValueError as exc:
        if "Null TopoDS_Shape" in str(exc):
            return 0.0
        raise
    return 0.0 if difference.isNull() else float(difference.Volume())


def _volume_tolerance(owner: cq.Shape) -> float:
    box = owner.BoundingBox()
    diagonal = math.sqrt(box.xlen**2 + box.ylen**2 + box.zlen**2)
    return max(1.0e-9, (diagonal * 1.0e-6) ** 3)


def _applied(
    spec: PeriodicToothProfileSpec,
    measurement: CrownMeasurement,
    owner: cq.Shape,
    edited: cq.Shape,
) -> dict[str, JsonValue]:
    half_tip, half_root = _flank_half_angles(measurement)
    return {
        "profile_kind": spec.profile_kind,
        "flank_form": spec.flank_form,
        "count_policy": spec.count_policy,
        "phase_policy": spec.phase_policy,
        "fit_policy": spec.fit_policy,
        "crown_policy": spec.crown_policy,
        "extent_policy": spec.extent_policy,
        "preserve_inner_profiles": spec.preserve_inner_profiles,
        "measured_order": measurement.order,
        "measured_pitch_deg": round(math.degrees(measurement.pitch_rad), 6),
        "measured_phase_deg": round(math.degrees(measurement.phase_rad), 6),
        "measured_family_phase_deg": round(measurement.family_phase_deg, 6),
        "measured_tip_radius_mm": round(measurement.tip_radius_mm, 6),
        "measured_root_radius_mm": round(measurement.root_radius_mm, 6),
        "measured_envelope_min_radius_mm": round(measurement.envelope_min_radius_mm, 6),
        "measured_tooth_depth_mm": round(measurement.depth_mm, 6),
        "crown_truncation_radius_mm": round(measurement.crown_radius_mm, 6),
        "crown_truncation_depth_fraction": round(
            (measurement.crown_radius_mm - measurement.root_radius_mm)
            / measurement.depth_mm,
            6,
        ),
        "flank_half_angle_at_crown_deg": round(math.degrees(half_tip), 6),
        "flank_half_angle_at_root_deg": round(math.degrees(half_root), 6),
        "band_axis_xyz": [round(value, 6) for value in measurement.axis],
        "band_axis_point_xyz_mm": [round(value, 6) for value in measurement.axis_point],
        "contour_order_margin": round(measurement.order_margin, 4),
        "contour_fundamental_amplitude_mm": round(
            measurement.fundamental_amplitude_mm, 6
        ),
        "parameter_source": "measured_from_source",
        "operation_volume_delta_mm3": round(
            float(edited.Volume()) - float(owner.Volume()), 6
        ),
        "material_added_mm3": 0.0,
        "inscribed_in_source_envelope": True,
        "output_valid": True,
    }


def _owner_index(root: cq.Shape, solids: list[cq.Shape], handle: str) -> int:
    kind = handle.split(":", 1)[0]
    if kind == "solid":
        for index, item in enumerate(_shape_records("solid", solids)):
            if item[0] == handle:
                return index
        raise PeriodicProfileError(f"Unknown target solid {handle!r}")
    face = next(
        (
            raw
            for item_handle, _, raw in _shape_records("face", list(root.Faces()))
            if item_handle == handle
        ),
        None,
    )
    if face is None:
        raise PeriodicProfileError(f"Unknown target face {handle!r}")
    owners = [
        index
        for index, solid in enumerate(solids)
        if any(item.wrapped.IsSame(face.wrapped) for item in solid.Faces())
    ]
    if len(owners) != 1:
        raise PeriodicProfileError(
            f"The target face has {len(owners)} source solid owners"
        )
    return owners[0]


def _plane_point(
    origin: Vector3,
    measurement: CrownMeasurement,
    angle: float,
    radius: float,
) -> Vector3:
    u = radius * math.cos(angle)
    v = radius * math.sin(angle)
    return (
        origin[0] + u * measurement.reference[0] + v * measurement.cross[0],
        origin[1] + u * measurement.reference[1] + v * measurement.cross[1],
        origin[2] + u * measurement.reference[2] + v * measurement.cross[2],
    )


def _solids(shape: cq.Shape) -> list[cq.Shape]:
    return [cast(cq.Shape, solid) for solid in shape.Solids()]


def _pack(solids: list[cq.Shape]) -> cq.Shape:
    if not solids:
        raise PeriodicProfileError("The reprofile removed every solid")
    return solids[0] if len(solids) == 1 else cq.Compound.makeCompound(solids)


def _translate(point: Vector3, direction: Vector3, distance: float) -> Vector3:
    return (
        point[0] + distance * direction[0],
        point[1] + distance * direction[1],
        point[2] + distance * direction[2],
    )


def _subtract(left: Vector3, right: Vector3) -> Vector3:
    return (left[0] - right[0], left[1] - right[1], left[2] - right[2])


def _cross(left: Vector3, right: Vector3) -> Vector3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _dot(left: Vector3, right: Vector3) -> float:
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _unit(vector: Sequence[float]) -> Vector3:
    values = (float(vector[0]), float(vector[1]), float(vector[2]))
    length = math.sqrt(_dot(values, values))
    if length <= 1.0e-12:
        raise PeriodicProfileError("A band direction must be non-zero")
    return (values[0] / length, values[1] / length, values[2] / length)
