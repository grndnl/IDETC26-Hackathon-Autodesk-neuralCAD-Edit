"""Source-only route filtering, ranking, and mesh comparison."""

from __future__ import annotations

import math
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .models import (
    CandidateDisposition,
    CrossRouteVerdict,
    Operation,
    RouteStatus,
    RouteTrial,
)
from .unrequested_growth import GrowthAssessment, assess_growth

_DISPOSITION_PRIORITY = {
    CandidateDisposition.CERTIFIED: 4,
    CandidateDisposition.BEST_EFFORT: 3,
    CandidateDisposition.PARTIAL: 2,
    CandidateDisposition.SOURCE_FALLBACK: 1,
    CandidateDisposition.NONE: 0,
}
_ROUTE_PRIORITY = {
    "typed_focused": 4,
    "typed_direct": 3,
    "script": 2,
    "passthrough": 1,
}
_VISUAL_PRIORITY = {
    CrossRouteVerdict.APPLIED: 5,
    CrossRouteVerdict.PARTIAL: 4,
    CrossRouteVerdict.UNKNOWN: 3,
    CrossRouteVerdict.ABSENT: 2,
    CrossRouteVerdict.WRONG_FEATURE: 1,
}

SelectionRule = Literal[
    "visual_verdict",
    "disposition",
    "predicates",
    "magnitude_tiebreak",
    "route_priority",
]

ExpectedChangeBand = Literal["large", "moderate", "small", "unclassified"]

# Volumetric-F1 floor per expected-change band. ``source_similarity`` is the
# volumetric F1 between the source mesh and the candidate mesh, so the floor is
# the smallest source overlap a candidate may retain and still be considered a
# plausible answer to *this* request.
#
# The numbers are the widest gaps measured on the Public-48 merged run
# (``experiments/public48/artifacts/final48_merged``) between candidates that
# beat the no-op baseline post hoc and candidates that did not. Per band, the
# lowest *useful* and the highest *useless* observed similarity were:
#
# - large:    useful 0.2434 (request 18, gpt-5.2 baseline, Diff F1 0.2387) and
#             0.3002 (request 18, script route, Diff F1 0.2926);
#             useless 0.0000 (request 36 "Scale the part 10x", Diff F1 0.0).
#             0.20 separates them and still rejects a runaway rebuild.
# - moderate: useful 0.3655 (request 35, typed routes, Diff F1 0.9998);
#             useless 0.2331 (request 32, script route, Diff F1 0.0320).
#             0.30 is the largest floor that keeps every measured useful
#             moderate candidate. Similarity separates this band weakly:
#             request 35's *worst* candidate sits at 0.3680, above its two best
#             at 0.3655, so the floor can only be a runaway guard here.
# - small:    useful 0.9707 (request 34, script route, Diff F1 0.5816);
#             useless 0.6334 (request 34, typed_focused, Diff F1 0.0429).
#             No correct edge-finish candidate anywhere in the run fell below
#             0.9377, so 0.85 keeps ~9% headroom and still rejects the rebuild.
#
# An unmatched request keeps the historical 0.60 default: no band was measured
# for it, so the filter must not become either stricter or looser by guessing.
_EXPECTED_CHANGE_FLOORS: Mapping[ExpectedChangeBand, float] = {
    "large": 0.20,
    "moderate": 0.30,
    "small": 0.85,
    "unclassified": 0.60,
}

# A plan that itself declares a scale, a mirror, a merge, or a volume change
# above 40% keeps the pre-existing escape hatch. It is applied as a *minimum*
# with the request-derived floor so this rule can only loosen, never tighten.
_DECLARED_LARGE_MAGNITUDE_FLOOR = 0.30

# Cues that a correct answer necessarily rebuilds a large fraction of the part.
# Every entry is present in the Public-48 request texts; the measured example is
# named beside it.
_LARGE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Request 36 "Scale the part 10x".
    ("scale_whole_part", re.compile(r"\bscale\s+(?:the|this|it|up|down|by|\d)")),
    # Request 31 "Mirror the part ... Merge the mirrored part ... one body";
    # its correct answer measured 0.6666 source similarity at Diff F1 1.0.
    ("mirror_body", re.compile(r"\bmirror(?:ed|ing)?\b")),
    # Requests 6 and 18 "Make the part symmetrical ..." / "make this part symmetric".
    (
        "make_symmetric",
        re.compile(
            r"\b(?:make|makes|made|making|be|become|is|are)\b[^.;]{0,60}\bsymmetr"
        ),
    ),
    # Request 18 "Delete all chamfers and radii"; request 44 "Remove the largest
    # radius that is all around the part".
    (
        "remove_whole_class",
        re.compile(
            r"\b(?:delete|remove|strip|clear|eliminate)\b[^.;]{0,40}\b(?:all|every|any)\b"
        ),
    ),
    # Requests 3, 29, 30 and 48 replace a whole profile, tooth form, or plug.
    (
        "replace_whole_class",
        re.compile(
            r"\b(?:convert|change|replace|turn|swap)\b[^.;]{0,80}"
            r"\b(?:into|to|for|by|with)\b[^.;]{0,80}"
            r"\b(?:profile|shape|type|teeth|plug|design|geometry|form|version|system)\b"
        ),
    ),
)

# Nouns that name a constructed or removed feature rather than an edge finish.
# The vocabulary is taken from the 48 public request texts.
_MODERATE_FEATURE_NOUNS = frozenset(
    """
    bearing bearings blade blades boss bosses button buttons cap caps cover covers
    cutout cutouts cylinder cylinders draft drafts feature features flange flanges
    handle handles head heads hole holes leg legs lever levers mechanism mount
    mounting opening openings pattern pin pins plateau plug pocket pockets port
    ports rib ribs rod rods screw screws slot slots stand structure switch switches
    tab tabs teeth text thread threads tooth wall walls
    """.split()
)
_MODERATE_VERBS = re.compile(
    r"\b(?:add|adds|added|adding|apply|change|changes|changing|convert|create"
    r"|creates|creating|cut|cuts|delete|design|designs|extend|insert|inserts"
    r"|make|makes|multiply|offset|prolong|remove|removes|replace)\b"
)

# Residual cues: an edge finish or an explicit dimensional shift, and nothing
# structural. Both change a negligible fraction of the part volume.
_SMALL_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "edge_finish",
        re.compile(
            r"\b(?:fillet|fillets|chamfer|chamfers|round|rounds|rounded|rounding"
            r"|radius|radii|groove|grooves)\b"
        ),
    ),
    (
        "dimension_shift",
        re.compile(
            r"\b(?:reduce|reduced|increase|prolong|extend|shorten|raise|lower"
            r"|shift|move|offset|taller|shallower|deeper|thinner|thicker)\b"
            r"[^.;]{0,60}\b\d"
        ),
    ),
)
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True, slots=True)
class ExpectedChange:
    """The magnitude band one request's own wording implies for a correct edit."""

    band: ExpectedChangeBand
    floor: float
    rule: str
    evidence: str

    def as_record(self) -> dict[str, object]:
        """Return the auditable form written into ``portfolio.json``."""

        return {
            "band": self.band,
            "floor": self.floor,
            "rule": self.rule,
            "evidence": self.evidence,
        }


def classify_expected_change(
    request_text: str | None,
    *,
    default_floor: float = 0.60,
) -> ExpectedChange:
    """Classify how much of the part a correct answer to ``request_text`` may change.

    The band is an *upper tolerance* on divergence from the source, never a
    requirement: classifying a request as ``large`` only permits a big change,
    it never demands one. The errors are therefore asymmetric. Calling a large
    request ``small`` discards a correct edit and scores 0.0 on every metric,
    while calling a small request ``large`` merely leaves the filter as weak as
    an unclassified request. The rules below are ordered to prefer the
    permissive mistake: ``large`` cues win, ``moderate`` is the default for any
    request that names a constructed or removed feature, and ``small`` applies
    only as a residual for requests that mention nothing structural at all.

    Returns ``unclassified`` with ``default_floor`` when no cue matches, so an
    unrecognised request keeps exactly the historical behaviour.
    """

    if not request_text or not request_text.strip():
        return ExpectedChange(
            band="unclassified",
            floor=default_floor,
            rule="no_request_text",
            evidence="",
        )
    text = " ".join(request_text.split()).casefold()
    for rule, pattern in _LARGE_CUES:
        match = pattern.search(text)
        if match is not None:
            return ExpectedChange(
                band="large",
                floor=_EXPECTED_CHANGE_FLOORS["large"],
                rule=rule,
                evidence=match.group(0),
            )
    nouns = sorted(set(_WORD.findall(text)) & _MODERATE_FEATURE_NOUNS)
    if nouns and _MODERATE_VERBS.search(text) is not None:
        return ExpectedChange(
            band="moderate",
            floor=_EXPECTED_CHANGE_FLOORS["moderate"],
            rule="feature_construction",
            evidence=", ".join(nouns[:4]),
        )
    for rule, pattern in _SMALL_CUES:
        match = pattern.search(text)
        if match is not None:
            return ExpectedChange(
                band="small",
                floor=_EXPECTED_CHANGE_FLOORS["small"],
                rule=rule,
                evidence=match.group(0),
            )
    return ExpectedChange(
        band="unclassified",
        floor=default_floor,
        rule="no_cue",
        evidence="",
    )


@dataclass(frozen=True, slots=True)
class PortfolioSelection:
    """Selected route plus the complete source-only ranking rationale."""

    winner: RouteTrial
    deciding_rule: SelectionRule
    ranking: tuple[dict[str, object], ...]
    expected_change: ExpectedChange


def select_best(
    trials: Sequence[RouteTrial],
    *,
    request_text: str | None = None,
    magnitude_floor: float = 0.60,
) -> RouteTrial:
    """Select one produced route using only source-derived evidence."""

    return rank_portfolio(
        trials,
        request_text=request_text,
        magnitude_floor=magnitude_floor,
    ).winner


def rank_portfolio(
    trials: Sequence[RouteTrial],
    *,
    request_text: str | None = None,
    magnitude_floor: float = 0.60,
) -> PortfolioSelection:
    """Rank produced routes and retain an auditable reason for the winner.

    ``request_text`` is the requester's own instruction. It selects the
    expected-change band that sets the magnitude floor; ``magnitude_floor``
    remains the floor for a request whose wording matches no band.

    Two independent filters drop a produced candidate. The magnitude floor asks
    whether the candidate kept enough of the source; the unrequested-growth
    postcondition in :mod:`.unrequested_growth` asks whether it put material
    outside the source's own bounding box with nothing in the request or the
    plan asking for the part to get bigger. Both leave the passthrough fallback
    in place, so a request whose only candidates are implausible ships the
    source instead of an implausible answer.
    """

    expected_change = classify_expected_change(
        request_text,
        default_floor=magnitude_floor,
    )
    produced = [trial for trial in trials if trial.status == RouteStatus.PRODUCED]
    growth = {id(trial): _growth_assessment(trial, request_text) for trial in produced}
    retained = [
        trial
        for trial in produced
        if (
            trial.source_similarity is None
            or not math.isfinite(trial.source_similarity)
            or trial.source_similarity >= _effective_floor(trial, expected_change)
        )
        and not growth[id(trial)].unwarranted
    ]
    if not retained:
        passthrough = next(
            (
                trial
                for trial in trials
                if trial.route == "passthrough" and trial.status == RouteStatus.PRODUCED
            ),
            None,
        )
        if passthrough is None:
            raise ValueError("A produced passthrough trial is required")
        winner = passthrough
        deciding_rule: SelectionRule = "route_priority"
    else:
        winner, deciding_rule = _winner_and_rule(retained)
    ordered = sorted(retained, key=_rank, reverse=True)
    ranks = {id(trial): index for index, trial in enumerate(ordered, start=1)}
    retained_ids = {id(trial) for trial in retained}
    ranking = tuple(
        _ranking_rationale(
            trial,
            winner=winner,
            deciding_rule=deciding_rule,
            retained=id(trial) in retained_ids,
            rank=ranks.get(id(trial)),
            expected_change=expected_change,
            growth=growth.get(id(trial)),
        )
        for trial in trials
    )
    return PortfolioSelection(
        winner=winner,
        deciding_rule=deciding_rule,
        ranking=ranking,
        expected_change=expected_change,
    )


def mesh_volumetric_f1(stl_a: Path, stl_b: Path) -> float:
    """Compute repository volumetric F1 directly from two STL paths."""

    import numpy as np
    import open3d as o3d

    from src.utils import evals_diff

    meshes = [o3d.io.read_triangle_mesh(str(path)) for path in (stl_a, stl_b)]
    if any(len(mesh.vertices) == 0 for mesh in meshes):
        return float("nan")
    voxel_size, min_bound, max_bound = evals_diff._shared_voxel_frame(
        meshes,
        size_meshes=[meshes[0]],
    )
    if voxel_size <= 0:
        return float("nan")
    dimensions = evals_diff._grid_dims(voxel_size, min_bound, max_bound)
    if np.prod(dimensions, dtype=float) > evals_diff._MAX_GRID_VOXELS:
        return 0.0
    masks = [
        evals_diff._occupancy_mask(
            mesh,
            voxel_size,
            min_bound,
            max_bound,
            dimensions,
        )
        for mesh in meshes
    ]
    return evals_diff._f1_from_masks(masks[0], masks[1])


def publish_route_candidates(
    trials: Sequence[RouteTrial],
    output_dir: Path,
) -> tuple[RouteTrial, ...]:
    """Copy every produced STEP/STL into the stable portfolio candidate set."""

    output_dir.mkdir(parents=True, exist_ok=False)
    published: list[RouteTrial] = []
    for trial in trials:
        if trial.status != RouteStatus.PRODUCED:
            published.append(trial)
            continue
        if trial.candidate_step is None:
            raise ValueError(f"Produced route {trial.route!r} has no candidate STEP")
        source_step = Path(trial.candidate_step).expanduser().resolve()
        if not source_step.is_file():
            raise FileNotFoundError(source_step)
        destination_step = output_dir / f"{trial.route}.step"
        shutil.copyfile(source_step, destination_step)
        destination_stl = output_dir / f"{trial.route}.stl"
        source_stl = (
            Path(trial.candidate_stl).expanduser().resolve()
            if trial.candidate_stl is not None
            else None
        )
        if source_stl is not None and source_stl.is_file():
            shutil.copyfile(source_stl, destination_stl)
        else:
            import cadquery as cq

            from src.utils.mesh_export import export_stl

            imported = cq.importers.importStep(str(destination_step))
            export_stl(imported, destination_stl)
        if not destination_stl.is_file():
            raise RuntimeError(f"Could not publish STL for route {trial.route!r}")
        published.append(
            trial.model_copy(
                update={
                    "candidate_step": str(destination_step),
                    "candidate_stl": str(destination_stl),
                }
            )
        )
    return tuple(published)


def _rank(trial: RouteTrial) -> tuple[float, ...]:
    return tuple(component for _, key in _RANKING_LEVELS for component in key(trial))


def _visual_verdict(trial: RouteTrial) -> CrossRouteVerdict:
    return (
        CrossRouteVerdict.ABSENT
        if trial.route == "passthrough"
        else trial.visual_verdict
    )


def _obligation_ratio(trial: RouteTrial) -> float:
    return (
        trial.obligation_executed / trial.obligation_total
        if trial.obligation_total
        else 0.0
    )


def _magnitude_rank(trial: RouteTrial) -> float:
    return (
        -trial.source_similarity
        if trial.source_similarity is not None
        and math.isfinite(trial.source_similarity)
        else -math.inf
    )


_RANKING_LEVELS: tuple[
    tuple[SelectionRule, Callable[[RouteTrial], tuple[float, ...]]], ...
] = (
    (
        "visual_verdict",
        lambda trial: (float(_VISUAL_PRIORITY[_visual_verdict(trial)]),),
    ),
    (
        "disposition",
        lambda trial: (float(_DISPOSITION_PRIORITY[trial.disposition]),),
    ),
    (
        "predicates",
        lambda trial: (
            float(trial.hard_predicates_passed),
            _obligation_ratio(trial),
        ),
    ),
    ("magnitude_tiebreak", lambda trial: (_magnitude_rank(trial),)),
    (
        "route_priority",
        lambda trial: (float(_ROUTE_PRIORITY.get(trial.route, 0)),),
    ),
)


def _winner_and_rule(
    retained: Sequence[RouteTrial],
) -> tuple[RouteTrial, SelectionRule]:
    narrowed = list(retained)
    if len(narrowed) == 1:
        return narrowed[0], "route_priority"
    for rule, key in _RANKING_LEVELS:
        best = max(key(trial) for trial in narrowed)
        narrowed = [trial for trial in narrowed if key(trial) == best]
        if len(narrowed) == 1:
            return narrowed[0], rule
    return narrowed[0], "route_priority"


def _effective_floor(trial: RouteTrial, expected_change: ExpectedChange) -> float:
    """Combine the request-derived band with the plan's own magnitude declaration.

    The declared-magnitude escape hatch is applied as a minimum, so a plan that
    declares a scale, a mirror, a merge, or a volume change above 40% can only
    loosen the request-derived floor and never tighten it.
    """

    if _declares_large_magnitude(trial):
        return min(expected_change.floor, _DECLARED_LARGE_MAGNITUDE_FLOOR)
    return expected_change.floor


def _growth_assessment(
    trial: RouteTrial,
    request_text: str | None,
) -> GrowthAssessment:
    """Measure one produced candidate's departure from the source envelope."""

    result = trial.result
    snapshot = result.snapshot if result is not None else None
    return assess_growth(
        source_bbox=snapshot.summary.bbox if snapshot is not None else None,
        candidate_step=trial.candidate_step,
        request_text=request_text,
        result=result,
    )


def _ranking_rationale(
    trial: RouteTrial,
    *,
    winner: RouteTrial,
    deciding_rule: SelectionRule,
    retained: bool,
    rank: int | None,
    expected_change: ExpectedChange,
    growth: GrowthAssessment | None,
) -> dict[str, object]:
    declares_large = _declares_large_magnitude(trial)
    floor = _effective_floor(trial, expected_change)
    drop_reason = None
    if trial.status != RouteStatus.PRODUCED:
        drop_reason = "status_not_produced"
    elif growth is not None and growth.unwarranted:
        drop_reason = "unwarranted_bounding_box_growth"
    elif not retained:
        drop_reason = "source_similarity_below_magnitude_floor"
    is_winner = trial is winner
    return {
        "route": trial.route,
        "status": trial.status.value,
        "retained": retained,
        "drop_reason": drop_reason,
        "rank": rank,
        "verdict": _visual_verdict(trial).value,
        "visual_evidence": trial.visual_evidence,
        "disposition": trial.disposition.value,
        "predicates": {
            "hard_passed": trial.hard_predicates_passed,
            "hard_total": trial.hard_predicates_total,
        },
        "obligations": {
            "executed": trial.obligation_executed,
            "total": trial.obligation_total,
            "ratio": _obligation_ratio(trial),
        },
        "source_similarity": trial.source_similarity,
        "magnitude_floor": floor,
        "expected_change": {
            **expected_change.as_record(),
            "plan_declares_large_magnitude": declares_large,
        },
        "unrequested_growth": None if growth is None else growth.as_record(),
        "winner": is_winner,
        "winner_decided_by": deciding_rule if is_winner else None,
    }


def _declares_large_magnitude(trial: RouteTrial) -> bool:
    result = trial.result
    if result is None or result.plan is None:
        return False
    if any(
        step.operation in {Operation.SCALE, Operation.MIRROR}
        or _declares_merge(step.parameters)
        for step in result.plan.steps
    ):
        return True
    source_volume = (
        result.snapshot.summary.volume_mm3 if result.snapshot is not None else None
    )
    if result.edit_contract is not None and any(
        _declared_volume_fraction(
            {parameter.name: parameter.value},
            source_volume,
        )
        > 0.40
        for parameter in result.edit_contract.parameters
    ):
        return True
    return any(
        _declared_volume_fraction(step.parameters, source_volume) > 0.40
        for step in result.plan.steps
    )


def _declared_volume_fraction(
    parameters: Mapping[str, object],
    source_volume_mm3: float | None,
) -> float:
    for name in ("volume_change_fraction", "declared_volume_change_fraction"):
        value = parameters.get(name)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return abs(float(value))
    for name in ("volume_change_percent", "declared_volume_change_percent"):
        value = parameters.get(name)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return abs(float(value)) / 100.0
    if source_volume_mm3 is not None and source_volume_mm3 > 0.0:
        for name in (
            "volume_change_mm3",
            "declared_volume_change_mm3",
            "expected_volume_change_mm3",
        ):
            value = parameters.get(name)
            if isinstance(value, int | float) and not isinstance(value, bool):
                return abs(float(value)) / source_volume_mm3
        for name in ("target_volume_mm3", "declared_target_volume_mm3"):
            value = parameters.get(name)
            if isinstance(value, int | float) and not isinstance(value, bool):
                return abs(float(value) - source_volume_mm3) / source_volume_mm3
    return 0.0


def _declares_merge(parameters: Mapping[str, object]) -> bool:
    return any(
        isinstance(value, str) and value.casefold().startswith("merge")
        for name, value in parameters.items()
        if name
        in {"mode", "operation", "composition", "result_policy", "semantic_kind"}
    )
