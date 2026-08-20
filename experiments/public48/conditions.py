"""Named Public-48 harness conditions."""

from __future__ import annotations

import os
from typing import cast

from collections.abc import Callable

from src.harnesses.neuralcad.active_perception import ActivePerception
from src.harnesses.neuralcad.active_perception_models import OpenAIFocusJudge
from src.harnesses.neuralcad.focused_views import TargetFitFocusRenderer
from src.harnesses.neuralcad.live_models import (
    OpenAIModel,
    OpenAIPlanner,
    OpenAIVisualReviewer,
    provider_api_key_names,
)
from src.harnesses.neuralcad.models import InteractionPolicy
from src.harnesses.neuralcad.runner import Harness
from src.harnesses.neuralcad.routes.base import Route
from src.harnesses.neuralcad.routes.passthrough import PassthroughRoute
from src.harnesses.neuralcad.routes.cross_review import OpenAICrossRouteReviewer
from src.harnesses.neuralcad.routes.script import OpenAIScriptModel, ScriptRoute
from src.harnesses.neuralcad.routes.typed import TypedRoute
from src.harnesses.neuralcad.semantic_discovery import (
    GenericSemanticCandidateExpander,
    SemanticTargetDiscovery,
)
from src.harnesses.neuralcad.semantic_interpretation_models import (
    OpenAISemanticInterpreter,
)

HarnessBuilder = Callable[[str | None, frozenset[str]], Harness]
# One knob for a whole-harness model ablation: NEURALCAD_MODEL_ID replaces the
# model on every adapter, including the script route, so a run measures one model
# end to end rather than a mixture. Unset, the production model is used.
_MODEL_OVERRIDE = os.environ.get("NEURALCAD_MODEL_ID", "").strip()
M28_MODEL: OpenAIModel = cast("OpenAIModel", _MODEL_OVERRIDE or "gpt-5.6-terra")
CONFIGURABLE_ROUTE_NAMES = ("typed_focused", "typed_direct", "script")
CONDITION_ROUTE_NAMES = {
    "portfolio_offline": frozenset({"typed_direct"}),
    "portfolio_full": frozenset(CONFIGURABLE_ROUTE_NAMES),
    "portfolio_normalized": frozenset(CONFIGURABLE_ROUTE_NAMES),
    "portfolio_full_reviewed": frozenset(CONFIGURABLE_ROUTE_NAMES),
    "portfolio_argus": frozenset(CONFIGURABLE_ROUTE_NAMES),
}


def _missing_key_message(condition: str) -> str:
    """Name the key the active provider actually needs, not a fixed variable."""

    return f"{condition} requires " + " or ".join(provider_api_key_names())


def build_m28_replay(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Reproduce the frozen M28 harness configuration."""

    _reject_disabled_routes("m28_replay", disabled_routes)
    if api_key is None:
        raise ValueError(_missing_key_message("m28_replay"))
    model = M28_MODEL
    planner = OpenAIPlanner(
        api_key,
        model=model,
        reasoning_effort="medium",
        inventory_mode="compact",
        output_schema="auto",
    )
    return Harness(
        planner=planner,
        max_attempts=1,
        execute=True,
        semantic_discovery=SemanticTargetDiscovery(
            OpenAISemanticInterpreter(
                api_key,
                model=model,
                reasoning_effort="medium",
            ),
            GenericSemanticCandidateExpander(),
            render_width_px=700,
            render_height_px=700,
        ),
        perception=ActivePerception(
            OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="low",
                stage="scout",
            ),
            TargetFitFocusRenderer(max_views=3),
            confirmation_judge=OpenAIFocusJudge(
                api_key,
                model=model,
                reasoning_effort="low",
                stage="confirmation",
            ),
            max_hypotheses=3,
            max_focus_views=3,
            scout_samples=3,
            confirmation_samples=1,
        ),
        interaction_policy=InteractionPolicy(enabled=False, max_variants=2),
        certification_repair=False,
    )


def build_observe_only(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Build the fully offline observation-only condition."""

    _reject_disabled_routes("observe_only", disabled_routes)
    del api_key
    return Harness(planner=None)


def build_portfolio_offline(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Run the no-key route attribution control with a publication floor."""

    del api_key
    typed_direct = TypedRoute(
        name="typed_direct",
        harness=Harness(
            planner=None,
            max_attempts=2,
            execute=True,
        ),
        requires_canonical_views=False,
    )
    return Harness(
        routes=_enabled_routes(
            (typed_direct, PassthroughRoute()),
            disabled_routes,
        )
    )


def _portfolio_full_routes(
    api_key: str,
    *,
    normalize_plans: bool = False,
) -> tuple[TypedRoute, TypedRoute, ScriptRoute, PassthroughRoute]:
    model = M28_MODEL
    typed_focused = TypedRoute(
        name="typed_focused",
        harness=Harness(
            planner=OpenAIPlanner(
                api_key,
                model=model,
                reasoning_effort="medium",
                inventory_mode="compact",
                output_schema="auto",
            ),
            max_attempts=1,
            execute=True,
            semantic_discovery=SemanticTargetDiscovery(
                OpenAISemanticInterpreter(
                    api_key,
                    model=model,
                    reasoning_effort="medium",
                ),
                GenericSemanticCandidateExpander(),
                render_width_px=700,
                render_height_px=700,
            ),
            perception=ActivePerception(
                OpenAIFocusJudge(
                    api_key,
                    model=model,
                    reasoning_effort="low",
                    stage="scout",
                ),
                TargetFitFocusRenderer(max_views=3),
                confirmation_judge=OpenAIFocusJudge(
                    api_key,
                    model=model,
                    reasoning_effort="low",
                    stage="confirmation",
                ),
                max_hypotheses=3,
                max_focus_views=3,
                scout_samples=3,
                confirmation_samples=1,
            ),
            interaction_policy=InteractionPolicy(enabled=False, max_variants=2),
            certification_repair=False,
            normalize_plans=normalize_plans,
        ),
    )
    typed_direct = TypedRoute(
        name="typed_direct",
        harness=Harness(
            planner=OpenAIPlanner(api_key, model=model),
            reviewer=OpenAIVisualReviewer(api_key, model=model),
            max_attempts=2,
            execute=True,
            normalize_plans=normalize_plans,
        ),
    )
    return (
        typed_focused,
        typed_direct,
        ScriptRoute(OpenAIScriptModel(api_key, model=M28_MODEL)),
        PassthroughRoute(),
    )


def build_portfolio_full(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Register the paid four-route portfolio without running it eagerly."""

    if api_key is None:
        raise ValueError(_missing_key_message("portfolio_full"))
    return Harness(
        routes=_enabled_routes(_portfolio_full_routes(api_key), disabled_routes)
    )


def build_portfolio_normalized(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Register the full portfolio with audited plan normalization enabled."""

    if api_key is None:
        raise ValueError(_missing_key_message("portfolio_normalized"))
    return Harness(
        routes=_enabled_routes(
            _portfolio_full_routes(api_key, normalize_plans=True),
            disabled_routes,
        )
    )


def build_portfolio_full_reviewed(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Run the same four routes with one route-neutral review per candidate."""

    if api_key is None:
        raise ValueError(_missing_key_message("portfolio_full_reviewed"))
    return Harness(
        routes=_enabled_routes(_portfolio_full_routes(api_key), disabled_routes),
        cross_route_reviewer=OpenAICrossRouteReviewer(api_key, model=M28_MODEL),
    )


def build_portfolio_argus(
    api_key: str | None,
    disabled_routes: frozenset[str] = frozenset(),
) -> Harness:
    """Run every landed ARGUS layer at once: the production configuration.

    This is the only condition that combines all three, which prior conditions
    each supplied in isolation:

    * ``normalize_plans`` -- repair planner payloads the harness can derive
      instead of rejecting them (``portfolio_normalized``).
    * ``cross_route_reviewer`` -- one route-neutral visual verdict per candidate,
      so selection ranks on observed change rather than on route order
      (``portfolio_full_reviewed``).
    * ``decompose_requests`` -- split a multi-clause request into ordered steps
      and checkpoint each one, so a request that fails on clause 3 still
      publishes the work done for clauses 1 and 2.
    """

    if api_key is None:
        raise ValueError(_missing_key_message("portfolio_argus"))
    return Harness(
        routes=_enabled_routes(
            _portfolio_full_routes(api_key, normalize_plans=True),
            disabled_routes,
        ),
        cross_route_reviewer=OpenAICrossRouteReviewer(api_key, model=M28_MODEL),
        decompose_requests=True,
    )


def _enabled_routes(
    routes: tuple[Route, ...],
    disabled_routes: frozenset[str],
) -> tuple[Route, ...]:
    available = {route.name for route in routes if route.name != "passthrough"}
    unknown = disabled_routes - available
    if unknown:
        raise ValueError(
            "Routes are not configurable for this condition: "
            + ", ".join(sorted(unknown))
        )
    return tuple(route for route in routes if route.name not in disabled_routes)


def _reject_disabled_routes(
    condition: str,
    disabled_routes: frozenset[str],
) -> None:
    if disabled_routes:
        raise ValueError(
            f"Condition {condition} has no configurable routes: "
            + ", ".join(sorted(disabled_routes))
        )


CONDITIONS: dict[str, HarnessBuilder] = {
    "m28_replay": build_m28_replay,
    "observe_only": build_observe_only,
    "portfolio_offline": build_portfolio_offline,
    "portfolio_full": build_portfolio_full,
    "portfolio_normalized": build_portfolio_normalized,
    "portfolio_full_reviewed": build_portfolio_full_reviewed,
    "portfolio_argus": build_portfolio_argus,
}

LIVE_MODEL_CONDITIONS = frozenset(
    {
        "m28_replay",
        "portfolio_full",
        "portfolio_normalized",
        "portfolio_full_reviewed",
        "portfolio_argus",
    }
)
COLOR_VIEW_CONDITIONS = frozenset(
    {
        "portfolio_full",
        "portfolio_normalized",
        "portfolio_full_reviewed",
        "portfolio_argus",
    }
)
