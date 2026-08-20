"""Live model adapters for source-only planning and visual candidate review."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

import httpx
from openai import APITimeoutError, OpenAI
from pydantic import Field, JsonValue, model_validator

from .capabilities import CAPABILITY_REGISTRY, capability_prompt
from .certification import CandidateReviewPacket
from .models import (
    CandidateReview,
    CheckIssue,
    EditStep,
    EditTask,
    GroundedEditTask,
    IntentDraftProposal,
    Operation,
    PlanDraft,
    PlannerMetadata,
    SceneSnapshot,
    StrictModel,
)
from .plan_normalization import Normalization, normalize_plan_payload
from .planner_evidence import (
    InventoryMode,
    PlannerPromptEvidence,
    build_planner_prompt_evidence,
)
from .trace import canonical_sha256, file_sha256

OpenAIModel = Literal["gpt-5.6-terra", "gpt-5.6-luna"]
OpenAIReviewModel = OpenAIModel
ResolvedPlannerOutputSchema = Literal["plan_draft", "intent_draft_proposal"]
PlannerOutputSchema = Literal["plan_draft", "intent_draft_proposal", "auto"]

DEFAULT_MODEL_READ_TIMEOUT_SECONDS = 120.0
DEFAULT_MODEL_CONNECT_TIMEOUT_SECONDS = 30.0
DEFAULT_MODEL_MAX_RETRIES = 1
READ_TIMEOUT_ENV = "NEURALCAD_MODEL_READ_TIMEOUT_SECONDS"
CONNECT_TIMEOUT_ENV = "NEURALCAD_MODEL_CONNECT_TIMEOUT_SECONDS"
MAX_RETRIES_ENV = "NEURALCAD_MODEL_MAX_RETRIES"

ModelProvider = Literal["openai", "openrouter"]
MODEL_PROVIDER_ENV = "NEURALCAD_MODEL_PROVIDER"
DEFAULT_MODEL_PROVIDER: ModelProvider = "openai"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL_NAMESPACE = "openai"
PROVIDER_API_KEY_NAMES: dict[ModelProvider, tuple[str, ...]] = {
    "openai": ("GPT_API_KEY", "OPENAI_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
}


class ModelCallTimeoutError(TimeoutError):
    """One provider call exceeded its connect or read bound.

    The provider SDK's own timeout type is translated into this error so that a
    bound violation is distinguishable from an unbounded transport failure in
    every recorded :class:`ModelCallRecord`.
    """


def model_read_timeout_seconds(configured: float | None = None) -> float:
    """Resolve the per-call read bound from argument, environment, or default."""

    if configured is not None:
        return _positive_seconds("read timeout", configured)
    return _env_seconds(READ_TIMEOUT_ENV, DEFAULT_MODEL_READ_TIMEOUT_SECONDS)


def model_connect_timeout_seconds(configured: float | None = None) -> float:
    """Resolve the per-call connect bound from argument, environment, or default."""

    if configured is not None:
        return _positive_seconds("connect timeout", configured)
    return _env_seconds(CONNECT_TIMEOUT_ENV, DEFAULT_MODEL_CONNECT_TIMEOUT_SECONDS)


def model_max_retries(configured: int | None = None) -> int:
    """Resolve the bounded provider retry count; never unbounded."""

    if configured is not None:
        if configured < 0:
            raise ValueError("Provider retries cannot be negative")
        return int(configured)
    raw = os.environ.get(MAX_RETRIES_ENV, "").strip()
    if not raw:
        return DEFAULT_MODEL_MAX_RETRIES
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{MAX_RETRIES_ENV} must be an integer, got {raw!r}") from exc
    if value < 0:
        raise ValueError(f"{MAX_RETRIES_ENV} cannot be negative, got {value}")
    return value


def model_call_timeout(
    read_timeout_seconds: float | None = None,
    connect_timeout_seconds: float | None = None,
) -> httpx.Timeout:
    """Build the explicit connect/read/write/pool bound for one provider call."""

    read = model_read_timeout_seconds(read_timeout_seconds)
    connect = model_connect_timeout_seconds(connect_timeout_seconds)
    return httpx.Timeout(read, connect=connect, write=read, pool=connect)


def model_provider(configured: str | None = None) -> ModelProvider:
    """Resolve which transport serves the model identities this harness declares.

    The provider selects a base URL, an API key name, and an id namespace. It
    never selects a different model: ``gpt-5.6-terra`` reached through
    OpenRouter is the same model reached through the direct API.
    """

    raw = (
        configured if configured is not None else os.environ.get(MODEL_PROVIDER_ENV, "")
    )
    return _validated_provider(raw)


def provider_base_url(provider: ModelProvider | None = None) -> str | None:
    """Return the base URL a provider needs, or ``None`` for the direct API."""

    resolved = provider or model_provider()
    return OPENROUTER_BASE_URL if resolved == "openrouter" else None


def provider_model_id(model: str, provider: ModelProvider | None = None) -> str:
    """Map a declared model identity onto the active provider's id namespace.

    Idempotent: an id that already carries a namespace is returned unchanged, so
    an explicitly configured ``openai/gpt-5.5`` is never double-prefixed.
    """

    resolved = provider or model_provider()
    if resolved != "openrouter" or "/" in model:
        return model
    return f"{OPENROUTER_MODEL_NAMESPACE}/{model}"


def provider_api_key_names(provider: ModelProvider | None = None) -> tuple[str, ...]:
    """Name the environment keys that authenticate against the active provider."""

    return PROVIDER_API_KEY_NAMES[provider or model_provider()]


def _validated_provider(raw: str) -> ModelProvider:
    value = raw.strip().lower()
    if not value:
        return DEFAULT_MODEL_PROVIDER
    if value not in PROVIDER_API_KEY_NAMES:
        supported = ", ".join(sorted(PROVIDER_API_KEY_NAMES))
        raise ValueError(
            f"{MODEL_PROVIDER_ENV} must be one of {supported}, got {raw!r}"
        )
    return value


def build_openai_client(
    api_key: str,
    *,
    base_url: str | None = None,
    read_timeout_seconds: float | None = None,
    connect_timeout_seconds: float | None = None,
    max_retries: int | None = None,
) -> OpenAI:
    """Construct an OpenAI client that can never wait without a bound.

    An explicit ``base_url`` always wins; otherwise the active provider decides,
    so every adapter that builds its own client inherits the transport switch.
    """

    options: dict[str, Any] = {
        "api_key": api_key,
        "timeout": model_call_timeout(read_timeout_seconds, connect_timeout_seconds),
        "max_retries": model_max_retries(max_retries),
    }
    resolved_base_url = base_url if base_url is not None else provider_base_url()
    if resolved_base_url is not None:
        options["base_url"] = resolved_base_url
    return OpenAI(**options)


def as_model_call_error(exc: Exception) -> Exception:
    """Translate a provider or transport timeout into ``ModelCallTimeoutError``."""

    if isinstance(exc, ModelCallTimeoutError):
        return exc
    if isinstance(exc, (APITimeoutError, httpx.TimeoutException, TimeoutError)):
        return ModelCallTimeoutError(
            f"Model call exceeded its timeout: {type(exc).__name__}: {exc}"
        )
    return exc


def _positive_seconds(label: str, value: float) -> float:
    number = float(value)
    if number <= 0:
        raise ValueError(f"The {label} must be positive, got {value!r}")
    return number


def _env_seconds(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc
    return _positive_seconds(name, value)


class _ReviewIssueChoice(StrictModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)


class _CandidateReviewChoice(StrictModel):
    """Provider-safe visual verdict without recursive JsonValue fields."""

    decision: Literal["accept", "retry", "reject"]
    summary: str = Field(min_length=1)
    issues: tuple[_ReviewIssueChoice, ...] = ()

    @model_validator(mode="after")
    def require_issues(self) -> _CandidateReviewChoice:
        if self.decision != "accept" and not self.issues:
            raise ValueError("Retry and reject reviews require at least one issue")
        return self


PLANNER_SYSTEM_PROMPT = f"""You are the semantic planner inside a CAD editing harness.
Return exactly one JSON object matching the supplied schema. Do not return markdown.
Use only the edit instruction, source-only CAD inventory, and structured failure feedback.
Never claim execution succeeded and never invent source topology handles or face/edge indices.
Preserve every explicit dimension and constraint from the instruction.
Source images, when attached, are only for semantic target and orientation recognition. Never
estimate a numerical value from pixels; use explicit text values and deterministic inventory data.

The inventory may carry `coaxial_cylinder_families`, `periodic_feature_families`, and
`repeated_solid_families`. These are measured, not estimated. When a request names a relation
between existing features -- connecting, joining, bridging, mating, "both holes", "into the
bearing" -- resolve its endpoints from `coaxial_cylinder_families` before proposing any placement.
When a request reshapes a repeated feature, take its order, pitch and phase from
`periodic_feature_families`. When the repeated feature is an outer band -- round tooth
lobes to straight spur teeth, a scalloped rim to flats -- plan `replace_profile` with
`profile_kind=periodic_teeth` and state no tooth dimension at all; the executor measures order,
phase, tip radius, root radius and crown truncation from the source and applies the profile by
intersection, so it cannot add material. Never use `profile_kind=polygon` for a band of more than
12 repeats: a regular polygon has one radius and would flatten the tooth tips. When a request adds another instance of a repeated feature, take the
axis and angle from `repeated_solid_families.placement_by_added_count`. Never count instances in a
rendered view when one of these blocks states the count.
A grip, anti-slip, knurl, spline, or serration feature on a cylindrical surface runs ALONG the axis, not around it: axial ridges resist rotation, and rotation is what slipping means for a shaft, pin, bore, or sleeve. Cut circumferential rings only when the request names axial retention, pull-out, a retaining ring, or a seal.

A connective feature named between existing features -- a connecting hole, pin, screw, rod, sleeve,
or bridge -- is material filling the space between them, and that space is already empty, so a cut
there removes nothing: add a body along the resolved axis that spans the gap and overlaps the
features it joins into one solid, then cut any opening the request states through the result. Size
that body from the connective feature's own stated dimension plus the least wall that still leaves a
valid solid, not from the diameter of the features it joins, and never exactly on an existing
surface. A plan whose every step is subtractive leaves such a clause unfulfilled. This reading needs
a named connecting feature; a purpose clause such as "for easier assembly", "to improve fit", or "to
prevent slipping" is not one, and neither is removing an interference between two existing parts.

Decompose the instruction into a short obligation ledger before authoring steps. Each independent
requested change, location, dimension, matching relation, and preservation condition that affects
execution is one obligation. Give every executable obligation an O-prefixed ID and map it from one
or more steps through obligation_ids. A planned obligation with no mapped step is invalid. If a
necessary design decision is genuinely unavailable, mark only that obligation blocked, state the
blocker, and ask one concrete clarification question; do not hide it in uncertainties or emit a
placeholder CAD primitive. Never claim that one partial step fulfills a multi-clause request.

{capability_prompt()}

For each executable step, provide target_selector instead of topology handles. Use a marked
feature's view_marker when available. Otherwise combine kind, owner_source_refs, geometry_type,
axis_dimension, center/bounding-box evidence, and a deterministic rank. A single selector must
resolve uniquely; a multiple selector declares count; an all selector deliberately selects every
matching feature. When candidate_target_groups are present, prefer their semantic summaries and
view markers, then set target_selector.candidate_group_ids to the chosen group IDs. Those groups
freeze exact hidden topology members; do not reproduce,
filter, or rank them. Capability binding supplies any hidden source-derived parameters after
selection. Treat each group's compatible_operations as the only allowed hands for that target.
Select and compose catalog operations; never invent
operation names.

When the request names a face by an object-relative word rather than by geometry -- "the
back", "the lower back panel", "the underside" -- set target_selector.named_face_term to that
word instead of guessing coordinates or a rank. It orders faces by how far each outward normal
points that way, how far along that direction the face sits, its area, and whether it opens to
the outside. It requires kind=face, and it replaces rank_by rather than accompanying it.

Candidate-group IDs, source refs, and target choices belong only in target_selector. They are not
design parameters: never repeat them in contract.parameters or contract.free_parameters. A
geometry-grounded contract has no free or unresolved choices. If a genuine discretionary value
remains while interaction is unavailable, use bounded_variants with two or three design-policy
values instead of leaving a blocked or unresolved geometry-grounded contract.
When one step creates or changes the surface needed by a later step, do not reuse the source-frozen
candidate group for that later target. Give the later selector defer_to_runtime=true plus a unique
geometry/rank relation (for example the highest new planar face), so it resolves only after the
checkpoint exists.

A primitive object is one parameter, named `primitive` by create_primitive and `tool` by a boolean,
and it holds its own fields directly with no placement or dimensions wrapper: cylinder and tube take
radius_mm, height_mm, start_xyz_mm (the base-face centre) and axis_xyz; tube adds inner_radius_mm;
box takes min_xyz_mm and size_xyz_mm.

For construct_feature, feature_contract is strict and accepts no descriptive aliases:
- feature_kind: opening|boss|rib|slot|groove|flange|attached_ring
- profile.kind: circle|ring|rectangle|rounded_rectangle|slot|polygon|text. Use radius_mm;
  ring uses outer_radius_mm+inner_radius_mm; rectangle uses width_mm+height_mm; rounded_rectangle
  also uses corner_radius_mm; slot uses length_mm+width_mm; polygon uses sides+diameter_mm;
  attached_ring additionally puts thickness_mm in profile.
- placement.reference_view: front|back|top|bottom|left|right; horizontal: left|center|right;
  vertical: lower|center|upper; margin_policy: none|fixed|equal_side_and_vertical; optional
  frame_policy: strict|host_normal. margin_mm is present only for fixed. attached_ring uses
  attachment_axis=view_horizontal|view_vertical and a positive embed_depth_mm.
  margin_policy is not a general "leave a sensible margin" flag. equal_side_and_vertical
  centres the feature horizontally, so it is accepted only with horizontal=center and
  vertical=lower|upper. To place a feature in a named corner or side, say so with
  horizontal and vertical and leave margin_policy=none.
- all features except attached_ring require extent. extent.policy is blind|through_host|through_all;
  affected_owner_scope is host|intersecting; depth_mm appears only for blind. attached_ring has no
  extent. Use only these field names and enum literals.

Legacy compiler macros remain accepted for the prior platform-hole, spanner-fill, opposite-cover,
all-edge fillet, wheel-slot fillet, lever-extension, and symmetric-button experiments. Prefer the
general catalog plus target_selector for new tasks. Make constraints and success criteria observable
and state unresolved design choices explicitly. An unsupported outcome is valid evidence."""

REVIEW_SYSTEM_PROMPT = """You are the visual-only verification stage of a mechanical CAD editing harness.
Compare all seven matched source/candidate view pairs as views of the same object.
Judge only binary semantic appearance: whether the intended kind of change is visibly present in the
intended region and whether unrelated geometry has an obvious visual regression. Numerical values,
dimensions, counts hidden by occlusion, exact radii, topology, validity, and execution completeness
are checked by deterministic CAD code before this call. Never estimate or re-verify those facts from
pixels. Any spatial or numerical fact named in the passed deterministic checks is authoritative; do
not reverse it from visual impression. You have no target/reference edit and must not assume one.

Return a CandidateReview through the supplied structured-output schema.
- accept: the requested change is clearly present and no material regression is visible.
- retry: the candidate is plausible but an actionable correction is needed.
- reject: the candidate is invalid, unrelated, or cannot reasonably be repaired from the evidence.
For retry or reject, provide concise issue codes and actionable visual messages. Do not use topology
indices or claim a numerical mismatch. Do not accept merely because a plan was generated; inspect the
rendered geometry."""


class ModelCallRecord(StrictModel):
    """Secret-free provider evidence drained into the enclosing harness trace."""

    sequence: int = Field(ge=1)
    provider: Literal["deepseek", "openai", "openrouter"]
    model: str = Field(min_length=1)
    purpose: Literal[
        "planning",
        "candidate_review",
        "target_grounding",
        "semantic_interpretation",
        "script_generation",
        "cross_route_review",
    ]
    stage: (
        Literal[
            "planning",
            "candidate_review",
            "target_grounding",
            "semantic_interpretation",
            "script_generation",
            "cross_route_review",
        ]
        | None
    ) = None
    request_sha256: str = Field(min_length=64, max_length=64)
    system_prompt: str = Field(min_length=1)
    user_prompt: str = Field(min_length=1)
    image_paths: tuple[str, ...] = ()
    image_sha256: tuple[str, ...] = ()
    response_id: str | None = None
    response_text: str | None = None
    raw_response: JsonValue | None = None
    usage: dict[str, JsonValue] = Field(default_factory=dict)
    duration_ms: int = Field(ge=0)
    error: str | None = None
    normalizations: tuple[Normalization, ...] = ()
    """Audited repairs applied to this response before it was strict-parsed.

    The adapter is the first layer that parses a planner response, so a repair it
    applies has no later record: ``runner`` writes
    ``attempt_NN_normalization.json`` from its own pass over an already-parsed
    draft. Publishing the records here keeps a parse-time repair as visible in the
    trace as a runner-time one, and puts it beside the ``response_text`` it was
    applied to.
    """


def load_env_value(env_file: Path, *names: str) -> str:
    """Read the first non-empty named value without mutating process environment."""

    values = _read_env_file(env_file)
    for name in names:
        value = values.get(name, "")
        if value:
            return value
    joined = ", ".join(names)
    raise RuntimeError(f"None of these keys is configured in {env_file}: {joined}")


def load_env_setting(env_file: Path, name: str) -> str:
    """Read one optional non-secret setting, returning ``""`` when it is absent."""

    return _read_env_file(env_file).get(name, "")


def load_model_provider(env_file: Path | None = None) -> ModelProvider:
    """Resolve the provider from the process environment, then from an env file.

    The process environment wins so a single invocation can override the file
    that drives a whole batch; the file supplies the default for runs that are
    configured entirely through ``--env-file``.
    """

    raw = os.environ.get(MODEL_PROVIDER_ENV, "").strip()
    if not raw and env_file is not None:
        raw = load_env_setting(env_file.expanduser().resolve(), MODEL_PROVIDER_ENV)
    return _validated_provider(raw)


def apply_model_provider(env_file: Path | None = None) -> ModelProvider:
    """Publish the resolved provider so forked case processes inherit it.

    Only the provider name, never a key, is written into the environment.
    """

    provider = load_model_provider(env_file)
    os.environ[MODEL_PROVIDER_ENV] = provider
    return provider


def _read_env_file(env_file: Path) -> dict[str, str]:
    if not env_file.is_file():
        raise FileNotFoundError(f"Environment file does not exist: {env_file}")
    values: dict[str, str] = {}
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _dump_sdk_value(value: Any) -> JsonValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_dump_sdk_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _dump_sdk_value(item) for key, item in value.items()}
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump(mode="json", warnings=False)
        except TypeError:
            dumped = model_dump(mode="json")
        return _dump_sdk_value(dumped)
    return str(value)


def _usage_payload(response: Any) -> dict[str, JsonValue]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    dumped = _dump_sdk_value(usage)
    return dumped if isinstance(dumped, dict) else {"value": dumped}


class _RecordedAdapter:
    def __init__(self) -> None:
        self._call_records: list[ModelCallRecord] = []

    def drain_call_records(self) -> tuple[ModelCallRecord, ...]:
        records = tuple(self._call_records)
        self._call_records.clear()
        return records

    def _record(
        self,
        *,
        provider: Literal["deepseek", "openai", "openrouter"],
        model: str,
        purpose: Literal[
            "planning",
            "candidate_review",
            "target_grounding",
            "semantic_interpretation",
            "script_generation",
            "cross_route_review",
        ],
        system_prompt: str,
        user_prompt: str,
        image_paths: tuple[str, ...],
        image_sha256: tuple[str, ...] | None = None,
        started: float,
        response: Any = None,
        response_text: str | None = None,
        error: str | None = None,
        normalizations: tuple[Normalization, ...] = (),
    ) -> None:
        image_hashes = image_sha256 or tuple(
            file_sha256(Path(path)) for path in image_paths
        )
        if len(image_hashes) != len(image_paths):
            raise ValueError("Recorded image hashes must match image paths")
        request_sha = canonical_sha256(
            {
                "provider": provider,
                "model": model,
                "purpose": purpose,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "image_sha256": image_hashes,
            }
        )
        self._call_records.append(
            ModelCallRecord(
                sequence=len(self._call_records) + 1,
                provider=provider,
                model=model,
                purpose=purpose,
                stage=purpose,
                request_sha256=request_sha,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                image_paths=image_paths,
                image_sha256=image_hashes,
                response_id=getattr(response, "id", None),
                response_text=response_text,
                raw_response=_dump_sdk_value(response)
                if response is not None
                else None,
                usage=_usage_payload(response),
                duration_ms=max(0, round((time.monotonic() - started) * 1000)),
                error=error,
                normalizations=normalizations,
            )
        )


PlannerDraft = PlanDraft | IntentDraftProposal


class PlannerPayloadRepairError(ValueError):
    """Strict parsing rejected a planner payload the normalizer already repaired.

    Raised only when audited repairs were applied and the payload still does not
    parse. A payload the normalizer leaves untouched keeps today's failure: the
    original ``ValidationError`` is re-raised unchanged.
    """

    def __init__(
        self,
        *,
        original: Exception,
        repaired: Exception,
        normalizations: tuple[Normalization, ...],
    ) -> None:
        self.original = original
        self.repaired = repaired
        self.normalizations = normalizations
        applied = ", ".join(f"{item.rule}@{item.path}" for item in normalizations)
        super().__init__(
            f"{type(repaired).__name__}: {repaired}\n"
            f"The payload was repaired first by {len(normalizations)} audited "
            f"normalization(s) [{applied}] and still does not parse. Before "
            f"repair it failed with {type(original).__name__}: {original}"
        )


def repair_and_parse_planner_payload(
    response_text: str,
    response_type: type[PlanDraft] | type[IntentDraftProposal],
    snapshot: SceneSnapshot,
) -> tuple[PlannerDraft, tuple[Normalization, ...]]:
    """Parse one planner response, repairing it only when strict parsing fails.

    The adapter is the first layer that parses a planner response, and
    ``plan_normalization.normalize_contract`` says in its own docstring that it
    exists to run "before strict ``EditContract`` parsing". It did not: the only
    normalization pass sits at ``runner``, downstream of this parse, so a payload
    the harness can repair from its own already-authored fields was fatal here.

    The repair is attempted *after* the strict parse rather than before it. Both
    orders fix the same payloads -- measured over the 120 recorded public-48
    planner responses, the six that fail strict parsing are repaired either way
    and every other payload parses to the identical draft -- but repairing only
    on failure leaves a payload that already parses byte-identical, so the 14
    recorded responses the runner repairs today keep their
    ``attempt_NN_normalization.json`` record and their entry in
    ``HarnessResult.plan_normalizations``, which
    ``experiments/frozen_plan_regression`` reads.

    Nothing is invented. ``normalize_plan_payload`` repairs duplicate parameter
    bookkeeping, provenance, the route label implied by the contract's own
    fields, the variant count that route then admits, and frozen operation and
    unit dialects; it cannot infer dimensions, selectors, or feature geometry.
    Whatever it cannot repair still fails. A payload it records nothing for fails
    with exactly today's message; a payload it records something for -- a repair
    that was not enough, or a refusal such as ``operation_alias_declined`` --
    fails with today's message plus what the normalizer did and why, so the
    reason the harness could not rescue it is in the trace.

    The waiver context mirrors ``runner._parse_payload``: a derived branching
    route whose planner supplied one otherwise auditable variant is waived, and
    the normalizer records that waiver as a ``variant_count_from_route`` rule.
    """

    try:
        return response_type.model_validate_json(response_text), ()
    except Exception as original:  # noqa: BLE001 - any parse failure is repairable
        try:
            payload = json.loads(response_text)
            if not isinstance(payload, Mapping):
                raise TypeError(
                    f"Planner returned {type(payload).__name__}, expected an object"
                )
            result = normalize_plan_payload(
                payload,
                snapshot,
                catalog=CAPABILITY_REGISTRY,
            )
        except Exception:  # noqa: BLE001 - an unrepairable payload keeps its error
            raise original from None
        if not result.normalizations:
            raise
        waive_single_branch = any(
            item.rule == "variant_count_from_route" for item in result.normalizations
        )
        try:
            draft = response_type.model_validate(
                result.payload,
                context={"waive_single_branch": waive_single_branch},
            )
        except Exception as repaired:  # noqa: BLE001 - report both failures
            raise PlannerPayloadRepairError(
                original=original,
                repaired=repaired,
                normalizations=result.normalizations,
            ) from original
        return draft, result.normalizations


class OpenAIPlanner(_RecordedAdapter):
    """OpenAI multimodal planner that emits a source-grounded semantic draft."""

    name: str
    metadata: PlannerMetadata

    def __init__(
        self,
        api_key: str,
        *,
        model: OpenAIModel = "gpt-5.6-terra",
        reasoning_effort: Literal["low", "medium", "high"] = "medium",
        inventory_mode: InventoryMode = "compact",
        output_schema: PlannerOutputSchema = "plan_draft",
        image_detail: Literal["low", "high", "auto"] = "high",
        normalize_plans: bool = False,
        read_timeout_seconds: float | None = None,
        connect_timeout_seconds: float | None = None,
        max_retries: int | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__()
        if not api_key:
            raise ValueError("An OpenAI API key is required")
        self.model = model
        self.provider = model_provider()
        self.request_model = provider_model_id(model, self.provider)
        self._timeout = model_call_timeout(
            read_timeout_seconds,
            connect_timeout_seconds,
        )
        self.name = f"openai-multimodal:{model}:{reasoning_effort}"
        self._reasoning_effort = reasoning_effort
        self._inventory_mode = inventory_mode
        self._output_schema = output_schema
        self._image_detail = image_detail
        self._normalize_plans = normalize_plans
        self._configuration: dict[str, Any] = {
            "endpoint": "chat.completions",
            "model": model,
            "reasoning_effort": reasoning_effort,
            "response_format": "json_object",
            "local_validation": output_schema,
            "inventory_mode": inventory_mode,
            "output_schema": output_schema,
            "image_detail": image_detail,
            "reasoning_length_retry": {
                "reasoning_effort": "low",
                "max_completion_tokens": 6000,
            },
        }
        self.metadata = PlannerMetadata(
            model=model,
            model_config_sha256=self._configuration_digest(),
            prompt_sha256=sha256(PLANNER_SYSTEM_PROMPT.encode()).hexdigest(),
        )
        self._client = client or build_openai_client(
            api_key,
            read_timeout_seconds=read_timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            max_retries=max_retries,
        )

    def _configuration_digest(self) -> str:
        """Digest the configuration, naming the repair only when it is enabled.

        The digest identifies observable behaviour. With the repair disabled this
        adapter parses exactly as the shipped one did and must keep the shipped
        digest, so the recorded provenance of earlier runs still matches; with the
        repair enabled it must not collide with it.
        """

        configuration = dict(self._configuration)
        if self._normalize_plans:
            configuration["payload_repair"] = "normalize_plan_payload"
        return sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()

    def set_normalize_plans(self, enabled: bool) -> None:
        """Follow the enclosing harness's ``normalize_plans`` setting.

        ``Harness`` owns that flag, and it is an ablation control: with it off,
        the harness must not repair a planner payload anywhere, including at this
        parse. The adapter is constructed before the harness that will hold it,
        so the harness propagates the setting here rather than the adapter
        guessing it. The configuration digest is refreshed with it, because the
        adapter's parsing behaviour has changed.
        """

        if bool(enabled) == self._normalize_plans:
            return
        self._normalize_plans = bool(enabled)
        self.metadata = self.metadata.model_copy(
            update={"model_config_sha256": self._configuration_digest()}
        )

    def propose(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        feedback: tuple[CheckIssue, ...],
    ) -> PlanDraft | IntentDraftProposal:
        output_schema = _resolved_planner_schema(task, self._output_schema)
        response_type = (
            PlanDraft if output_schema == "plan_draft" else IntentDraftProposal
        )
        evidence = build_planner_prompt_evidence(
            task,
            snapshot,
            feedback,
            response_type.model_json_schema(),
            inventory_mode=self._inventory_mode,
        )
        system_prompt = _planner_system_prompt(output_schema)
        message_content = _planner_message_content(evidence, self._image_detail)
        messages = cast(
            Any,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": message_content},
            ],
        )
        configurations: tuple[
            tuple[Literal["low", "medium", "high"], int],
            ...,
        ] = (
            (self._reasoning_effort, 4000),
            ("low", 6000),
        )
        for index, (reasoning_effort, max_tokens) in enumerate(configurations):
            started = time.monotonic()
            response: Any = None
            try:
                response = self._client.chat.completions.create(
                    model=self.request_model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    reasoning_effort=reasoning_effort,
                    max_completion_tokens=max_tokens,
                    stream=False,
                    timeout=self._timeout,
                )
                choice = response.choices[0]
                response_text = choice.message.content
                if not isinstance(response_text, str) or not response_text.strip():
                    if (
                        index == 0
                        and getattr(choice, "finish_reason", None) == "length"
                    ):
                        self._record(
                            provider=self.provider,
                            model=self.request_model,
                            purpose="planning",
                            system_prompt=system_prompt,
                            user_prompt=evidence.user_prompt,
                            image_paths=evidence.image_paths,
                            started=started,
                            response=response,
                            error=(
                                "OpenAI returned a reasoning-only length response; "
                                "retrying once at low effort."
                            ),
                        )
                        continue
                    raise ValueError("OpenAI returned no PlanDraft JSON")
                if self._normalize_plans:
                    draft, normalizations = repair_and_parse_planner_payload(
                        response_text,
                        response_type,
                        snapshot,
                    )
                else:
                    draft = response_type.model_validate_json(response_text)
                    normalizations = ()
                self._record(
                    provider=self.provider,
                    model=self.request_model,
                    purpose="planning",
                    system_prompt=system_prompt,
                    user_prompt=evidence.user_prompt,
                    image_paths=evidence.image_paths,
                    started=started,
                    response=response,
                    response_text=response_text,
                    normalizations=normalizations,
                )
                return draft
            except Exception as exc:
                failure = as_model_call_error(exc)
                self._record(
                    provider=self.provider,
                    model=self.request_model,
                    purpose="planning",
                    system_prompt=system_prompt,
                    user_prompt=evidence.user_prompt,
                    image_paths=evidence.image_paths,
                    started=started,
                    response=response,
                    error=f"{type(failure).__name__}: {failure}",
                    normalizations=(
                        failure.normalizations
                        if isinstance(failure, PlannerPayloadRepairError)
                        else ()
                    ),
                )
                if failure is exc:
                    raise
                raise failure from exc
        raise RuntimeError("Planner retry loop exhausted without a response")


def _resolved_planner_schema(
    task: EditTask,
    configured: PlannerOutputSchema,
) -> ResolvedPlannerOutputSchema:
    if configured != "auto":
        return configured
    selected: tuple[str, ...] = ()
    if isinstance(task, GroundedEditTask):
        selected = task.grounding.selected_group_ids
    else:
        active = task.metadata.get("active_perception")
        raw = active.get("selected_group_ids") if isinstance(active, dict) else None
        if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            selected = tuple(raw)
    return "intent_draft_proposal" if len(selected) > 1 else "plan_draft"


def _planner_system_prompt(output_schema: ResolvedPlannerOutputSchema) -> str:
    if output_schema == "plan_draft":
        return PLANNER_SYSTEM_PROMPT + "\nReturn one handle-free PlanDraft."
    return (
        PLANNER_SYSTEM_PROMPT
        + """
Return one IntentDraftProposal. Derive route precedence as concept branches, then bounded variants,
then geometry-grounded, then direct. Direct and geometry-grounded routes require one variant.
Bounded-variants and concept-branches routes require 2-3 assumption-explicit variants. Bind every
free parameter in varied_parameters. The harness selects among source-feasible variants without
reference-edit access."""
    )


def _planner_message_content(
    evidence: PlannerPromptEvidence,
    image_detail: Literal["low", "high", "auto"],
) -> str | list[dict[str, Any]]:
    if not evidence.image_paths:
        return evidence.user_prompt
    content: list[dict[str, Any]] = [{"type": "text", "text": evidence.user_prompt}]
    for index, raw_path in enumerate(evidence.image_paths, start=1):
        path = Path(raw_path)
        content.extend(
            (
                {
                    "type": "text",
                    "text": f"SOURCE VIEW {index:02d}: {path.stem}",
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _image_data_url(path),
                        "detail": image_detail,
                    },
                },
            )
        )
    return content


def _plan_draft_schema() -> dict[str, Any]:
    return PlanDraft.model_json_schema()


def _image_data_url(path: Path) -> str:
    suffix = path.suffix.lower()
    media_type = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(suffix)
    if media_type is None:
        raise ValueError(f"Unsupported review image type: {path.suffix}")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _review_prompt(packet: CandidateReviewPacket) -> str:
    visual_questions = [_visual_question(step) for step in packet.plan.steps]
    passed_check_codes = [
        check.code for check in packet.deterministic_checks if check.passed
    ]
    return "\n\n".join(
        (
            "EDIT INSTRUCTION — NUMERICAL VALUES REDACTED\n"
            + _semantic_review_instruction(packet.instruction),
            "VISUAL SEMANTIC QUESTIONS\n"
            + "\n".join(f"- {question}" for question in visual_questions),
            (
                "DETERMINISTIC GATE\nThe following non-visual checks already passed; "
                "do not estimate or repeat their numerical work:\n"
                + "\n".join(f"- {code}" for code in passed_check_codes)
            ),
            (
                "VIEW ORDER\nEach labelled source image is immediately followed by "
                "the candidate image from the identical orthographic camera. Inspect "
                "all seven pairs before deciding."
            ),
        )
    )


def _semantic_review_instruction(instruction: str) -> str:
    """Retain semantic location/kind while withholding numerical measurements."""

    return re.sub(
        r"(?i)(?:r\s*=\s*)?\d+(?:[.,]\d+)?\s*"
        r"(?:mm|cm|millimetres?|millimeters?|centimetres?|centimeters?)\b",
        "[dimension]",
        instruction,
    )


def _visual_question(step: EditStep) -> str:
    if step.operation == Operation.PATTERN:
        return (
            "Are repeated cylindrical holes visibly added to the intended platform "
            "parts, without obvious damage elsewhere?"
        )
    if step.operation == Operation.BOOLEAN_ADD:
        semantic_kind = step.parameters.get("semantic_kind")
        if semantic_kind == "slot_depth_fill":
            return (
                "Is the main open-jaw cutout visibly shallower while the spanner's "
                "overall form remains intact?"
            )
        if semantic_kind == "opposite_face_covers":
            return (
                "Are cover parts visibly present on both opposite sides of the "
                "central part, without an obvious misplaced addition?"
            )
        if semantic_kind == "lever_extension":
            return (
                "Is the intended protruding control lever visibly longer along its "
                "existing axis, without obvious deformation elsewhere?"
            )
    if step.operation == Operation.COPY:
        if step.parameters.get("semantic_kind") == "symmetric_button_pair":
            return (
                "Are the added horizontal button forms visibly present on the intended "
                "panel without obvious collateral damage? Exact copy count, spacing, and "
                "opposite symmetric translations already passed deterministic checks; "
                "do not reinterpret those facts from pixels."
            )
    if step.operation == Operation.ADD_COAXIAL_PIN:
        return (
            "Is a cylindrical pin visibly placed through the intended bearing region "
            "without an obvious misplaced addition?"
        )
    if step.operation == Operation.FILLET_EDGES:
        return (
            "Is edge rounding visibly present in the intended region without an "
            "obvious regression elsewhere?"
        )
    if step.operation == Operation.CONSTRUCT_AND_ATTACH:
        return (
            "Is the newly constructed feature visibly attached to the selected host "
            "region, with the intended coarse orientation and no obvious collision?"
        )
    if step.operation == Operation.REMOVE_EDGE_FINISH:
        return (
            "Are the selected rounded or bevelled regions visibly restored to sharp "
            "support-face intersections without obvious damage elsewhere?"
        )
    if step.operation == Operation.REPLACE_EDGE_FINISH:
        return (
            "Is the selected legacy fillet visibly replaced by the requested finish "
            "in the intended region, without an obvious change elsewhere? Exact "
            "finish size and support correspondence already passed deterministic checks."
        )
    if step.operation == Operation.COPY_EDGE_FINISH:
        return (
            "Does the bounded target side now carry the same coarse rounding pattern "
            "as the declared reference side, without obvious changes elsewhere?"
        )
    if step.operation == Operation.EXTRUDE_PROFILE:
        return (
            "Is the requested profile visibly added or cut on the correct semantic "
            "side and region named by the edit instruction, without obvious changes "
            "to another side of the object?"
        )
    if step.operation == Operation.SWEEP_PROFILE:
        return (
            "Is the swept rib, groove, or rod visibly present along the intended "
            "source path without an obvious disconnected addition or collateral cut?"
        )
    return (
        f"Is the intended {step.operation.value.replace('_', ' ')} visibly present "
        "in the expected region without obvious collateral damage?"
    )


class OpenAIVisualReviewer(_RecordedAdapter):
    """Matched-view candidate reviewer using an image-capable OpenAI model."""

    name: str

    def __init__(
        self,
        api_key: str,
        *,
        model: OpenAIReviewModel = "gpt-5.6-terra",
        reasoning_effort: Literal["low", "medium", "high"] = "medium",
        image_detail: Literal["low", "high", "auto"] = "high",
        read_timeout_seconds: float | None = None,
        connect_timeout_seconds: float | None = None,
        max_retries: int | None = None,
        client: Any | None = None,
    ) -> None:
        super().__init__()
        if not api_key:
            raise ValueError("An OpenAI API key is required")
        self.model = model
        self.provider = model_provider()
        self.request_model = provider_model_id(model, self.provider)
        self.name = f"openai-vision:{model}:{reasoning_effort}"
        self._reasoning_effort = reasoning_effort
        self._image_detail = image_detail
        self._timeout = model_call_timeout(
            read_timeout_seconds,
            connect_timeout_seconds,
        )
        self._client = client or build_openai_client(
            api_key,
            read_timeout_seconds=read_timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
            max_retries=max_retries,
        )

    def review(self, packet: CandidateReviewPacket) -> CandidateReview:
        source_by_name = {
            view.camera.spec.name: view for view in packet.source_views.views
        }
        candidate_by_name = {
            view.camera.spec.name: view for view in packet.candidate_views.views
        }
        if source_by_name.keys() != candidate_by_name.keys():
            raise ValueError("Source and candidate camera sets do not match")

        user_prompt = _review_prompt(packet)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_prompt}]
        image_paths: list[str] = []
        for source_view in packet.source_views.views:
            name = source_view.camera.spec.name
            candidate_view = candidate_by_name[name]
            source_path = Path(source_view.plain_path)
            candidate_path = Path(candidate_view.plain_path)
            image_paths.extend((str(source_path), str(candidate_path)))
            content.extend(
                (
                    {"type": "input_text", "text": f"SOURCE VIEW — {name}"},
                    {
                        "type": "input_image",
                        "image_url": _image_data_url(source_path),
                        "detail": self._image_detail,
                    },
                    {"type": "input_text", "text": f"CANDIDATE VIEW — {name}"},
                    {
                        "type": "input_image",
                        "image_url": _image_data_url(candidate_path),
                        "detail": self._image_detail,
                    },
                )
            )

        started = time.monotonic()
        response: Any = None
        try:
            response = self._client.responses.parse(
                model=self.request_model,
                instructions=REVIEW_SYSTEM_PROMPT,
                input=cast(Any, [{"role": "user", "content": content}]),
                text_format=_CandidateReviewChoice,
                reasoning={"effort": self._reasoning_effort},
                max_output_tokens=3200,
                store=False,
                timeout=self._timeout,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise ValueError("OpenAI returned no structured CandidateReview")
            if isinstance(parsed, CandidateReview):
                review = parsed
            else:
                choice = (
                    parsed
                    if isinstance(parsed, _CandidateReviewChoice)
                    else _CandidateReviewChoice.model_validate(parsed)
                )
                review = CandidateReview(
                    decision=choice.decision,
                    summary=choice.summary,
                    issues=tuple(
                        CheckIssue(code=issue.code, message=issue.message)
                        for issue in choice.issues
                    ),
                )
            response_text = getattr(response, "output_text", None)
            self._record(
                provider=self.provider,
                model=self.request_model,
                purpose="candidate_review",
                system_prompt=REVIEW_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=tuple(image_paths),
                started=started,
                response=response,
                response_text=response_text,
            )
            return review
        except Exception as exc:
            failure = as_model_call_error(exc)
            self._record(
                provider=self.provider,
                model=self.request_model,
                purpose="candidate_review",
                system_prompt=REVIEW_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=tuple(image_paths),
                started=started,
                response=response,
                error=f"{type(failure).__name__}: {failure}",
            )
            if failure is exc:
                raise
            raise failure from exc
