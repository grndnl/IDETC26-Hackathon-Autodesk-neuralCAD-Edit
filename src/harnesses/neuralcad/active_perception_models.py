"""Live visual adapter for bounded, source-only target grounding."""

from __future__ import annotations

import base64
import json
import time
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import Field, model_validator

from .active_perception import FocusDecision, FocusOutcome, FocusRequest
from .live_models import (
    build_openai_client,
    model_provider,
    provider_model_id,
    OpenAIModel,
    _RecordedAdapter,
)
from .models import StrictModel

FOCUS_SYSTEM_PROMPT = """You are the active visual grounding stage of a CAD editing harness.
Your only task is to identify which source-frozen candidate target group the human instruction
refers to. Do not plan an edit, invent geometry, estimate dimensions from pixels, or claim that an
operation can execute. Treat camera names as world-coordinate labels, not proof of which side a
human calls front, back, top, or bottom. Reconcile markers across all supplied images as views of
one object. Candidate summaries are deterministic source geometry. Use the images for position,
orientation, extent, occlusion, and which object a marker sits on; never assert a colour, material,
or finish that the images do not actually show, and never let an unverified appearance claim decide
between two candidates. Return only candidate group IDs from the supplied list. A focused answer
means the complete intended target set is resolved and may contain one, two, or three groups when
the request is plural. Ambiguous means the IDs are competing interpretations, not multiple
required targets.
For an add/create request, the requested feature does not exist yet: candidate groups represent
possible host surfaces or attachment regions. Select the host that best satisfies the requested
location; do not return unavailable merely because the new switch, opening, rib, ring, or boss is
absent from the source model.
If the evidence cannot distinguish those interpretations, retain the best two or three instead of
guessing. In relational focus boards, ``TGnn/T`` marks the candidate edit side and ``TGnn/R`` marks
its comparison-only opposite reference; compare their local finish, but return only ``TGnn``."""


class _FocusChoice(StrictModel):
    outcome: FocusOutcome
    group_ids: tuple[str, ...] = Field(default=(), max_length=3)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_choice(self) -> _FocusChoice:
        if len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError("Target-grounding group IDs must be unique")
        if self.outcome == FocusOutcome.FOCUSED and not self.group_ids:
            raise ValueError("A focused choice requires at least one group")
        if self.outcome == FocusOutcome.AMBIGUOUS and len(self.group_ids) < 2:
            raise ValueError("An ambiguous choice requires two or three groups")
        if self.outcome == FocusOutcome.UNAVAILABLE and self.group_ids:
            raise ValueError("An unavailable choice cannot name a group")
        return self


class OpenAIFocusJudge(_RecordedAdapter):
    """Image-capable target judge that cannot see exact B-rep handles."""

    name: str

    def __init__(
        self,
        api_key: str,
        *,
        model: OpenAIModel = "gpt-5.6-terra",
        reasoning_effort: Literal["low", "medium", "high"] = "medium",
        image_detail: Literal["low", "high", "auto"] = "high",
        stage: Literal["scout", "confirmation"] = "scout",
        max_attempts: int = 2,
        client: Any | None = None,
    ) -> None:
        super().__init__()
        if not api_key:
            raise ValueError("An OpenAI API key is required")
        if not 1 <= max_attempts <= 3:
            raise ValueError("Focus model attempts must be between 1 and 3")
        self.model = model
        self.provider = model_provider()
        self.request_model = provider_model_id(model, self.provider)
        self.name = f"openai-focus:{model}:{stage}:{reasoning_effort}"
        self._reasoning_effort = reasoning_effort
        self._image_detail = image_detail
        self._stage = stage
        self._max_attempts = max_attempts
        self._client = client or build_openai_client(api_key)

    def choose(self, request: FocusRequest) -> FocusDecision:
        user_prompt = _focus_prompt(request, self._stage)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_prompt}]
        image_paths: list[str] = []
        image_hashes: list[str] = []
        for view in request.canonical_views:
            path = Path(view.image_path).resolve()
            payload = path.read_bytes()
            payload_sha256 = sha256(payload).hexdigest()
            if payload_sha256 != view.image_sha256:
                raise ValueError(f"Focus image changed after observation: {view.name}")
            image_paths.append(str(path))
            image_hashes.append(payload_sha256)
            content.extend(
                (
                    {"type": "input_text", "text": f"SOURCE VIEW — {view.name}"},
                    {
                        "type": "input_image",
                        "image_url": _image_payload_data_url(path, payload),
                        "detail": self._image_detail,
                    },
                )
            )
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            started = time.monotonic()
            response: Any = None
            try:
                response = self._client.responses.parse(
                    model=self.request_model,
                    instructions=FOCUS_SYSTEM_PROMPT,
                    input=cast(Any, [{"role": "user", "content": content}]),
                    text_format=_FocusChoice,
                    reasoning={"effort": self._reasoning_effort},
                    max_output_tokens=1200,
                    store=False,
                )
                parsed = response.output_parsed
                if parsed is None:
                    raise ValueError("OpenAI returned no structured target decision")
                choice = (
                    parsed
                    if isinstance(parsed, _FocusChoice)
                    else _FocusChoice.model_validate(parsed)
                )
                available = {hypothesis.group_id for hypothesis in request.hypotheses}
                unknown = set(choice.group_ids) - available
                if unknown:
                    raise ValueError(
                        "OpenAI selected unknown candidate groups: "
                        + ", ".join(sorted(unknown))
                    )
                decision = FocusDecision(
                    source_sha256=request.source_sha256,
                    outcome=choice.outcome,
                    group_ids=choice.group_ids,
                    rationale=choice.rationale,
                )
                self._record(
                    provider=self.provider,
                    model=self.request_model,
                    purpose="target_grounding",
                    system_prompt=FOCUS_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    image_paths=tuple(image_paths),
                    image_sha256=tuple(image_hashes),
                    started=started,
                    response=response,
                    response_text=getattr(response, "output_text", None),
                )
                return decision
            except Exception as exc:  # noqa: BLE001 - bounded provider retry
                last_error = exc
                self._record(
                    provider=self.provider,
                    model=self.request_model,
                    purpose="target_grounding",
                    system_prompt=FOCUS_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    image_paths=tuple(image_paths),
                    image_sha256=tuple(image_hashes),
                    started=started,
                    response=response,
                    error=f"{type(exc).__name__}: {exc}",
                )
        assert last_error is not None
        raise last_error


def _image_payload_data_url(path: Path, payload: bytes) -> str:
    media_type = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"Unsupported focus image type: {path.suffix}")
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _focus_prompt(
    request: FocusRequest,
    stage: Literal["scout", "confirmation"],
) -> str:
    stage_instruction = (
        "SCOUT: this is hypothesis generation, not final selection. When more than "
        "one candidate exists, return the best three (or every candidate if fewer) "
        "as ambiguous so the camera stage can inspect them. If the request clearly "
        "requires several groups together, focused may contain the complete plural set."
        if stage == "scout"
        else "CONFIRMATION: use the target-fit views to resolve the retained hypotheses. "
        "Source-context views are retained after the focus boards; use them to preserve "
        "appearance, object identity, and the global mechanical scene. "
        "Return focused with every required group when the request is plural; remain "
        "ambiguous only when the IDs are competing interpretations."
    )
    if stage == "confirmation" and request.prior_rationale:
        # Measured over 39 recorded public-48 cases, confirmation returned the
        # scout's first-listed group 35 times (89.7%) -- it ratified an ordering
        # rather than arbitrating. On request 22 every scout sample returned the
        # same *set* and only the order flipped, and confirmation followed
        # position 1 every time. So the deference sentence is only honest when
        # the scout samples actually agreed; when they did not, their order
        # carries no preference and saying otherwise manufactures one.
        scout_agreed = "did not agree" not in request.prior_rationale
        stage_instruction += "\nSCOUT RATIONALE: " + request.prior_rationale
        stage_instruction += (
            "\nTreat this as prior evidence. Refine it with the focused views; "
            "do not reverse it without stating the contradictory visual evidence."
            if scout_agreed
            else "\nThe scout stage did not converge; treat the retained IDs as "
            "equally weighted and decide from the focus views."
        )
    hypotheses = [
        hypothesis.model_dump(mode="json") for hypothesis in request.hypotheses
    ]
    return "\n\n".join(
        (
            f"EDIT REQUEST\n{request.instruction}",
            stage_instruction,
            _render_appearance_section(request),
            "SOURCE-FROZEN CANDIDATE GROUPS\n"
            + json.dumps(hypotheses, indent=2, ensure_ascii=True, sort_keys=True),
            "Return a focused, ambiguous, or unavailable decision with a concise visual rationale.",
        )
    )


NO_COLOR_RENDER_NOTE = (
    "RENDER APPEARANCE\n"
    "This render carries no material or colour information: the source file declares none, so "
    "every solid is shaded in the same neutral grey and the only saturated pixels in the image are "
    "this harness's own markers. Colour adjectives in the request cannot be grounded visually. "
    "Do not claim that one candidate is darker, lighter, or a different colour than another; "
    "resolve the target from geometry, position, size, and the candidate summaries instead."
)
"""What the judge is told when the file it is looking at has no colour at all.

This exists because the alternative was measured.  On request 22 -- "prolong
black lever ... by 5cm" -- the judge picked a 3.53 mm^2 tab face over the
671 mm^2 face of the 140 mm handle and justified it by stating that one
candidate "is the narrow black lever" and the other "the larger light-colored
handle".  Both were rendered in the same grey.  The prompt had invited exactly
that by telling it image appearance decides semantic role, so the invitation is
withdrawn and the absence of colour is stated as a fact.
"""

SOURCE_COLOR_RENDER_NOTE = (
    "RENDER APPEARANCE\n"
    "These renders use the source model's own per-solid colours, read from the CAD file. Marker dots "
    "and labels are overlays drawn by this harness and are never part of the model, so ignore their "
    "colour entirely. A colour word in the request describes the physical product and does not "
    "reliably match the CAD file's colours: treat it as weak evidence, and decide between candidates "
    "on geometry, position, size, and how the object is used."
)
"""What the judge is told when the file it is looking at does carry colour.

The last sentence is measured, not caution for its own sake.  Request 22 asks
for the "black lever"; the solid its ground-truth edit moves is the portafilter
handle at sRGB (245, 245, 246), and the black object in that file is a dial
panel the edit never touches.  A judge that resolved the request by matching the
word to the colour would have been wrong on the one case where the colour is
finally visible to it.
"""


def _render_appearance_section(request: FocusRequest) -> str:
    if request.render_color_source == "none":
        return NO_COLOR_RENDER_NOTE
    return SOURCE_COLOR_RENDER_NOTE
