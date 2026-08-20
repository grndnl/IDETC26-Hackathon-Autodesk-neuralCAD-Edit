"""OpenAI adapter for handle-free semantic CAD scene interpretation."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, Literal, cast


from .live_models import (
    build_openai_client,
    model_provider,
    provider_model_id,
    OpenAIModel,
    _RecordedAdapter,
)
from .semantic_interpretation import (
    SemanticDecisionClass,
    SemanticHypothesis,
    SemanticInterpretation,
    SemanticInterpretationRequest,
)
from .models import StrictModel
from .trace import file_sha256

SEMANTIC_INTERPRETATION_SYSTEM_PROMPT = """You are the semantic eye of a CAD editing harness.
First understand the object, the human's functional vocabulary, and the requested target relation.
Do not plan kernel operations and do not name B-rep handles, indices, or coordinates as a substitute
for semantic understanding. Camera names are coordinate labels, not proof of which side a human
calls front, back, left, or right. Reconcile every image as a view of the same source model.

Classify the request correctly:
- semantic_resolution: the images and mechanical meaning can identify the target;
- delegated_discretion: the requester intentionally lets the editor choose a design value;
- missing_required_decision: a required choice is genuinely absent and cannot be inferred;
- explicit: no semantic ambiguity remains.

Do not call a request underspecified merely because deterministic geometry has not yet reduced a
word such as lever, cutout, nozzle, blade, hole, or matching side to topology. Use visual and common
mechanical meaning. Return one best hypothesis when evidence supports it; return two or three only
when they are genuinely plausible. For a multi-clause request, emit one hypothesis per independent
target relation, up to three. Use all_edges when the instruction explicitly says all/every edge;
never reduce that complete scope to long_edge. Use profile_replacement when an existing closed
inner profile (spline, flower, round, polygonal, or similar) must change to another profile. Use
edge_finish_replacement when an existing fillet or round must be removed and replaced by a
chamfer or another finish; the target is the curved finish surface, not either planar support. Use
reference_hole_pattern when a three/four-point mounting layout must copy or resemble another
component shown in the same source; identify both the target face and the comparison reference. Use
flange_host when a new flange starts on a flat support footprint, especially when its center must
remain open; prefer a bounded host whose existing inner wire explains that open center. Use
slot_perimeter for the complete boundary of one named slot, especially around a wheel; it is not an
all-edge request. Use matching_edge_finish when an existing chamfer or radius supplies
the size for another edge. Use through_hole only to edit existing complete holes. Use freeform_region
when the request creates a new hole, opening, rib, ring, mounting feature, or other construction on a
host surface. Choose the closest generic geometry query, describe visual and relation cues, and state
what a focused camera should inspect. Never estimate dimensions from pixels.
"""


class _SemanticChoice(StrictModel):
    decision_class: SemanticDecisionClass
    hypotheses: tuple[SemanticHypothesis, ...]
    rationale: str
    requester_question: str | None = None


class OpenAISemanticInterpreter(_RecordedAdapter):
    """Multimodal interpreter that runs before deterministic candidate discovery."""

    name: str

    def __init__(
        self,
        api_key: str,
        *,
        model: OpenAIModel = "gpt-5.6-terra",
        reasoning_effort: Literal["low", "medium", "high"] = "medium",
        image_detail: Literal["low", "high", "auto"] = "high",
        client: Any | None = None,
    ) -> None:
        super().__init__()
        if not api_key:
            raise ValueError("An OpenAI API key is required")
        self.model = model
        self.provider = model_provider()
        self.request_model = provider_model_id(model, self.provider)
        self.name = f"openai-semantic:{model}:{reasoning_effort}"
        self._reasoning_effort = reasoning_effort
        self._image_detail = image_detail
        self._client = client or build_openai_client(api_key)

    def interpret(
        self,
        request: SemanticInterpretationRequest,
    ) -> SemanticInterpretation:
        user_prompt = _semantic_prompt(request)
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_prompt}]
        image_paths: list[str] = []
        image_hashes: list[str] = []
        for view in request.canonical_views:
            path = Path(view.image_path).resolve()
            payload = path.read_bytes()
            payload_sha256 = file_sha256(path)
            if payload_sha256 != view.image_sha256:
                raise ValueError(f"Semantic source image changed: {view.name}")
            image_paths.append(str(path))
            image_hashes.append(payload_sha256)
            content.extend(
                (
                    {"type": "input_text", "text": f"SOURCE VIEW — {view.name}"},
                    {
                        "type": "input_image",
                        "image_url": _image_data_url(path, payload),
                        "detail": self._image_detail,
                    },
                )
            )
        started = time.monotonic()
        response: Any = None
        try:
            response = self._client.responses.parse(
                model=self.request_model,
                instructions=SEMANTIC_INTERPRETATION_SYSTEM_PROMPT,
                input=cast(Any, [{"role": "user", "content": content}]),
                text_format=_SemanticChoice,
                reasoning={"effort": self._reasoning_effort},
                max_output_tokens=1800,
                store=False,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise ValueError(
                    "OpenAI returned no structured semantic interpretation"
                )
            choice = (
                parsed
                if isinstance(parsed, _SemanticChoice)
                else _SemanticChoice.model_validate(parsed)
            )
            interpretation = SemanticInterpretation(
                request_id=request.request_id,
                source_sha256=request.source_sha256,
                **choice.model_dump(),
            )
            self._record(
                provider=self.provider,
                model=self.request_model,
                purpose="semantic_interpretation",
                system_prompt=SEMANTIC_INTERPRETATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=tuple(image_paths),
                image_sha256=tuple(image_hashes),
                started=started,
                response=response,
                response_text=getattr(response, "output_text", None),
            )
            return interpretation
        except Exception as exc:
            self._record(
                provider=self.provider,
                model=self.request_model,
                purpose="semantic_interpretation",
                system_prompt=SEMANTIC_INTERPRETATION_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=tuple(image_paths),
                image_sha256=tuple(image_hashes),
                started=started,
                response=response,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise


def _semantic_prompt(request: SemanticInterpretationRequest) -> str:
    return "\n\n".join(
        (
            f"EDIT REQUEST\n{request.instruction}",
            "SOURCE STRUCTURE (COUNTS ONLY)\n"
            + json.dumps(
                {
                    "solids": request.solid_count,
                    "faces": request.face_count,
                    "edges": request.edge_count,
                },
                sort_keys=True,
            ),
            "Interpret the object and semantic target before proposing any topology candidates.",
        )
    )


def _image_data_url(path: Path, payload: bytes) -> str:
    media_type = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"Unsupported semantic image type: {path.suffix}")
    return f"data:{media_type};base64,{base64.b64encode(payload).decode('ascii')}"
