"""Route-neutral visual review after independent candidate production."""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

from pydantic import Field

from ..certification.review import build_cross_route_review_pair
from ..live_models import (
    ModelCallRecord,
    OpenAIModel,
    _image_data_url,
    _RecordedAdapter,
    as_model_call_error,
    build_openai_client,
    model_call_timeout,
    model_provider,
    provider_model_id,
    model_read_timeout_seconds,
)
from ..models import (
    CrossRouteVerdict,
    EditTask,
    RouteStatus,
    RouteTrial,
    SceneSnapshot,
    StrictModel,
)
from ..usage import token_usage_from_payloads

MAX_CROSS_ROUTE_REVIEWS = 3


def cross_route_review_deadline_seconds() -> float:
    """Bound the whole review stage to one read timeout per reviewable candidate."""

    return MAX_CROSS_ROUTE_REVIEWS * model_read_timeout_seconds()


CROSS_ROUTE_REVIEW_SYSTEM_PROMPT = """You are the route-neutral visual comparison stage of a
mechanical CAD editing harness. You receive exactly one source image and one candidate image made
with the same camera matrix, plus the requester's verbatim edit instruction. You have no ground
truth, route identity, geometry score, or selector preference. Judge only whether the visible
candidate change addresses the requested feature; do not infer hidden dimensions or certify CAD
validity. Return one structured verdict: applied, partial, absent, or wrong_feature. Evidence must
be one concise sentence grounded in the two images. Do not reward an edit merely for changing more
geometry."""


class CrossRouteReviewRequest(StrictModel):
    """The route-blind evidence supplied in one bounded visual call."""

    request_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    source_image_path: str = Field(min_length=1)
    source_image_sha256: str = Field(min_length=64, max_length=64)
    candidate_image_path: str = Field(min_length=1)
    candidate_image_sha256: str = Field(min_length=64, max_length=64)
    camera_name: str = Field(min_length=1)


class CrossRouteReview(StrictModel):
    """One coarse visual judgment that cannot certify candidate geometry."""

    verdict: CrossRouteVerdict
    evidence: str = Field(min_length=1)


class _CrossRouteReviewChoice(StrictModel):
    """Provider schema excludes ``unknown``, which is reserved for local failures."""

    verdict: Literal["applied", "partial", "absent", "wrong_feature"]
    evidence: str = Field(min_length=1)


class CrossRouteReviewer(Protocol):
    """One-call model boundary for source/candidate visual comparison."""

    name: str

    def review(self, request: CrossRouteReviewRequest) -> CrossRouteReview: ...


class OpenAICrossRouteReviewer(_RecordedAdapter):
    """Single-call OpenAI reviewer for one matched source/candidate pair."""

    name: str

    def __init__(
        self,
        api_key: str,
        *,
        model: OpenAIModel = "gpt-5.6-terra",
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
        self.name = f"openai-cross-route-review:{model}:{reasoning_effort}"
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

    def review(self, request: CrossRouteReviewRequest) -> CrossRouteReview:
        source_path = Path(request.source_image_path).expanduser().resolve()
        candidate_path = Path(request.candidate_image_path).expanduser().resolve()
        from ..trace import file_sha256

        if file_sha256(source_path) != request.source_image_sha256:
            raise ValueError("Cross-review source image changed after rendering")
        if file_sha256(candidate_path) != request.candidate_image_sha256:
            raise ValueError("Cross-review candidate image changed after rendering")
        user_prompt = _review_prompt(request.instruction)
        content = [
            {"type": "input_text", "text": user_prompt},
            {"type": "input_text", "text": "SOURCE IMAGE"},
            {
                "type": "input_image",
                "image_url": _image_data_url(source_path),
                "detail": self._image_detail,
            },
            {"type": "input_text", "text": "CANDIDATE IMAGE"},
            {
                "type": "input_image",
                "image_url": _image_data_url(candidate_path),
                "detail": self._image_detail,
            },
        ]
        image_paths = (str(source_path), str(candidate_path))
        started = time.monotonic()
        response: Any = None
        try:
            response = self._client.responses.parse(
                model=self.request_model,
                instructions=CROSS_ROUTE_REVIEW_SYSTEM_PROMPT,
                input=cast(Any, [{"role": "user", "content": content}]),
                text_format=_CrossRouteReviewChoice,
                reasoning={"effort": self._reasoning_effort},
                max_output_tokens=300,
                store=False,
                timeout=self._timeout,
            )
            parsed = response.output_parsed
            if parsed is None:
                raise ValueError("OpenAI returned no structured cross-route verdict")
            payload = (
                parsed.model_dump(mode="python")
                if isinstance(parsed, StrictModel)
                else parsed
            )
            choice = _CrossRouteReviewChoice.model_validate(payload)
            review = CrossRouteReview(
                verdict=choice.verdict,
                evidence=choice.evidence,
            )
            self._record(
                provider=self.provider,
                model=self.request_model,
                purpose="cross_route_review",
                system_prompt=CROSS_ROUTE_REVIEW_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=image_paths,
                started=started,
                response=response,
                response_text=getattr(response, "output_text", None),
            )
            return review
        except Exception as exc:
            failure = as_model_call_error(exc)
            self._record(
                provider=self.provider,
                model=self.request_model,
                purpose="cross_route_review",
                system_prompt=CROSS_ROUTE_REVIEW_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=image_paths,
                started=started,
                response=response,
                error=f"{type(failure).__name__}: {failure}",
            )
            if failure is exc:
                raise
            raise failure from exc


def review_request_safely(
    reviewer: CrossRouteReviewer,
    request: CrossRouteReviewRequest,
    output_dir: Path,
) -> tuple[CrossRouteReview, tuple[ModelCallRecord, ...]]:
    """Make exactly one reviewer call and turn every failure into ``unknown``."""

    records: tuple[ModelCallRecord, ...] = ()
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        response = CrossRouteReview.model_validate(reviewer.review(request))
    except Exception as exc:  # noqa: BLE001 - unknown is the failure contract
        response = CrossRouteReview(
            verdict=CrossRouteVerdict.UNKNOWN,
            evidence=f"Cross-route reviewer failed: {type(exc).__name__}: {exc}",
        )
    finally:
        records = _drain_records(reviewer, output_dir)
    return response, records


def review_route_trials(
    task: EditTask,
    snapshot: SceneSnapshot | None,
    trials: Sequence[RouteTrial],
    reviewer: CrossRouteReviewer,
    output_dir: Path,
    *,
    max_candidates: int = MAX_CROSS_ROUTE_REVIEWS,
    deadline_seconds: float | None = None,
) -> tuple[RouteTrial, ...]:
    """Review at most three produced edits and convert every failure to unknown."""

    review_limit = max(0, min(max_candidates, MAX_CROSS_ROUTE_REVIEWS))
    budget = (
        cross_route_review_deadline_seconds()
        if deadline_seconds is None
        else float(deadline_seconds)
    )
    started_stage = time.monotonic()
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except Exception as exc:  # noqa: BLE001 - review must never break publication
        return tuple(
            _unavailable_trial(trial, exc)
            if trial.status == RouteStatus.PRODUCED and trial.route != "passthrough"
            else _passthrough_trial(trial)
            if trial.route == "passthrough"
            else trial
            for trial in trials
        )

    reviewed = 0
    updated: list[RouteTrial] = []
    manifest: list[dict[str, object]] = []
    for trial in trials:
        if trial.route == "passthrough":
            normalized = _passthrough_trial(trial)
            updated.append(normalized)
            manifest.append(_manifest_row(normalized, reviewed=False))
            continue
        if trial.status != RouteStatus.PRODUCED:
            updated.append(trial)
            manifest.append(_manifest_row(trial, reviewed=False))
            continue
        elapsed = time.monotonic() - started_stage
        if reviewed >= review_limit or elapsed >= budget:
            reason = (
                f"Skipped after the {review_limit}-candidate review cap."
                if reviewed >= review_limit
                else (
                    "Skipped after the cross-route review budget of "
                    f"{budget:.0f}s expired at {elapsed:.0f}s."
                )
            )
            skipped = trial.model_copy(
                update={
                    "visual_verdict": CrossRouteVerdict.UNKNOWN,
                    "visual_evidence": reason,
                }
            )
            updated.append(skipped)
            manifest.append(_manifest_row(skipped, reviewed=False))
            continue

        reviewed += 1
        review_dir = output_dir / f"candidate_{reviewed:02d}"
        records: tuple[ModelCallRecord, ...] = ()
        records_drained = False
        try:
            review_dir.mkdir(parents=True, exist_ok=False)
            if snapshot is None:
                raise ValueError("Shared source observation is unavailable")
            if trial.candidate_step is None:
                raise ValueError("Produced route has no candidate STEP")
            pair = build_cross_route_review_pair(
                task,
                snapshot,
                Path(trial.candidate_step),
                review_dir / "views",
            )
            request = CrossRouteReviewRequest(
                request_id=task.request_id,
                instruction=task.instruction,
                source_image_path=pair.images.source_path,
                source_image_sha256=pair.images.source_sha256,
                candidate_image_path=pair.images.candidate_path,
                candidate_image_sha256=pair.images.candidate_sha256,
                camera_name=pair.images.source_camera.spec.name,
            )
            _write_json(review_dir / "request.json", request.model_dump(mode="json"))
            response, records = review_request_safely(reviewer, request, review_dir)
            records_drained = True
            verdict = response.verdict
            evidence = response.evidence
        except Exception as exc:  # noqa: BLE001 - unknown is the failure contract
            verdict = CrossRouteVerdict.UNKNOWN
            evidence = f"Cross-route reviewer failed: {type(exc).__name__}: {exc}"
        finally:
            if not records_drained:
                records = _drain_records(reviewer, review_dir)

        usage = token_usage_from_payloads(
            record.model_dump(mode="python") for record in records
        )
        reviewed_trial = trial.model_copy(
            update={
                "visual_verdict": verdict,
                "visual_evidence": evidence,
                "model_calls": trial.model_calls + usage.model_calls,
                "input_tokens": trial.input_tokens + usage.input_tokens,
                "output_tokens": trial.output_tokens + usage.output_tokens,
                "duration_ms": trial.duration_ms + usage.duration_ms,
            }
        )
        updated.append(reviewed_trial)
        manifest.append(_manifest_row(reviewed_trial, reviewed=True))
        try:
            _write_json(
                review_dir / "verdict.json",
                {
                    "route": trial.route,
                    "verdict": verdict.value,
                    "evidence": evidence,
                },
            )
        except Exception:  # noqa: BLE001 - verdict remains in the returned trial
            pass

    try:
        _write_json(output_dir / "manifest.json", manifest)
    except Exception:  # noqa: BLE001 - returned evidence remains authoritative
        pass
    return tuple(updated)


def _passthrough_trial(trial: RouteTrial) -> RouteTrial:
    return trial.model_copy(
        update={
            "visual_verdict": CrossRouteVerdict.ABSENT,
            "visual_evidence": (
                "Passthrough is the unchanged source and therefore contains no applied edit."
            ),
        }
    )


def _unavailable_trial(trial: RouteTrial, exc: Exception) -> RouteTrial:
    return trial.model_copy(
        update={
            "visual_verdict": CrossRouteVerdict.UNKNOWN,
            "visual_evidence": (
                f"Cross-route reviewer failed: {type(exc).__name__}: {exc}"
            ),
        }
    )


def _drain_records(
    reviewer: CrossRouteReviewer,
    output_dir: Path,
) -> tuple[ModelCallRecord, ...]:
    drain = getattr(reviewer, "drain_call_records", None)
    if not callable(drain):
        return ()
    try:
        records = tuple(ModelCallRecord.model_validate(record) for record in drain())
        for index, record in enumerate(records, start=1):
            _write_json(
                output_dir / f"model_call_{index:02d}.json",
                record.model_dump(mode="json"),
            )
        return records
    except Exception:  # noqa: BLE001 - accounting failure cannot abort ranking
        return ()


def _manifest_row(trial: RouteTrial, *, reviewed: bool) -> dict[str, object]:
    return {
        "route": trial.route,
        "status": trial.status.value,
        "reviewed": reviewed,
        "verdict": trial.visual_verdict.value,
        "evidence": trial.visual_evidence,
    }


def _review_prompt(instruction: str) -> str:
    return (
        "EDIT INSTRUCTION (VERBATIM)\n"
        f"{instruction}\n\n"
        "Does the candidate show the change the request asked for? Answer one of "
        "applied / partial / absent / wrong_feature, plus one sentence of evidence."
    )


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
