"""Global ambiguity policy behind one serializable interaction interface."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pydantic import ValidationError

from .active_perception import PerceptionPacket
from .models import (
    ClarificationConstraint,
    ClarificationContract,
    EditTask,
    InteractionDisposition,
    InteractionOption,
    InteractionPolicy,
    InteractionQuestion,
    InteractionReason,
    InteractionResume,
    InteractionState,
    InteractionTicket,
    SceneSnapshot,
)
from .target_contract import ClarificationTicket as TargetClarificationTicket


class InteractionError(ValueError):
    """A stale, malformed, or contradictory pause/resume contract."""


@dataclass(frozen=True)
class InteractionResolution:
    task: EditTask
    state: InteractionState
    contract: ClarificationContract | None = None


def target_interaction_ticket(
    task: EditTask,
    snapshot: SceneSnapshot,
    target_ticket: TargetClarificationTicket,
    packet: PerceptionPacket,
    *,
    round_number: int = 1,
    prior_contract: ClarificationContract | None = None,
) -> InteractionTicket:
    """Adapt a private-topology-free target choice to the global ticket contract."""

    image_paths = tuple(dict.fromkeys(view.image_path for view in packet.focus_views))[
        :7
    ]
    options = tuple(
        InteractionOption(
            option_id=candidate.group_id,
            description=candidate.description,
            marker_ids=candidate.marker_ids,
        )
        for candidate in target_ticket.candidates
    )
    question = InteractionQuestion(
        question_id=_question_id(round_number, 1),
        prompt=target_ticket.question,
        options=options,
        image_paths=image_paths,
    )
    body = {
        "request_id": task.request_id,
        "source_sha256": snapshot.source_sha256,
        "instruction_sha256": target_ticket.instruction_sha256,
        "reason": InteractionReason.TARGET_GROUNDING.value,
        "round": round_number,
        "questions": [question.model_dump(mode="json")],
        "upstream_ticket_id": target_ticket.ticket_id,
        "prior_contract": (
            prior_contract.model_dump(mode="json")
            if prior_contract is not None
            else None
        ),
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return InteractionTicket(
        ticket_id=f"IT-{digest[:16]}",
        resume_token=f"IR-{digest[16:48]}",
        request_id=task.request_id,
        source_sha256=snapshot.source_sha256,
        instruction_sha256=target_ticket.instruction_sha256,
        reason=InteractionReason.TARGET_GROUNDING,
        round=round_number,
        questions=(question,),
        upstream_ticket_id=target_ticket.ticket_id,
        prior_contract=prior_contract,
    )


def perception_interaction_ticket(
    task: EditTask,
    snapshot: SceneSnapshot,
    packet: PerceptionPacket,
    *,
    round_number: int = 1,
    prior_contract: ClarificationContract | None = None,
) -> InteractionTicket:
    """Create a finite target-choice ticket directly from redacted perception."""

    selected = set(packet.selected_group_ids)
    options = tuple(
        InteractionOption(
            option_id=hypothesis.group_id,
            description=hypothesis.semantic_summary,
            marker_ids=hypothesis.marker_ids,
        )
        for hypothesis in packet.hypotheses
        if hypothesis.group_id in selected
    )
    if len(options) < 2:
        raise InteractionError("Ambiguous perception needs at least two target options")
    image_paths = tuple(dict.fromkeys(view.image_path for view in packet.focus_views))[
        :7
    ]
    question = InteractionQuestion(
        question_id=_question_id(round_number, 1),
        prompt="Which marked geometric target should be edited?",
        options=options,
        image_paths=image_paths,
    )
    instruction_sha256 = hashlib.sha256(task.instruction.strip().encode()).hexdigest()
    body = {
        "request_id": task.request_id,
        "source_sha256": snapshot.source_sha256,
        "instruction_sha256": instruction_sha256,
        "reason": InteractionReason.TARGET_GROUNDING.value,
        "round": round_number,
        "questions": [question.model_dump(mode="json")],
        "prior_contract": (
            prior_contract.model_dump(mode="json")
            if prior_contract is not None
            else None
        ),
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return InteractionTicket(
        ticket_id=f"IT-{digest[:16]}",
        resume_token=f"IR-{digest[16:48]}",
        request_id=task.request_id,
        source_sha256=snapshot.source_sha256,
        instruction_sha256=instruction_sha256,
        reason=InteractionReason.TARGET_GROUNDING,
        round=round_number,
        questions=(question,),
        prior_contract=prior_contract,
    )


def design_interaction_ticket(
    task: EditTask,
    snapshot: SceneSnapshot,
    questions: tuple[str, ...],
    policy: InteractionPolicy,
    *,
    round_number: int = 1,
    prior_contract: ClarificationContract | None = None,
) -> InteractionTicket:
    """Turn planner-declared missing decisions into one bounded external ticket."""

    bounded = questions[: policy.max_questions_per_round]
    if not bounded:
        raise InteractionError("A design interaction requires at least one question")
    modeled = tuple(
        InteractionQuestion(
            question_id=_question_id(round_number, index),
            prompt=question,
        )
        for index, question in enumerate(bounded, start=1)
    )
    instruction_sha256 = hashlib.sha256(task.instruction.strip().encode()).hexdigest()
    body = {
        "request_id": task.request_id,
        "source_sha256": snapshot.source_sha256,
        "instruction_sha256": instruction_sha256,
        "reason": InteractionReason.DESIGN_CHOICE.value,
        "round": round_number,
        "questions": [question.model_dump(mode="json") for question in modeled],
        "prior_contract": (
            prior_contract.model_dump(mode="json")
            if prior_contract is not None
            else None
        ),
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return InteractionTicket(
        ticket_id=f"IT-{digest[:16]}",
        resume_token=f"IR-{digest[16:48]}",
        request_id=task.request_id,
        source_sha256=snapshot.source_sha256,
        instruction_sha256=instruction_sha256,
        reason=InteractionReason.DESIGN_CHOICE,
        round=round_number,
        questions=modeled,
        prior_contract=prior_contract,
    )


def apply_interaction_resume(
    task: EditTask,
    snapshot: SceneSnapshot,
    policy: InteractionPolicy,
) -> InteractionResolution:
    """Validate one external response and install its immutable local contract."""

    raw = task.metadata.get("interaction_resume")
    if raw is None:
        return InteractionResolution(task=task, state=InteractionState.NOT_NEEDED)
    if not isinstance(raw, dict):
        raise InteractionError("interaction_resume must be a structured object")
    try:
        resume = InteractionResume.model_validate(raw)
    except ValidationError as exc:
        raise InteractionError(f"interaction_resume schema error: {exc}") from exc
    ticket = resume.ticket
    response = resume.response
    if ticket.request_id != task.request_id:
        raise InteractionError("The interaction ticket belongs to another request")
    if ticket.source_sha256 != snapshot.source_sha256:
        raise InteractionError("The interaction ticket belongs to another source")
    instruction_sha256 = hashlib.sha256(task.instruction.strip().encode()).hexdigest()
    if ticket.instruction_sha256 != instruction_sha256:
        raise InteractionError("The interaction ticket belongs to another instruction")
    if ticket.round > policy.max_rounds:
        raise InteractionError(
            "The interaction ticket exceeds the configured round limit"
        )
    if ticket.round == 1 and ticket.prior_contract is not None:
        raise InteractionError("A first-round ticket cannot carry a prior contract")
    if ticket.round > 1 and (
        ticket.prior_contract is None or ticket.prior_contract.round != ticket.round - 1
    ):
        raise InteractionError("The interaction ticket has a broken round history")
    if (
        response.ticket_id != ticket.ticket_id
        or response.resume_token != ticket.resume_token
    ):
        raise InteractionError(
            "The interaction response does not match its ticket token"
        )
    if response.disposition != InteractionDisposition.ANSWERED:
        metadata = dict(task.metadata)
        if ticket.prior_contract is not None:
            metadata["clarification_contract"] = ticket.prior_contract.model_dump(
                mode="json"
            )
        return InteractionResolution(
            task=task.model_copy(update={"metadata": metadata}),
            state=InteractionState.FALLBACK,
            contract=ticket.prior_contract,
        )

    questions = {question.question_id: question for question in ticket.questions}
    constraints: list[ClarificationConstraint] = []
    for answer in response.answers:
        question = questions.get(answer.question_id)
        if question is None:
            raise InteractionError("The interaction response names an unknown question")
        if question.options:
            offered = {option.option_id for option in question.options}
            if answer.selected_option_id not in offered:
                raise InteractionError(
                    "The selected interaction option was not offered"
                )
        elif answer.selected_option_id is not None:
            raise InteractionError(
                "A free-text interaction answer cannot select an option"
            )
        constraints.append(
            ClarificationConstraint(
                question_id=answer.question_id,
                answer_text=answer.answer_text,
                selected_option_id=answer.selected_option_id,
                reason=ticket.reason,
            )
        )
    answered = {constraint.question_id for constraint in constraints}
    if answered != set(questions):
        raise InteractionError(
            "Every question in an answered ticket requires one answer"
        )

    prior_constraints = (
        ticket.prior_contract.constraints if ticket.prior_contract is not None else ()
    )
    all_constraints = prior_constraints + tuple(constraints)
    if len({item.question_id for item in all_constraints}) != len(all_constraints):
        raise InteractionError("Interaction history reused a question identifier")
    response_sha256 = hashlib.sha256(
        json.dumps(
            {
                "prior_response_sha256": (
                    ticket.prior_contract.response_sha256
                    if ticket.prior_contract is not None
                    else None
                ),
                "response": response.model_dump(mode="json"),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    contract = ClarificationContract(
        ticket_id=ticket.ticket_id,
        response_sha256=response_sha256,
        reason=ticket.reason,
        round=ticket.round,
        constraints=all_constraints,
    )
    metadata = dict(task.metadata)
    metadata["clarification_contract"] = contract.model_dump(mode="json")
    if ticket.reason == InteractionReason.TARGET_GROUNDING:
        if len(constraints) != 1:
            raise InteractionError("A target ticket requires exactly one choice")
        selected = constraints[0].selected_option_id
        if selected is None:
            raise InteractionError("A target clarification requires a selected option")
        metadata["interaction_target_choice"] = selected
        if ticket.upstream_ticket_id is not None:
            metadata["target_choice"] = {
                "ticket_id": ticket.upstream_ticket_id,
                "candidate_id": selected,
            }
    return InteractionResolution(
        task=task.model_copy(update={"metadata": metadata}),
        state=InteractionState.RESUMED,
        contract=contract,
    )


def _question_id(round_number: int, index: int) -> str:
    return f"Q{((round_number - 1) * 3) + index:02d}"


__all__ = [
    "InteractionError",
    "InteractionPolicy",
    "InteractionResolution",
    "apply_interaction_resume",
    "design_interaction_ticket",
    "perception_interaction_ticket",
    "target_interaction_ticket",
]
