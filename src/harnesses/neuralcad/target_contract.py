"""A handle-free semantic target contract before CAD planning.

The public models in this module deliberately contain only opaque candidate-group
identifiers and rendered marker identifiers.  Exact B-rep members are validated
locally through :mod:`candidate_groups` and never copied into an outcome.
"""

from __future__ import annotations

import hashlib
import json
import re
from enum import StrEnum
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from .active_perception import FocusOutcome, PerceptionPacket
from .candidate_groups import CandidateGroupError, load_candidate_target_groups
from .models import (
    CandidateTargetGroup,
    EditTask,
    GroundedEditTask,
    Operation,
    SceneSnapshot,
    StrictModel,
)


class FrameTerm(StrEnum):
    """A user-relative directional term, never a claimed world axis."""

    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"
    TOP = "top"
    BOTTOM = "bottom"
    CENTER = "center"


class ReferenceFrameEvidence(StrictModel):
    """Frame language and marker evidence without coordinate-system claims."""

    terms: tuple[FrameTerm, ...] = ()
    resolved: bool
    basis: Literal["view_relative", "not_applicable", "clarification_choice"]
    marker_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_terms(self) -> ReferenceFrameEvidence:
        if len(set(self.terms)) != len(self.terms):
            raise ValueError("Reference-frame terms must be unique")
        if len(set(self.marker_ids)) != len(self.marker_ids):
            raise ValueError("Reference-frame markers must be unique")
        if self.terms and self.basis == "not_applicable":
            raise ValueError("Directional terms require view-relative evidence")
        if not self.terms and self.basis != "not_applicable":
            raise ValueError("A frame basis requires at least one directional term")
        return self


class TargetRoleEvidence(StrictModel):
    """An optional mechanical-role assertion, kept separate from topology."""

    role: str | None = None
    resolved: bool = False
    marker_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_role(self) -> TargetRoleEvidence:
        if self.role is not None and not self.role.strip():
            raise ValueError("A target role must not be blank")
        if self.resolved and self.role is None:
            raise ValueError("A resolved target role requires a role label")
        if len(set(self.marker_ids)) != len(self.marker_ids):
            raise ValueError("Target-role markers must be unique")
        return self


class TopologyIntent(StrictModel):
    """The safe, source-scoped description of one locked topology family."""

    target_group_id: str = Field(pattern=r"^TG\d{2}$")
    member_kind: Literal["solid", "face", "edge"]
    member_count: int = Field(ge=1)


class OperationIntent(StrictModel):
    """Allowed target operations, without parameters or exact topology."""

    compatible_operations: tuple[Operation, ...] = Field(min_length=1)
    requested_effect: str | None = None

    @model_validator(mode="after")
    def validate_operations(self) -> OperationIntent:
        if len(set(self.compatible_operations)) != len(self.compatible_operations):
            raise ValueError("Compatible operations must be unique")
        if self.requested_effect is not None and not self.requested_effect.strip():
            raise ValueError("Requested effect must not be blank")
        return self


class ContractObligation(StrictModel):
    """One request clause accounted for before planner invocation."""

    obligation_id: str = Field(pattern=r"^O\d{2}$")
    requirement: str = Field(min_length=1)
    status: Literal["bound", "preserve"] = "bound"


class SemanticTargetContract(StrictModel):
    """The complete, planner-safe contract for one selected target group."""

    source_sha256: str = Field(min_length=64, max_length=64)
    instruction_sha256: str = Field(min_length=64, max_length=64)
    target_lock_id: str = Field(pattern=r"^TL-[0-9a-f]{16}$")
    selected_group_id: str = Field(pattern=r"^TG\d{2}$")
    marker_ids: tuple[str, ...] = ()
    reference_frame: ReferenceFrameEvidence
    mechanical_role: TargetRoleEvidence
    topology_target: TopologyIntent
    operation_intent: OperationIntent
    obligations: tuple[ContractObligation, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_contract(self) -> SemanticTargetContract:
        if len(set(self.marker_ids)) != len(self.marker_ids):
            raise ValueError("Contract markers must be unique")
        if self.selected_group_id != self.topology_target.target_group_id:
            raise ValueError("Locked group and topology target must agree")
        identifiers = [item.obligation_id for item in self.obligations]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Contract obligations must be unique")
        return self


class ClarificationCandidate(StrictModel):
    """One finite, marker-linked user choice with no B-rep members."""

    group_id: str = Field(pattern=r"^TG\d{2}$")
    description: str = Field(min_length=1)
    member_kind: Literal["solid", "face", "edge"]
    member_count: int = Field(ge=1)
    marker_ids: tuple[str, ...] = ()


class ClarificationTicket(StrictModel):
    """A deterministic, source- and candidate-scoped clarification request."""

    ticket_id: str = Field(pattern=r"^TC-[0-9a-f]{16}$")
    source_sha256: str = Field(min_length=64, max_length=64)
    instruction_sha256: str = Field(min_length=64, max_length=64)
    question: str = Field(min_length=1)
    candidates: tuple[ClarificationCandidate, ...] = Field(min_length=2, max_length=3)

    @model_validator(mode="after")
    def validate_candidates(self) -> ClarificationTicket:
        identifiers = [candidate.group_id for candidate in self.candidates]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Clarification candidates must be unique")
        return self


class TargetChoice(StrictModel):
    """A choice from one ticket; ``None`` represents explicit abstention."""

    ticket_id: str = Field(pattern=r"^TC-[0-9a-f]{16}$")
    candidate_id: str | None = Field(default=None, pattern=r"^TG\d{2}$")


class TargetContractStatus(StrEnum):
    LOCKED = "locked"
    CLARIFICATION_REQUIRED = "clarification_required"
    ABSTAINED = "abstained"


class ContractFailure(StrictModel):
    """A fail-closed cause safe to persist in public evidence."""

    code: str = Field(min_length=1)
    message: str = Field(min_length=1)


class TargetContractOutcome(StrictModel):
    """The sole public result of semantic target contracting."""

    status: TargetContractStatus
    contract: SemanticTargetContract | None = None
    clarification: ClarificationTicket | None = None
    failure: ContractFailure | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> TargetContractOutcome:
        if self.status == TargetContractStatus.LOCKED:
            if self.contract is None or self.clarification is not None or self.failure:
                raise ValueError("A locked outcome requires only a contract")
        elif self.status == TargetContractStatus.CLARIFICATION_REQUIRED:
            if self.clarification is None or self.contract is not None or self.failure:
                raise ValueError("A clarification outcome requires only a ticket")
        elif (
            self.contract is not None
            or self.clarification is not None
            or not self.failure
        ):
            raise ValueError("An abstained outcome requires only a failure")
        return self


class _TargetSemantics(StrictModel):
    """Optional safe hints supplied by a local caller until a judge emits them."""

    reference_frame: ReferenceFrameEvidence | None = None
    target_role: TargetRoleEvidence | None = None
    operation_intent: OperationIntent | None = None
    obligations: tuple[str, ...] = ()


class SemanticTargetContractor:
    """Build a finite target lock or clarification without planning CAD geometry."""

    def resolve(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        packet: PerceptionPacket,
    ) -> TargetContractOutcome:
        """Resolve source-frozen candidates into a safe contract outcome.

        Candidate groups remain local to this method.  The returned models can be
        handed to a VLM without exposing B-rep handles or coordinates.
        """

        outcome = self._resolve(task, snapshot, packet)
        serialized = json.dumps(outcome.model_dump(mode="json"), sort_keys=True)
        if any(feature.handle in serialized for feature in snapshot.features):
            return _abstain(
                ContractFailure(
                    code="private_topology_leak",
                    message="Public target-contract evidence contained private topology.",
                )
            )
        return outcome

    def _resolve(
        self,
        task: EditTask,
        snapshot: SceneSnapshot,
        packet: PerceptionPacket,
    ) -> TargetContractOutcome:
        """Resolve after the public seam has installed its redaction gate."""

        error = _validate_packet(task, snapshot, packet)
        if error is not None:
            return _abstain(error)
        try:
            groups = load_candidate_target_groups(task, snapshot)
        except CandidateGroupError:
            return _abstain(
                ContractFailure(
                    code="candidate_group_error",
                    message="Source-frozen candidate targets could not be validated.",
                )
            )
        if not groups:
            return _abstain(
                ContractFailure(
                    code="no_candidate_groups",
                    message="No source-frozen candidate targets are available.",
                )
            )

        semantics, error = _semantics(task)
        if error is not None:
            return _abstain(error)
        assert semantics is not None

        selected = tuple(packet.selected_group_ids)
        if any(group_id not in groups for group_id in selected):
            return _abstain(
                ContractFailure(
                    code="unknown_packet_candidate",
                    message="The perception packet named an unavailable target candidate.",
                )
            )
        if packet.outcome == FocusOutcome.UNAVAILABLE:
            return _abstain(
                ContractFailure(
                    code="perception_unavailable",
                    message="Visual target perception was unavailable.",
                )
            )

        needs_frame_choice = (
            packet.outcome == FocusOutcome.FOCUSED
            and not _reference_frame(task, semantics).resolved
        )
        needs_choice = packet.outcome == FocusOutcome.AMBIGUOUS or needs_frame_choice
        if needs_choice:
            contextual = tuple(
                group_id for view in packet.focus_views for group_id in view.group_ids
            )
            candidate_ids = _clarification_ids(selected, contextual, groups)
            if len(candidate_ids) < 2:
                return _abstain(
                    ContractFailure(
                        code="finite_clarification_unavailable",
                        message="The unresolved target cannot be expressed as two or three choices.",
                    )
                )
            ticket = _ticket(task, snapshot, candidate_ids, groups)
            choice, error = _choice(task)
            if error is not None:
                return _abstain(error)
            if choice is None:
                return TargetContractOutcome(
                    status=TargetContractStatus.CLARIFICATION_REQUIRED,
                    clarification=ticket,
                )
            if choice.ticket_id != ticket.ticket_id:
                return _abstain(
                    ContractFailure(
                        code="stale_target_choice",
                        message="The target choice does not belong to this clarification ticket.",
                    )
                )
            if choice.candidate_id is None:
                return _abstain(
                    ContractFailure(
                        code="target_choice_abstained",
                        message="The supplied target choice explicitly abstained.",
                    )
                )
            if choice.candidate_id not in candidate_ids:
                return _abstain(
                    ContractFailure(
                        code="target_choice_not_offered",
                        message="The supplied target choice was not one of the offered candidates.",
                    )
                )
            return _lock(task, snapshot, groups[choice.candidate_id], semantics, True)

        if len(selected) != 1:
            return _abstain(
                ContractFailure(
                    code="focused_target_missing",
                    message="A focused perception result must identify exactly one target.",
                )
            )
        return _lock(task, snapshot, groups[selected[0]], semantics, False)


def _validate_packet(
    task: EditTask,
    snapshot: SceneSnapshot,
    packet: PerceptionPacket,
) -> ContractFailure | None:
    if packet.request_id != task.request_id:
        return ContractFailure(
            code="packet_request_mismatch",
            message="The perception packet belongs to a different edit request.",
        )
    if packet.source_sha256 != snapshot.source_sha256:
        return ContractFailure(
            code="packet_source_mismatch",
            message="The perception packet belongs to a different source snapshot.",
        )
    if packet.outcome != packet.report.outcome:
        return ContractFailure(
            code="packet_outcome_mismatch",
            message="The perception packet and report disagree about their outcome.",
        )
    return None


def _semantics(
    task: EditTask,
) -> tuple[_TargetSemantics | None, ContractFailure | None]:
    raw = task.metadata.get("target_semantics")
    if raw is None:
        return _TargetSemantics(), None
    if not isinstance(raw, dict):
        return None, ContractFailure(
            code="target_semantics_schema_error",
            message="Target semantics must be a structured safe metadata object.",
        )
    try:
        semantics = _TargetSemantics.model_validate(raw)
    except ValidationError:
        return None, ContractFailure(
            code="target_semantics_schema_error",
            message="Target semantics did not match the semantic-contract schema.",
        )
    instruction_terms = set(_instruction_frame_terms(task.instruction))
    if semantics.reference_frame is not None and not set(
        semantics.reference_frame.terms
    ).issubset(instruction_terms):
        return None, ContractFailure(
            code="reference_frame_instruction_mismatch",
            message="Reference-frame evidence added a direction absent from the request.",
        )
    return semantics, None


def _choice(task: EditTask) -> tuple[TargetChoice | None, ContractFailure | None]:
    raw = task.metadata.get("target_choice")
    if raw is None:
        return None, None
    if not isinstance(raw, dict):
        return None, ContractFailure(
            code="target_choice_schema_error",
            message="Target choice must be a ticket-scoped structured object.",
        )
    try:
        return TargetChoice.model_validate(raw), None
    except ValidationError:
        return None, ContractFailure(
            code="target_choice_schema_error",
            message="Target choice did not match the clarification schema.",
        )


def _reference_frame(
    task: EditTask,
    semantics: _TargetSemantics,
) -> ReferenceFrameEvidence:
    if semantics.reference_frame is not None:
        return semantics.reference_frame
    terms = _instruction_frame_terms(task.instruction)
    return ReferenceFrameEvidence(
        terms=terms,
        resolved=not terms,
        basis="not_applicable" if not terms else "view_relative",
    )


def _instruction_frame_terms(instruction: str) -> tuple[FrameTerm, ...]:
    text = instruction.casefold()
    return tuple(
        term for term in FrameTerm if re.search(rf"\b{re.escape(term.value)}\b", text)
    )


def _clarification_ids(
    preferred: tuple[str, ...],
    contextual: tuple[str, ...],
    groups: dict[str, CandidateTargetGroup],
) -> tuple[str, ...]:
    output: list[str] = []
    for group_id in (*preferred, *contextual, *sorted(groups)):
        if group_id not in groups:
            continue
        if group_id not in output:
            output.append(group_id)
        if len(output) == 3:
            break
    return tuple(output)


def _ticket(
    task: EditTask,
    snapshot: SceneSnapshot,
    candidate_ids: tuple[str, ...],
    groups: dict[str, CandidateTargetGroup],
) -> ClarificationTicket:
    instruction_sha = _instruction_sha(task.instruction)
    ticket_sha = hashlib.sha256(
        "\x00".join(
            (snapshot.source_sha256, instruction_sha, *sorted(candidate_ids))
        ).encode()
    ).hexdigest()
    return ClarificationTicket(
        ticket_id=f"TC-{ticket_sha[:16]}",
        source_sha256=snapshot.source_sha256,
        instruction_sha256=instruction_sha,
        question="Which marked candidate is the intended target?",
        candidates=tuple(
            ClarificationCandidate(
                group_id=group_id,
                description=groups[group_id].semantic_summary,
                member_kind=groups[group_id].member_kind,
                member_count=len(groups[group_id].member_handles),
                marker_ids=_marker_ids(task, groups[group_id]),
            )
            for group_id in candidate_ids
        ),
    )


def _lock(
    task: EditTask,
    snapshot: SceneSnapshot,
    group: CandidateTargetGroup,
    semantics: _TargetSemantics,
    chosen_by_clarification: bool,
) -> TargetContractOutcome:
    frame = _reference_frame(task, semantics)
    if chosen_by_clarification and not frame.resolved:
        frame = frame.model_copy(
            update={"resolved": True, "basis": "clarification_choice"}
        )
    markers = _marker_ids(task, group)
    if not set(frame.marker_ids).issubset(markers):
        return _abstain(
            ContractFailure(
                code="frame_marker_mismatch",
                message="Reference-frame evidence names markers outside the selected target.",
            )
        )
    role = semantics.target_role or TargetRoleEvidence()
    if not set(role.marker_ids).issubset(markers):
        return _abstain(
            ContractFailure(
                code="role_marker_mismatch",
                message="Mechanical-role evidence names markers outside the selected target.",
            )
        )
    operation = semantics.operation_intent or OperationIntent(
        compatible_operations=group.compatible_operations,
    )
    if not set(operation.compatible_operations).issubset(group.compatible_operations):
        return _abstain(
            ContractFailure(
                code="operation_incompatible_with_target",
                message="The declared operation is not compatible with the selected target.",
            )
        )
    obligations = semantics.obligations or (task.instruction.strip(),)
    contract = SemanticTargetContract(
        source_sha256=snapshot.source_sha256,
        instruction_sha256=_instruction_sha(task.instruction),
        target_lock_id=_lock_id(snapshot.source_sha256, group.group_id),
        selected_group_id=group.group_id,
        marker_ids=markers,
        reference_frame=frame,
        mechanical_role=role,
        topology_target=TopologyIntent(
            target_group_id=group.group_id,
            member_kind=group.member_kind,
            member_count=len(group.member_handles),
        ),
        operation_intent=operation,
        obligations=tuple(
            ContractObligation(
                obligation_id=f"O{index:02d}",
                requirement=obligation,
            )
            for index, obligation in enumerate(obligations, start=1)
        ),
    )
    return TargetContractOutcome(
        status=TargetContractStatus.LOCKED,
        contract=contract,
    )


def _marker_ids(task: EditTask, group: CandidateTargetGroup) -> tuple[str, ...]:
    raw_markers = (
        task.grounding.planner_markers
        if isinstance(task, GroundedEditTask)
        else task.metadata.get("planner_markers")
    )
    if not isinstance(raw_markers, (list, tuple)):
        return ()
    marker_by_member: dict[str, str] = {}
    for marker in raw_markers:
        if not isinstance(marker, dict):
            continue
        member = marker.get("handle")
        marker_id = marker.get("marker_id")
        if isinstance(member, str) and isinstance(marker_id, str):
            marker_by_member[member] = marker_id
    return tuple(
        marker_by_member[member]
        for member in group.marker_handles
        if member in marker_by_member
    )


def _instruction_sha(instruction: str) -> str:
    return hashlib.sha256(instruction.strip().encode()).hexdigest()


def _lock_id(source_sha256: str, group_id: str) -> str:
    return (
        "TL-"
        + hashlib.sha256(f"{source_sha256}\x00{group_id}".encode()).hexdigest()[:16]
    )


def _abstain(failure: ContractFailure) -> TargetContractOutcome:
    return TargetContractOutcome(status=TargetContractStatus.ABSTAINED, failure=failure)
