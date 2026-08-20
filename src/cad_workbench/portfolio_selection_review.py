"""Anonymous selection review for one immutable CAD trial portfolio."""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from .context import WorkbenchService
from .critic_tools import OPENAI_CRITIC_TOOLS, CriticToolRouter
from .late_commitment_contracts import (
    SelectedCandidateRecord,
    SelectionReview,
    canonical_digest,
)
from .late_commitment_review_protocol import (
    ReviewProtocol,
    ReviewProtocolResult,
    allocate_review_artifact_root,
    response_text,
)
from .late_commitment_store import LateCommitmentArtifactStore
from .openai_config import OpenAIOrchestratorConfig, UsageTotals
from .openai_media import RenderAttachmentBuilder
from .review_sources import BoundReviewSource
from .reviews import shape_delta
from .run_ledger import RunLedger
from .shape_backend import structural_regressions

SELECTION_REVIEW_PROMPT_VERSION = (
    "cad-portfolio-selection-review-v3-material-coverage"
)
_MAX_ISSUES = 12
_MAX_TEXT = 4000

SELECTION_REVIEW_FORMAT: dict[str, object] = {
    "type": "json_schema",
    "name": "cad_portfolio_selection_review",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "disposition": {
                "type": "string",
                "enum": ["SELECT", "PORTFOLIO_INCOMPLETE"],
            },
            "summary": {"type": "string"},
            "request_reading": {"type": "string"},
            "uncertainty_dimensions": {
                "type": "array",
                "items": {"type": "string"},
            },
            "strongest_missing_interpretation": {
                "type": ["string", "null"]
            },
            "strongest_missing_interpretation_material": {"type": "boolean"},
            "selected_slot": {"type": ["string", "null"]},
            "required_alternative": {"type": ["string", "null"]},
            "blocking_issues": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "disposition",
            "summary",
            "request_reading",
            "uncertainty_dimensions",
            "strongest_missing_interpretation",
            "strongest_missing_interpretation_material",
            "selected_slot",
            "required_alternative",
            "blocking_issues",
        ],
        "additionalProperties": False,
    },
}

SELECTION_REVIEW_PROMPT = """You are the independent read-only selection Reviewer. Infer the best-supported semantic interpretation from the exact text, starting model, and anonymous CAD alternatives. State your own request reading, every material uncertainty dimension, and the strongest missing interpretation before choosing an outcome. Mark strongest_missing_interpretation_material true when it changes the operation class, physical target, model/view-frame mapping, orientation, extent, or mechanism architecture enough to materially change the edited region. Prioritize those differences over small inferred numeric variations. Candidate labels A and B are fresh random slots; do not infer construction order or Engineer preference. SELECT the best-supported semantic interpretation even when its implementation has a correctable defect; exact verification owns implementation repair. When a material missing interpretation exists and expansion_available is true, you must use PORTFOLIO_INCOMPLETE and request that one specific alternative. When expansion is unavailable, select the closest supported interpretation while retaining the material-missing flag so exact verification and repair can improve it. Structural deltas and inherited-warning regressions are supplied identically for every slot. Do not seek human references, hidden benchmark targets, or metrics. Do not output persistent artifact identifiers."""


class SelectionTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class SelectionReviewResult:
    protocol: ReviewProtocolResult
    review: SelectionReview | None
    selected: SelectedCandidateRecord | None
    slot_mapping: Mapping[str, str]
    packet: Mapping[str, object]
    packet_sha256: str


class PortfolioSelectionReviewSession:
    def __init__(
        self,
        service: WorkbenchService,
        store: LateCommitmentArtifactStore,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: SelectionTransport,
        *,
        initial_usage: UsageTotals | None = None,
        shuffle: Callable[[list[object]], None] | None = None,
    ) -> None:
        self.service = service
        self.store = store
        self.config = config
        self.ledger = ledger
        self.transport = transport
        self.initial_usage = initial_usage or UsageTotals()
        self._shuffle = shuffle or secrets.SystemRandom().shuffle

    def run(self, portfolio_id: str) -> SelectionReviewResult:
        portfolio = self.store.read_portfolio(portfolio_id)
        facts = self.store.read_request_facts(portfolio.request_facts_id)
        facts_sha256 = canonical_digest(facts.to_data())
        if facts_sha256 != portfolio.request_facts_sha256:
            raise ValueError("portfolio request-facts binding is stale")
        entries = list(self.store.resolved_portfolio_entries(portfolio_id))
        self._shuffle(entries)
        slots = ("A", "B")[: len(entries)]
        slot_mapping = {
            slot: entry.trial_id for slot, entry in zip(slots, entries, strict=True)
        }
        sources: list[BoundReviewSource] = [
            BoundReviewSource.from_snapshot(
                self.service, portfolio.base_snapshot_id, role="START"
            )
        ]
        slot_packets: dict[str, object] = {}
        start_snapshot = self.service.controller.store.snapshot(
            portfolio.base_snapshot_id
        )
        for slot, entry in zip(slots, entries, strict=True):
            trial = self.service.controller.trial_executor.trial(entry.trial_id)
            if (
                not trial.is_keepable
                or trial.candidate_step is None
                or trial.validation is None
                or trial.base_snapshot_id != portfolio.base_snapshot_id
                or trial.candidate_sha256 != entry.candidate_sha256
                or canonical_digest(trial.validation.to_data())
                != entry.validation_sha256
            ):
                raise ValueError("portfolio entry no longer matches its immutable trial")
            source = BoundReviewSource.from_trial(
                self.service, entry.trial_id, role=slot
            )
            sources.append(source)
            hypothesis = self.store.read_hypothesis(entry.hypothesis_id)
            receipt_status = "NOT_APPLICABLE"
            receipt_summary: Mapping[str, object] | None = None
            if entry.receipt_binding_id is not None:
                binding = self.service.operation_receipts.read(
                    entry.receipt_binding_id
                )
                receipt_status = self.service.operation_receipts.verify_trial_binding(
                    binding,
                    trial_id=entry.trial_id,
                    request_facts_sha256=facts_sha256,
                    candidate_sha256=entry.candidate_sha256,
                    unit_context=self.service.shared_start_context().units.to_agent_data(),
                )
                receipt_summary = {
                    key: value
                    for key, value in binding.items()
                    if key
                    in {
                        "authority",
                        "phase",
                        "request_facts_sha256",
                        "candidate_sha256",
                        "unit_context",
                    }
                }
            slot_packets[slot] = {
                "candidate_sha256": entry.candidate_sha256,
                "validation": trial.validation.to_data(),
                "structural_delta": shape_delta(
                    start_snapshot.summary, trial.summary
                ),
                "new_inherited_warning_counts": structural_regressions(
                    trial.validation, start_snapshot.validation
                ),
                "validation_sha256": entry.validation_sha256,
                "receipt_status": receipt_status,
                "receipt": receipt_summary,
                "semantic_coverage": {
                    "interpretation": hypothesis.interpretation,
                    "signature": hypothesis.semantic_signature.to_data(),
                    "confidence": hypothesis.confidence,
                    "controlled_contrasts": [
                        item.to_data() for item in hypothesis.contrasts
                    ],
                },
                "supporting_evidence": self._bounded_evidence(entry.evidence_ids),
            }

        source_tuple = tuple(sources)
        atlas_records = {
            source.role: self.service.controller.atlases.render_bound_source(
                source,
                framing_sources=source_tuple,
                before_render=self.service._reserve_atlas_renders,
            )
            for source in source_tuple
        }
        attachments = RenderAttachmentBuilder(self.service)
        media = attachments.for_anonymous_atlases(
            tuple(
                (role, atlas_records[role].evidence_id)
                for role in ("START", *slots)
            )
        )
        if len(entries) == 2:
            comparison = self.service.controller.compare_trials(
                [entry.trial_id for entry in entries],
                views=["toprightiso", "front", "top"],
            )
            media.extend(
                attachments.for_anonymous_comparison(
                    comparison.evidence_id,
                    slot_by_trial_id={value: key for key, value in slot_mapping.items()},
                )
            )

        start_context = self.service.shared_start_context().to_agent_data()
        start_context.pop("task_id", None)
        starting_file = start_context.get("starting_file")
        if isinstance(starting_file, dict):
            starting_file.pop("path", None)
        workflow = self.store.load_current()
        expansion_available = (
            self.config.portfolio_expansion_enabled
            and workflow.expansion_count < self.store.expansion_limit
        )
        packet: dict[str, object] = {
            "authority": "anonymous-cad-portfolio-selection-v1",
            "prompt_version": SELECTION_REVIEW_PROMPT_VERSION,
            "portfolio_sha256": canonical_digest(portfolio.to_data()),
            "request": {
                "text": self.service.controller.store.task.request_text,
                "type": self.service.controller.store.task.request_type,
            },
            "request_facts": facts.to_data(),
            "request_facts_sha256": facts_sha256,
            "start_context": start_context,
            "available_slots": list(slots),
            "expansion_available": expansion_available,
            "slots": slot_packets,
            "visual_evidence": {
                "matched_atlases": True,
                "same_camera_comparison": len(entries) == 2,
            },
        }
        router = CriticToolRouter.from_sources(
            self.service,
            source_tuple,
            max_output_chars=self.config.max_tool_output_chars,
            artifact_root=allocate_review_artifact_root(
                self.service.controller.store.root, "portfolio_selection"
            ),
            analysis_role="selection_critic",
            analysis_timeout_seconds=self.config.worker_timeout_seconds,
        )
        allowed_tools = tuple(
            tool
            for tool in OPENAI_CRITIC_TOOLS
            if tool["name"] != "critic_read_evidence"
        )

        def validate_response(response: object) -> Mapping[str, object]:
            try:
                payload = json.loads(response_text(response))
            except json.JSONDecodeError as error:
                raise ValueError("selection review is not valid JSON") from error
            return validate_selection_payload(
                payload,
                available_slots=set(slots),
                expansion_available=expansion_available,
            )

        protocol = ReviewProtocol(
            self.config,
            self.ledger,
            self.transport,
            initial_usage=self.initial_usage,
        ).run(
            phase="portfolio_selection",
            packet=packet,
            tools=allowed_tools,
            router=router,
            validator=validate_response,
            response_format=SELECTION_REVIEW_FORMAT,
            instructions=SELECTION_REVIEW_PROMPT,
            input_parts=media,
        )
        if protocol.status != "VALIDATED" or protocol.payload is None:
            return SelectionReviewResult(
                protocol,
                None,
                None,
                dict(slot_mapping),
                packet,
                canonical_digest(packet),
            )
        review = SelectionReview.from_data(
            {
                "review_id": self.store.next_selection_review_id(),
                "portfolio_id": portfolio.portfolio_id,
                "portfolio_sha256": canonical_digest(portfolio.to_data()),
                **dict(protocol.payload),
            }
        )
        selected = self.store.record_selection(
            review, portfolio.portfolio_id, slot_mapping=slot_mapping
        )
        return SelectionReviewResult(
            protocol,
            review,
            selected,
            dict(slot_mapping),
            packet,
            canonical_digest(packet),
        )

    def _bounded_evidence(self, evidence_ids: tuple[str, ...]) -> list[object]:
        results: list[object] = []
        remaining = 20_000
        for evidence_id in evidence_ids[:8]:
            value = _without_private_ids(self.service.read_evidence(evidence_id))
            serialized = json.dumps(value, ensure_ascii=False, sort_keys=True)
            if len(serialized) > remaining:
                break
            results.append(value)
            remaining -= len(serialized)
        return results


def validate_selection_payload(
    payload: object,
    *,
    available_slots: set[str],
    expansion_available: bool,
) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        raise ValueError("selection review must be an object")
    expected = {
        "disposition",
        "summary",
        "request_reading",
        "uncertainty_dimensions",
        "strongest_missing_interpretation",
        "strongest_missing_interpretation_material",
        "selected_slot",
        "required_alternative",
        "blocking_issues",
    }
    if set(payload) != expected:
        raise ValueError("selection review does not match the closed schema")
    normalized = SelectionReview.from_data(
        {
            "review_id": "temporary-parent-id",
            "portfolio_id": "temporary-portfolio",
            "portfolio_sha256": "0" * 64,
            **dict(payload),
        }
    ).to_data()
    if normalized["disposition"] == "REJECT_ALL":
        raise ValueError("score-first selection does not permit REJECT_ALL")
    if (
        normalized["disposition"] == "PORTFOLIO_INCOMPLETE"
        and not expansion_available
    ):
        raise ValueError(
            "PORTFOLIO_INCOMPLETE is invalid after the expansion budget is exhausted"
        )
    if (
        normalized["disposition"] == "SELECT"
        and normalized["strongest_missing_interpretation_material"]
        and expansion_available
    ):
        raise ValueError(
            "a material missing interpretation must consume portfolio expansion"
        )
    selected_slot = normalized["selected_slot"]
    if selected_slot is not None and selected_slot not in available_slots:
        raise ValueError("selected slot is not available")
    for name in ("summary", "request_reading", "required_alternative"):
        value = normalized[name]
        if isinstance(value, str) and len(value) > _MAX_TEXT:
            raise ValueError(f"{name} exceeds the bounded review length")
    for name in ("uncertainty_dimensions", "blocking_issues"):
        values = normalized[name]
        if len(values) > _MAX_ISSUES or any(len(value) > _MAX_TEXT for value in values):
            raise ValueError(f"{name} exceeds the bounded review length")
    return {name: normalized[name] for name in expected}


def _without_private_ids(value: object) -> object:
    forbidden = (
        "trial",
        "hypothesis",
        "snapshot",
        "evidence_id",
        "source_id",
        "preference",
        "expansion",
        "label",
    )
    if isinstance(value, Mapping):
        return {
            str(key): _without_private_ids(item)
            for key, item in value.items()
            if not any(token in str(key).lower() for token in forbidden)
        }
    if isinstance(value, (list, tuple)):
        return [_without_private_ids(item) for item in value]
    return value
