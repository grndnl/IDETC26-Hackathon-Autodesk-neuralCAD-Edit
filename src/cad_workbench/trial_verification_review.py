"""Fresh exact-trial verification with mechanical checks and stable issues."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

from .context import WorkbenchService
from .critic_tools import OPENAI_CRITIC_TOOLS, CriticToolRouter
from .late_commitment_contracts import (
    RequestFactsRecord,
    ReviewIssue,
    SemanticSignature,
    VerificationReview,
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
from .shape_backend import is_structurally_acceptable, structural_regressions

TRIAL_VERIFICATION_PROMPT_VERSION = "cad-trial-verification-review-v2-score-first"
ALL_VERIFICATION_CHECKS = frozenset(
    {
        "target",
        "operation",
        "placement",
        "orientation",
        "extent",
        "dimensions",
        "units",
        "count",
        "preservation",
        "relationships",
        "functionality",
        "structural_validity",
        "inherited_warnings",
        "literal_facts",
    }
)
_CHECK_RESULTS = ("PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE")
_ISSUE_DISPOSITIONS = ("CLOSED", "STILL_OPEN", "SUPERSEDED")

TRIAL_VERIFICATION_FORMAT: dict[str, object] = {
    "type": "json_schema",
    "name": "cad_exact_trial_verification",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "disposition": {
                "type": "string",
                "enum": ["ACCEPT", "REPAIR", "REJECT"],
            },
            "summary": {"type": "string"},
            "check_results": {
                "type": "object",
                "properties": {
                    name: {"type": "string", "enum": list(_CHECK_RESULTS)}
                    for name in sorted(ALL_VERIFICATION_CHECKS)
                },
                "required": sorted(ALL_VERIFICATION_CHECKS),
                "additionalProperties": False,
            },
            "blocking_issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "check_name": {
                            "type": "string",
                            "enum": sorted(ALL_VERIFICATION_CHECKS),
                        },
                        "summary": {"type": "string"},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "required_value": {
                            "type": ["string", "null"],
                        },
                        "observed_value": {
                            "type": ["string", "null"],
                        },
                        "closure_criterion": {"type": "string"},
                    },
                    "required": [
                        "check_name",
                        "summary",
                        "evidence_ids",
                        "required_value",
                        "observed_value",
                        "closure_criterion",
                    ],
                    "additionalProperties": False,
                },
            },
            "inherited_issue_dispositions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "issue_id": {"type": "string"},
                        "disposition": {
                            "type": "string",
                            "enum": list(_ISSUE_DISPOSITIONS),
                        },
                    },
                    "required": ["issue_id", "disposition"],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "disposition",
            "summary",
            "check_results",
            "blocking_issues",
            "inherited_issue_dispositions",
        ],
        "additionalProperties": False,
    },
}

TRIAL_VERIFICATION_PROMPT = """You are a fresh independent read-only Reviewer for one exact immutable CAD trial. Verify the literal request, selected semantic signature, exact geometry, physical receipt when present, structural delta, and every inherited issue. The harness supplies a complete check list: PASS every applicable check only with evidence; use NOT_APPLICABLE only where the packet marks a check non-required; UNKNOWN on a required check remains unresolved. Only values in literal request facts are exact hard constraints. A model-inferred numeric choice is not a defect merely because it differs slightly from an inferred ideal; block it only when the deviation materially violates the selected relationship, visible design intent, fit, or function. Structural validity is start-relative: the harness-owned structural_acceptance result already decides whether the candidate introduced or worsened a B-rep problem. An unchanged START warning is not a candidate failure, so copy the harness-owned PASS results for structural_validity and inherited_warnings. A consistent typed receipt proves parameter conversion, not resulting geometry. On repair verification, disposition every inherited issue as CLOSED, STILL_OPEN, or SUPERSEDED. Do not restate a STILL_OPEN inherited issue as a new issue. Describe each genuinely new blocker with evidence IDs, the required and observed values when measurable, and a concrete closure criterion; parent code assigns IDs. Do not seek human references, benchmark targets, or metrics."""


class VerificationTransport(Protocol):
    def create_response(self, **kwargs: object) -> object: ...


@dataclass(frozen=True, slots=True)
class VerificationReviewResult:
    protocol: ReviewProtocolResult
    review: VerificationReview | None
    issues: tuple[ReviewIssue, ...]
    packet: Mapping[str, object]
    packet_sha256: str


def compile_required_checks(
    facts: RequestFactsRecord, signature: SemanticSignature
) -> frozenset[str]:
    """Compile applicability from literal records without interpreting geometry."""
    if not isinstance(facts, RequestFactsRecord):
        raise TypeError("facts must be RequestFactsRecord")
    if not isinstance(signature, SemanticSignature):
        raise TypeError("signature must be SemanticSignature")
    required = {
        "target",
        "operation",
        "placement",
        "extent",
        "structural_validity",
        "inherited_warnings",
        "literal_facts",
    }
    if signature.orientation is not None:
        required.add("orientation")
    if facts.dimensions:
        required.update({"dimensions", "units"})
    if facts.feature_counts or signature.count is not None:
        required.add("count")
    required.update({"preservation", "functionality"})
    if facts.explicit_relationships:
        required.add("relationships")
    return frozenset(required)


class TrialVerificationReviewSession:
    def __init__(
        self,
        service: WorkbenchService,
        store: LateCommitmentArtifactStore,
        config: OpenAIOrchestratorConfig,
        ledger: RunLedger,
        transport: VerificationTransport,
        *,
        initial_usage: UsageTotals | None = None,
    ) -> None:
        self.service = service
        self.store = store
        self.config = config
        self.ledger = ledger
        self.transport = transport
        self.initial_usage = initial_usage or UsageTotals()

    def run(
        self,
        selection_id: str,
        *,
        repair_trial_id: str | None = None,
        inherited_selection_id: str | None = None,
    ) -> VerificationReviewResult:
        selection = self.store.read_selection(selection_id)
        selection_review = self.store.read_selection_review(
            selection.selection_review_id
        )
        portfolio = self.store.read_portfolio(selection.portfolio_id)
        facts = self.store.read_request_facts(portfolio.request_facts_id)
        facts_sha256 = canonical_digest(facts.to_data())
        if facts_sha256 != portfolio.request_facts_sha256:
            raise ValueError("selected portfolio has a stale request-facts binding")
        inherited = self.store.open_issues_for_selection(
            inherited_selection_id or selection_id
        )
        if inherited and repair_trial_id is None and inherited_selection_id is None:
            raise ValueError("open verification issues require an explicit repair trial")
        if not inherited and repair_trial_id is not None:
            raise ValueError("repair trial supplied without an open verification issue")
        trial_id = selection.trial_id if repair_trial_id is None else repair_trial_id
        trial = self.service.controller.trial_executor.trial(trial_id)
        if (
            not trial.is_keepable
            or trial.candidate_step is None
            or trial.summary is None
            or trial.validation is None
            or trial.base_snapshot_id != portfolio.base_snapshot_id
        ):
            raise ValueError("verification target is not a reviewable immutable trial")
        source = BoundReviewSource.from_trial(
            self.service, trial_id, role="CANDIDATE"
        )
        if source.candidate_sha256 != trial.candidate_sha256:
            raise ValueError("immutable trial hash changed before verification")
        if repair_trial_id is None and source.candidate_sha256 != selection.candidate_sha256:
            raise ValueError("selection no longer binds the exact selected trial")

        selected_entry = next(
            (
                entry
                for entry in self.store.resolved_portfolio_entries(
                    portfolio.portfolio_id
                )
                if entry.trial_id == selection.trial_id
            ),
            None,
        )
        if selected_entry is None:
            raise ValueError("selection cites a trial outside its portfolio")
        receipt_status = "NOT_APPLICABLE"
        receipt: Mapping[str, object] | None = None
        binding_id = (
            selected_entry.receipt_binding_id
            if repair_trial_id is None
            else self._repair_binding_id(trial_id)
        )
        if binding_id is not None:
            binding = self.service.operation_receipts.read(binding_id)
            receipt_status = self.service.operation_receipts.verify_trial_binding(
                binding,
                trial_id=trial_id,
                request_facts_sha256=facts_sha256,
                candidate_sha256=source.candidate_sha256,
                unit_context=self.service.shared_start_context().units.to_agent_data(),
            )
            receipt = {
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

        start_snapshot = self.service.controller.store.snapshot(
            portfolio.base_snapshot_id
        )
        required = compile_required_checks(facts, selection.semantic_signature)
        start_context = self.service.shared_start_context().to_agent_data()
        start_context.pop("task_id", None)
        starting_file = start_context.get("starting_file")
        if isinstance(starting_file, dict):
            starting_file.pop("path", None)
        new_regressions = structural_regressions(
            trial.validation, start_snapshot.validation
        )
        structural_accepted = is_structurally_acceptable(
            trial.validation, start_snapshot.validation
        )
        if not structural_accepted:
            raise ValueError(
                "verification target failed the harness structural-acceptance gate"
            )
        harness_check_results = {
            "structural_validity": "PASS",
            "inherited_warnings": "PASS",
        }
        packet: dict[str, object] = {
            "authority": "exact-cad-trial-verification-v1",
            "prompt_version": TRIAL_VERIFICATION_PROMPT_VERSION,
            "request": {
                "text": self.service.controller.store.task.request_text,
                "type": self.service.controller.store.task.request_type,
            },
            "request_facts": facts.to_data(),
            "request_facts_sha256": facts_sha256,
            "start_context": start_context,
            "selected_semantic_signature": selection.semantic_signature.to_data(),
            "selection_rationale": {
                "summary": selection_review.summary,
                "request_reading": selection_review.request_reading,
                "uncertainty_dimensions": list(
                    selection_review.uncertainty_dimensions
                ),
                "strongest_missing_interpretation": (
                    selection_review.strongest_missing_interpretation
                ),
                "strongest_missing_interpretation_material": (
                    selection_review.strongest_missing_interpretation_material
                ),
            },
            "candidate_sha256": source.candidate_sha256,
            "validation": trial.validation.to_data(),
            "structural_delta": shape_delta(start_snapshot.summary, trial.summary),
            "new_inherited_warning_counts": new_regressions,
            "structural_acceptance": {
                "authority": "harness",
                "status": "PASS" if structural_accepted else "FAIL",
                "start_brep_valid": start_snapshot.validation.is_valid,
                "candidate_brep_valid": trial.validation.is_valid,
                "new_regressions": new_regressions,
            },
            "receipt_status": receipt_status,
            "receipt": receipt,
            "required_checks": sorted(required),
            "all_checks": sorted(ALL_VERIFICATION_CHECKS),
            "inherited_issues": [
                {
                    "issue_id": issue.issue_id,
                    "check_name": issue.check_name,
                    "summary": issue.summary,
                }
                for issue in inherited
            ],
        }
        sources = (
            BoundReviewSource.from_snapshot(
                self.service, portfolio.base_snapshot_id, role="START"
            ),
            source,
        )
        atlas_records = {
            item.role: self.service.controller.atlases.render_bound_source(
                item,
                framing_sources=sources,
                before_render=self.service._reserve_atlas_renders,
            )
            for item in sources
        }
        media = RenderAttachmentBuilder(self.service).for_anonymous_atlases(
            (
                ("START", atlas_records["START"].evidence_id),
                ("CANDIDATE", atlas_records["CANDIDATE"].evidence_id),
            )
        )
        router = CriticToolRouter.from_sources(
            self.service,
            sources,
            max_output_chars=self.config.max_tool_output_chars,
            artifact_root=allocate_review_artifact_root(
                self.service.controller.store.root, "trial_verification"
            ),
            analysis_role="candidate_critic",
            analysis_timeout_seconds=self.config.worker_timeout_seconds,
        )
        allowed_tools = tuple(
            tool
            for tool in OPENAI_CRITIC_TOOLS
            if tool["name"] != "critic_read_evidence"
        )
        inherited_ids = {issue.issue_id for issue in inherited}

        def validate_response(response: object) -> Mapping[str, object]:
            try:
                payload = json.loads(response_text(response))
            except json.JSONDecodeError as error:
                raise ValueError("verification review is not valid JSON") from error
            return validate_verification_payload(
                payload,
                required_checks=required,
                inherited_issue_ids=inherited_ids,
                inherited_issues=inherited,
                harness_check_results=harness_check_results,
            )

        protocol = ReviewProtocol(
            self.config,
            self.ledger,
            self.transport,
            initial_usage=self.initial_usage,
        ).run(
            phase="trial_verification",
            packet=packet,
            tools=allowed_tools,
            router=router,
            validator=validate_response,
            response_format=TRIAL_VERIFICATION_FORMAT,
            instructions=TRIAL_VERIFICATION_PROMPT,
            input_parts=media,
        )
        packet_sha256 = canonical_digest(packet)
        if protocol.status != "VALIDATED" or protocol.payload is None:
            return VerificationReviewResult(
                protocol, None, (), packet, packet_sha256
            )
        verification_id = self.store.next_verification_id()
        new_issue_payloads = protocol.payload["blocking_issues"]
        assert isinstance(new_issue_payloads, list)
        new_issues = self.store.create_issues(
            verification_id, new_issue_payloads
        )
        inherited_dispositions = {
            item["issue_id"]: item["disposition"]
            for item in protocol.payload["inherited_issue_dispositions"]
        }
        blocking_ids = [issue.issue_id for issue in new_issues]
        blocking_ids.extend(
            issue_id
            for issue_id, disposition in inherited_dispositions.items()
            if disposition == "STILL_OPEN"
        )
        review = VerificationReview.from_data(
            {
                "verification_id": verification_id,
                "selection_id": selection.selection_id,
                "trial_id": trial_id,
                "candidate_sha256": source.candidate_sha256,
                "disposition": protocol.payload["disposition"],
                "summary": protocol.payload["summary"],
                "check_results": protocol.payload["check_results"],
                "blocking_issue_ids": blocking_ids,
                "inherited_issue_dispositions": inherited_dispositions,
            }
        )
        self.store.record_verification(review)
        return VerificationReviewResult(
            protocol, review, new_issues, packet, packet_sha256
        )

    def _repair_binding_id(self, trial_id: str) -> str | None:
        path = (
            self.service.controller.store.root
            / "trials"
            / trial_id
            / "operation_receipt_binding.json"
        )
        if not path.is_file():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
        payload = value.get("payload") if isinstance(value, dict) else None
        if isinstance(payload, dict) and isinstance(payload.get("binding_id"), str):
            return payload["binding_id"]
        if isinstance(value, dict) and isinstance(value.get("binding_id"), str):
            return value["binding_id"]
        raise ValueError("repair receipt binding artifact is malformed")


def validate_verification_payload(
    payload: object,
    *,
    required_checks: frozenset[str],
    inherited_issue_ids: set[str],
    inherited_issues: tuple[ReviewIssue, ...] = (),
    harness_check_results: Mapping[str, str] | None = None,
) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        raise ValueError("verification review must be an object")
    expected = {
        "disposition",
        "summary",
        "check_results",
        "blocking_issues",
        "inherited_issue_dispositions",
    }
    if set(payload) != expected:
        raise ValueError("verification review does not match the closed schema")
    disposition = payload["disposition"]
    if disposition not in {"ACCEPT", "REPAIR", "REJECT"}:
        raise ValueError("verification disposition is invalid")
    summary = payload["summary"]
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 4000:
        raise ValueError("verification summary must be bounded non-empty text")
    raw_checks = payload["check_results"]
    if not isinstance(raw_checks, Mapping) or set(raw_checks) != ALL_VERIFICATION_CHECKS:
        raise ValueError("verification must report every closed check")
    checks: dict[str, str] = {}
    for name, result in raw_checks.items():
        if result not in _CHECK_RESULTS:
            raise ValueError("verification check result is invalid")
        if name in required_checks and result == "NOT_APPLICABLE":
            raise ValueError(f"required check {name} cannot be NOT_APPLICABLE")
        if name not in required_checks and result != "NOT_APPLICABLE":
            raise ValueError(f"non-required check {name} must be NOT_APPLICABLE")
        checks[str(name)] = str(result)
    for name, expected_result in (harness_check_results or {}).items():
        if checks.get(name) != expected_result:
            raise ValueError(
                f"harness-owned check {name} must be {expected_result}"
            )
    if disposition == "ACCEPT":
        nonpassing = sorted(
            name for name in required_checks if checks[name] != "PASS"
        )
        if nonpassing:
            raise ValueError(
                "required check must PASS for ACCEPT: " + ", ".join(nonpassing)
            )
    raw_issues = payload["blocking_issues"]
    if not isinstance(raw_issues, list) or len(raw_issues) > 12:
        raise ValueError("blocking_issues must be a bounded array")
    issues: list[dict[str, object]] = []
    for item in raw_issues:
        issue_fields = {
            "check_name",
            "summary",
            "evidence_ids",
            "required_value",
            "observed_value",
            "closure_criterion",
        }
        if not isinstance(item, Mapping) or set(item) != issue_fields:
            raise ValueError("blocking issue does not match the closed schema")
        check_name = item["check_name"]
        issue_summary = item["summary"]
        if check_name not in ALL_VERIFICATION_CHECKS:
            raise ValueError("blocking issue check is invalid")
        if checks[str(check_name)] not in {"FAIL", "UNKNOWN"}:
            raise ValueError("blocking issue requires a failed or unknown check")
        if (
            not isinstance(issue_summary, str)
            or not issue_summary.strip()
            or len(issue_summary) > 4000
        ):
            raise ValueError("blocking issue summary is invalid")
        evidence_ids = item["evidence_ids"]
        if not isinstance(evidence_ids, list) or any(
            not isinstance(value, str) or not value.strip()
            for value in evidence_ids
        ):
            raise ValueError("blocking issue evidence_ids are invalid")
        required_value = item["required_value"]
        observed_value = item["observed_value"]
        if required_value is not None and (
            not isinstance(required_value, str) or not required_value.strip()
        ):
            raise ValueError("blocking issue required_value is invalid")
        if observed_value is not None and (
            not isinstance(observed_value, str) or not observed_value.strip()
        ):
            raise ValueError("blocking issue observed_value is invalid")
        closure_criterion = item["closure_criterion"]
        if (
            not isinstance(closure_criterion, str)
            or not closure_criterion.strip()
            or len(closure_criterion) > 4000
        ):
            raise ValueError("blocking issue closure_criterion is invalid")
        issues.append(
            {
                "check_name": str(check_name),
                "summary": issue_summary.strip(),
                "evidence_ids": [value.strip() for value in evidence_ids],
                "required_value": (
                    None if required_value is None else required_value.strip()
                ),
                "observed_value": (
                    None if observed_value is None else observed_value.strip()
                ),
                "closure_criterion": closure_criterion.strip(),
            }
        )
    raw_inherited = payload["inherited_issue_dispositions"]
    if not isinstance(raw_inherited, list):
        raise ValueError("inherited issue dispositions must be an array")
    inherited: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw_inherited:
        if not isinstance(item, Mapping) or set(item) != {"issue_id", "disposition"}:
            raise ValueError("inherited issue disposition is malformed")
        issue_id = item["issue_id"]
        issue_disposition = item["disposition"]
        if (
            not isinstance(issue_id, str)
            or issue_id not in inherited_issue_ids
            or issue_id in seen
        ):
            raise ValueError("inherited issue ID is missing, unknown, or duplicated")
        if issue_disposition not in _ISSUE_DISPOSITIONS:
            raise ValueError("inherited issue disposition is invalid")
        seen.add(issue_id)
        inherited.append(
            {"issue_id": issue_id, "disposition": str(issue_disposition)}
        )
    if seen != inherited_issue_ids:
        raise ValueError("every inherited issue requires a disposition")
    unresolved_inherited = any(
        item["disposition"] == "STILL_OPEN" for item in inherited
    )
    still_open_ids = {
        item["issue_id"]
        for item in inherited
        if item["disposition"] == "STILL_OPEN"
    }
    still_open_checks = {
        issue.check_name
        for issue in inherited_issues
        if issue.issue_id in still_open_ids
    }
    duplicate_checks = sorted(
        {str(item["check_name"]) for item in issues} & still_open_checks
    )
    if duplicate_checks:
        raise ValueError(
            "new blocking issues duplicate STILL_OPEN inherited checks: "
            + ", ".join(duplicate_checks)
        )
    if disposition == "ACCEPT" and (issues or unresolved_inherited):
        raise ValueError("ACCEPT cannot retain blocking issues")
    if disposition in {"REPAIR", "REJECT"} and not (issues or unresolved_inherited):
        raise ValueError(f"{disposition} requires a blocking issue")
    return {
        "disposition": str(disposition),
        "summary": summary.strip(),
        "check_results": checks,
        "blocking_issues": issues,
        "inherited_issue_dispositions": inherited,
    }
