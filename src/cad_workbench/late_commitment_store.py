"""Create-only durable authority for the late-commitment workflow."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .late_commitment_contracts import (
    PortfolioRecord,
    ProvisionalHypothesis,
    RequestFactsRecord,
    ReviewIssue,
    SelectedCandidateRecord,
    SelectionReview,
    VerificationReview,
    WorkflowState,
    canonical_digest,
)


_EDGES: dict[WorkflowState, frozenset[WorkflowState]] = {
    WorkflowState.CREATED: frozenset(
        {WorkflowState.CONTEXT_READY, WorkflowState.FAILED}
    ),
    WorkflowState.CONTEXT_READY: frozenset(
        {WorkflowState.CONSTRUCTING, WorkflowState.FAILED}
    ),
    WorkflowState.CONSTRUCTING: frozenset(
        {WorkflowState.PORTFOLIO_SUBMITTED, WorkflowState.FAILED}
    ),
    WorkflowState.PORTFOLIO_SUBMITTED: frozenset(
        {WorkflowState.SELECTION_REVIEW, WorkflowState.FAILED}
    ),
    WorkflowState.SELECTION_REVIEW: frozenset(
        {
            WorkflowState.SELECTED,
            WorkflowState.EXPANSION_SUBMITTED,
            WorkflowState.FAILED,
        }
    ),
    WorkflowState.EXPANSION_SUBMITTED: frozenset(
        {WorkflowState.SELECTION_REVIEW, WorkflowState.FAILED}
    ),
    WorkflowState.SELECTED: frozenset(
        {WorkflowState.VERIFICATION_REVIEW, WorkflowState.FAILED}
    ),
    WorkflowState.VERIFICATION_REVIEW: frozenset(
        {
            WorkflowState.VERIFIED,
            WorkflowState.REPAIR_SUBMITTED,
            WorkflowState.FAILED,
        }
    ),
    WorkflowState.REPAIR_SUBMITTED: frozenset(
        {
            WorkflowState.VERIFICATION_REVIEW,
            WorkflowState.RESELECTION_REQUIRED,
            WorkflowState.FAILED,
        }
    ),
    WorkflowState.RESELECTION_REQUIRED: frozenset(
        {WorkflowState.SELECTION_REVIEW, WorkflowState.FAILED}
    ),
    WorkflowState.VERIFIED: frozenset(
        {WorkflowState.PROMOTING, WorkflowState.FAILED}
    ),
    WorkflowState.PROMOTING: frozenset(
        {WorkflowState.SUCCEEDED, WorkflowState.FAILED}
    ),
    WorkflowState.SUCCEEDED: frozenset(),
    WorkflowState.FAILED: frozenset(),
}


@dataclass(frozen=True, slots=True)
class WorkflowRecord:
    transition_id: str
    ordinal: int
    source: WorkflowState
    target: WorkflowState
    artifact_ids: tuple[str, ...]
    previous_transition_sha256: str | None

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> "WorkflowRecord":
        expected = {
            "transition_id",
            "ordinal",
            "source",
            "target",
            "artifact_ids",
            "previous_transition_sha256",
        }
        if set(data) != expected:
            raise ValueError("workflow transition has invalid fields")
        transition_id = data["transition_id"]
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be non-empty text")
        ordinal = data["ordinal"]
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError("workflow ordinal must be nonnegative")
        raw_ids = data["artifact_ids"]
        if not isinstance(raw_ids, list) or any(
            not isinstance(item, str) or not item for item in raw_ids
        ):
            raise ValueError("artifact_ids must be an array of text")
        previous = data["previous_transition_sha256"]
        if previous is not None and (
            not isinstance(previous, str) or len(previous) != 64
        ):
            raise ValueError("previous transition digest is invalid")
        try:
            source = WorkflowState(data["source"])
            target = WorkflowState(data["target"])
        except (TypeError, ValueError) as error:
            raise ValueError("workflow state is invalid") from error
        return cls(
            transition_id,
            ordinal,
            source,
            target,
            tuple(raw_ids),
            previous,
        )

    def to_data(self) -> dict[str, object]:
        return {
            "transition_id": self.transition_id,
            "ordinal": self.ordinal,
            "source": self.source.value,
            "target": self.target.value,
            "artifact_ids": list(self.artifact_ids),
            "previous_transition_sha256": self.previous_transition_sha256,
        }


@dataclass(frozen=True, slots=True)
class LateCommitmentState:
    state: WorkflowState
    transition_count: int
    artifact_ids: tuple[str, ...]
    expansion_count: int
    repair_count: int
    last_transition_sha256: str | None


class LateCommitmentArtifactStore:
    """Persist case authority in independently hash-checked JSON records."""

    def __init__(
        self,
        case_root: Path,
        *,
        repair_limit: int = 1,
        expansion_limit: int = 1,
    ) -> None:
        if not isinstance(case_root, Path):
            raise ValueError("case_root must be a Path")
        for name, value in (
            ("repair_limit", repair_limit),
            ("expansion_limit", expansion_limit),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        self.case_root = case_root
        self.root = case_root / "semantic"
        self.repair_limit = repair_limit
        self.expansion_limit = expansion_limit

    def create_request_facts(
        self, payload: Mapping[str, object]
    ) -> RequestFactsRecord:
        self._reject_authoritative(payload, "facts_id")
        facts_id = self._next_id(self.root / "request_facts", "rq")
        record = RequestFactsRecord.from_data({"facts_id": facts_id, **dict(payload)})
        self._write_record(
            self.root / "request_facts" / f"{facts_id}.json",
            "request_facts",
            record.to_data(),
        )
        return record

    def read_request_facts(self, facts_id: str) -> RequestFactsRecord:
        payload = self._read_record(
            self.root / "request_facts" / f"{facts_id}.json",
            "request_facts",
        )
        return RequestFactsRecord.from_data(payload)

    def create_hypothesis(
        self, payload: Mapping[str, object]
    ) -> ProvisionalHypothesis:
        self._reject_authoritative(payload, "hypothesis_id")
        facts_id = payload.get("request_facts_id")
        if not isinstance(facts_id, str):
            raise ValueError("hypothesis requires request_facts_id")
        facts = self.read_request_facts(facts_id)
        if payload.get("request_facts_sha256") != canonical_digest(facts.to_data()):
            raise ValueError("hypothesis facts digest does not match stored facts")
        hypothesis_id = self._next_id(self.root / "hypotheses", "h")
        record = ProvisionalHypothesis.from_data(
            {"hypothesis_id": hypothesis_id, **dict(payload)}
        )
        self._write_record(
            self.root / "hypotheses" / f"{hypothesis_id}.json",
            "hypothesis",
            record.to_data(),
        )
        return record

    def read_hypothesis(self, hypothesis_id: str) -> ProvisionalHypothesis:
        payload = self._read_record(
            self.root / "hypotheses" / f"{hypothesis_id}.json",
            "hypothesis",
        )
        return ProvisionalHypothesis.from_data(payload)

    def create_portfolio(
        self,
        entries: Sequence[Mapping[str, object]],
        facts_id: str,
        *,
        base_snapshot_id: str,
        preferred_trial_id: str,
        expansion_of: str | None = None,
    ) -> PortfolioRecord:
        facts = self.read_request_facts(facts_id)
        for entry in entries:
            hypothesis_id = entry.get("hypothesis_id")
            if not isinstance(hypothesis_id, str):
                raise ValueError("portfolio entry requires hypothesis_id")
            try:
                hypothesis = self.read_hypothesis(hypothesis_id)
            except FileNotFoundError as error:
                raise ValueError(f"unknown hypothesis: {hypothesis_id}") from error
            if hypothesis.request_facts_id != facts_id:
                raise ValueError("portfolio hypotheses must share request facts")
        parent = None
        if expansion_of is not None:
            parent = self.read_portfolio(expansion_of)
        portfolio_id = self._next_id(self.root / "portfolios", "pf")
        record = PortfolioRecord.from_data(
            {
                "portfolio_id": portfolio_id,
                "request_facts_id": facts_id,
                "request_facts_sha256": canonical_digest(facts.to_data()),
                "base_snapshot_id": base_snapshot_id,
                "entries": [dict(item) for item in entries],
                "engineer_preferred_trial_id": preferred_trial_id,
                "expansion_of": expansion_of,
            }
        )
        if parent is not None:
            if parent.expansion_of is not None:
                raise ValueError("portfolio expansion depth exceeds one")
            if (
                parent.request_facts_id != record.request_facts_id
                or parent.request_facts_sha256 != record.request_facts_sha256
                or parent.base_snapshot_id != record.base_snapshot_id
            ):
                raise ValueError("portfolio expansion lineage changes immutable context")
            parent_by_trial = {item.trial_id: item for item in parent.entries}
            inherited = [
                item for item in record.entries if item.trial_id in parent_by_trial
            ]
            novel = [
                item for item in record.entries if item.trial_id not in parent_by_trial
            ]
            if len(novel) != 1:
                raise ValueError("portfolio expansion must add exactly one new trial")
            if record.engineer_preferred_trial_id != novel[0].trial_id:
                raise ValueError("expanded preference must name the new trial")
            if len(parent.entries) == 1:
                if inherited:
                    raise ValueError("single-slot expansion stores only the new trial")
            else:
                if len(inherited) != 1 or (
                    inherited[0].trial_id != parent.engineer_preferred_trial_id
                ):
                    raise ValueError(
                        "full-slot expansion must retain the preferred incumbent"
                    )
                if inherited[0] != parent_by_trial[inherited[0].trial_id]:
                    raise ValueError("expanded portfolio changes a parent entry")
        self._write_record(
            self.root / "portfolios" / f"{portfolio_id}.json",
            "portfolio",
            record.to_data(),
        )
        return record

    def read_portfolio(self, portfolio_id: str) -> PortfolioRecord:
        payload = self._read_record(
            self.root / "portfolios" / f"{portfolio_id}.json",
            "portfolio",
        )
        return PortfolioRecord.from_data(payload)

    def resolved_portfolio_entries(self, portfolio_id: str):
        """Return the exact initial-plus-expansion entry set in construction order."""

        portfolio = self.read_portfolio(portfolio_id)
        if portfolio.expansion_of is None:
            return portfolio.entries
        parent = self.read_portfolio(portfolio.expansion_of)
        if parent.expansion_of is not None:
            raise ValueError("portfolio expansion depth exceeds one")
        if (
            parent.request_facts_id != portfolio.request_facts_id
            or parent.request_facts_sha256 != portfolio.request_facts_sha256
            or parent.base_snapshot_id != portfolio.base_snapshot_id
        ):
            raise ValueError("portfolio expansion lineage changes immutable context")
        entries = (
            portfolio.entries
            if len(portfolio.entries) == 2
            else (*parent.entries, *portfolio.entries)
        )
        trial_ids = [entry.trial_id for entry in entries]
        if len(entries) > 2 or len(set(trial_ids)) != len(trial_ids):
            raise ValueError("resolved portfolio must contain one or two unique trials")
        return entries

    def next_selection_review_id(self) -> str:
        return self._next_id(self.root / "reviews/selection", "sr")

    def read_selection_review(self, review_id: str) -> SelectionReview:
        payload = self._read_record(
            self.root / "reviews/selection" / f"{review_id}.json",
            "selection_review",
        )
        return SelectionReview.from_data(payload)

    def read_selection(self, selection_id: str) -> SelectedCandidateRecord:
        payload = self._read_record(
            self.root / "selections" / f"{selection_id}.json",
            "selected_candidate",
        )
        return SelectedCandidateRecord.from_data(payload)

    def record_selection(
        self,
        review: SelectionReview,
        portfolio_id: str,
        *,
        slot_mapping: Mapping[str, str] | None = None,
    ) -> SelectedCandidateRecord | None:
        portfolio = self.read_portfolio(portfolio_id)
        if review.portfolio_id != portfolio_id:
            raise ValueError("selection review cites the wrong portfolio")
        if review.portfolio_sha256 != canonical_digest(portfolio.to_data()):
            raise ValueError("selection review portfolio digest does not match")
        self._write_record(
            self.root / "reviews/selection" / f"{review.review_id}.json",
            "selection_review",
            review.to_data(),
        )
        if review.disposition != "SELECT":
            return None
        if slot_mapping is None or review.selected_slot not in slot_mapping:
            raise ValueError("selected slot requires a parent-owned slot mapping")
        trial_id = slot_mapping[review.selected_slot]
        entry = next(
            (
                item
                for item in self.resolved_portfolio_entries(portfolio_id)
                if item.trial_id == trial_id
            ),
            None,
        )
        if entry is None:
            raise ValueError("selected slot resolves outside the portfolio")
        hypothesis = self.read_hypothesis(entry.hypothesis_id)
        selection_id = self._next_id(self.root / "selections", "sc")
        selected = SelectedCandidateRecord(
            selection_id,
            review.review_id,
            portfolio_id,
            trial_id,
            entry.candidate_sha256,
            hypothesis.semantic_signature,
        )
        self._write_record(
            self.root / "selections" / f"{selection_id}.json",
            "selected_candidate",
            selected.to_data(),
        )
        return selected

    def create_issues(
        self,
        review_id: str,
        issue_payloads: Sequence[Mapping[str, object]],
    ) -> tuple[ReviewIssue, ...]:
        records: list[ReviewIssue] = []
        for payload in issue_payloads:
            if "issue_id" in payload or "review_id" in payload:
                raise ValueError("issue IDs and review IDs are parent-owned")
            issue_id = self._next_id(self.root / "issues", "iss")
            record = ReviewIssue.from_data(
                {
                    "issue_id": issue_id,
                    "review_id": review_id,
                    "check_name": payload.get("check_name"),
                    "summary": payload.get("summary"),
                    "evidence_ids": payload.get("evidence_ids", []),
                    "required_value": payload.get("required_value"),
                    "observed_value": payload.get("observed_value"),
                    "closure_criterion": payload.get(
                        "closure_criterion",
                        "Resolve the stated issue and make its check pass.",
                    ),
                    "disposition": None,
                }
            )
            self._write_record(
                self.root / "issues" / f"{issue_id}.json",
                "review_issue",
                record.to_data(),
            )
            records.append(record)
        return tuple(records)

    def read_issue(self, issue_id: str) -> ReviewIssue:
        payload = self._read_record(
            self.root / "issues" / f"{issue_id}.json", "review_issue"
        )
        return ReviewIssue.from_data(payload)

    def issues_for_review(self, review_id: str) -> tuple[ReviewIssue, ...]:
        directory = self.root / "issues"
        if not directory.exists():
            return ()
        records = (
            ReviewIssue.from_data(self._read_record(path, "review_issue"))
            for path in sorted(directory.glob("iss-*.json"))
        )
        return tuple(record for record in records if record.review_id == review_id)

    def next_verification_id(self) -> str:
        return self._next_id(self.root / "reviews/verification", "vr")

    def read_verification(self, verification_id: str) -> VerificationReview:
        payload = self._read_record(
            self.root / "reviews/verification" / f"{verification_id}.json",
            "verification_review",
        )
        return VerificationReview.from_data(payload)

    def verifications_for_selection(
        self, selection_id: str
    ) -> tuple[VerificationReview, ...]:
        directory = self.root / "reviews/verification"
        if not directory.exists():
            return ()
        records = (
            VerificationReview.from_data(
                self._read_record(path, "verification_review")
            )
            for path in sorted(directory.glob("vr-*.json"))
        )
        return tuple(
            record for record in records if record.selection_id == selection_id
        )

    def open_issues_for_selection(
        self, selection_id: str
    ) -> tuple[ReviewIssue, ...]:
        issues: dict[str, ReviewIssue] = {}
        dispositions: dict[str, str | None] = {}
        for review in self.verifications_for_selection(selection_id):
            for issue_id, disposition in review.inherited_issue_dispositions:
                if issue_id not in issues:
                    issues[issue_id] = self.read_issue(issue_id)
                dispositions[issue_id] = disposition
            for issue in self.issues_for_review(review.verification_id):
                issues[issue.issue_id] = issue
                dispositions[issue.issue_id] = None
        return tuple(
            issue
            for issue_id, issue in issues.items()
            if dispositions[issue_id] in {None, "STILL_OPEN"}
        )

    def record_verification(self, review: VerificationReview) -> VerificationReview:
        self._write_record(
            self.root / "reviews/verification" / f"{review.verification_id}.json",
            "verification_review",
            review.to_data(),
        )
        return review

    def transition(
        self,
        expected: WorkflowState,
        target: WorkflowState,
        artifact_ids: Sequence[str],
    ) -> WorkflowRecord:
        state = self.load_current()
        if state.state is not expected:
            raise ValueError(
                f"workflow state is {state.state.value}, expected {expected.value}"
            )
        if target not in _EDGES[expected]:
            raise ValueError(
                f"invalid workflow transition: {expected.value} -> {target.value}"
            )
        if (
            target is WorkflowState.REPAIR_SUBMITTED
            and state.repair_count >= self.repair_limit
        ):
            raise ValueError("repair allowance is already exhausted")
        if (
            target is WorkflowState.EXPANSION_SUBMITTED
            and state.expansion_count >= self.expansion_limit
        ):
            raise ValueError("expansion allowance is already exhausted")
        if any(not isinstance(item, str) or not item for item in artifact_ids):
            raise ValueError("artifact IDs must be non-empty text")
        transition_id = f"tx-{state.transition_count:06d}"
        record = WorkflowRecord(
            transition_id,
            state.transition_count,
            expected,
            target,
            tuple(artifact_ids),
            state.last_transition_sha256,
        )
        self._write_record(
            self.root / "workflow/transitions" / f"{transition_id}.json",
            "workflow_transition",
            record.to_data(),
        )
        self._write_current(record)
        return record

    def load_current(self) -> LateCommitmentState:
        transition_dir = self.root / "workflow/transitions"
        paths = sorted(transition_dir.glob("tx-*.json")) if transition_dir.exists() else []
        state = WorkflowState.CREATED
        previous_digest: str | None = None
        artifacts: list[str] = []
        expansion_count = 0
        repair_count = 0
        for ordinal, path in enumerate(paths):
            payload = self._read_record(path, "workflow_transition")
            record = WorkflowRecord.from_data(payload)
            if record.transition_id != f"tx-{ordinal:06d}" or record.ordinal != ordinal:
                raise ValueError("workflow transition sequence is not monotonic")
            if record.source is not state:
                raise ValueError("workflow transition source breaks the durable chain")
            if record.previous_transition_sha256 != previous_digest:
                raise ValueError("workflow previous transition digest does not match")
            if record.target not in _EDGES[record.source]:
                raise ValueError("workflow transition edge is invalid")
            if record.target is WorkflowState.EXPANSION_SUBMITTED:
                expansion_count += 1
            if record.target is WorkflowState.REPAIR_SUBMITTED:
                repair_count += 1
            if (
                expansion_count > self.expansion_limit
                or repair_count > self.repair_limit
            ):
                raise ValueError("workflow allowance was exceeded")
            artifacts.extend(record.artifact_ids)
            state = record.target
            previous_digest = canonical_digest(record.to_data())
        return LateCommitmentState(
            state,
            len(paths),
            tuple(artifacts),
            expansion_count,
            repair_count,
            previous_digest,
        )

    @staticmethod
    def _reject_authoritative(payload: Mapping[str, object], field: str) -> None:
        if field in payload:
            raise ValueError(f"{field} is parent-owned")

    @staticmethod
    def _next_id(directory: Path, prefix: str) -> str:
        if not directory.exists():
            return f"{prefix}-000000"
        numbers: list[int] = []
        for path in directory.glob(f"{prefix}-*.json"):
            try:
                numbers.append(int(path.stem.split("-")[-1]))
            except ValueError as error:
                raise ValueError(f"malformed durable ID path: {path}") from error
        return f"{prefix}-{(max(numbers) + 1 if numbers else 0):06d}"

    @staticmethod
    def _write_record(path: Path, record_type: str, payload: Mapping[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema_version": 1,
            "record_type": record_type,
            "payload": dict(payload),
            "payload_sha256": canonical_digest(payload),
        }
        with path.open("x", encoding="utf-8") as stream:
            json.dump(envelope, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _read_record(path: Path, record_type: str) -> dict[str, object]:
        with path.open("r", encoding="utf-8") as stream:
            envelope = json.load(stream)
        if not isinstance(envelope, dict) or set(envelope) != {
            "schema_version",
            "record_type",
            "payload",
            "payload_sha256",
        }:
            raise ValueError("durable record envelope is invalid")
        if envelope["schema_version"] != 1 or envelope["record_type"] != record_type:
            raise ValueError("durable record type or schema is invalid")
        payload = envelope["payload"]
        if not isinstance(payload, dict):
            raise ValueError("durable record payload must be an object")
        if envelope["payload_sha256"] != canonical_digest(payload):
            raise ValueError("durable record payload digest does not match")
        return payload

    def _write_current(self, record: WorkflowRecord) -> None:
        directory = self.root / "workflow"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / "current.json"
        temporary = directory / f".current.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        payload = {
            "state": record.target.value,
            "transition_id": record.transition_id,
            "transition_sha256": canonical_digest(record.to_data()),
        }
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
