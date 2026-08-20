"""Create-only run metadata and append-only sanitized event records."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import uuid
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .contracts import WorkbenchFailure
from .openai_config import OpenAIOrchestratorConfig, UsageTotals

STAGE_NAMES = frozenset(
    {"scout", "solver", "critic", "recovery", "render", "finalize"}
)
AGENT_ROLES = frozenset(
    {
        "scout",
        "solver",
        "decision_critic",
        "candidate_critic",
        "selection_reviewer",
        "verification_reviewer",
    }
)
_BASE_AGENT_ROLES = frozenset(
    {"scout", "solver", "decision_critic", "candidate_critic"}
)
REVIEW_PHASES = frozenset({"portfolio_selection", "trial_verification"})

_KEY_PATTERN = re.compile(r"\bsk-(?:proj-|admin-)?[A-Za-z0-9_-]{8,}\b")


def _git_output(repo_root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=5.0,
    )
    return completed.stdout.strip()


def capture_code_provenance(repo_root: Path | None = None) -> dict[str, object]:
    """Capture the exact checkout and model-facing protocol versions."""

    requested_root = Path(repo_root or Path(__file__).resolve().parents[2]).resolve()
    from .critic import CRITIC_PROMPT_VERSION
    from .decision_critic_session import DECISION_CRITIC_PROMPT_VERSION
    from .interpretation import SCOUT_PROMPT_VERSION
    from .minimal_candidate_critic import MINIMAL_CANDIDATE_CRITIC_PROMPT_VERSION
    from .openai_prompt import (
        LATE_COMMITMENT_SYSTEM_PROMPT_VERSION,
        MINIMAL_ADAPTIVE_SYSTEM_PROMPT_VERSION,
        SYSTEM_PROMPT_VERSION,
    )
    from .request_contract import CURRENT_CONTRACT_SCHEMA_VERSION

    protocols = {
        "solver_prompt": SYSTEM_PROMPT_VERSION,
        "minimal_adaptive_solver_prompt": MINIMAL_ADAPTIVE_SYSTEM_PROMPT_VERSION,
        "late_commitment_solver_prompt": LATE_COMMITMENT_SYSTEM_PROMPT_VERSION,
        "decision_critic_prompt": DECISION_CRITIC_PROMPT_VERSION,
        "minimal_candidate_critic_prompt": MINIMAL_CANDIDATE_CRITIC_PROMPT_VERSION,
        "interpretation_scout_prompt": SCOUT_PROMPT_VERSION,
        "candidate_critic_prompt": CRITIC_PROMPT_VERSION,
        "request_contract_schema": CURRENT_CONTRACT_SCHEMA_VERSION,
    }
    try:
        worktree_root = Path(
            _git_output(requested_root, "rev-parse", "--show-toplevel")
        ).resolve()
        commit = _git_output(worktree_root, "rev-parse", "HEAD")
        branch = _git_output(worktree_root, "branch", "--show-current") or None
        dirty = bool(_git_output(worktree_root, "status", "--porcelain"))
    except (OSError, subprocess.SubprocessError) as error:
        return {
            "available": False,
            "git_commit": None,
            "git_branch": None,
            "git_dirty": None,
            "worktree_root": str(requested_root),
            "protocol_versions": protocols,
            "limitations": [f"git provenance unavailable: {type(error).__name__}"],
        }
    return {
        "available": True,
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": dirty,
        "worktree_root": str(worktree_root),
        "protocol_versions": protocols,
        "limitations": [],
    }


def capture_dependency_provenance() -> dict[str, str | None]:
    """Return dependency identities without importing renderer-heavy packages."""

    def installed(distribution: str) -> str | None:
        try:
            return version(distribution)
        except PackageNotFoundError:
            return None

    return {
        "python": platform.python_version(),
        "cadquery": installed("cadquery"),
        "ocp": installed("cadquery-ocp"),
    }


def redact_secrets(value: object) -> object:
    """Return a detached JSON-safe value with OpenAI-shaped keys removed."""

    serialized = json.dumps(value, ensure_ascii=False, default=str)
    redacted = _KEY_PATTERN.sub("[REDACTED_OPENAI_KEY]", serialized)
    return json.loads(redacted)


def _transcript_safe(value: object, *, key: str | None = None) -> object:
    if isinstance(value, dict):
        return {
            str(name): _transcript_safe(item, key=str(name))
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_transcript_safe(item) for item in value]
    if key in {"image_url", "audio_url"} and isinstance(value, str):
        if value.startswith("data:"):
            return "[OMITTED_DATA_URL]"
    if key == "data" and isinstance(value, str) and len(value) > 256:
        return "[OMITTED_BINARY_DATA]"
    return value


def _response_item_data(item: object) -> dict[str, object]:
    result: dict[str, object] = {"type": getattr(item, "type", None)}
    for name in ("id", "call_id", "name", "arguments", "role", "status"):
        value = getattr(item, name, None)
        if value is not None:
            result[name] = value
    content = getattr(item, "content", None)
    if content is not None:
        result["content"] = [
            {
                key: getattr(part, key)
                for key in ("type", "text", "refusal")
                if getattr(part, key, None) is not None
            }
            for part in content
        ]
    return result


@dataclass(frozen=True, slots=True)
class RunLedger:
    root: Path
    manifest_path: Path
    events_path: Path

    @classmethod
    def initialize(
        cls,
        root: Path,
        *,
        task_id: str,
        config: OpenAIOrchestratorConfig,
    ) -> "RunLedger":
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        case_root = Path(root).resolve()
        case_root.mkdir(parents=True, exist_ok=True)
        manifest_path = case_root / "openai_run_manifest.json"
        events_path = case_root / "openai_events.jsonl"
        manifest = {
            "manifest_version": 2,
            "run_id": str(uuid.uuid4()),
            "task_id": task_id,
            "config": config.to_data(),
            "code_provenance": capture_code_provenance(),
            "dependency_provenance": capture_dependency_provenance(),
        }
        try:
            with manifest_path.open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False, sort_keys=True)
                stream.write("\n")
        except FileExistsError as error:
            raise WorkbenchFailure(
                "run_manifest_exists",
                "OpenAI run manifest already exists",
                details={"manifest_path": str(manifest_path)},
            ) from error
        try:
            events_path.touch(exist_ok=False)
        except FileExistsError as error:
            raise WorkbenchFailure(
                "run_events_exist",
                "OpenAI run event ledger already exists",
                details={"events_path": str(events_path)},
            ) from error
        transcripts = case_root / "transcripts"
        transcripts.mkdir(exist_ok=False)
        transcript_roles = set(_BASE_AGENT_ROLES)
        if config.architecture_profile == "late_commitment_portfolio_v2":
            transcript_roles.update({"selection_reviewer", "verification_reviewer"})
        for role in sorted(transcript_roles):
            (transcripts / f"{role}.jsonl").touch(exist_ok=False)
        return cls(case_root, manifest_path, events_path)

    def append(self, event: dict[str, object]) -> None:
        if not isinstance(event, dict):
            raise ValueError("event must be a dictionary")
        sanitized = redact_secrets(event)
        with self.events_path.open("a", encoding="utf-8") as stream:
            json.dump(sanitized, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")

    def append_transcript(
        self, agent_role: str, event: dict[str, object]
    ) -> None:
        if agent_role not in AGENT_ROLES:
            raise ValueError(f"unknown agent role: {agent_role}")
        if not isinstance(event, dict):
            raise ValueError("transcript event must be a dictionary")
        sanitized = redact_secrets(_transcript_safe(event))
        path = self.root / "transcripts" / f"{agent_role}.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            json.dump(sanitized, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")

    def record_api_request(
        self, agent_role: str, request: dict[str, object]
    ) -> None:
        tools = request.get("tools")
        tool_names = [
            tool.get("name")
            for tool in tools
            if isinstance(tool, dict) and isinstance(tool.get("name"), str)
        ] if isinstance(tools, list) else []
        self.append_transcript(
            agent_role,
            {
                "kind": "api_request",
                "model": request.get("model"),
                "reasoning": request.get("reasoning"),
                "instructions": request.get("instructions"),
                "input": request.get("input"),
                "previous_response_id": request.get("previous_response_id"),
                "max_output_tokens": request.get("max_output_tokens"),
                "metadata": request.get("metadata"),
                "text": request.get("text"),
                "tool_names": tool_names,
            },
        )

    def record_api_response(self, agent_role: str, response: object) -> None:
        usage = getattr(response, "usage", None)
        details = getattr(usage, "input_tokens_details", None)
        self.append_transcript(
            agent_role,
            {
                "kind": "api_response",
                "response_id": getattr(response, "id", None),
                "status": getattr(response, "status", None),
                "output": [
                    _response_item_data(item)
                    for item in (getattr(response, "output", None) or [])
                ],
                "usage": {
                    "input_tokens": int(
                        getattr(usage, "input_tokens", 0) or 0
                    ),
                    "cached_input_tokens": int(
                        getattr(details, "cached_tokens", 0) or 0
                    ),
                    "output_tokens": int(
                        getattr(usage, "output_tokens", 0) or 0
                    ),
                },
            },
        )

    def record_usage(self, stage: str, usage: UsageTotals) -> None:
        if stage not in STAGE_NAMES:
            raise ValueError(f"unknown run stage: {stage}")
        if not isinstance(usage, UsageTotals):
            raise TypeError("usage must be UsageTotals")
        self.append(
            {
                "kind": "stage_usage",
                "stage": stage,
                "usage_increment": usage.to_data(),
            }
        )

    def record_agent_usage(
        self,
        agent_role: str,
        usage: UsageTotals,
        *,
        review_phase: str | None = None,
    ) -> None:
        if agent_role not in AGENT_ROLES:
            raise ValueError(f"unknown agent role: {agent_role}")
        phase_roles = {
            "portfolio_selection": "selection_reviewer",
            "trial_verification": "verification_reviewer",
        }
        if review_phase is not None and phase_roles.get(review_phase) != agent_role:
            raise ValueError("review phase requires its dedicated Reviewer role")
        if not isinstance(usage, UsageTotals):
            raise TypeError("usage must be UsageTotals")
        event: dict[str, object] = {
            "kind": "agent_usage",
            "agent_role": agent_role,
            "usage_increment": usage.to_data(),
        }
        if review_phase is not None:
            event["review_phase"] = review_phase
        self.append(event)
