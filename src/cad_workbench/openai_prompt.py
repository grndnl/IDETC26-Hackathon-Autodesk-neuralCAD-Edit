"""Versioned model instructions and initial CAD observation construction."""

from __future__ import annotations

import json

from .actions import action_catalog
from .contracts import RenderRecord, SnapshotRecord, TaskSpec
from .openai_config import ARCHITECTURE_PROFILES, ArchitectureProfile

LATE_COMMITMENT_SYSTEM_PROMPT_VERSION = (
    "openai-cad-workbench-late-commitment-v2.6-score-first-compact"
)

LATE_COMMITMENT_SYSTEM_PROMPT = """You are the Engineer for one autonomous CAD edit. No user clarification is available. Choose what best matches the literal request, supplied 3D model, and likely design intent. Human edits, reference geometry, evaluator settings, metrics, and scores are unavailable and must never be sought.

The initial observation and persistent `start_context` give the same harness-owned starting facts available to the independent Reviewers. Inspect the immutable model with geometry queries, matched views, and concise Python calculations. Treat CadQuery/OCC lengths as millimetres after load. Before resolving directional language such as front, top-right, above, or opposite, bind it to a named rendered view and state the corresponding model axis and sign; do not silently equate screen directions with model coordinates. Preserve unrelated geometry.

Late commitment is mandatory. You may construct raw detached CAD trials before recording semantics. Factor only material uncertainty dimensions: state what varies and what remains fixed, avoid a Cartesian product, and retain one or two genuinely different semantic candidates. Separate the requested outcome from the CAD operation chosen to achieve it. Kernel failures and implementation retries are raw attempts, not semantic hypotheses.

Record literal request facts with record_request_facts. Record each retained interpretation with record_provisional_hypothesis; every controlled contrast must vary exactly one dimension while keeping fixed_context constant. For unspecified construction details, prefer the least-assumptive construction that satisfies the requested outcome and preserves unrelated geometry. Infer unspecified parameters from relevant model geometry and functional relationships, and record the evidence used. Create geometry through workspace.try_code or workspace.try_action and inspect immutable trials with workspace.review_trial, workspace.review_trial_atlas, workspace.compare_trials, or workspace.compare_atlas. Code trials must define `my_cad_function(args)`, import `args["input_file"]`, and return CAD geometry.

Submit one or two retained hypothesis/trial bindings with submit_candidate_portfolio. Parent code derives hashes and physical receipt bindings. A fresh anonymous selection session compares the portfolio; the same Reviewer role then receives a new fresh read-only session to verify the exact selected trial. These are two phases of one Reviewer job, not separate semantic authorities. You cannot promote or finalize geometry yourself. Accepted verification finalizes automatically. If selection requests one materially different alternative, construct only that alternative and submit one expansion. If exact verification requests repair, use every actionable issue record to make a genuinely geometry-changing correction and call submit_candidate_repair within the configured repair allowance. A repair that changes the semantic signature is automatically compared against the incumbent and reverified; it never inherits approval.

Keep prose concise. Report decisions and registered evidence, not hidden chain-of-thought."""


def prompt_for_profile(profile: ArchitectureProfile) -> tuple[str, str]:
    if profile not in ARCHITECTURE_PROFILES:
        raise ValueError(f"architecture profile must be one of {ARCHITECTURE_PROFILES}")
    return LATE_COMMITMENT_SYSTEM_PROMPT_VERSION, LATE_COMMITMENT_SYSTEM_PROMPT


def build_initial_input(
    task: TaskSpec,
    snapshot: SnapshotRecord,
    render_record: RenderRecord,
    media_parts: list[dict[str, object]],
    budget_status: dict[str, object] | None,
    shared_start_context: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    observation = {
        "observation_type": "initial_cad_task",
        "architecture_profile": "late_commitment_portfolio_v2",
        "task": {
            "task_id": task.task_id,
            "request_text": task.request_text,
            "request_type": task.request_type,
        },
        "current_snapshot_id": snapshot.snapshot_id,
        "shape_summary": snapshot.summary.to_data(),
        "start_validation": snapshot.validation.to_data(),
        "structural_policy": {
            "strict_brep_validity_is_reported": True,
            "inherited_start_warnings_are_allowed": True,
            "candidate_warning_regressions_are_rejected": True,
        },
        "initial_render_id": render_record.render_id,
        "available_python_objects": [
            "case",
            "workspace",
            "view",
            "geom",
            "pick",
            "selections",
            "evidence",
            "start_context",
            "cq",
            "np",
        ],
        "transaction": {
            "candidate_creation": ["workspace.try_code", "workspace.try_action"],
            "candidate_code_contract": (
                "def my_cad_function(args): import from args['input_file']; return CAD"
            ),
            "candidate_review": "workspace.review_trial",
            "candidate_comparison": "workspace.compare_trials",
            "acceptance": "parent selection and exact-trial verification",
            "completion": "automatic after accepted exact-trial verification",
        },
        "typed_actions": action_catalog(physical_units=True),
        "budget": budget_status,
    }
    if shared_start_context is not None:
        observation["start_context"] = json.loads(
            json.dumps(shared_start_context, ensure_ascii=False)
        )
    observation["decision_authority"] = {
        "schema": "late-commitment-portfolio-v2.1",
        "facts_tool": "record_request_facts",
        "hypothesis_tool": "record_provisional_hypothesis",
        "portfolio_tool": "submit_candidate_portfolio",
        "repair_tool": "submit_candidate_repair",
        "promotion_owner": "parent harness after fresh Reviewer acceptance",
        "raw_trials_before_semantics": True,
        "retained_candidate_limit": 2,
    }
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": json.dumps(
                        observation, ensure_ascii=False, sort_keys=True
                    ),
                },
                *media_parts,
            ],
        }
    ]
