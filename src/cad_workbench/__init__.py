"""Interactive, snapshot-based CAD editing workbench."""

from .contracts import (
    CameraState,
    RenderRecord,
    SelectionHandle,
    ShapeSummary,
    SnapshotRecord,
    TaskSpec,
    TrialRecord,
    ValidationReport,
    WorkbenchFailure,
)
from .edit_decision import (
    DecisionAlternative,
    DecisionClause,
    EditDecision,
    EditDecisionStore,
    MaterialChoice,
)
from .inference_sandbox import (
    InferenceSandboxPolicy,
    build_inference_sandbox_policy,
    install_process_read_boundary,
    verify_sandbox_support,
)
from .openai_config import OpenAIOrchestratorConfig, PriceSchedule, UsageTotals
from .openai_orchestrator import OrchestrationResult
from .obligations import DecisionObligation, ObligationStore
from .request_contract import (
    RequestClause,
    RequestContract,
    RequestContractStore,
    RequestEnvelope,
)
from .task_loader import load_text_task

__all__ = [
    "CameraState",
    "DecisionObligation",
    "DecisionAlternative",
    "DecisionClause",
    "EditDecision",
    "EditDecisionStore",
    "InferenceSandboxPolicy",
    "MaterialChoice",
    "OpenAIOrchestratorConfig",
    "ObligationStore",
    "OrchestrationResult",
    "PriceSchedule",
    "RenderRecord",
    "RequestClause",
    "RequestContract",
    "RequestContractStore",
    "RequestEnvelope",
    "SelectionHandle",
    "ShapeSummary",
    "SnapshotRecord",
    "TaskSpec",
    "TrialRecord",
    "UsageTotals",
    "ValidationReport",
    "WorkbenchFailure",
    "build_inference_sandbox_policy",
    "install_process_read_boundary",
    "load_text_task",
    "verify_sandbox_support",
]
