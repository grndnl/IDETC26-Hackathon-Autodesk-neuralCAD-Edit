"""Private terminal-result and immutable-trace policy for one Harness run."""

from __future__ import annotations

from .models import HarnessResult, HarnessStatus
from .trace import TraceRecorder
from .usage import token_usage_from_trace


class RunLifecycle:
    """Own the sole HarnessResult construction and publication path."""

    def __init__(
        self,
        recorder: TraceRecorder,
        request_id: str,
        planner_name: str,
        reviewer_name: str | None,
    ) -> None:
        self._recorder = recorder
        self._base: dict[str, object] = {
            "request_id": request_id,
            "planner_name": planner_name,
            "reviewer_name": reviewer_name,
            "artifact_dir": str(recorder.output_dir),
        }

    def finish(
        self,
        status: HarnessStatus,
        **evidence: object,
    ) -> HarnessResult:
        """Validate, persist, and return one terminal run result."""

        self.remember(**evidence)
        if self._base.get("token_usage") is None:
            usage = token_usage_from_trace(self._recorder.output_dir)
            if usage is not None:
                self._base["token_usage"] = usage
        execution = self._base.get("execution")
        if execution is not None:
            if self._base.get("candidate_step") is None:
                self._base["candidate_step"] = getattr(
                    execution,
                    "output_step_path",
                    None,
                )
            if self._base.get("candidate_stl") is None:
                self._base["candidate_stl"] = getattr(
                    execution,
                    "output_stl_path",
                    None,
                )
        result = HarnessResult.model_validate({**self._base, "status": status})
        self._recorder.write_model("result.json", result)
        return result

    def remember(self, **evidence: object) -> None:
        """Retain typed-model evidence shared by later terminal outcomes."""

        unknown = set(evidence) - set(HarnessResult.model_fields)
        if unknown:
            raise TypeError(
                "Unknown HarnessResult evidence: " + ", ".join(sorted(unknown))
            )
        self._base.update(evidence)
