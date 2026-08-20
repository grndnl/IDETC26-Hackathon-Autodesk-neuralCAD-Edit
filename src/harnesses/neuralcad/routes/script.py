"""VLM-authored CadQuery script route with bounded repair evidence."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import cadquery as cq
from pydantic import Field, JsonValue, model_validator

from src.utils.mesh_export import export_stl

from ..live_models import (
    OPENROUTER_BASE_URL,
    ModelCallRecord,
    _RecordedAdapter,
    _image_data_url,
    build_openai_client,
    load_env_value,
    model_provider,
    provider_api_key_names,
    provider_model_id,
)
from ..models import (
    CandidateDisposition,
    EditTask,
    HarnessResult,
    HarnessStatus,
    RouteStatus,
    RouteTrial,
    StrictModel,
    TokenUsage,
)
from ..observation import SharedObservation
from ..planner_evidence import build_source_inventory
from ..trace import file_sha256
from ..usage import token_usage_from_payloads
from .base import Route
from .geometry import source_similarity

SCRIPT_SYSTEM_PROMPT = """You write one self-contained CadQuery Python edit script.
Return exactly one JSON object with one string field named script; do not use Markdown fences.
The subprocess already binds SOURCE_STEP to the absolute source STEP path and imports are allowed.
Import the source with cadquery, perform the requested edit, and assign the final CadQuery Workplane,
Shape, or Assembly to a global variable named result. Do not read reference or ground-truth geometry.
Do not use network access, subprocesses, shell commands, or write output files yourself. Preserve all
unrequested geometry. On a repair turn, fix the exact supplied traceback and stderr without hiding it.
A grip, anti-slip, knurl, spline, or serration feature on a cylindrical surface runs ALONG the axis, not around it: axial ridges resist rotation, and rotation is what slipping means for a shaft, pin, bore, or sleeve. Cut circumferential rings only when the request names axial retention, pull-out, a retaining ring, or a seal."""

_CHILD_RUNNER = r"""from __future__ import annotations

import os
import sys
from pathlib import Path

import cadquery as cq

from src.harnesses.cadquery_script import export_as_step


def deny_external_access(event, args):
    del args
    if event.startswith("socket.") or event in {
        "os.system",
        "os.posix_spawn",
        "subprocess.Popen",
    }:
        raise PermissionError(f"Generated scripts cannot use {event}")


SOURCE_STEP = os.environ["NEURALCAD_SOURCE_STEP"]
script_path = Path(os.environ["NEURALCAD_SCRIPT_PATH"])
output_dir = Path(os.environ["NEURALCAD_SCRIPT_OUTPUT"])
namespace = {
    "__builtins__": __builtins__,
    "__name__": "__generated_cadquery_script__",
    "SOURCE_STEP": SOURCE_STEP,
    "cq": cq,
    "cadquery": cq,
}
sys.addaudithook(deny_external_access)
exec(compile(script_path.read_text(encoding="utf-8"), str(script_path), "exec"), namespace)
if "result" not in namespace or namespace["result"] is None:
    raise RuntimeError("Generated script must assign a non-null global named result")
export_as_step(namespace["result"], str(output_dir))
if not (output_dir / "tmp.step").is_file():
    raise RuntimeError("CadQuery export did not produce tmp.step")
"""


class ScriptRequest(StrictModel):
    """Source-only evidence supplied to one script-generation attempt."""

    request_id: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    source_step: str = Field(min_length=1)
    source_sha256: str = Field(min_length=64, max_length=64)
    compact_inventory: dict[str, JsonValue]
    neutral_view_paths: tuple[str, ...] = Field(min_length=7, max_length=7)
    colored_view_paths: tuple[str, ...] = Field(default=(), max_length=7)
    neutral_view_names: tuple[str, ...] = Field(default=(), max_length=7)
    colored_view_names: tuple[str, ...] = Field(default=(), max_length=7)
    """The camera each image was rendered from, as its producer declared it.

    A colour view supplied by the dataset carries the dataset's own camera name in
    its file name, and that name is not always the camera the pixels came from: on
    the public-48 inputs the file called ``_front.jpg`` is the view from below for
    half the source models. ``experiments/public48/run_all.py`` reconciles the two
    conventions and publishes the reconciled name as the source-view key, so the
    name has to travel with the path instead of being re-derived from the file
    stem at prompt time.
    """

    attempt: int = Field(ge=1, le=3)
    feedback: str | None = None

    @model_validator(mode="after")
    def validate_view_names(self) -> ScriptRequest:
        for names, paths, channel in (
            (self.neutral_view_names, self.neutral_view_paths, "neutral"),
            (self.colored_view_names, self.colored_view_paths, "colored"),
        ):
            if names and len(names) != len(paths):
                raise ValueError(
                    f"Each {channel} view name must label exactly one {channel} view"
                )
        return self

    def labelled_views(self) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
        """Pair every supplied image with the camera name its producer declared.

        A path whose producer declared no name is labelled by position only. The
        file stem is never used as a camera label: a stem asserts a camera the
        image may not have been rendered from, and a positional label asserts
        nothing the harness cannot prove.
        """

        return (
            ("NEUTRAL", _labelled(self.neutral_view_names, self.neutral_view_paths)),
            ("COLORED", _labelled(self.colored_view_names, self.colored_view_paths)),
        )


def _labelled(
    names: Sequence[str],
    paths: Sequence[str],
) -> tuple[tuple[str, str], ...]:
    return tuple(
        (names[index] if index < len(names) else f"view_{index + 1:02d}", path)
        for index, path in enumerate(paths)
    )


class ScriptProposal(StrictModel):
    script: str = Field(min_length=1)


class ScriptModel(Protocol):
    name: str

    def propose(self, request: ScriptRequest) -> ScriptProposal: ...


class ScriptRoute(Route):
    """Generate, execute, repair, and preserve one free-form CadQuery candidate."""

    name = "script"
    requires_snapshot = True
    requires_canonical_views = True

    def __init__(self, model: ScriptModel, *, max_attempts: int = 3) -> None:
        if not 1 <= max_attempts <= 3:
            raise ValueError("ScriptRoute max_attempts must be between 1 and 3")
        self.model = model
        self.max_attempts = max_attempts

    def run_route(
        self,
        task: EditTask,
        output_dir: Path,
        observation: SharedObservation | None,
    ) -> RouteTrial:
        if observation is None or observation.canonical_views is None:
            raise ValueError("ScriptRoute requires the shared canonical view packet")
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError(
                f"Script route directory must be new or empty: {output_dir}"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        inventory = build_source_inventory(task, observation.snapshot, mode="compact")
        neutral_paths = tuple(
            view.plain_path for view in observation.canonical_views.views
        )
        neutral_names = tuple(
            f"{view.camera.spec.sequence_index:02d}_{view.camera.spec.name}"
            for view in observation.canonical_views.views
        )
        colored_paths = tuple(view.path for view in observation.colored_views)
        colored_names = tuple(view.name for view in observation.colored_views)
        feedback: str | None = None
        call_records: list[ModelCallRecord] = []
        last_error: str | None = None

        for attempt in range(1, self.max_attempts + 1):
            attempt_dir = output_dir / f"attempt_{attempt:02d}"
            attempt_dir.mkdir(parents=True, exist_ok=False)
            request = ScriptRequest(
                request_id=task.request_id,
                instruction=task.instruction,
                source_step=str(task.step_path.expanduser().resolve()),
                source_sha256=observation.snapshot.source_sha256,
                compact_inventory=inventory,
                neutral_view_paths=neutral_paths,
                colored_view_paths=colored_paths,
                neutral_view_names=neutral_names,
                colored_view_names=colored_names,
                attempt=attempt,
                feedback=feedback,
            )
            (attempt_dir / "request.json").write_text(
                request.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            try:
                proposal = self.model.propose(request)
                script = proposal.script
                proposal_error = None
            except Exception:  # noqa: BLE001 - model failures can be repaired
                script = "# Model proposal failed before returning a script.\n"
                proposal_error = traceback.format_exc()
            finally:
                call_records.extend(_drain_model_records(self.model, attempt_dir))
            script_path = attempt_dir / "script.py"
            script_path.write_text(script, encoding="utf-8")
            if proposal_error is None:
                execution = _execute_script(task, script_path, attempt_dir)
            else:
                execution = _ScriptExecution(
                    candidate_step=None,
                    candidate_stl=None,
                    stdout="",
                    stderr=proposal_error,
                    traceback_text=proposal_error,
                )
            _write_execution_evidence(attempt_dir, execution)
            if execution.candidate_step is not None:
                candidate_step = output_dir / "candidate.step"
                candidate_stl = output_dir / "candidate.stl"
                shutil.copyfile(execution.candidate_step, candidate_step)
                assert execution.candidate_stl is not None
                shutil.copyfile(execution.candidate_stl, candidate_stl)
                similarity = source_similarity(task, output_dir, candidate_stl)
                usage = _token_usage(call_records)
                result = HarnessResult(
                    request_id=task.request_id,
                    status=HarnessStatus.EXECUTED,
                    planner_name=self.model.name,
                    snapshot=observation.snapshot,
                    candidate_disposition=CandidateDisposition.BEST_EFFORT,
                    candidate_step=str(candidate_step),
                    candidate_stl=str(candidate_stl),
                    token_usage=usage,
                    artifact_dir=str(output_dir.resolve()),
                )
                (output_dir / "result.json").write_text(
                    result.model_dump_json(indent=2) + "\n",
                    encoding="utf-8",
                )
                return RouteTrial(
                    route=self.name,
                    status=RouteStatus.PRODUCED,
                    disposition=CandidateDisposition.BEST_EFFORT,
                    candidate_step=str(candidate_step),
                    candidate_stl=str(candidate_stl),
                    candidate_sha256=file_sha256(candidate_step),
                    harness_status=result.status,
                    source_similarity=similarity,
                    model_calls=usage.model_calls,
                    attempt_count=attempt,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    duration_ms=usage.duration_ms,
                    artifact_dir=str(output_dir.resolve()),
                    result=result,
                )
            last_error = execution.traceback_text or execution.stderr
            feedback = (
                "The previous script failed. Repair it using this exact evidence.\n"
                f"STDERR:\n{execution.stderr}\n"
                f"TRACEBACK:\n{execution.traceback_text}"
            )

        usage = _token_usage(call_records)
        result = HarnessResult(
            request_id=task.request_id,
            status=HarnessStatus.FAILED,
            planner_name=self.model.name,
            snapshot=observation.snapshot,
            failure_stage="execution",
            error=last_error,
            token_usage=usage,
            artifact_dir=str(output_dir.resolve()),
        )
        (output_dir / "result.json").write_text(
            result.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        return RouteTrial(
            route=self.name,
            status=RouteStatus.EMPTY,
            disposition=CandidateDisposition.NONE,
            harness_status=result.status,
            failure_stage=result.failure_stage,
            error=result.error,
            model_calls=usage.model_calls,
            attempt_count=self.max_attempts,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            duration_ms=usage.duration_ms,
            artifact_dir=str(output_dir.resolve()),
            result=result,
        )


class _ScriptExecution(StrictModel):
    candidate_step: str | None
    candidate_stl: str | None
    stdout: str
    stderr: str
    traceback_text: str


class _ChatCompletionsScriptModel(_RecordedAdapter):
    provider: Literal["openai", "openrouter"]

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        provider: Literal["openai", "openrouter"],
        client: Any,
        openai_reasoning_params: bool,
    ) -> None:
        super().__init__()
        if not api_key:
            raise ValueError(f"A {provider} API key is required")
        if not model:
            raise ValueError("A script model ID is required")
        self.model = model
        self.provider = provider
        self.name = f"{provider}-cadquery-script:{model}"
        self._client = client
        # Reasoning parameters follow the model family, not the transport: an
        # OpenAI reasoning model keeps them whichever provider serves it.
        self._openai_reasoning_params = openai_reasoning_params

    def propose(self, request: ScriptRequest) -> ScriptProposal:
        user_prompt = _script_prompt(request)
        image_paths = request.neutral_view_paths + request.colored_view_paths
        content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for channel, labelled in request.labelled_views():
            for index, (name, path_text) in enumerate(labelled, start=1):
                path = Path(path_text)
                content.extend(
                    (
                        {
                            "type": "text",
                            "text": f"{channel} SOURCE VIEW {index:02d}: {name}",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": _image_data_url(path),
                                "detail": "high",
                            },
                        },
                    )
                )
        started = time.monotonic()
        response: Any = None
        try:
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": cast(
                    Any,
                    [
                        {"role": "system", "content": SCRIPT_SYSTEM_PROMPT},
                        {"role": "user", "content": content},
                    ],
                ),
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            if self._openai_reasoning_params:
                kwargs.update(reasoning_effort="medium", max_completion_tokens=8000)
            else:
                kwargs["max_tokens"] = 8000
            response = self._client.chat.completions.create(**kwargs)
            response_text = response.choices[0].message.content
            if not isinstance(response_text, str) or not response_text.strip():
                raise ValueError("Script model returned no JSON")
            proposal = ScriptProposal.model_validate_json(response_text)
            self._record(
                provider=self.provider,
                model=self.model,
                purpose="script_generation",
                system_prompt=SCRIPT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=image_paths,
                started=started,
                response=response,
                response_text=response_text,
            )
            return proposal
        except Exception as exc:
            self._record(
                provider=self.provider,
                model=self.model,
                purpose="script_generation",
                system_prompt=SCRIPT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                image_paths=image_paths,
                started=started,
                response=response,
                error=f"{type(exc).__name__}: {exc}",
            )
            raise


class OpenAIScriptModel(_ChatCompletionsScriptModel):
    """OpenAI multimodal script generator with uniform call evidence.

    The declared model identity is OpenAI's either way; ``NEURALCAD_MODEL_PROVIDER``
    only decides whether it is reached directly or through OpenRouter.
    """

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-5.6-terra",
        client: Any | None = None,
    ) -> None:
        provider = model_provider()
        super().__init__(
            api_key=api_key,
            model=provider_model_id(model, provider),
            provider=provider,
            client=client or build_openai_client(api_key, read_timeout_seconds=240.0),
            openai_reasoning_params=True,
        )

    @classmethod
    def from_env(
        cls,
        env_file: Path,
        *,
        model: str = "gpt-5.6-terra",
        client: Any | None = None,
    ) -> OpenAIScriptModel:
        key = load_env_value(env_file, *provider_api_key_names())
        return cls(key, model=model, client=client)


class OpenRouterScriptModel(_ChatCompletionsScriptModel):
    """OpenRouter multimodal script generator using its OpenAI-compatible API."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "openai/gpt-5.5",
        client: Any | None = None,
    ) -> None:
        if "/" not in model:
            raise ValueError("OpenRouter model IDs must include a provider prefix")
        super().__init__(
            api_key=api_key,
            model=model,
            provider="openrouter",
            client=client
            or build_openai_client(
                api_key,
                base_url=OPENROUTER_BASE_URL,
                read_timeout_seconds=240.0,
            ),
            openai_reasoning_params=False,
        )

    @classmethod
    def from_env(
        cls,
        env_file: Path,
        *,
        model: str = "openai/gpt-5.5",
        client: Any | None = None,
    ) -> OpenRouterScriptModel:
        key = load_env_value(env_file, "OPENROUTER_API_KEY")
        return cls(key, model=model, client=client)


def _execute_script(
    task: EditTask,
    script_path: Path,
    attempt_dir: Path,
) -> _ScriptExecution:
    with tempfile.TemporaryDirectory(prefix="neuralcad-script-") as raw_temporary:
        temporary = Path(raw_temporary)
        runner_path = temporary / "run_generated.py"
        runner_path.write_text(_CHILD_RUNNER, encoding="utf-8")
        environment = _subprocess_environment()
        environment.update(
            {
                "NEURALCAD_SOURCE_STEP": str(task.step_path.expanduser().resolve()),
                "NEURALCAD_SCRIPT_PATH": str(script_path.resolve()),
                "NEURALCAD_SCRIPT_OUTPUT": str(temporary),
            }
        )
        try:
            completed = subprocess.run(
                [sys.executable, str(runner_path)],
                cwd=temporary,
                env=environment,
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = _stream_text(exc.stdout)
            stderr = _stream_text(exc.stderr)
            failure = f"TimeoutExpired: generated script exceeded 120 seconds: {exc}"
            return _ScriptExecution(
                candidate_step=None,
                candidate_stl=None,
                stdout=stdout,
                stderr=stderr,
                traceback_text=failure,
            )
        if completed.returncode != 0:
            return _ScriptExecution(
                candidate_step=None,
                candidate_stl=None,
                stdout=completed.stdout,
                stderr=completed.stderr,
                traceback_text=completed.stderr,
            )
        temporary_step = temporary / "tmp.step"
        try:
            imported = cq.importers.importStep(str(temporary_step))
            shape = imported.val()
            if (
                not isinstance(shape, cq.Shape)
                or not shape.isValid()
                or not shape.Solids()
            ):
                raise ValueError("Generated STEP is not valid solid geometry")
            candidate_step = attempt_dir / "candidate.step"
            candidate_stl = attempt_dir / "candidate.stl"
            shutil.copyfile(temporary_step, candidate_step)
            export_stl(imported, candidate_stl)
        except Exception:
            failure = traceback.format_exc()
            return _ScriptExecution(
                candidate_step=None,
                candidate_stl=None,
                stdout=completed.stdout,
                stderr=completed.stderr,
                traceback_text=failure,
            )
        return _ScriptExecution(
            candidate_step=str(candidate_step),
            candidate_stl=str(candidate_stl),
            stdout=completed.stdout,
            stderr=completed.stderr,
            traceback_text="",
        )


def _subprocess_environment() -> dict[str, str]:
    allowed = {
        "DISPLAY",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "PATH",
        "PYTHONHOME",
        "PYTHONPATH",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "TZ",
        "WAYLAND_DISPLAY",
        "XDG_RUNTIME_DIR",
    }
    environment = {key: value for key, value in os.environ.items() if key in allowed}
    root = Path(__file__).resolve().parents[4]
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        f"{root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(root)
    )
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def _write_execution_evidence(
    attempt_dir: Path,
    execution: _ScriptExecution,
) -> None:
    (attempt_dir / "stdout.txt").write_text(execution.stdout, encoding="utf-8")
    (attempt_dir / "stderr.txt").write_text(execution.stderr, encoding="utf-8")
    (attempt_dir / "traceback.txt").write_text(
        execution.traceback_text,
        encoding="utf-8",
    )


def _drain_model_records(model: object, attempt_dir: Path) -> list[ModelCallRecord]:
    drain = getattr(model, "drain_call_records", None)
    if not callable(drain):
        return []
    records = [ModelCallRecord.model_validate(record) for record in drain()]
    for index, record in enumerate(records, start=1):
        (attempt_dir / f"model_call_{index:02d}.json").write_text(
            record.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
    return records


def _token_usage(records: Sequence[ModelCallRecord]) -> TokenUsage:
    return token_usage_from_payloads(
        record.model_dump(mode="python") for record in records
    )


def _script_prompt(request: ScriptRequest) -> str:
    feedback = request.feedback or "None; this is the first script attempt."
    return "\n\n".join(
        (
            f"EDIT INSTRUCTION\n{request.instruction}",
            f"SOURCE_STEP BINDING\nSOURCE_STEP = {request.source_step!r}",
            "COMPACT SOURCE-ONLY INVENTORY\n"
            + json.dumps(
                request.compact_inventory, sort_keys=True, separators=(",", ":")
            ),
            "SHARED VIEW EVIDENCE\n"
            f"Neutral canonical views: {len(request.neutral_view_paths)}. "
            f"Original colored views: {len(request.colored_view_paths)}.",
            f"EXACT FAILURE EVIDENCE FROM PRIOR ATTEMPT\n{feedback}",
        )
    )


def _stream_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value
