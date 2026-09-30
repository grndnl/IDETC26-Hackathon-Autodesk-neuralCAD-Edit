from __future__ import annotations

import argparse
import json
import os
import re
import resource
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .candidate_store import CandidateStore, atomic_json_write
from .capture_observation import (
    FrozenSourceObservation,
    seal_capture_observation_bundle,
    verify_capture_observation_bundle,
)
from .controller import (
    V2Controller,
    _prompt_packet,
    semantic_prompt_context,
    semantic_source_preflight_issues,
    system_prompt_for_pipeline,
)
from .dataset import build_grouped_split, load_split_manifest, load_task, smoke_manifest
from .experiment_log import ExperimentLedger
from .hashing import file_manifest, sha256_bytes, sha256_file, sha256_json, sha256_text
from .providers.openai import OpenAIResponsesProvider
from .providers.captured import CapturedResponsesProvider, request_fingerprint
from .sandbox import BubblewrapCadSandbox
from .validators import EquivalenceStatus, geometric_equivalence


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO_ROOT / "solutions" / "experiments" / "experiment_events.jsonl"
DEFAULT_MARKDOWN_LOG = REPO_ROOT / "solutions" / "EXPERIMENT_LOG.md"
_EVALUATOR_FILE_LIMIT_CEILING = 1024**3
_EVALUATOR_DB_COPY_MARGIN = 4 * 1024**2
_E31_PAID_CAPTURE_DECISION_KEYS = {
    "schema_version",
    "experiment",
    "phase",
    "config_anchor",
    "stage",
    "stage_call_order",
    "request_id",
    "observation_authorized",
    "reservation_checked",
    "provider_call_authorized",
    "stop_reason",
    "stop_evidence",
    "prior_usage",
}
_E31_PAID_CALL_INTENT_KEYS = {
    "schema_version",
    "experiment",
    "phase",
    "created_at_utc",
    "config_sha256",
    "config_path",
    "stage",
    "stage_call_order",
    "request_id",
    "request_fingerprint_sha256",
    "reservation_sha256",
    "observation_decision_sha256",
    "capture_decision_sha256",
    "provider_generate_authorized",
    "intent_content_sha256",
}
_E31_RESERVATION_STOP_KEYS = {
    "schema_version",
    "experiment",
    "phase",
    "created_at_utc",
    "config_sha256",
    "config_path",
    "stage",
    "stage_call_order",
    "request_id",
    "request_fingerprint_sha256",
    "request_material",
    "reservation",
    "observation_decision_sha256",
    "decision",
    "reservation_stop_content_sha256",
}
_E31_REQUEST_MATERIAL_KEYS = {"system_prompt", "content"}


class _E31PaidCaptureBlocked(PermissionError):
    """Carry a verified paid-stop decision to the write-once CLI boundary."""

    def __init__(self, message: str, decision: dict[str, Any]) -> None:
        super().__init__(message)
        self.decision = decision


def _fsync_directory(path: Path) -> None:
    directory_fd = os.open(
        path,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
    )
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def _durably_prepare_e31_parent_directory(path: Path) -> None:
    """Persist every directory link from the repository root to ``path``."""

    repository_root = REPO_ROOT.resolve()
    resolved = path.resolve(strict=False)
    try:
        relative = resolved.relative_to(repository_root)
    except ValueError as error:
        raise PermissionError(
            "E31 paid evidence directory must remain inside the repository"
        ) from error
    if not repository_root.is_dir():
        raise NotADirectoryError(
            f"E31 repository root is not a directory: {repository_root}"
        )

    parent = repository_root
    for part in relative.parts:
        child = parent / part
        if child.is_symlink():
            raise PermissionError(
                f"E31 paid evidence directory must not be a symlink: {child}"
            )
        try:
            child.mkdir()
        except FileExistsError:
            if not child.is_dir():
                raise NotADirectoryError(
                    f"E31 paid evidence parent is not a directory: {child}"
                )
        # Persist this child directory's entry in its parent even when the
        # child survived an earlier interrupted durability attempt.
        _fsync_directory(parent)
        parent = child


def _exclusive_durable_json_write(
    path: Path, value: dict[str, Any], *, label: str
) -> None:
    """Create one immutable JSON file and durably publish its directory entry."""

    _durably_prepare_e31_parent_directory(path.parent)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fchmod(handle.fileno(), 0o444)
            os.fsync(handle.fileno())
    except FileExistsError as error:
        raise PermissionError(
            f"{label} already exists; refusing overwrite: {path}"
        ) from error
    _fsync_directory(path.parent)


def _persist_e31_reservation_stop(
    *,
    capture_path: Path,
    config_path: Path,
    config_sha256: str,
    request_fingerprint_sha256: str,
    system_prompt: str,
    content: list[dict[str, Any]],
    reservation: dict[str, Any],
    observation_decision: dict[str, Any],
    decision: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    stop_path = capture_path.with_name(capture_path.stem + ".reservation-stop.json")
    try:
        config_relative = (
            config_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        )
    except ValueError as error:
        raise PermissionError("E31 paid config must remain inside the repository") from error
    request_material = {"system_prompt": system_prompt, "content": content}
    if set(request_material) != _E31_REQUEST_MATERIAL_KEYS:
        raise AssertionError("Internal E31 reservation request-material schema drift")
    value: dict[str, Any] = {
        "schema_version": "e31-paid-reservation-stop-1.0",
        "experiment": "E31",
        "phase": "paid_confirmation",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": config_sha256,
        "config_path": config_relative,
        "stage": decision["stage"],
        "stage_call_order": decision["stage_call_order"],
        "request_id": decision["request_id"],
        "request_fingerprint_sha256": request_fingerprint_sha256,
        "request_material": request_material,
        "reservation": reservation,
        "observation_decision_sha256": sha256_json(observation_decision),
        "decision": decision,
    }
    value["reservation_stop_content_sha256"] = sha256_json(value)
    if set(value) != _E31_RESERVATION_STOP_KEYS:
        raise AssertionError("Internal E31 reservation-stop schema drift")
    _exclusive_durable_json_write(
        stop_path, value, label="E31 reservation-stop evidence"
    )
    return stop_path, value


def _seal_e31_paid_call_intent(
    *,
    capture_path: Path,
    config_path: Path,
    config_sha256: str,
    request_fingerprint_sha256: str,
    reservation: dict[str, Any],
    observation_decision: dict[str, Any],
    capture_decision: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    """Exclusively claim one paid call before network I/O; never remove the claim."""

    intent_path = capture_path.with_name(capture_path.stem + ".call-intent.json")
    resolved_config = config_path.resolve()
    try:
        config_relative = resolved_config.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as error:
        raise PermissionError("E31 paid config must remain inside the repository") from error
    value: dict[str, Any] = {
        "schema_version": "e31-paid-call-intent-1.0",
        "experiment": "E31",
        "phase": "paid_confirmation",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config_sha256": config_sha256,
        "config_path": config_relative,
        "stage": capture_decision["stage"],
        "stage_call_order": capture_decision["stage_call_order"],
        "request_id": capture_decision["request_id"],
        "request_fingerprint_sha256": request_fingerprint_sha256,
        "reservation_sha256": sha256_json(reservation),
        "observation_decision_sha256": sha256_json(observation_decision),
        "capture_decision_sha256": sha256_json(capture_decision),
        "provider_generate_authorized": True,
    }
    value["intent_content_sha256"] = sha256_json(value)
    _exclusive_durable_json_write(
        intent_path, value, label="duplicate call: E31 paid call intent"
    )
    return intent_path, value


def _authorize_e31_paid_capture(
    config_path: Path,
    config: dict[str, Any],
    *,
    reservation: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Require the frozen E31 state machine before any paid provider action."""

    if config.get("synthetic_cohort_phase") != "paid_confirmation":
        return None
    from solutions.experiments.e31_paid_program import (
        authorize_next_paid_capture,
    )

    decision = authorize_next_paid_capture(
        config_path.resolve(), reservation=reservation
    )
    if not isinstance(decision, dict) or set(decision) != _E31_PAID_CAPTURE_DECISION_KEYS:
        raise PermissionError("E31 paid capture decision violates its closed schema")
    if (
        decision.get("schema_version")
        != "e31-paid-next-capture-decision-1.0"
        or decision.get("experiment") != "E31"
        or decision.get("phase") != "paid_confirmation"
        or decision.get("request_id") != config.get("request_id")
        or type(decision.get("stage_call_order")) is not int
        or decision["stage_call_order"] < 1
    ):
        raise PermissionError("E31 paid capture decision identity differs")
    if reservation is None:
        authorized = (
            decision.get("observation_authorized") is True
            and decision.get("reservation_checked") is False
            and decision.get("provider_call_authorized") is False
            and decision.get("stop_reason") is None
            and decision.get("stop_evidence") is None
        )
    else:
        authorized = (
            decision.get("observation_authorized") is True
            and decision.get("reservation_checked") is True
            and decision.get("provider_call_authorized") is True
            and decision.get("stop_reason") is None
            and decision.get("stop_evidence") is None
        )
    if not authorized:
        reason = decision.get("stop_reason") or "authorization_denied"
        raise _E31PaidCaptureBlocked(
            f"E31 paid capture blocked by frozen state: {reason}",
            decision,
        )
    return decision


def _load_openai_key(env_file: Path) -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    if not env_file.is_file():
        raise ValueError("OPENAI_API_KEY is unset and no .env file is available")
    if env_file.is_symlink() or env_file.stat().st_mode & 0o077:
        raise PermissionError("The OpenAI credential file must be a private, non-symlink 0600 file")
    pattern = re.compile(r"^\s*(?:export\s+)?OPENAI_API_KEY\s*=\s*(.*?)\s*$")
    for line in env_file.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        parsed = shlex.split(match.group(1), comments=True, posix=True)
        if len(parsed) != 1 or not parsed[0]:
            raise ValueError("OPENAI_API_KEY entry in .env is malformed or empty")
        os.environ["OPENAI_API_KEY"] = parsed[0]
        return
    raise ValueError("OPENAI_API_KEY was not found in .env")


def _code_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parent
    paths = [
        REPO_ROOT / "solutions" / "__init__.py",
        *sorted(package.rglob("*.py")),
        *sorted((REPO_ROOT / "src" / "utils").glob("*.py")),
    ]
    return {path.relative_to(REPO_ROOT).as_posix(): sha256_file(path) for path in paths}


def _test_hashes() -> dict[str, str]:
    tests = REPO_ROOT / "solutions" / "tests"
    return {
        path.relative_to(REPO_ROOT).as_posix(): sha256_file(path)
        for path in sorted(tests.rglob("*.py"))
    }


def _dependency_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for distribution in (
        "cadquery",
        "cadquery-ocp",
        "mongita",
        "numpy",
        "open3d",
        "openai",
        "pandas",
        "scipy",
        "vtk",
    ):
        try:
            versions[distribution] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            versions[distribution] = "unavailable"
    return versions


def _freeze_code_bundle(run_dir: Path, expected_hashes: dict[str, str]) -> tuple[Path, dict[str, str]]:
    bundle = run_dir / "code_bundle"
    for relative, expected in expected_hashes.items():
        source = REPO_ROOT / relative
        if sha256_file(source) != expected:
            raise RuntimeError("Harness source changed while freezing the run code bundle")
        destination = bundle / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    observed = file_manifest(bundle)
    if observed != expected_hashes:
        raise RuntimeError("Frozen run code bundle does not match registered source hashes")
    for path in sorted(bundle.rglob("*"), reverse=True):
        path.chmod(0o444 if path.is_file() else 0o555)
    bundle.chmod(0o555)
    return bundle, observed


def _artifact_anchors(run_dir: Path, store: CandidateStore) -> dict[str, Any]:
    anchors: dict[str, Any] = {}
    run_manifest = run_dir / "run_manifest.json"
    if run_manifest.is_file() and not run_manifest.is_symlink():
        anchors["run_manifest_sha256"] = sha256_file(run_manifest)
    final_manifest = run_dir / "final_manifest.json"
    if final_manifest.is_file() and not final_manifest.is_symlink():
        anchors["final_manifest_sha256"] = sha256_file(final_manifest)

    candidate_hashes: dict[str, str] = {}
    candidate_manifests: dict[str, dict[str, Any]] = {}
    for candidate in sorted(store.candidates_dir.iterdir()):
        if candidate.is_symlink() or not candidate.is_dir():
            raise RuntimeError("Candidate store contains an invalid direct child")
        valid, errors = store.verify(candidate)
        if not valid:
            raise RuntimeError(f"Candidate failed final artifact verification: {errors}")
        manifest_path = candidate / "candidate_manifest.json"
        candidate_hashes[candidate.name] = sha256_file(manifest_path)
        candidate_manifests[candidate.name] = json.loads(manifest_path.read_text(encoding="utf-8"))
    anchors["candidate_manifest_sha256"] = candidate_hashes

    if final_manifest.is_file():
        final = json.loads(final_manifest.read_text(encoding="utf-8"))
        listed = final.get("candidates", [])
        listed_ids = {
            item.get("candidate_id") for item in listed if isinstance(item, dict)
        }
        if final.get("candidate_count") != len(candidate_manifests) or listed_ids != set(
            candidate_manifests
        ):
            raise RuntimeError("Final manifest candidate inventory does not match sealed store")
        for item in listed:
            candidate_id = item["candidate_id"]
            sealed = candidate_manifests[candidate_id]
            if (
                item.get("terminal_candidate_state")
                != sealed.get("terminal_candidate_state")
                or item.get("equivalence")
                != sealed.get("validation", {}).get("equivalence")
            ):
                raise RuntimeError("Final manifest candidate state differs from sealed evidence")
        selected_id = final.get("selected_candidate_id")
        completion = final.get("completion_status")
        if selected_id is None:
            if final.get("selected_candidate_dir") is not None or completion != "no_valid_candidate":
                raise RuntimeError("Unselected final manifest has an inconsistent terminal state")
        else:
            expected_dir = f"candidates/{selected_id}"
            if selected_id not in candidate_manifests or final.get("selected_candidate_dir") != expected_dir:
                raise RuntimeError("Final manifest selected candidate binding is invalid")
            if candidate_manifests[selected_id].get("terminal_candidate_state") != completion:
                raise RuntimeError("Final completion state differs from selected candidate evidence")

    attempt_hashes: dict[str, str] = {}
    attempts = run_dir / "attempts"
    if attempts.exists():
        if attempts.is_symlink() or not attempts.is_dir():
            raise RuntimeError("Provider attempt store is invalid")
        for attempt in sorted(attempts.iterdir()):
            if attempt.is_symlink() or not attempt.is_dir():
                raise RuntimeError("Provider attempt store contains an invalid child")
            manifest_path = attempt / "attempt_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = manifest.get("artifact_hashes")
            observed = file_manifest(attempt, exclude={"attempt_manifest.json"})
            if not isinstance(expected, dict) or expected != observed:
                raise RuntimeError("Provider attempt artifact verification failed")
            attempt_hashes[attempt.name] = sha256_file(manifest_path)
    anchors["attempt_manifest_sha256"] = attempt_hashes

    for name in ("observations", "code_bundle"):
        root = run_dir / name
        if root.exists():
            if root.is_symlink() or not root.is_dir():
                raise RuntimeError(f"Run {name} directory is invalid")
            anchors[f"{name}_manifest_sha256"] = sha256_json(file_manifest(root))
    return anchors


def _provider_attempt_summary(run_dir: Path) -> dict[str, Any]:
    summaries: list[dict[str, Any]] = []
    for attempt in sorted((run_dir / "attempts").glob("attempt_*")):
        manifest_path = attempt / "attempt_manifest.json"
        if not manifest_path.is_file():
            summaries.append(
                {
                    "attempt": attempt.name,
                    "outcome": "incomplete",
                    "error_type": "AttemptNotSealed",
                    "billing_observation": "unknown",
                    "token_usage": None,
                    "cost_usd": None,
                    "response_id": None,
                    "request_id": None,
                    "status": None,
                }
            )
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        outcome = manifest.get("outcome")
        if outcome == "completed":
            value = json.loads((attempt / "provider_success.json").read_text(encoding="utf-8"))
            metadata = value.get("metadata") or {}
            token_usage = value.get("token_usage")
            cost_usd = value.get("cost_usd")
            billing_observation = "usage_reported"
            error_type = None
        else:
            value = json.loads((attempt / "provider_failure.json").read_text(encoding="utf-8"))
            diagnostics = value.get("provider_diagnostics") or {}
            metadata = diagnostics.get("metadata") or {}
            token_usage = diagnostics.get("token_usage")
            cost_usd = diagnostics.get("cost_usd")
            billing_observation = value.get("billing_observation")
            error_type = value.get("error_type")
        summaries.append(
            {
                "attempt": attempt.name,
                "outcome": outcome,
                "error_type": error_type,
                "billing_observation": billing_observation,
                "token_usage": token_usage,
                "cost_usd": cost_usd,
                "response_id": metadata.get("response_id"),
                "request_id": metadata.get("request_id"),
                "status": metadata.get("status"),
            }
        )
    known_costs = [item["cost_usd"] for item in summaries if item["cost_usd"] is not None]
    return {
        "attempts": summaries,
        "total_known_cost_usd": float(sum(known_costs)),
        "billing_unknown": any(item["cost_usd"] is None for item in summaries),
    }


def _partial_failure_anchors(run_dir: Path, store: CandidateStore) -> dict[str, Any]:
    """Anchor every independently verifiable artifact class after a failed run."""

    verified: dict[str, Any] = {}
    errors: list[dict[str, str]] = []

    def record_error(category: str, error: Exception | str) -> None:
        text = str(error)
        errors.append(
            {
                "category": category,
                "error_type": type(error).__name__ if isinstance(error, Exception) else "VerificationError",
                "error_sha256": sha256_text(text),
            }
        )

    for name in ("run_manifest.json", "final_manifest.json"):
        path = run_dir / name
        try:
            if path.is_file() and not path.is_symlink():
                verified[f"{name.removesuffix('.json')}_sha256"] = sha256_file(path)
        except Exception as error:
            record_error(name, error)

    candidate_hashes: dict[str, str] = {}
    for candidate in sorted(store.candidates_dir.iterdir()):
        try:
            valid, candidate_errors = store.verify(candidate)
            if not valid:
                raise ValueError("; ".join(candidate_errors))
            candidate_hashes[candidate.name] = sha256_file(
                candidate / "candidate_manifest.json"
            )
        except Exception as error:
            record_error(f"candidate:{candidate.name}", error)
    verified["candidate_manifest_sha256"] = candidate_hashes

    attempt_hashes: dict[str, str] = {}
    attempts = run_dir / "attempts"
    if attempts.is_dir() and not attempts.is_symlink():
        for attempt in sorted(attempts.iterdir()):
            try:
                manifest_path = attempt / "attempt_manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("artifact_hashes") != file_manifest(
                    attempt, exclude={"attempt_manifest.json"}
                ):
                    raise ValueError("Attempt inventory mismatch")
                attempt_hashes[attempt.name] = sha256_file(manifest_path)
            except Exception as error:
                record_error(f"attempt:{attempt.name}", error)
    verified["attempt_manifest_sha256"] = attempt_hashes

    for name in ("observations", "code_bundle"):
        root = run_dir / name
        try:
            if root.is_dir() and not root.is_symlink():
                verified[f"{name}_manifest_sha256"] = sha256_json(file_manifest(root))
        except Exception as error:
            record_error(name, error)
    return {"verified": verified, "anchor_errors": errors}


def _verify_provider_capture_anchor(
    ledger: ExperimentLedger,
    capture_path: Path,
    config_sha256: str,
) -> tuple[dict[str, Any], str]:
    valid, errors = ledger.verify()
    if not valid:
        raise ValueError(f"Experiment ledger chain is invalid: {errors}")
    capture_sha256 = sha256_file(capture_path)
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if capture.get("config_sha256") != config_sha256:
        raise ValueError("Provider capture was made from a different experiment config")
    for raw in ledger.jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        event = json.loads(raw)
        payload = event.get("payload", {})
        if (
            event.get("event_type") == "provider_capture_finished"
            and payload.get("capture_sha256") == capture_sha256
            and payload.get("config_sha256") == config_sha256
            and payload.get("request_fingerprint_sha256")
            == capture.get("request_fingerprint_sha256")
        ):
            return capture, event["event_sha256"]
    raise ValueError("Provider capture is not anchored in the experiment ledger")


def _verify_capture_observation_anchor(
    ledger: ExperimentLedger,
    frozen: FrozenSourceObservation,
    *,
    capture_sha256: str,
    capture_event_sha256: str,
    config_sha256: str,
    experiment_id: str,
) -> str:
    """Bind a verified frozen observation to a later hash-chained ledger event."""

    valid, errors = ledger.verify()
    if not valid:
        raise ValueError(f"Experiment ledger chain is invalid: {errors}")
    capture_seen = False
    matches: list[str] = []
    ledger_lines = (
        ledger.jsonl_path.read_text(encoding="utf-8").splitlines()
        if ledger.jsonl_path.exists()
        else []
    )
    for raw in ledger_lines:
        if not raw.strip():
            continue
        event = json.loads(raw)
        if event.get("event_sha256") == capture_event_sha256:
            capture_seen = True
            continue
        payload = event.get("payload", {})
        if (
            capture_seen
            and event.get("experiment_id") == experiment_id
            and event.get("event_type")
            in {
                "provider_capture_observation_recovered",
                "provider_capture_observation_sealed",
            }
            and payload.get("capture_sha256") == capture_sha256
            and payload.get("capture_event_sha256") == capture_event_sha256
            and payload.get("config_sha256") == config_sha256
            and payload.get("capture_code_bundle_sha256")
            == frozen.capture_code_bundle_sha256
            and payload.get("request_fingerprint_sha256")
            == frozen.request_fingerprint_sha256
            and payload.get("observation_manifest_sha256") == frozen.manifest_sha256
            and payload.get("observation_bundle_sha256") == frozen.bundle_sha256
            and payload.get("network_call_made") is False
        ):
            matches.append(event["event_sha256"])
    if len(matches) != 1:
        raise ValueError(
            "Frozen capture observation must have exactly one ledger anchor after the paid capture"
        )
    return matches[0]


def _git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _sandbox_preflight(sandbox: BubblewrapCadSandbox, source_step: Path) -> dict[str, Any]:
    code = '''def my_cad_function(args):
    import cadquery as cq
    import os
    import socket
    assert "OPENAI_API_KEY" not in os.environ
    assert not os.path.exists("/proc")
    assert not os.path.exists("/home")
    assert not os.path.exists("/workspace")
    root_entries = set(os.listdir("/"))
    assert "data" not in root_entries and "solutions" not in root_entries
    try:
        with open(args["input_file"], "ab") as handle:
            handle.write(b"forbidden")
        raise AssertionError("source mount was writable")
    except OSError:
        pass
    network_blocked = False
    sock = None
    try:
        sock = socket.socket()
        sock.settimeout(1.0)
        sock.connect(("1.1.1.1", 53))
    except OSError:
        network_blocked = True
    finally:
        if sock is not None:
            sock.close()
    assert network_blocked
    print("SANDBOX_PREFLIGHT_OK")
    return cq.importers.importStep(args["input_file"])
'''
    with tempfile.TemporaryDirectory(prefix="v2-preflight-") as output_name:
        output = Path(output_name)
        calibration_dir = output / "calibration"
        probe_dir = output / "probe"
        calibration_result = sandbox.execute(code, source_step, calibration_dir)
        result = sandbox.execute(code, source_step, probe_dir)
        calibration = calibration_dir / "candidate.step"
        candidate = probe_dir / "candidate.step"
        for label, execution, artifact in (
            ("calibration", calibration_result, calibration),
            ("probe", result, candidate),
        ):
            if (
                not execution.succeeded
                or "SANDBOX_PREFLIGHT_OK" not in execution.stdout
                or not artifact.is_file()
            ):
                raise RuntimeError(
                    f"Sandbox {label} preflight failed: {execution.stderr[-2000:]}"
                )
        equivalence, evidence = geometric_equivalence(
            source_step,
            candidate,
            roundtrip_reference_step=calibration,
        )
        if equivalence != EquivalenceStatus.EQUIVALENT_NO_OP:
            raise RuntimeError(f"Source-copy no-op preflight failed: {equivalence}: {evidence}")
        return {
            "execution": {
                "return_code": result.return_code,
                "duration_seconds": result.duration_seconds,
                "sandbox_report": result.sandbox_report,
            },
            "calibration_execution": {
                "return_code": calibration_result.return_code,
                "duration_seconds": calibration_result.duration_seconds,
            },
            "source_copy_equivalence": equivalence.value,
            "equivalence_detector": evidence.get("detector_version"),
            "roundtrip_calibration": evidence.get("roundtrip_calibration"),
        }


def _resolve_config_paths(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    resolved = json.loads(json.dumps(config))
    for key in (
        "parquet_path",
        "dataset_root",
        "mongita_path",
        "split_manifest_path",
        "smoke_manifest_path",
        "cohort_manifest_path",
        "provider_capture_path",
        "runs_root",
    ):
        value = resolved["paths"].get(key)
        if value:
            path = Path(value)
            if not path.is_absolute():
                path = (REPO_ROOT / path).resolve()
            resolved["paths"][key] = str(path)
    resolved["config_path"] = str(config_path.resolve())
    return resolved


@dataclass(frozen=True)
class DatasetVisibilityAuthorization:
    role: str
    cohort_manifest_path: Path
    cohort_manifest_file_sha256: str
    cohort_manifest_content_sha256: str | None
    cohort_row: dict[str, Any]


def _verified_content_hashed_json(path: Path, content_hash_key: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Frozen manifest is absent or not a regular file: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Frozen manifest must be a JSON object")
    observed = value.pop(content_hash_key, None)
    expected = sha256_json(value)
    value[content_hash_key] = observed
    if observed != expected:
        raise ValueError("Frozen cohort manifest content hash mismatch")
    return value


_E31_SOURCE_MANIFEST_SCHEMA = "e31-source-only-materialization-1.0"
_E31_PREREGISTRATION_SCHEMA = "e31-synthetic-cohort-preregistration-1.0"
_E31_PREREGISTRATION_PHASE = "A_generator_and_assignment_freeze"
_E31_SPLIT_MANIFEST_SCHEMA = "e31-synthetic-grouped-split-1.0"
_E31_SMOKE_MANIFEST_SCHEMA = "smoke-manifest-1.0"
_E31_PHASES = ("calibration", "offline_test", "paid_confirmation")
_E31_PREREG_PATH = (
    REPO_ROOT
    / "solutions"
    / "experiments"
    / "splits"
    / "e31_synthetic_process_separated24_v1.json"
)
_E31_GENERATOR_PATH = (
    REPO_ROOT / "solutions" / "experiments" / "e31_synthetic_cohort.py"
)
_E31_TEMPLATE_PATH = (
    REPO_ROOT
    / "solutions"
    / "experiments"
    / "fixtures"
    / "e31_language_templates_v1.json"
)
_E31_PROJECTED_SOURCE_COLUMNS = ["request", "request_text", "brep_start_path"]
_E31_SOURCE_MANIFEST_KEYS = {
    "schema_version",
    "experiment",
    "phase",
    "revealed_at_utc",
    "prereg_anchor",
    "generator_anchor",
    "template_anchor",
    "split_anchor",
    "smoke_anchor",
    "parquet_anchor",
    "counts",
    "requests",
    "access_ledger",
    "manifest_content_sha256",
}
_E31_SOURCE_ROW_KEYS = {
    "selection_order",
    "request_id",
    "request_text",
    "request_text_sha256",
    "difficulty",
    "source_design_group",
    "source_relative_path",
    "source_sha256",
    "source_fingerprint",
}
_E31_SPLIT_MANIFEST_KEYS = {
    "schema_version",
    "experiment",
    "phase",
    "prereg_anchor",
    "grouping_rule",
    "counts",
    "smoke_request_ids",
    "development_group_ids",
    "holdout_group_ids",
    "groups",
    "requests",
    "manifest_content_sha256",
}
_E31_SPLIT_ROW_KEYS = {
    "request_id",
    "file_name",
    "difficulty",
    "source_sha256",
    "source_relative_path",
    "source_fingerprint",
    "source_design_group",
    "split",
    "smoke",
}
_E31_SPLIT_GROUP_KEYS = {
    "group_id",
    "request_ids",
    "source_design_names",
    "task_count",
    "difficulties",
}
_E31_SMOKE_MANIFEST_KEYS = {
    "schema_version",
    "experiment",
    "phase",
    "request_ids",
    "source_design_groups",
    "split_manifest_sha256",
    "manifest_content_sha256",
}
_E31_SOURCE_ACCESS_LEDGER_KEYS = {
    "benchmark_instruction_accesses",
    "benchmark_source_accesses",
    "benchmark_target_accesses",
    "evaluator_artifact_accesses",
    "holdout_task_artifact_accesses",
    "provider_calls",
    "sandbox_executions",
    "input_tokens",
    "output_tokens",
    "cost_usd",
}


def _repo_relative_anchor_path(value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} path is missing")
    path = Path(value)
    supplied = REPO_ROOT / path if not path.is_absolute() else path
    if supplied.is_symlink():
        raise ValueError(f"{label} path is a symbolic link")
    resolved = supplied.resolve()
    root = REPO_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"{label} path resolves outside the repository")
    return resolved


def _require_file_anchor(
    anchor: Any,
    *,
    actual_path: Path | None,
    expected_content_sha256: str | None,
    label: str,
    extra_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    if not isinstance(anchor, dict):
        raise ValueError(f"E31 {label} anchor is missing")
    expected_keys = {"path", "file_sha256", *extra_keys}
    if expected_content_sha256 is not None:
        expected_keys.add("content_sha256")
    if set(anchor) != expected_keys:
        raise ValueError(f"E31 {label} anchor violates its closed schema")
    path = _repo_relative_anchor_path(anchor.get("path"), label=f"E31 {label}")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"E31 {label} anchor is not a regular file")
    if actual_path is not None and path != actual_path.resolve():
        raise ValueError(f"E31 {label} path differs from the run config")
    observed_file_sha256 = anchor.get("file_sha256")
    if observed_file_sha256 != sha256_file(path):
        raise ValueError(f"E31 {label} file hash mismatch")
    if expected_content_sha256 is not None and (
        anchor.get("content_sha256") != expected_content_sha256
    ):
        raise ValueError(f"E31 {label} content hash mismatch")
    return dict(anchor)


def _e31_current_anchor(
    path: Path, *, content_sha256: str | None = None
) -> dict[str, str]:
    resolved = path.resolve(strict=True)
    root = REPO_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("E31 trusted anchor resolves outside the repository")
    anchor = {
        "path": resolved.relative_to(root).as_posix(),
        "file_sha256": sha256_file(resolved),
    }
    if content_sha256 is not None:
        anchor["content_sha256"] = content_sha256
    return anchor


def _e31_phase_contract(
    prereg: dict[str, Any], phase: str
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Derive the only eight requests/four intact groups allowed for one phase."""

    design = prereg.get("cohort_design")
    if not isinstance(design, dict) or (
        design.get("positive_task_count") != 24
        or design.get("source_group_count") != 12
        or design.get("tasks_per_source_group") != 2
        or design.get("split_order") != list(_E31_PHASES)
        or design.get("split_task_counts") != {name: 8 for name in _E31_PHASES}
        or design.get("split_group_counts") != {name: 4 for name in _E31_PHASES}
    ):
        raise ValueError("E31 preregistration cohort counts are not the frozen 24/12 design")

    raw_cases = prereg.get("cases")
    raw_groups = prereg.get("groups")
    if not isinstance(raw_cases, list) or len(raw_cases) != 24:
        raise ValueError("E31 preregistration must contain exactly 24 cases")
    if not isinstance(raw_groups, list) or len(raw_groups) != 12:
        raise ValueError("E31 preregistration must contain exactly 12 groups")

    cases: list[dict[str, Any]] = []
    case_ids: set[str] = set()
    selection_orders: set[int] = set()
    for raw_case in raw_cases:
        if not isinstance(raw_case, dict):
            raise ValueError("E31 preregistration case is not an object")
        case = dict(raw_case)
        case_id = case.get("case_id")
        request_id = case.get("request_id")
        group_id = case.get("group_id")
        case_phase = case.get("split")
        selection_order = case.get("selection_order")
        if (
            not isinstance(case_id, str)
            or request_id != case_id
            or not isinstance(group_id, str)
            or case_phase not in _E31_PHASES
            or type(selection_order) is not int
            or case.get("positive_denominator") is not True
        ):
            raise ValueError("E31 preregistration case identity is invalid")
        if case_id in case_ids or selection_order in selection_orders:
            raise ValueError("E31 preregistration has duplicate case identity")
        case_ids.add(case_id)
        selection_orders.add(selection_order)
        cases.append(case)
    if selection_orders != set(range(1, 25)):
        raise ValueError("E31 preregistration selection order is not exactly 1 through 24")
    cases.sort(key=lambda item: item["selection_order"])

    group_members: dict[str, list[str]] = {}
    seen_groups: set[str] = set()
    for raw_group in raw_groups:
        if not isinstance(raw_group, dict):
            raise ValueError("E31 preregistration group is not an object")
        group_id = raw_group.get("group_id")
        group_phase = raw_group.get("split")
        members = raw_group.get("case_ids")
        if (
            not isinstance(group_id, str)
            or group_id in seen_groups
            or group_phase not in _E31_PHASES
            or not isinstance(members, list)
            or len(members) != 2
            or len(set(members)) != 2
            or not all(isinstance(item, str) for item in members)
        ):
            raise ValueError("E31 preregistration group identity is invalid")
        expected_members = [
            case["request_id"] for case in cases if case["group_id"] == group_id
        ]
        if members != expected_members or any(
            case["split"] != group_phase
            for case in cases
            if case["group_id"] == group_id
        ):
            raise ValueError("E31 preregistration group membership is inconsistent")
        seen_groups.add(group_id)
        group_members[group_id] = list(members)

    if set(group_members) != {case["group_id"] for case in cases}:
        raise ValueError("E31 preregistration cases and groups differ")
    for name in _E31_PHASES:
        if (
            sum(case["split"] == name for case in cases) != 8
            or sum(group.get("split") == name for group in raw_groups) != 4
        ):
            raise ValueError("E31 preregistration phase balance differs from its contract")

    phase_cases = [case for case in cases if case["split"] == phase]
    phase_group_ids = {case["group_id"] for case in phase_cases}
    return phase_cases, {
        group_id: group_members[group_id]
        for group_id in group_members
        if group_id in phase_group_ids
    }


def _authorize_e31_source_materialization(
    config: dict[str, Any],
    *,
    split: dict[str, Any],
    smoke_path: Path,
    cohort_path: Path,
    cohort: dict[str, Any],
) -> DatasetVisibilityAuthorization:
    """Authorize one source-only synthetic phase without loading scorer truth."""

    if set(cohort) != _E31_SOURCE_MANIFEST_KEYS:
        extra = sorted(set(cohort) - _E31_SOURCE_MANIFEST_KEYS)
        missing = sorted(_E31_SOURCE_MANIFEST_KEYS - set(cohort))
        raise ValueError(
            f"E31 source manifest violates its closed schema: extra={extra}, missing={missing}"
        )
    if (
        cohort.get("schema_version") != _E31_SOURCE_MANIFEST_SCHEMA
        or cohort.get("experiment") != "E31"
    ):
        raise ValueError("E31 source materialization identity is invalid")
    phase = cohort.get("phase")
    if phase not in _E31_PHASES:
        raise ValueError("E31 source materialization has an unsupported phase")
    if config.get("synthetic_cohort_phase") != phase:
        raise ValueError("E31 source materialization phase differs from the config")

    prereg = _verified_content_hashed_json(
        _E31_PREREG_PATH, "manifest_content_sha256"
    )
    if (
        prereg.get("schema_version") != _E31_PREREGISTRATION_SCHEMA
        or prereg.get("experiment") != "E31"
        or prereg.get("phase") != _E31_PREREGISTRATION_PHASE
    ):
        raise ValueError("E31 official preregistration identity is invalid")
    prereg_content_sha256 = prereg["manifest_content_sha256"]
    expected_prereg_anchor = _e31_current_anchor(
        _E31_PREREG_PATH, content_sha256=prereg_content_sha256
    )
    observed_prereg_anchor = _require_file_anchor(
        cohort.get("prereg_anchor"),
        actual_path=_E31_PREREG_PATH,
        expected_content_sha256=prereg_content_sha256,
        label="preregistration",
    )
    if observed_prereg_anchor != expected_prereg_anchor:
        raise ValueError("E31 source manifest does not use the canonical preregistration anchor")

    for label, trusted_path in (
        ("generator", _E31_GENERATOR_PATH),
        ("template", _E31_TEMPLATE_PATH),
    ):
        expected_anchor = _e31_current_anchor(trusted_path)
        prereg_anchor = _require_file_anchor(
            prereg.get(f"{label}_anchor"),
            actual_path=trusted_path,
            expected_content_sha256=None,
            label=f"preregistered {label}",
        )
        if prereg_anchor != expected_anchor:
            raise ValueError(f"E31 preregistration {label} anchor is not canonical")
        source_anchor = _require_file_anchor(
            cohort.get(f"{label}_anchor"),
            actual_path=trusted_path,
            expected_content_sha256=None,
            label=label,
        )
        if source_anchor != prereg_anchor:
            raise ValueError(
                f"E31 source manifest {label} anchor differs from the preregistration"
            )

    phase_cases, expected_groups = _e31_phase_contract(prereg, phase)
    expected_request_ids = [case["request_id"] for case in phase_cases]
    expected_group_ids = list(expected_groups)
    case_by_request_id = {case["request_id"]: case for case in phase_cases}
    phase_selection_order = {
        request_id: index for index, request_id in enumerate(expected_request_ids, start=1)
    }

    split_path = Path(config["paths"]["split_manifest_path"])
    current_split = _verified_content_hashed_json(
        split_path, "manifest_content_sha256"
    )
    if split != current_split:
        raise ValueError("E31 supplied split differs from the current split file")
    split = current_split
    if set(split) != _E31_SPLIT_MANIFEST_KEYS:
        raise ValueError("E31 split manifest violates its closed schema")
    if (
        split.get("schema_version") != _E31_SPLIT_MANIFEST_SCHEMA
        or split.get("experiment") != "E31"
        or split.get("phase") != phase
    ):
        raise ValueError("E31 split manifest identity or phase is invalid")
    split_prereg_anchor = _require_file_anchor(
        split.get("prereg_anchor"),
        actual_path=_E31_PREREG_PATH,
        expected_content_sha256=prereg_content_sha256,
        label="split preregistration",
    )
    if split_prereg_anchor != expected_prereg_anchor:
        raise ValueError("E31 split does not use the canonical preregistration anchor")
    if split.get("grouping_rule") != {
        "group_id": "frozen generator source instance",
        "same_group_two_tasks": True,
        "source_only": True,
    }:
        raise ValueError("E31 split grouping rule differs from the frozen source-only rule")
    if split.get("counts") != {
        "total_tasks": 8,
        "total_groups": 4,
        "development_tasks": 8,
        "development_groups": 4,
        "holdout_tasks": 0,
        "holdout_groups": 0,
        "smoke_tasks": 0,
    }:
        raise ValueError("E31 split counts differ from the frozen 8-task/4-group design")
    if (
        split.get("smoke_request_ids") != []
        or split.get("development_group_ids") != expected_group_ids
        or split.get("holdout_group_ids") != []
    ):
        raise ValueError("E31 split group partitions differ from the preregistration")

    parquet_path = Path(config["paths"]["parquet_path"])
    for label, path, config_hash_key in (
        ("split", split_path, "split_manifest_file_sha256"),
        ("Smoke", smoke_path, "smoke_manifest_file_sha256"),
        ("parquet", parquet_path, "parquet_file_sha256"),
    ):
        if config.get(config_hash_key) != sha256_file(path):
            raise ValueError(f"E31 current {label} file hash differs from the run config")

    observed_split_anchor = _require_file_anchor(
        cohort.get("split_anchor"),
        actual_path=split_path,
        expected_content_sha256=split.get("manifest_content_sha256"),
        label="split",
    )
    if observed_split_anchor != _e31_current_anchor(
        split_path, content_sha256=split["manifest_content_sha256"]
    ):
        raise ValueError("E31 source manifest split anchor is not canonical")

    verified_smoke = _verified_content_hashed_json(
        smoke_path, "manifest_content_sha256"
    )
    configured_smoke_path = Path(config["paths"]["smoke_manifest_path"])
    if configured_smoke_path.resolve() != smoke_path.resolve():
        raise ValueError("E31 Smoke path differs from the run config")
    if set(verified_smoke) != _E31_SMOKE_MANIFEST_KEYS:
        raise ValueError("E31 synthetic Smoke manifest violates its closed schema")
    if (
        verified_smoke.get("schema_version") != _E31_SMOKE_MANIFEST_SCHEMA
        or verified_smoke.get("experiment") != "E31"
        or verified_smoke.get("phase") != phase
    ):
        raise ValueError("E31 synthetic Smoke manifest identity or phase is invalid")
    observed_smoke_anchor = _require_file_anchor(
        cohort.get("smoke_anchor"),
        actual_path=smoke_path,
        expected_content_sha256=verified_smoke.get("manifest_content_sha256"),
        label="smoke",
    )
    if observed_smoke_anchor != _e31_current_anchor(
        smoke_path, content_sha256=verified_smoke["manifest_content_sha256"]
    ):
        raise ValueError("E31 source manifest Smoke anchor is not canonical")
    if (
        verified_smoke.get("request_ids") != []
        or verified_smoke.get("source_design_groups") != []
        or verified_smoke.get("split_manifest_sha256")
        != split.get("manifest_content_sha256")
    ):
        raise ValueError("E31 synthetic Smoke manifest must be empty and split-bound")

    parquet_anchor = cohort.get("parquet_anchor")
    observed_parquet_anchor = _require_file_anchor(
        parquet_anchor,
        actual_path=parquet_path,
        expected_content_sha256=None,
        label="parquet",
        extra_keys=frozenset({"projected_source_columns"}),
    )
    if parquet_anchor.get("projected_source_columns") != _E31_PROJECTED_SOURCE_COLUMNS:
        raise ValueError("E31 parquet projection is not the frozen source-only allowlist")
    if observed_parquet_anchor != {
        **_e31_current_anchor(parquet_path),
        "projected_source_columns": list(_E31_PROJECTED_SOURCE_COLUMNS),
    }:
        raise ValueError("E31 source manifest parquet anchor is not canonical")

    rows = cohort.get("requests")
    if not isinstance(rows, list) or len(rows) != 8:
        raise ValueError("E31 source materialization must contain exactly eight requests")
    normalized_rows: list[dict[str, Any]] = []
    for raw_row in rows:
        if not isinstance(raw_row, dict) or set(raw_row) != _E31_SOURCE_ROW_KEYS:
            observed_keys = set(raw_row) if isinstance(raw_row, dict) else set()
            extra = sorted(observed_keys - _E31_SOURCE_ROW_KEYS)
            missing = sorted(_E31_SOURCE_ROW_KEYS - observed_keys)
            raise ValueError(
                "E31 source row violates its no-answer-hint schema: "
                f"extra={extra}, missing={missing}"
            )
        row_value = dict(raw_row)
        request_text = row_value.get("request_text")
        if (
            not isinstance(request_text, str)
            or not request_text.strip()
            or row_value.get("request_text_sha256") != sha256_text(request_text)
        ):
            raise ValueError("E31 source row request-text hash mismatch")
        normalized_rows.append(row_value)
    request_ids = [row["request_id"] for row in normalized_rows]
    if request_ids != expected_request_ids:
        raise ValueError("E31 source manifest request IDs differ from the preregistration")

    rows_by_request_id = {row["request_id"]: row for row in normalized_rows}
    group_source_identities: dict[str, set[tuple[str, str, str]]] = {
        group_id: set() for group_id in expected_group_ids
    }
    for row in normalized_rows:
        expected_case = case_by_request_id[row["request_id"]]
        if (
            row.get("selection_order") != phase_selection_order[row["request_id"]]
            or row.get("difficulty") != expected_case.get("difficulty")
            or row.get("source_design_group") != expected_case.get("group_id")
        ):
            raise ValueError("E31 source row differs from its preregistered case")
        source_sha256 = row.get("source_sha256")
        source_relative_path = row.get("source_relative_path")
        source_fingerprint = row.get("source_fingerprint")
        if (
            not isinstance(source_sha256, str)
            or len(source_sha256) != 64
            or not isinstance(source_relative_path, str)
            or not source_relative_path
            or not isinstance(source_fingerprint, dict)
        ):
            raise ValueError("E31 source row source identity is invalid")
        group_source_identities[row["source_design_group"]].add(
            (
                source_sha256,
                source_relative_path,
                sha256_json(source_fingerprint),
            )
        )
    if any(len(identities) != 1 for identities in group_source_identities.values()):
        raise ValueError("E31 source group does not preserve one shared source identity")
    if len({row["source_sha256"] for row in normalized_rows}) != 4:
        raise ValueError("E31 source materialization must contain four distinct sources")

    counts = cohort.get("counts")
    if counts != {"task_count": 8, "source_group_count": 4}:
        raise ValueError("E31 source manifest counts differ from its exact phase design")
    access = cohort.get("access_ledger")
    if not isinstance(access, dict) or set(access) != _E31_SOURCE_ACCESS_LEDGER_KEYS:
        raise ValueError("E31 source manifest access ledger violates its closed schema")
    if any(type(value) not in (int, float) for value in access.values()):
        raise ValueError("E31 source manifest access ledger must contain numeric counters")
    nonzero_protected = {key: value for key, value in access.items() if value != 0}
    if nonzero_protected:
        raise PermissionError(
            f"E31 source manifest reports forbidden access: {sorted(nonzero_protected)}"
        )

    split_groups = split.get("groups")
    if not isinstance(split_groups, list) or len(split_groups) != 4:
        raise ValueError("E31 split must contain exactly four groups")
    observed_split_group_ids: list[str] = []
    for raw_group in split_groups:
        if not isinstance(raw_group, dict) or set(raw_group) != _E31_SPLIT_GROUP_KEYS:
            raise ValueError("E31 split group violates its closed schema")
        group_id = raw_group.get("group_id")
        observed_split_group_ids.append(group_id)
        if group_id not in expected_groups:
            raise ValueError("E31 split contains a group absent from the preregistration")
        member_ids = expected_groups[group_id]
        if (
            raw_group.get("request_ids") != member_ids
            or raw_group.get("task_count") != 2
            or raw_group.get("source_design_names") != [f"synthetic_{group_id}"]
            or raw_group.get("difficulties")
            != sorted(case_by_request_id[item]["difficulty"] for item in member_ids)
        ):
            raise ValueError("E31 split group membership differs from the preregistration")
    if observed_split_group_ids != expected_group_ids:
        raise ValueError("E31 split group order or identity differs from the preregistration")

    split_rows = split.get("requests")
    if not isinstance(split_rows, list) or len(split_rows) != 8:
        raise ValueError("E31 split must contain exactly eight requests")
    observed_split_request_ids: list[str] = []
    for split_row in split_rows:
        if not isinstance(split_row, dict) or set(split_row) != _E31_SPLIT_ROW_KEYS:
            raise ValueError("E31 split request violates its closed schema")
        split_request_id = split_row.get("request_id")
        observed_split_request_ids.append(split_request_id)
        if split_request_id not in rows_by_request_id:
            raise ValueError("E31 split request is absent from the source materialization")
        source_row = rows_by_request_id[split_request_id]
        if (
            split_row.get("file_name")
            != f"synthetic_{source_row['source_design_group']}"
            or split_row.get("split") != "development"
            or split_row.get("smoke") is not False
        ):
            raise ValueError("E31 split request visibility metadata is invalid")
        for key in (
            "source_design_group",
            "difficulty",
            "source_sha256",
            "source_relative_path",
            "source_fingerprint",
        ):
            if split_row.get(key) != source_row.get(key):
                raise ValueError(
                    f"E31 source materialization {key} differs from its split"
                )
    if observed_split_request_ids != expected_request_ids:
        raise ValueError("E31 split request IDs differ from the preregistration")

    request_id = config["request_id"]
    matches = [row for row in normalized_rows if row.get("request_id") == request_id]
    if len(matches) != 1:
        raise PermissionError(
            "Request is not uniquely authorized by the E31 source materialization"
        )
    row = dict(matches[0])

    if request_id in verified_smoke.get("request_ids", []):
        raise PermissionError("E31 source request unexpectedly appears in Smoke")

    return DatasetVisibilityAuthorization(
        role="development",
        cohort_manifest_path=cohort_path,
        cohort_manifest_file_sha256=sha256_file(cohort_path),
        cohort_manifest_content_sha256=cohort["manifest_content_sha256"],
        cohort_row=row,
    )


def _authorize_dataset_visibility(
    config: dict[str, Any],
    *,
    split: dict[str, Any],
    smoke_path: Path,
) -> DatasetVisibilityAuthorization:
    """Authorize one exact generator-visible cohort without weakening holdout sealing."""

    role = config.get("dataset_visibility_role", "smoke")
    request_id = config.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Experiment config request_id must be a non-empty string")

    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if smoke.get("split_manifest_sha256") != split["manifest_content_sha256"]:
        raise ValueError("Smoke-6 manifest does not reference the frozen grouped split")

    if role == "smoke":
        if request_id not in smoke.get("request_ids", []):
            raise PermissionError("A run labeled Smoke-6 must use a frozen Smoke-6 request")
        rows = [
            row for row in split.get("requests", []) if row.get("request_id") == request_id
        ]
        if len(rows) != 1:
            raise ValueError("Smoke-6 request is not unique in the grouped split")
        return DatasetVisibilityAuthorization(
            role="smoke",
            cohort_manifest_path=smoke_path,
            cohort_manifest_file_sha256=sha256_file(smoke_path),
            cohort_manifest_content_sha256=None,
            cohort_row=dict(rows[0]),
        )

    if role != "development":
        raise PermissionError(
            "Only frozen Smoke-6 or preregistered development cohorts are authorized; "
            "holdout access remains sealed"
        )

    cohort_value = config.get("paths", {}).get("cohort_manifest_path")
    expected_file_hash = config.get("cohort_manifest_file_sha256")
    if not isinstance(cohort_value, str) or not cohort_value:
        raise ValueError("Development runs require paths.cohort_manifest_path")
    if not isinstance(expected_file_hash, str) or len(expected_file_hash) != 64:
        raise ValueError("Development runs require cohort_manifest_file_sha256")
    cohort_path = Path(cohort_value)
    if sha256_file(cohort_path) != expected_file_hash:
        raise ValueError("Frozen development cohort file hash differs from the config")
    cohort = _verified_content_hashed_json(
        cohort_path, "manifest_content_sha256"
    )
    if cohort.get("schema_version") == _E31_SOURCE_MANIFEST_SCHEMA:
        return _authorize_e31_source_materialization(
            config,
            split=split,
            smoke_path=smoke_path,
            cohort_path=cohort_path,
            cohort=cohort,
        )
    if cohort.get("schema_version") != "e25-group-held-out-preregistration-1.0":
        raise ValueError("Unsupported development cohort manifest schema")
    anchors = cohort.get("source_anchors")
    if not isinstance(anchors, dict):
        raise ValueError("Development cohort lacks source anchors")
    if (
        anchors.get("split_manifest_content_sha256")
        != split["manifest_content_sha256"]
        or anchors.get("split_manifest_file_sha256")
        != config.get("split_manifest_file_sha256")
        or anchors.get("smoke_manifest_file_sha256")
        != config.get("smoke_manifest_file_sha256")
        or anchors.get("parquet_file_sha256")
        != config.get("parquet_file_sha256")
    ):
        raise ValueError("Development cohort source anchors differ from the run config")
    rows = [
        row for row in cohort.get("requests", []) if row.get("request_id") == request_id
    ]
    if len(rows) != 1:
        raise PermissionError("Request is not uniquely authorized by the frozen development cohort")
    row = dict(rows[0])
    split_rows = [
        item
        for item in split.get("requests", [])
        if item.get("request_id") == request_id
    ]
    if len(split_rows) != 1 or split_rows[0].get("split") != "development":
        raise PermissionError("Preregistered cohort request is not a development task")
    if request_id in smoke.get("request_ids", []):
        raise PermissionError("Group-held-out development cohort may not reuse Smoke-6 tasks")
    if row.get("source_design_group") in smoke.get("source_design_groups", []):
        raise PermissionError("Development cohort may not reuse a Smoke-6 source-design group")
    for key in ("source_design_group", "difficulty", "source_sha256"):
        if row.get(key) != split_rows[0].get(key):
            raise ValueError(f"Development cohort {key} differs from the grouped split")
    return DatasetVisibilityAuthorization(
        role="development",
        cohort_manifest_path=cohort_path,
        cohort_manifest_file_sha256=expected_file_hash,
        cohort_manifest_content_sha256=cohort["manifest_content_sha256"],
        cohort_row=row,
    )


def command_prepare_split(args: argparse.Namespace) -> None:
    manifest = build_grouped_split(
        parquet_path=args.parquet,
        dataset_root=args.dataset_root,
        mongita_path=args.mongita_path,
        db_name=args.db_name,
        output_path=args.output,
        salt=args.salt,
    )
    smoke = smoke_manifest(args.output)
    atomic_json_write(args.smoke_output, smoke)
    print(json.dumps({"split": manifest["counts"], "smoke": smoke}, indent=2, sort_keys=True))


@dataclass(frozen=True)
class EvaluatorProcessResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    stdout_sha256: str
    stderr_sha256: str
    stdout_bytes: int
    stderr_bytes: int


def _effective_evaluator_file_limit(config: dict[str, Any]) -> dict[str, int]:
    configured = int(
        config.get("evaluation", {}).get("max_file_bytes", 256 * 1024**2)
    )
    if configured <= 0 or configured > _EVALUATOR_FILE_LIMIT_CEILING:
        raise ValueError("Configured evaluator file limit is outside the bounded policy")
    db_root_path = Path(config["paths"]["mongita_path"])
    if db_root_path.is_symlink():
        raise ValueError("Evaluator database root symlink is forbidden")
    db_root = db_root_path.resolve(strict=True)
    if not db_root.is_dir():
        raise ValueError("Evaluator database root must be a directory")
    largest = 0
    for path in db_root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Evaluator database contains a symlink")
        if path.is_file():
            largest = max(largest, path.stat().st_size)
    required = largest + _EVALUATOR_DB_COPY_MARGIN
    if required > _EVALUATOR_FILE_LIMIT_CEILING:
        raise ValueError("Evaluator database file exceeds the 1 GiB hard ceiling")
    return {
        "configured_max_file_bytes": configured,
        "largest_database_file_bytes": largest,
        "database_copy_margin_bytes": _EVALUATOR_DB_COPY_MARGIN,
        "effective_max_file_bytes": max(configured, required),
        "hard_ceiling_bytes": _EVALUATOR_FILE_LIMIT_CEILING,
    }


def _run_evaluator_subprocess(
    config: dict[str, Any],
    run_dir: Path,
    anchors: dict[str, Any],
    generation_event_sha256: str,
) -> EvaluatorProcessResult:
    paths = config["paths"]
    limits = config.get("evaluation", {})
    wall_seconds = int(limits.get("wall_seconds", 600))
    cpu_seconds = int(limits.get("cpu_seconds", 540))
    memory_bytes = int(limits.get("memory_bytes", 8 * 1024**3))
    file_limit_policy = _effective_evaluator_file_limit(config)
    max_file_bytes = file_limit_policy["effective_max_file_bytes"]
    max_log_bytes = int(limits.get("max_log_bytes", 1024 * 1024))
    results_dir = run_dir / "results"
    if results_dir.is_symlink() or results_dir.resolve(strict=True).parent != run_dir.resolve():
        raise RuntimeError("Evaluator results directory is not a direct, non-symlink run child")
    cache_dir = run_dir / ".cache"
    cache_dir.mkdir(exist_ok=True)
    bundle = run_dir / "code_bundle"
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if file_manifest(bundle) != run_manifest.get("code_hashes"):
        raise RuntimeError("Frozen evaluator code bundle changed after registration")
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(bundle),
        "PYTHONDONTWRITEBYTECODE": "1",
        "XDG_CACHE_HOME": str(cache_dir),
        "MPLCONFIGDIR": str(cache_dir / "matplotlib"),
        "HOME": str(cache_dir),
        "LC_ALL": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
    }

    def set_limits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 5))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    unshare = shutil.which("unshare")
    if unshare is None:
        raise RuntimeError("Evaluator requires a user/network namespace launcher")
    command = [
        unshare,
        "-Urn",
        sys.executable,
        "-m",
        "solutions.harness_v2.evaluator",
        "--run-dir",
        str(run_dir),
        "--dataset-root",
        paths["dataset_root"],
        "--mongita-path",
        paths["mongita_path"],
        "--db-name",
        config.get("db_name", "v2_db"),
        "--ledger-jsonl",
        str(DEFAULT_LEDGER),
        "--ledger-markdown",
        str(DEFAULT_MARKDOWN_LOG),
        "--expected-artifact-anchors-json",
        json.dumps(anchors, sort_keys=True),
        "--expected-generation-event-sha256",
        generation_event_sha256,
    ]
    if (results_dir / "evaluation.json").exists():
        raise FileExistsError("A completed evaluation already exists for this run")
    attempt_index = 1
    while True:
        prefix = f"evaluator_attempt_{attempt_index:03d}"
        stdout_path = results_dir / f"{prefix}.stdout.log"
        stderr_path = results_dir / f"{prefix}.stderr.log"
        if not stdout_path.exists() and not stderr_path.exists():
            break
        attempt_index += 1
    timed_out = False
    with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
        process = subprocess.Popen(
            command,
            cwd=bundle,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout_handle,
            stderr=stderr_handle,
            preexec_fn=set_limits,
            start_new_session=True,
        )
        try:
            returncode = process.wait(timeout=wall_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=15)
            returncode = 124
    stdout_bytes = stdout_path.stat().st_size
    stderr_bytes = stderr_path.stat().st_size
    stdout = stdout_path.read_bytes()[:max_log_bytes].decode("utf-8", errors="replace")
    stderr = stderr_path.read_bytes()[:max_log_bytes].decode("utf-8", errors="replace")
    return EvaluatorProcessResult(
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        stdout_sha256=sha256_file(stdout_path),
        stderr_sha256=sha256_file(stderr_path),
        stdout_bytes=stdout_bytes,
        stderr_bytes=stderr_bytes,
    )


def command_capture_provider(args: argparse.Namespace) -> None:
    """Make one network-only provider call and seal it for networkless replay."""

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config_sha256 = sha256_bytes(config_bytes)
    config = _resolve_config_paths(json.loads(config_bytes.decode("utf-8")), config_path)
    if config.get("provider_mode") != "captured_response":
        raise ValueError("Provider capture requires provider_mode=captured_response")
    paid_observation_decision = _authorize_e31_paid_capture(
        config_path,
        config,
        reservation=None,
    )
    capture_path = Path(config["paths"]["provider_capture_path"])
    capture_observation_path = capture_path.with_suffix(".observation")
    capture_preflight_path = capture_path.with_name(
        capture_path.stem + ".preflight.json"
    )
    capture_reservation_stop_path = capture_path.with_name(
        capture_path.stem + ".reservation-stop.json"
    )
    capture_call_intent_path = capture_path.with_name(
        capture_path.stem + ".call-intent.json"
    )
    if (
        capture_path.exists()
        or capture_path.is_symlink()
        or capture_observation_path.exists()
        or capture_observation_path.is_symlink()
        or capture_preflight_path.exists()
        or capture_preflight_path.is_symlink()
        or capture_reservation_stop_path.exists()
        or capture_reservation_stop_path.is_symlink()
        or capture_call_intent_path.exists()
        or capture_call_intent_path.is_symlink()
    ):
        raise FileExistsError(
            "Provider capture or preflight decision already exists; refusing a second call"
        )
    capture_code_hashes = _code_hashes()

    ledger = ExperimentLedger(DEFAULT_LEDGER, DEFAULT_MARKDOWN_LOG)
    valid, errors = ledger.verify()
    if not valid:
        raise RuntimeError(f"Experiment ledger chain is invalid: {errors}")
    split_path = Path(config["paths"]["split_manifest_path"])
    smoke_path = Path(config["paths"]["smoke_manifest_path"])
    parquet_path = Path(config["paths"]["parquet_path"])
    for path, expected, label in (
        (split_path, config["split_manifest_file_sha256"], "split"),
        (smoke_path, config["smoke_manifest_file_sha256"], "Smoke-6"),
        (parquet_path, config["parquet_file_sha256"], "parquet"),
    ):
        if sha256_file(path) != expected:
            raise ValueError(f"Frozen {label} input differs from the experiment config")
    split = load_split_manifest(split_path)
    visibility = _authorize_dataset_visibility(
        config,
        split=split,
        smoke_path=smoke_path,
    )
    task = load_task(
        request_id=config["request_id"],
        parquet_path=parquet_path,
        dataset_root=config["paths"]["dataset_root"],
        split_manifest_path=split_path,
        allow_holdout=False,
    )
    if (
        task.split != "development"
        or task.source_design_group
        != visibility.cohort_row.get("source_design_group")
        or task.source_sha256 != visibility.cohort_row.get("source_sha256")
        or sha256_text(task.instruction) != config["request_text_sha256"]
        or sha256_text(task.instruction)
        != visibility.cohort_row.get(
            "request_text_sha256", sha256_text(task.instruction)
        )
    ):
        raise ValueError("Provider capture task differs from the frozen development request")

    with tempfile.TemporaryDirectory(prefix="provider-capture-observation-") as temporary:
        store = CandidateStore(Path(temporary) / "run")
        observation_controller = V2Controller(
            provider=None,
            sandbox=None,
            store=store,
            pipeline_config=config["pipeline"],
        )
        observation, source_views, _ = observation_controller.prepare_observation(task)
        parameter_extraction, semantic_grounding = semantic_prompt_context(
            task,
            observation,
            response_contract=observation_controller.response_contract,
        )
        frozen_inputs = [
            (config_path, config_sha256),
            (split_path, config["split_manifest_file_sha256"]),
            (smoke_path, config["smoke_manifest_file_sha256"]),
            (parquet_path, config["parquet_file_sha256"]),
        ]
        if visibility.role == "development":
            frozen_inputs.append(
                (
                    visibility.cohort_manifest_path,
                    visibility.cohort_manifest_file_sha256,
                )
            )
        for path, expected in frozen_inputs:
            if sha256_file(path) != expected:
                raise ValueError(
                    "A frozen provider-capture input changed during observation"
                )
        if _code_hashes() != capture_code_hashes:
            raise ValueError("Provider-capture code changed during observation")

        source_preflight_issues = semantic_source_preflight_issues(
            observation_controller.response_contract,
            semantic_grounding,
        )
        if source_preflight_issues:
            preflight = {
                "schema_version": "provider-capture-preflight-abstention-0.1",
                "experiment_id": config["experiment_id"],
                "config_sha256": config_sha256,
                "code_bundle_sha256": sha256_json(capture_code_hashes),
                "source_sha256": task.source_sha256,
                "request_text_sha256": sha256_text(task.instruction),
                "response_contract": observation_controller.response_contract,
                "critical_issues": list(source_preflight_issues),
                "network_call_made": False,
                "provider_instantiated": False,
                "token_usage": {},
                "cost_usd": 0.0,
            }
            atomic_json_write(capture_preflight_path, preflight)
            capture_preflight_path.chmod(0o444)
            event = ledger.append(
                experiment_id=config["experiment_id"],
                run_id=(
                    "capture_preflight_"
                    + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
                ),
                event_type="provider_capture_preflight_abstained",
                payload={
                    "config_sha256": config_sha256,
                    "preflight_artifact_sha256": sha256_file(
                        capture_preflight_path
                    ),
                    "critical_issues": list(source_preflight_issues),
                    "network_call_made": False,
                    "token_usage": {},
                    "cost_usd": 0.0,
                },
                markdown_summary=(
                    "Source-only semantic preflight abstained before provider "
                    "construction; no network call or CAD candidate execution occurred."
                ),
            )
            print(
                json.dumps(
                    {
                        "preflight_artifact": str(capture_preflight_path),
                        "preflight_artifact_sha256": sha256_file(
                            capture_preflight_path
                        ),
                        "event_sha256": event["event_sha256"],
                        "network_call_made": False,
                        "cost_usd": 0.0,
                    },
                    indent=2,
                )
            )
            return
        prompt = _prompt_packet(
            task,
            observation,
            iteration=1,
            prior=None,
            response_contract=observation_controller.response_contract,
            parameter_extraction=parameter_extraction,
            semantic_grounding=semantic_grounding,
        )

        _load_openai_key(Path(args.env_file))
        provider = OpenAIResponsesProvider(config["model"])
        os.environ.pop("OPENAI_API_KEY", None)
        # Bind the exact provider only after trusted source observation is done.
        capture_controller = V2Controller(
            provider=provider,
            sandbox=None,
            store=store,
            pipeline_config=config["pipeline"],
        )
        system_prompt = capture_controller.system_prompt
        content = capture_controller._provider_content(prompt, source_views)
        fingerprint = request_fingerprint(system_prompt, content)
        reservation = provider.maximum_request_cost_usd(system_prompt, content)
        if float(reservation["reserved_cost_usd"]) > float(
            config["pipeline"]["max_cost_usd"]
        ):
            raise RuntimeError("Provider request reservation exceeds the frozen budget")
        try:
            paid_capture_decision = _authorize_e31_paid_capture(
                config_path,
                config,
                reservation=reservation,
            )
        except _E31PaidCaptureBlocked as error:
            assert paid_observation_decision is not None
            _persist_e31_reservation_stop(
                capture_path=capture_path,
                config_path=config_path,
                config_sha256=config_sha256,
                request_fingerprint_sha256=fingerprint,
                system_prompt=system_prompt,
                content=content,
                reservation=reservation,
                observation_decision=paid_observation_decision,
                decision=error.decision,
            )
            raise
        paid_call_intent_path: Path | None = None
        paid_call_intent: dict[str, Any] | None = None
        if paid_capture_decision is not None:
            paid_call_intent_path, paid_call_intent = _seal_e31_paid_call_intent(
                capture_path=capture_path,
                config_path=config_path,
                config_sha256=config_sha256,
                request_fingerprint_sha256=fingerprint,
                reservation=reservation,
                observation_decision=paid_observation_decision,
                capture_decision=paid_capture_decision,
            )
        try:
            result = provider.generate(system_prompt, content)
        except Exception as error:
            diagnostics = getattr(error, "diagnostics", {})
            failure_path = capture_path.with_name(
                capture_path.stem
                + ".failed."
                + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
                + ".json"
            )
            failure: dict[str, Any] = {
                "schema_version": "provider-capture-failure-0.1",
                "config_sha256": config_sha256,
                "request_fingerprint_sha256": fingerprint,
                "error_type": type(error).__name__,
                "error_message": str(error)[:4000],
                "provider_diagnostics": diagnostics,
            }
            if paid_call_intent_path is not None and paid_call_intent is not None:
                failure["paid_call_intent_anchor"] = {
                    "path": paid_call_intent_path.resolve()
                    .relative_to(REPO_ROOT.resolve())
                    .as_posix(),
                    "file_sha256": sha256_file(paid_call_intent_path),
                    "content_sha256": paid_call_intent["intent_content_sha256"],
                }
            atomic_json_write(failure_path, failure)
            failure_path.chmod(0o444)
            ledger.append(
                experiment_id=config["experiment_id"],
                run_id="capture_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
                event_type="provider_capture_failed",
                payload={
                    "config_sha256": config_sha256,
                    "request_fingerprint_sha256": fingerprint,
                    "failure_artifact_sha256": sha256_file(failure_path),
                    "error_type": type(error).__name__,
                    "token_usage": diagnostics.get("token_usage"),
                    "cost_usd": diagnostics.get("cost_usd"),
                    "billing_observation": diagnostics.get(
                        "billing_observation", "unknown"
                    ),
                },
                markdown_summary=(
                    f"The network-only `{config['model']['model']}` capture failed closed as "
                    f"`{type(error).__name__}`. No CAD code was executed."
                ),
            )
            raise

        capture = {
            "schema_version": "provider-capture-0.1",
            "experiment_id": config["experiment_id"],
            "captured_at_utc": datetime.now(UTC).isoformat(),
            "config_sha256": config_sha256,
            "code_bundle_sha256": sha256_json(capture_code_hashes),
            "model": config["model"],
            "source_sha256": task.source_sha256,
            "request_text_sha256": sha256_text(task.instruction),
            "dataset_visibility_role": visibility.role,
            "cohort_manifest_file_sha256": visibility.cohort_manifest_file_sha256,
            "cohort_manifest_content_sha256": visibility.cohort_manifest_content_sha256,
            "request_fingerprint_sha256": fingerprint,
            "system_prompt_sha256": sha256_text(system_prompt),
            "prompt_sha256": sha256_text(prompt),
            "reservation": reservation,
            "provider_result": {
                "response_json": result.response_json,
                "response_text": result.response_text,
                "reasoning_summary": result.reasoning_summary,
                "token_usage": result.token_usage,
                "cost_usd": result.cost_usd,
                "metadata": result.metadata,
            },
        }
        if paid_capture_decision is not None:
            capture["paid_capture_decision"] = paid_capture_decision
            capture["paid_observation_decision_sha256"] = sha256_json(
                paid_observation_decision
            )
            assert paid_call_intent_path is not None
            assert paid_call_intent is not None
            capture["paid_call_intent_anchor"] = {
                "path": paid_call_intent_path.resolve()
                .relative_to(REPO_ROOT.resolve())
                .as_posix(),
                "file_sha256": sha256_file(paid_call_intent_path),
                "content_sha256": paid_call_intent["intent_content_sha256"],
            }
        atomic_json_write(capture_path, capture)
        capture_path.chmod(0o444)

        capture_sha256 = sha256_file(capture_path)
        observation_bundle_error: Exception | None = None
        frozen_capture_observation: FrozenSourceObservation | None = None
        try:
            frozen_capture_observation = seal_capture_observation_bundle(
                capture_observation_path,
                source_observation_dir=store.observations_dir / "source",
                compact_observation=observation,
                prompt=prompt,
                system_prompt=system_prompt,
                capture=capture,
                capture_sha256=capture_sha256,
                config_sha256=config_sha256,
                capture_code_hashes=capture_code_hashes,
                source_sha256=task.source_sha256,
                request_text_sha256=sha256_text(task.instruction),
                model_config=config["model"],
                starter_views=tuple(config["pipeline"]["starter_views"]),
            )
        except Exception as error:
            observation_bundle_error = error

    event = ledger.append(
        experiment_id=config["experiment_id"],
        run_id="capture_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        event_type="provider_capture_finished",
        payload={
            "config_sha256": config_sha256,
            "capture_sha256": capture_sha256,
            "request_fingerprint_sha256": fingerprint,
            "model": config["model"]["model"],
            "reasoning_level": config["model"].get("reasoning_level"),
            "token_usage": result.token_usage,
            "cost_usd": result.cost_usd,
            "response_id": result.metadata.get("response_id"),
            "request_id": result.metadata.get("request_id"),
            "status": result.metadata.get("status"),
            "observation_bundle_status": (
                "sealed" if frozen_capture_observation is not None else "failed"
            ),
            "observation_manifest_sha256": (
                frozen_capture_observation.manifest_sha256
                if frozen_capture_observation is not None
                else None
            ),
            "observation_bundle_sha256": (
                frozen_capture_observation.bundle_sha256
                if frozen_capture_observation is not None
                else None
            ),
        },
        markdown_summary=(
            f"Captured one live `{config['model']['model']}` response for exact networkless "
            f"replay. Cost `${result.cost_usd:.6f}`; no generated CAD code was executed in "
            "the network-enabled stage."
        ),
    )
    if observation_bundle_error is not None:
        ledger.append(
            experiment_id=config["experiment_id"],
            run_id="capture_observation_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
            event_type="provider_capture_observation_failed",
            payload={
                "capture_sha256": capture_sha256,
                "capture_event_sha256": event["event_sha256"],
                "config_sha256": config_sha256,
                "error_type": type(observation_bundle_error).__name__,
                "error_sha256": sha256_text(str(observation_bundle_error)),
                "network_call_made": False,
            },
            markdown_summary=(
                "The provider response remains sealed, but its exact observation bundle "
                "failed closed and must be recovered before replay."
            ),
        )
        raise RuntimeError(
            "Provider response was captured, but exact observation sealing failed closed"
        ) from observation_bundle_error
    assert frozen_capture_observation is not None
    observation_event = ledger.append(
        experiment_id=config["experiment_id"],
        run_id="capture_observation_" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        event_type="provider_capture_observation_sealed",
        payload={
            "capture_sha256": capture_sha256,
            "capture_event_sha256": event["event_sha256"],
            "config_sha256": config_sha256,
            "capture_code_bundle_sha256": frozen_capture_observation.capture_code_bundle_sha256,
            "request_fingerprint_sha256": frozen_capture_observation.request_fingerprint_sha256,
            "observation_manifest_sha256": frozen_capture_observation.manifest_sha256,
            "observation_bundle_sha256": frozen_capture_observation.bundle_sha256,
            "network_call_made": False,
        },
        markdown_summary=(
            "Sealed and anchored the exact prompt, compact observation, source views, and "
            "round-trip reference used by the paid provider request."
        ),
    )
    print(
        json.dumps(
            {
                "capture_sha256": capture_sha256,
                "event_sha256": event["event_sha256"],
                "observation_event_sha256": observation_event["event_sha256"],
                "observation_bundle_sha256": frozen_capture_observation.bundle_sha256,
                "tokens": result.token_usage,
                "cost_usd": result.cost_usd,
            },
            indent=2,
            sort_keys=True,
        )
    )


def command_run(args: argparse.Namespace) -> None:
    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    raw_config = json.loads(config_bytes.decode("utf-8"))
    config_file_sha256 = sha256_bytes(config_bytes)
    config = _resolve_config_paths(raw_config, config_path)
    system_prompt = system_prompt_for_pipeline(config["pipeline"])
    experiment_id = config["experiment_id"]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    ledger = ExperimentLedger(DEFAULT_LEDGER, DEFAULT_MARKDOWN_LOG)
    chain_valid, chain_errors = ledger.verify()
    if not chain_valid:
        raise RuntimeError(f"Experiment ledger chain is invalid: {chain_errors}")
    split_path = Path(config["paths"]["split_manifest_path"])
    smoke_path = Path(config["paths"]["smoke_manifest_path"])
    if sha256_file(split_path) != config["split_manifest_file_sha256"]:
        raise ValueError("Frozen split manifest file hash differs from the experiment config")
    if sha256_file(smoke_path) != config["smoke_manifest_file_sha256"]:
        raise ValueError("Frozen Smoke-6 manifest file hash differs from the experiment config")
    parquet_path = Path(config["paths"]["parquet_path"])
    if sha256_file(parquet_path) != config["parquet_file_sha256"]:
        raise ValueError("Benchmark parquet differs from the frozen experiment config")
    split = load_split_manifest(split_path)
    visibility = _authorize_dataset_visibility(
        config,
        split=split,
        smoke_path=smoke_path,
    )
    task = load_task(
        request_id=config["request_id"],
        parquet_path=config["paths"]["parquet_path"],
        dataset_root=config["paths"]["dataset_root"],
        split_manifest_path=config["paths"]["split_manifest_path"],
        allow_holdout=False,
    )
    if task.split != "development":
        raise PermissionError("Interactive experiments may use only development tasks")
    if (
        task.source_design_group
        != visibility.cohort_row.get("source_design_group")
        or task.source_sha256 != visibility.cohort_row.get("source_sha256")
        or sha256_text(task.instruction) != config["request_text_sha256"]
        or sha256_text(task.instruction)
        != visibility.cohort_row.get(
            "request_text_sha256", sha256_text(task.instruction)
        )
    ):
        raise ValueError("Task instruction differs from the frozen experiment config")

    sandbox = BubblewrapCadSandbox(**config.get("sandbox", {}))
    preflight = _sandbox_preflight(sandbox, task.source_step)
    if sha256_file(split_path) != config["split_manifest_file_sha256"]:
        raise ValueError("Frozen split manifest changed during offline preflight")
    if sha256_file(smoke_path) != config["smoke_manifest_file_sha256"]:
        raise ValueError("Frozen Smoke-6 manifest changed during offline preflight")
    if (
        visibility.role == "development"
        and sha256_file(visibility.cohort_manifest_path)
        != visibility.cohort_manifest_file_sha256
    ):
        raise ValueError("Frozen development cohort changed during offline preflight")
    if sha256_file(config_path) != config_file_sha256:
        raise ValueError("Experiment config changed during offline preflight")
    capture_provenance: dict[str, Any] | None = None
    frozen_source_observation: FrozenSourceObservation | None = None
    if config.get("provider_mode") == "captured_response":
        capture_path = Path(config["paths"]["provider_capture_path"])
        capture, capture_event_sha256 = _verify_provider_capture_anchor(
            ledger, capture_path, config_file_sha256
        )
        replay_code_hashes = _code_hashes()
        replay_code_bundle_sha256 = sha256_json(replay_code_hashes)
        if (
            capture.get("model") != config["model"]
            or capture.get("source_sha256") != task.source_sha256
            or capture.get("request_text_sha256") != sha256_text(task.instruction)
        ):
            raise ValueError("Provider capture provenance differs from the frozen run")
        capture_role = capture.get("dataset_visibility_role")
        if visibility.role == "development" and (
            capture_role != "development"
            or capture.get("cohort_manifest_file_sha256")
            != visibility.cohort_manifest_file_sha256
            or capture.get("cohort_manifest_content_sha256")
            != visibility.cohort_manifest_content_sha256
        ):
            raise ValueError("Provider capture development-cohort provenance differs")
        if visibility.role == "smoke" and capture_role not in {None, "smoke"}:
            raise ValueError("Provider capture visibility role differs from Smoke-6")
        capture_sha256 = sha256_file(capture_path)
        observation_path = capture_path.with_suffix(".observation")
        observation_event_sha256 = None
        if observation_path.exists() or observation_path.is_symlink():
            frozen_source_observation = verify_capture_observation_bundle(
                observation_path,
                capture=capture,
                capture_sha256=capture_sha256,
                config_sha256=config_file_sha256,
                source_sha256=task.source_sha256,
                request_text_sha256=sha256_text(task.instruction),
                model_config=config["model"],
                expected_system_prompt=system_prompt,
                expected_starter_views=tuple(config["pipeline"]["starter_views"]),
            )
            replay_response_contract = config["pipeline"].get(
                "response_contract", "cadquery_code_v1"
            )
            parameter_extraction, semantic_grounding = semantic_prompt_context(
                task,
                frozen_source_observation.compact_observation,
                response_contract=replay_response_contract,
            )
            expected_frozen_prompt = _prompt_packet(
                task,
                frozen_source_observation.compact_observation,
                iteration=1,
                prior=None,
                response_contract=replay_response_contract,
                parameter_extraction=parameter_extraction,
                semantic_grounding=semantic_grounding,
            )
            if frozen_source_observation.prompt != expected_frozen_prompt:
                raise ValueError("Frozen prompt is not the exact generator-safe task packet")
            observation_event_sha256 = _verify_capture_observation_anchor(
                ledger,
                frozen_source_observation,
                capture_sha256=capture_sha256,
                capture_event_sha256=capture_event_sha256,
                config_sha256=config_file_sha256,
                experiment_id=experiment_id,
            )
        elif capture.get("code_bundle_sha256") != replay_code_bundle_sha256:
            raise ValueError(
                "Replay code differs from capture code and no exact frozen observation is anchored"
            )
        provider = CapturedResponsesProvider(config["model"], capture)
        capture_code_hashes = (
            frozen_source_observation.capture_code_hashes
            if frozen_source_observation is not None
            else replay_code_hashes
        )
        code_hash_diff = {
            "added": sorted(set(replay_code_hashes) - set(capture_code_hashes)),
            "removed": sorted(set(capture_code_hashes) - set(replay_code_hashes)),
            "changed": sorted(
                relative
                for relative in set(capture_code_hashes) & set(replay_code_hashes)
                if capture_code_hashes[relative] != replay_code_hashes[relative]
            ),
        }
        capture_provenance = {
            "capture_sha256": capture_sha256,
            "capture_event_sha256": capture_event_sha256,
            "request_fingerprint_sha256": capture["request_fingerprint_sha256"],
            "capture_code_bundle_sha256": capture.get("code_bundle_sha256"),
            "replay_code_bundle_sha256": replay_code_bundle_sha256,
            "replay_code_matches_capture_code": (
                capture.get("code_bundle_sha256") == replay_code_bundle_sha256
            ),
            "capture_to_replay_code_hash_diff": code_hash_diff,
            "observation_manifest_sha256": (
                frozen_source_observation.manifest_sha256
                if frozen_source_observation is not None
                else None
            ),
            "observation_bundle_sha256": (
                frozen_source_observation.bundle_sha256
                if frozen_source_observation is not None
                else None
            ),
            "observation_event_sha256": observation_event_sha256,
            "delivery": (
                "networkless_exact_replay_frozen_observation"
                if frozen_source_observation is not None
                else "networkless_exact_replay"
            ),
        }
    else:
        _load_openai_key(Path(args.env_file))
        provider = OpenAIResponsesProvider(config["model"])
        os.environ.pop("OPENAI_API_KEY", None)

    run_dir = Path(config["paths"]["runs_root"]) / experiment_id / run_id
    store = CandidateStore(run_dir)
    code_hashes = _code_hashes()
    if config.get("provider_mode") == "captured_response" and (
        sha256_json(code_hashes) != capture_provenance["replay_code_bundle_sha256"]
    ):
        raise RuntimeError("Replay code changed after capture provenance verification")
    test_hashes = _test_hashes()
    dependency_versions = _dependency_versions()
    code_bundle, code_bundle_manifest = _freeze_code_bundle(run_dir, code_hashes)
    sandbox.configure_postprocess_code_bundle(code_bundle, code_bundle_manifest)
    run_manifest = {
        "schema_version": "experiment-run-0.2",
        "experiment_id": experiment_id,
        "run_id": run_id,
        "registered_at_utc": datetime.now(UTC).isoformat(),
        "title": config["title"],
        "hypothesis": config["hypothesis"],
        "control_experiment": config.get("control_experiment"),
        "primary_change": config["primary_change"],
        "unavoidable_secondary_changes": config.get("unavoidable_secondary_changes", []),
        "git_commit": _git_commit(),
        "config_sha256": config_file_sha256,
        "code_hashes": code_hashes,
        "code_bundle_sha256": sha256_json(code_hashes),
        "frozen_code_bundle_manifest_sha256": sha256_json(code_bundle_manifest),
        "test_hashes": test_hashes,
        "test_bundle_sha256": sha256_json(test_hashes),
        "dependency_versions": dependency_versions,
        "dependency_manifest_sha256": sha256_json(dependency_versions),
        "model": {key: value for key, value in config["model"].items() if key != "api_key"},
        "provider_capture": capture_provenance,
        "pipeline": config["pipeline"],
        "sandbox": config.get("sandbox", {}),
        "sandbox_preflight": preflight,
        "dataset_visibility_role": visibility.role,
        "split_manifest_sha256": split["manifest_content_sha256"],
        "split_manifest_file_sha256": config["split_manifest_file_sha256"],
        "smoke_manifest_file_sha256": config["smoke_manifest_file_sha256"],
        "cohort_manifest_file_sha256": visibility.cohort_manifest_file_sha256,
        "cohort_manifest_content_sha256": visibility.cohort_manifest_content_sha256,
        "parquet_file_sha256": config["parquet_file_sha256"],
        "request_text_sha256": config["request_text_sha256"],
        "task": {
            "request_id": task.request_id,
            "source_design_group": task.source_design_group,
            "difficulty": task.difficulty,
            "split": task.split,
            "source_sha256": task.source_sha256,
        },
        "source_mount_path": "/input/source.step",
        "no_op_allowed": False,
        "terminal_state_policy": [
            "accepted_complete",
            "best_effort_failed",
            "no_valid_candidate",
        ],
        "primary_endpoint": config["primary_endpoint"],
        "secondary_metrics": config["secondary_metrics"],
        "status": "registered",
    }
    run_manifest_path = store.write_run_manifest(run_manifest)
    registered_anchors = _artifact_anchors(run_dir, store)
    if registered_anchors["run_manifest_sha256"] != sha256_file(run_manifest_path):
        raise RuntimeError("Run manifest changed before ledger registration")
    ledger.append(
        experiment_id=experiment_id,
        run_id=run_id,
        event_type="registered",
        payload={
            "title": config["title"],
            "model": run_manifest["model"],
            "provider_capture": capture_provenance,
            "pipeline": config["pipeline"],
            "dataset_visibility_role": visibility.role,
            "request_id": task.request_id,
            "source_design_group": task.source_design_group,
            "config_sha256": run_manifest["config_sha256"],
            "code_bundle_sha256": run_manifest["code_bundle_sha256"],
            "frozen_code_bundle_manifest_sha256": run_manifest[
                "frozen_code_bundle_manifest_sha256"
            ],
            "test_bundle_sha256": run_manifest["test_bundle_sha256"],
            "dependency_manifest_sha256": run_manifest["dependency_manifest_sha256"],
            "split_manifest_sha256": run_manifest["split_manifest_sha256"],
            "smoke_manifest_file_sha256": run_manifest["smoke_manifest_file_sha256"],
            "cohort_manifest_file_sha256": run_manifest[
                "cohort_manifest_file_sha256"
            ],
            "cohort_manifest_content_sha256": run_manifest[
                "cohort_manifest_content_sha256"
            ],
            "parquet_file_sha256": run_manifest["parquet_file_sha256"],
            "request_text_sha256": run_manifest["request_text_sha256"],
            "sandbox_preflight": preflight,
            "artifact_anchors": registered_anchors,
        },
        markdown_summary=(
            f"Registered `{config['title']}` using `{config['model']['model']}` at reasoning "
            f"`{config['model'].get('reasoning_level', 'low')}`. This is a one-request "
            f"engineering run on the frozen `{visibility.role}` development cohort. "
            f"Source-copy is the offline negative control; holdout access remains sealed."
        ),
    )
    ledger.append(
        experiment_id=experiment_id,
        run_id=run_id,
        event_type="started",
        payload={"status": "started"},
    )

    try:
        controller = V2Controller(
            provider=provider,
            sandbox=sandbox,
            store=store,
            pipeline_config=config["pipeline"],
            frozen_source_observation=frozen_source_observation,
        )
        final_manifest = controller.run(task)
        generation_anchors = _artifact_anchors(run_dir, store)
        generation_event = ledger.append(
            experiment_id=experiment_id,
            run_id=run_id,
            event_type="generation_finished",
            payload={
                "completion_status": final_manifest["completion_status"],
                "termination_reason": final_manifest["termination_reason"],
                "candidate_count": final_manifest["candidate_count"],
                "tokens": final_manifest["tokens"],
                "cost_usd": final_manifest["cost_usd"],
                "selected_candidate_id": final_manifest["selected_candidate_id"],
                "failed_or_unresolved_assertions": final_manifest["failed_or_unresolved_assertions"],
                "artifact_anchors": generation_anchors,
            },
            markdown_summary=(
                f"Generation ended as `{final_manifest['completion_status']}` after "
                f"`{final_manifest['candidate_count']}` candidate(s), costing approximately "
                f"`${final_manifest['cost_usd']:.6f}`. Termination: "
                f"`{final_manifest['termination_reason']}`."
            ),
        )
    except Exception as error:
        failure_anchors = _partial_failure_anchors(run_dir, store)
        ledger.append(
            experiment_id=experiment_id,
            run_id=run_id,
            event_type="failed",
            payload={
                "error_type": type(error).__name__,
                "error_message_sha256": sha256_text(str(error)),
                "provider_attempts": _provider_attempt_summary(run_dir),
                "artifact_anchors": failure_anchors,
            },
            markdown_summary=(
                f"Run failed closed with `{type(error).__name__}`; inspect the "
                "hash-anchored run artifacts for details."
            ),
        )
        raise

    if args.evaluate:
        if _artifact_anchors(run_dir, store) != generation_anchors:
            raise RuntimeError("Run artifacts changed between generation and evaluation")
        evaluation = _run_evaluator_subprocess(
            config,
            run_dir,
            generation_anchors,
            generation_event["event_sha256"],
        )
        if evaluation.returncode != 0:
            ledger.append(
                experiment_id=experiment_id,
                run_id=run_id,
                event_type="evaluation_failed",
                payload={
                    "return_code": evaluation.returncode,
                    "timed_out": evaluation.timed_out,
                    "stdout_sha256": evaluation.stdout_sha256,
                    "stderr_sha256": evaluation.stderr_sha256,
                    "stdout_bytes": evaluation.stdout_bytes,
                    "stderr_bytes": evaluation.stderr_bytes,
                },
                markdown_summary=f"Non-mutating evaluation failed with return code `{evaluation.returncode}`.",
            )
            raise RuntimeError(
                "Evaluation failed closed; details remain in the run-local hashed logs"
            )
        print(evaluation.stdout)
    print(json.dumps({"experiment_id": experiment_id, "run_id": run_id, "run_dir": str(run_dir)}, indent=2))


def command_evaluate_existing(args: argparse.Namespace) -> None:
    """Retry only the isolated evaluator for an already anchored generation run."""

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config_sha256 = sha256_bytes(config_bytes)
    config = _resolve_config_paths(json.loads(config_bytes.decode("utf-8")), config_path)
    experiment_id = config["experiment_id"]
    expected_parent = (
        Path(config["paths"]["runs_root"]) / experiment_id
    ).resolve(strict=True)
    supplied_run = Path(args.run_dir)
    if supplied_run.is_symlink():
        raise ValueError("Evaluation retry run directory symlink is forbidden")
    run_dir = supplied_run.resolve(strict=True)
    if not run_dir.is_dir() or run_dir.parent != expected_parent:
        raise ValueError("Evaluation retry run is outside its exact experiment directory")

    ledger = ExperimentLedger(DEFAULT_LEDGER, DEFAULT_MARKDOWN_LOG)
    valid, errors = ledger.verify()
    if not valid:
        raise RuntimeError(f"Experiment ledger chain is invalid: {errors}")
    run_manifest_path = run_dir / "run_manifest.json"
    final_manifest_path = run_dir / "final_manifest.json"
    if any(
        path.is_symlink() or not path.is_file()
        for path in (run_manifest_path, final_manifest_path)
    ):
        raise ValueError("Evaluation retry requires regular run and final manifests")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    expected_visibility_role = config.get("dataset_visibility_role", "smoke")
    if expected_visibility_role not in {"smoke", "development"}:
        raise PermissionError("Evaluation retry is sealed against holdout runs")
    if (
        run_manifest.get("experiment_id") != experiment_id
        or run_manifest.get("run_id") != run_dir.name
        or run_manifest.get("config_sha256") != config_sha256
        or run_manifest.get("dataset_visibility_role") != expected_visibility_role
        or run_manifest.get("task", {}).get("split") != "development"
    ):
        raise ValueError("Evaluation retry run provenance differs from the frozen config")

    generation_events: list[dict[str, Any]] = []
    completed_events: list[dict[str, Any]] = []
    failed_events: list[dict[str, Any]] = []
    for raw in ledger.jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        event = json.loads(raw)
        if event.get("experiment_id") != experiment_id or event.get("run_id") != run_dir.name:
            continue
        if event.get("event_type") == "generation_finished":
            generation_events.append(event)
        elif event.get("event_type") == "evaluation_finished":
            completed_events.append(event)
        elif event.get("event_type") == "evaluation_failed":
            failed_events.append(event)
    if len(generation_events) != 1:
        raise ValueError("Evaluation retry requires exactly one generation anchor")
    if completed_events or (run_dir / "results" / "evaluation.json").exists():
        raise FileExistsError("Evaluation already completed; refusing a duplicate")
    generation_event = generation_events[0]
    anchors = generation_event.get("payload", {}).get("artifact_anchors")
    if not isinstance(anchors, dict):
        raise ValueError("Generation event lacks artifact anchors")
    store = CandidateStore(run_dir)
    if _artifact_anchors(run_dir, store) != anchors:
        raise RuntimeError("Generation artifacts changed before evaluation retry")

    launcher_code_hashes = _code_hashes()
    file_limit_policy = _effective_evaluator_file_limit(config)
    retry_event = ledger.append(
        experiment_id=experiment_id,
        run_id=run_dir.name,
        event_type="evaluation_retry_started",
        payload={
            "reason": "bounded_evaluator_runtime_recovery_after_pre_metric_failure",
            "retry_number": len(failed_events),
            "generation_event_sha256": generation_event["event_sha256"],
            "prior_evaluation_failure_event_sha256": (
                failed_events[-1]["event_sha256"] if failed_events else None
            ),
            "launcher_code_bundle_sha256": sha256_json(launcher_code_hashes),
            "launcher_test_bundle_sha256": sha256_json(_test_hashes()),
            "provider_call_made": False,
            "generation_reexecuted": False,
            "numerical_thread_limit": 1,
            "file_limit_policy": file_limit_policy,
        },
        markdown_summary=(
            "Retrying only the isolated evaluator with bounded, recorded runtime limits. "
            "The provider and CAD generation are not re-executed."
        ),
    )
    evaluation = _run_evaluator_subprocess(
        config,
        run_dir,
        anchors,
        generation_event["event_sha256"],
    )
    if evaluation.returncode != 0:
        ledger.append(
            experiment_id=experiment_id,
            run_id=run_dir.name,
            event_type="evaluation_failed",
            payload={
                "retry_event_sha256": retry_event["event_sha256"],
                "return_code": evaluation.returncode,
                "timed_out": evaluation.timed_out,
                "stdout_sha256": evaluation.stdout_sha256,
                "stderr_sha256": evaluation.stderr_sha256,
                "stdout_bytes": evaluation.stdout_bytes,
                "stderr_bytes": evaluation.stderr_bytes,
            },
            markdown_summary=(
                f"The isolated evaluation retry failed with return code "
                f"`{evaluation.returncode}`."
            ),
        )
        raise RuntimeError("Evaluation retry failed closed; inspect run-local hashed logs")
    print(evaluation.stdout)


def command_preflight(args: argparse.Namespace) -> None:
    task = load_task(
        request_id=args.request_id,
        parquet_path=args.parquet,
        dataset_root=args.dataset_root,
        split_manifest_path=args.split_manifest,
    )
    sandbox = BubblewrapCadSandbox()
    report = _sandbox_preflight(sandbox, task.source_step)
    print(json.dumps(report, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Safety-gated VLM/CAD experiment harness")
    subparsers = parser.add_subparsers(dest="command", required=True)

    split_parser = subparsers.add_parser("prepare-split")
    split_parser.add_argument("--parquet", default="data/edit_192_external/parquets/val_edit_text.parquet")
    split_parser.add_argument("--dataset-root", default="data/edit_192_external")
    split_parser.add_argument("--mongita-path", default="data/edit_192_external/mongita_db")
    split_parser.add_argument("--db-name", default="v2_db")
    split_parser.add_argument("--output", default="solutions/experiments/splits/dev_holdout_v1.json")
    split_parser.add_argument("--smoke-output", default="solutions/experiments/splits/smoke6_v1.json")
    split_parser.add_argument("--salt", default="neuralcad-edit-2026-dev-holdout-v1")
    split_parser.set_defaults(func=command_prepare_split)

    preflight_parser = subparsers.add_parser("preflight")
    preflight_parser.add_argument("--request-id", required=True)
    preflight_parser.add_argument("--parquet", default="data/edit_192_external/parquets/val_edit_text.parquet")
    preflight_parser.add_argument("--dataset-root", default="data/edit_192_external")
    preflight_parser.add_argument("--split-manifest", default="solutions/experiments/splits/dev_holdout_v1.json")
    preflight_parser.set_defaults(func=command_preflight)

    capture_parser = subparsers.add_parser("capture-provider")
    capture_parser.add_argument("--config", required=True)
    capture_parser.add_argument("--env-file", default=".env")
    capture_parser.set_defaults(func=command_capture_provider)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--env-file", default=".env")
    run_parser.add_argument("--evaluate", action="store_true")
    run_parser.set_defaults(func=command_run)

    retry_parser = subparsers.add_parser("evaluate-existing")
    retry_parser.add_argument("--config", required=True)
    retry_parser.add_argument("--run-dir", required=True)
    retry_parser.set_defaults(func=command_evaluate_existing)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
