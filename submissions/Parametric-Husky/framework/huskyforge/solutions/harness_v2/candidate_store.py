from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any

from .hashing import file_manifest, sha256_file


def atomic_json_write(path: str | Path, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, destination)


class CandidateStore:
    """Immutable candidate artifacts with atomic staging-to-sealed promotion."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.staging_dir = self.run_dir / ".staging"
        self.candidates_dir = self.run_dir / "candidates"
        self.observations_dir = self.run_dir / "observations"
        self.results_dir = self.run_dir / "results"
        for path in (self.staging_dir, self.candidates_dir, self.observations_dir, self.results_dir):
            path.mkdir(parents=True, exist_ok=True)

    def write_run_manifest(self, manifest: dict[str, Any]) -> Path:
        path = self.run_dir / "run_manifest.json"
        if path.exists():
            raise FileExistsError(f"Run manifest already exists: {path}")
        atomic_json_write(path, manifest)
        return path

    def create_stage(self, candidate_id: str) -> Path:
        if "/" in candidate_id or ".." in candidate_id:
            raise ValueError("candidate_id must be a simple relative label")
        target = self.staging_dir / candidate_id
        sealed = self.candidates_dir / candidate_id
        if target.exists() or sealed.exists():
            raise FileExistsError(f"Candidate already exists: {candidate_id}")
        target.mkdir(mode=0o700)
        return target

    def discard_stage(self, stage: str | Path) -> None:
        path = Path(stage).resolve()
        if path.parent != self.staging_dir:
            raise ValueError("Refusing to discard a directory outside candidate staging")
        shutil.rmtree(path)

    def seal(self, stage: str | Path, manifest: dict[str, Any]) -> Path:
        stage_path = Path(stage).resolve()
        if stage_path.parent != self.staging_dir:
            raise ValueError("Stage is outside the candidate store")
        candidate_id = stage_path.name
        destination = self.candidates_dir / candidate_id
        if destination.exists():
            raise FileExistsError(f"Sealed candidate already exists: {candidate_id}")

        artifact_hashes = file_manifest(stage_path, exclude={"candidate_manifest.json"})
        complete_manifest = {**manifest, "artifact_hashes": artifact_hashes}
        atomic_json_write(stage_path / "candidate_manifest.json", complete_manifest)
        os.replace(stage_path, destination)
        self._make_read_only(destination)
        return destination

    def verify(self, candidate_dir: str | Path) -> tuple[bool, list[str]]:
        root = Path(candidate_dir)
        errors: list[str] = []
        try:
            resolved_root = root.resolve(strict=True)
            resolved_candidates = self.candidates_dir.resolve(strict=True)
        except OSError as error:
            return False, [f"Candidate path is unavailable: {error}"]
        if root.is_symlink():
            errors.append("Candidate root symlink is forbidden")
        if resolved_root.parent != resolved_candidates:
            errors.append("Candidate is not a direct child of this candidate store")
        manifest_path = root / "candidate_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as error:
            return False, [f"Manifest unreadable: {error}"]
        expected = manifest.get("artifact_hashes", {})
        if not isinstance(expected, dict) or not expected:
            errors.append("artifact_hashes must be a non-empty object")
            expected = {}
        if manifest.get("candidate_id") != resolved_root.name:
            errors.append("Manifest candidate_id does not match candidate directory")

        safe_expected: dict[str, str] = {}
        for relative, digest in expected.items():
            if not isinstance(relative, str) or not relative:
                errors.append("Artifact path must be a non-empty string")
                continue
            posix = PurePosixPath(relative)
            if (
                posix.is_absolute()
                or relative != posix.as_posix()
                or "\\" in relative
                or any(part in {"", ".", ".."} for part in posix.parts)
                or relative == "candidate_manifest.json"
            ):
                errors.append(f"Unsafe artifact path: {relative}")
                continue
            if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                errors.append(f"Invalid SHA-256 digest: {relative}")
                continue
            resolved_artifact = (resolved_root / relative).resolve(strict=False)
            if resolved_artifact == resolved_root or resolved_root not in resolved_artifact.parents:
                errors.append(f"Artifact escapes candidate root: {relative}")
                continue
            safe_expected[relative] = digest

        required = {
            "generated.py",
            "provider_response.json",
            "execution.json",
            "validation.json",
        }
        recoverable_states = {"accepted_complete", "best_effort_failed"}
        if manifest.get("terminal_candidate_state") in recoverable_states:
            required.update(
                {
                    "candidate.step",
                    "candidate.stl",
                    "postprocess_execution.json",
                    "postprocess_summary.json",
                }
            )
        for relative in sorted(required - set(safe_expected)):
            errors.append(f"Required candidate artifact is unregistered: {relative}")

        observed_files: set[str] = set()
        for path in root.rglob("*"):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                errors.append(f"Symlink artifact is forbidden: {relative}")
            elif path.is_file() and relative != "candidate_manifest.json":
                observed_files.add(relative)
        unexpected = sorted(observed_files - set(safe_expected))
        for relative in unexpected:
            errors.append(f"Unexpected artifact: {relative}")
        missing_from_manifest = sorted(set(safe_expected) - observed_files)
        for relative in missing_from_manifest:
            errors.append(f"Missing artifact: {relative}")
        for relative, digest in safe_expected.items():
            path = root / relative
            if path.is_file() and not path.is_symlink() and sha256_file(path) != digest:
                errors.append(f"Hash mismatch: {relative}")

        if manifest.get("terminal_candidate_state") in recoverable_states and not errors:
            try:
                validation = json.loads((root / "validation.json").read_text(encoding="utf-8"))
                postprocess = json.loads(
                    (root / "postprocess_execution.json").read_text(encoding="utf-8")
                )
                if manifest.get("validation") != validation:
                    errors.append("Candidate manifest validation differs from validation.json")
                required_gates = {
                    "execution_success",
                    "source_immutable",
                    "source_hash_matches_task",
                    "fresh_step_exists",
                    "fresh_step_nonempty",
                    "fresh_step_mtime",
                    "step_reopens",
                    "nonempty_brep",
                    "brep_valid",
                    "finite_geometry",
                    "derived_artifacts_present",
                }
                gates = validation.get("generic_gates", {})
                if (
                    validation.get("equivalence") != "changed"
                    or not isinstance(gates, dict)
                    or any(gates.get(key) is not True for key in required_gates)
                ):
                    errors.append("Recoverable candidate lacks changed/all-generic-pass evidence")
                if manifest.get("postprocess_execution") != postprocess:
                    errors.append("Candidate manifest postprocess evidence differs from artifact")
                report = postprocess.get("sandbox_report", {})
                if (
                    postprocess.get("return_code") != 0
                    or postprocess.get("timed_out") is not False
                    or report.get("inputs_immutable") is not True
                    or report.get("untrusted_candidate_parsed_out_of_process") is not True
                ):
                    errors.append("Recoverable candidate lacks successful isolated postprocess evidence")
                blocking = validation.get("blocking_assertions", [])
                statuses = [item.get("status") for item in blocking if isinstance(item, dict)]
                state = manifest.get("terminal_candidate_state")
                if state == "accepted_complete" and (
                    not statuses or any(status != "pass" for status in statuses)
                ):
                    errors.append("Accepted candidate does not pass every blocking assertion")
                if state == "best_effort_failed" and (
                    not statuses or all(status == "pass" for status in statuses)
                ):
                    errors.append("Best-effort candidate lacks an unresolved/failed assertion")
            except Exception as error:
                errors.append(f"Recoverable candidate evidence is malformed: {type(error).__name__}")
        return not errors, errors

    @staticmethod
    def _make_read_only(root: Path) -> None:
        for path in sorted(root.rglob("*"), reverse=True):
            if path.is_file():
                path.chmod(0o444)
            elif path.is_dir():
                path.chmod(0o555)
        root.chmod(0o555)
