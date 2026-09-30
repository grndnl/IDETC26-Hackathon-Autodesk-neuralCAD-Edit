"""Verification contract for exact source observations used by a paid capture."""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .candidate_store import atomic_json_write
from .hashing import file_manifest, sha256_file, sha256_json, sha256_text
from .providers.captured import request_fingerprint
from .providers.openai import encode_image_file


_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class FrozenSourceObservation:
    """A fully verified, immutable set of source inputs for exact replay."""

    root: Path
    compact_observation: dict[str, Any]
    prompt: str
    prompt_sha256: str
    system_prompt_sha256: str
    request_fingerprint_sha256: str
    starter_views: tuple[str, ...]
    artifact_hashes: dict[str, str]
    manifest_sha256: str
    bundle_sha256: str
    capture_code_bundle_sha256: str
    capture_code_hashes: dict[str, str]


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def verify_capture_observation_bundle(
    bundle_dir: str | Path,
    *,
    capture: dict[str, Any],
    capture_sha256: str,
    config_sha256: str,
    source_sha256: str,
    request_text_sha256: str,
    model_config: dict[str, Any],
    expected_system_prompt: str,
    expected_starter_views: tuple[str, ...],
) -> FrozenSourceObservation:
    """Fail closed unless a bundle reconstructs the exact paid provider request."""

    root_path = Path(bundle_dir)
    if root_path.is_symlink():
        raise ValueError("Capture observation root symlink is forbidden")
    try:
        root = root_path.resolve(strict=True)
    except OSError as error:
        raise ValueError(f"Capture observation bundle is unavailable: {error}") from error
    if not root.is_dir():
        raise ValueError("Capture observation bundle must be a directory")
    if root.stat().st_mode & 0o222:
        raise ValueError("Capture observation bundle must be read-only")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Capture observation bundle contains a symlink")
        if path.is_dir():
            raise ValueError("Capture observation artifacts must be flat regular files")
        if path.stat().st_mode & 0o222:
            raise ValueError("Capture observation artifacts must be read-only")

    manifest_path = root / "observation_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Capture observation manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as error:
        raise ValueError("Capture observation manifest is unreadable") from error
    if not isinstance(manifest, dict):
        raise ValueError("Capture observation manifest must be an object")

    expected = manifest.get("artifact_hashes")
    if not isinstance(expected, dict) or not expected:
        raise ValueError("Capture observation artifact_hashes must be nonempty")
    safe_expected: dict[str, str] = {}
    for relative, digest in expected.items():
        if not isinstance(relative, str) or not relative:
            raise ValueError("Capture observation artifact path is malformed")
        posix = PurePosixPath(relative)
        if (
            posix.is_absolute()
            or len(posix.parts) != 1
            or relative != posix.as_posix()
            or relative == "observation_manifest.json"
        ):
            raise ValueError(f"Unsafe capture observation artifact path: {relative}")
        safe_expected[relative] = _require_sha256(
            digest, f"Capture observation digest for {relative}"
        )
    observed = file_manifest(root, exclude={"observation_manifest.json"})
    if observed != safe_expected:
        raise ValueError("Capture observation artifact inventory or hash differs")

    views = tuple(manifest.get("starter_views", ()))
    if views != expected_starter_views or not views or len(set(views)) != len(views):
        raise ValueError("Capture observation starter-view contract differs")
    required = {
        "brep_report.json",
        "compact_observation.json",
        "controller_source_roundtrip.step",
        "prompt.txt",
        "system_prompt.txt",
        *(f"source_{view}.png" for view in views),
    }
    if set(safe_expected) != required:
        raise ValueError("Capture observation artifact allowlist differs")

    capture_digest = _require_sha256(capture_sha256, "Capture SHA-256")
    config_digest = _require_sha256(config_sha256, "Config SHA-256")
    source_digest = _require_sha256(source_sha256, "Source SHA-256")
    request_digest = _require_sha256(request_text_sha256, "Request-text SHA-256")
    for key, expected_value in (
        ("capture_sha256", capture_digest),
        ("config_sha256", config_digest),
        ("source_sha256", source_digest),
        ("request_text_sha256", request_digest),
        ("system_prompt_sha256", capture.get("system_prompt_sha256")),
        ("prompt_sha256", capture.get("prompt_sha256")),
        ("request_fingerprint_sha256", capture.get("request_fingerprint_sha256")),
        ("capture_code_bundle_sha256", capture.get("code_bundle_sha256")),
    ):
        if manifest.get(key) != expected_value:
            raise ValueError(f"Capture observation {key} differs from paid capture")
    if capture.get("config_sha256") != config_digest:
        raise ValueError("Paid capture config differs from replay config")
    if capture.get("source_sha256") != source_digest:
        raise ValueError("Paid capture source differs from replay source")
    if capture.get("request_text_sha256") != request_digest:
        raise ValueError("Paid capture request text differs from replay task")
    if capture.get("model") != model_config:
        raise ValueError("Paid capture model configuration differs from replay")

    capture_code_hashes = manifest.get("capture_code_hashes")
    if not isinstance(capture_code_hashes, dict) or not capture_code_hashes:
        raise ValueError("Capture-era code hash inventory is missing")
    for relative, digest in capture_code_hashes.items():
        posix = PurePosixPath(relative) if isinstance(relative, str) else None
        if (
            not isinstance(relative, str)
            or not relative
            or posix is None
            or posix.is_absolute()
            or relative != posix.as_posix()
            or "\\" in relative
            or any(part in {"", ".", ".."} for part in posix.parts)
        ):
            raise ValueError("Capture-era code hash path is malformed")
        _require_sha256(digest, f"Capture-era code digest for {relative}")
    capture_code_bundle_sha256 = _require_sha256(
        manifest.get("capture_code_bundle_sha256"), "Capture code bundle SHA-256"
    )
    if sha256_json(capture_code_hashes) != capture_code_bundle_sha256:
        raise ValueError("Capture-era code inventory does not match its bundle digest")

    bounded_sizes = {
        "system_prompt.txt": 64 * 1024,
        "prompt.txt": 2 * 1024 * 1024,
        "compact_observation.json": 5 * 1024 * 1024,
        "brep_report.json": 20 * 1024 * 1024,
        **{f"source_{view}.png": 20 * 1024 * 1024 for view in views},
    }
    for relative, maximum in bounded_sizes.items():
        size = (root / relative).stat().st_size
        if not (0 < size <= maximum):
            raise ValueError(f"Capture observation artifact is empty or oversized: {relative}")
    system_prompt = (root / "system_prompt.txt").read_text(encoding="utf-8")
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if system_prompt != expected_system_prompt:
        raise ValueError("Frozen system prompt differs from the controller contract")
    if sha256_text(system_prompt) != manifest["system_prompt_sha256"]:
        raise ValueError("Frozen system prompt hash differs")
    if sha256_text(prompt) != manifest["prompt_sha256"]:
        raise ValueError("Frozen request prompt hash differs")
    try:
        compact_observation = json.loads(
            (root / "compact_observation.json").read_text(encoding="utf-8")
        )
        brep_report = json.loads((root / "brep_report.json").read_text(encoding="utf-8"))
    except Exception as error:
        raise ValueError("Capture observation JSON artifact is unreadable") from error
    if not isinstance(compact_observation, dict) or not isinstance(brep_report, dict):
        raise ValueError("Capture observation JSON artifacts must be objects")
    if brep_report.get("source_sha256") != source_digest:
        raise ValueError("Capture B-rep report source hash differs")
    roundtrip = root / "controller_source_roundtrip.step"
    if not (0 < roundtrip.stat().st_size <= 128 * 1024 * 1024):
        raise ValueError("Capture source round-trip STEP is empty or oversized")

    source_view_hashes = manifest.get("source_view_hashes")
    if not isinstance(source_view_hashes, dict) or set(source_view_hashes) != set(views):
        raise ValueError("Capture source-view hash inventory differs")
    content: list[dict[str, Any]] = [
        {"type": "input_text", "text": prompt},
        {"type": "input_text", "text": "Labeled source views follow."},
    ]
    image_detail = model_config.get("image_detail", "high")
    for view in views:
        view_path = root / f"source_{view}.png"
        if source_view_hashes[view] != sha256_file(view_path):
            raise ValueError(f"Capture source-view hash differs: {view}")
        content.append(encode_image_file(view_path, detail=image_detail))
    observed_fingerprint = request_fingerprint(system_prompt, content)
    if observed_fingerprint != manifest["request_fingerprint_sha256"]:
        raise ValueError("Capture observation does not reconstruct the paid request")

    return FrozenSourceObservation(
        root=root,
        compact_observation=compact_observation,
        prompt=prompt,
        prompt_sha256=manifest["prompt_sha256"],
        system_prompt_sha256=manifest["system_prompt_sha256"],
        request_fingerprint_sha256=manifest["request_fingerprint_sha256"],
        starter_views=views,
        artifact_hashes=safe_expected,
        manifest_sha256=sha256_file(manifest_path),
        bundle_sha256=sha256_json(file_manifest(root)),
        capture_code_bundle_sha256=capture_code_bundle_sha256,
        capture_code_hashes=dict(capture_code_hashes),
    )


def seal_capture_observation_bundle(
    destination: str | Path,
    *,
    source_observation_dir: str | Path,
    compact_observation: dict[str, Any],
    prompt: str,
    system_prompt: str,
    capture: dict[str, Any],
    capture_sha256: str,
    config_sha256: str,
    capture_code_hashes: dict[str, str],
    source_sha256: str,
    request_text_sha256: str,
    model_config: dict[str, Any],
    starter_views: tuple[str, ...],
) -> FrozenSourceObservation:
    """Persist the exact paid-request inputs before their temporary directory is lost."""

    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Capture observation destination already exists")
    source_root_path = Path(source_observation_dir)
    if source_root_path.is_symlink():
        raise ValueError("Trusted source observation directory is invalid")
    source_root = source_root_path.resolve(strict=True)
    if not source_root.is_dir():
        raise ValueError("Trusted source observation directory is invalid")
    staging = target.with_name(f".{target.name}.{uuid.uuid4().hex}.staging")
    staging.mkdir(mode=0o700)
    required_source_files = {
        "brep_report.json",
        "controller_source_roundtrip.step",
        *(f"source_{view}.png" for view in starter_views),
    }
    try:
        for relative in sorted(required_source_files):
            source = source_root / relative
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"Trusted capture observation artifact is missing: {relative}")
            shutil.copy2(source, staging / relative)
        atomic_json_write(staging / "compact_observation.json", compact_observation)
        (staging / "prompt.txt").write_text(prompt, encoding="utf-8")
        (staging / "system_prompt.txt").write_text(system_prompt, encoding="utf-8")
        artifacts = file_manifest(staging)
        manifest = {
            "schema_version": "provider-capture-observation-0.2",
            "capture_sha256": capture_sha256,
            "config_sha256": config_sha256,
            "capture_code_bundle_sha256": sha256_json(capture_code_hashes),
            "capture_code_hashes": capture_code_hashes,
            "source_sha256": source_sha256,
            "request_text_sha256": request_text_sha256,
            "system_prompt_sha256": sha256_text(system_prompt),
            "prompt_sha256": sha256_text(prompt),
            "request_fingerprint_sha256": capture["request_fingerprint_sha256"],
            "starter_views": list(starter_views),
            "source_view_hashes": {
                view: sha256_file(staging / f"source_{view}.png")
                for view in starter_views
            },
            "artifact_hashes": artifacts,
        }
        atomic_json_write(staging / "observation_manifest.json", manifest)
        for path in staging.iterdir():
            path.chmod(0o444)
        staging.chmod(0o555)
        os.replace(staging, target)
    except Exception:
        if staging.exists():
            staging.chmod(0o700)
            for path in staging.iterdir():
                if path.is_file():
                    path.chmod(0o600)
            shutil.rmtree(staging)
        raise
    return verify_capture_observation_bundle(
        target,
        capture=capture,
        capture_sha256=capture_sha256,
        config_sha256=config_sha256,
        source_sha256=source_sha256,
        request_text_sha256=request_text_sha256,
        model_config=model_config,
        expected_system_prompt=system_prompt,
        expected_starter_views=starter_views,
    )
