#!/usr/bin/env python3
"""Build the public HuskyForge CAD-output bundle from the frozen production run."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


TEAM_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
PUBLIC_USER_ID = "Parametric-Husky_HuskyForge"
DEFAULT_RUN = (
    REPO_ROOT
    / "data/model_outputs/edit_v2/cadquery_script/"
    / "v2_deep_repair_10att_e83/val_edit_text"
)
DEFAULT_RESULTS = REPO_ROOT / "data/edit_192_external/results/all_results.json"
INTERNAL_SCORE_ID = "v2_deep_repair_10att_e83"
METRIC_KEYS = ("chamfer_similarity_norm", "volume_f1", "diff_f1")
QUALITATIVE_REQUEST_IDS = (
    "SUJ2G2UMJQR7PMBX_1759209987.785593",
    "3YH2WFSRM22W7DKT_1769773335.525203",
    "B7A2N74ZJBF9MZHU_1770174133.012106",
    "F332D3FXML85WLR2_1769607142.566352",
    "ZK22J6VYRKQ2RTFD_1758874422.1403751",
)
ARTIFACTS = {
    "tmp.step": "model.step",
    "tmp.stl": "model.stl",
    "audit.json": "audit.json",
    "accepted_function.py": "accepted_function.py",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest_edit_per_request(run_dir: Path) -> dict[str, tuple[float, Path]]:
    latest: dict[str, tuple[float, Path]] = {}
    for settings_path in run_dir.glob("**/settings.json"):
        try:
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            request_id = str(settings["edit_request_id"])
            started = float(settings["start_time"])
        except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
            continue
        if request_id not in latest or started > latest[request_id][0]:
            latest[request_id] = (started, settings_path.parent)
    return latest


def load_metrics(results_path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(results_path.read_text(encoding="utf-8"))
    merged: dict[str, dict[str, Any]] = {}
    for tier_name, tier in raw.items():
        model = tier.get(INTERNAL_SCORE_ID, {})
        for metric in METRIC_KEYS:
            for request_id, value in model.get(metric, {}).items():
                row = merged.setdefault(
                    request_id,
                    {"difficulty": tier_name.removeprefix("edit_")},
                )
                row[metric] = float(value)
    return merged


def public_settings(settings: dict[str, Any], request_id: str) -> dict[str, Any]:
    started = float(settings.get("start_time", 0.0))
    clean = dict(settings)
    clean["userId"] = PUBLIC_USER_ID
    clean["edit_id"] = f"{PUBLIC_USER_ID}_{started:.6f}"
    clean["filename"] = f"outputs/HuskyForge-48/{request_id}/model.step"
    clean["framework"] = "HuskyForge"
    clean["team"] = "Parametric Husky"
    return clean


def sanitize_audit(audit: dict[str, Any]) -> dict[str, Any]:
    clean = dict(audit)
    source_step = clean.get("source_step")
    if isinstance(source_step, str):
        try:
            clean["source_step"] = str(Path(source_step).resolve().relative_to(REPO_ROOT))
        except (ValueError, OSError):
            clean["source_step"] = Path(source_step).name
    clean["framework"] = "HuskyForge"
    clean["team"] = "Parametric Husky"
    return clean


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=TEAM_ROOT / "outputs" / "HuskyForge-48",
    )
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()

    selected = latest_edit_per_request(args.run_dir)
    if len(selected) != 48:
        raise RuntimeError(f"Expected 48 requests, found {len(selected)}")
    metrics = load_metrics(args.results)
    if len(metrics) != 48:
        raise RuntimeError(f"Expected metrics for 48 requests, found {len(metrics)}")

    output_dir = args.output.resolve()
    if output_dir.exists():
        if not args.replace:
            raise FileExistsError(f"{output_dir} exists; pass --replace")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    qualitative_dir = TEAM_ROOT / "presentation" / "assets" / "test_examples"
    qualitative_dir.mkdir(parents=True, exist_ok=True)

    index: dict[str, Any] = {}
    total_cost = 0.0
    accepted = 0
    for request_id, (_, source_dir) in sorted(selected.items()):
        target = output_dir / request_id
        target.mkdir()
        settings = json.loads((source_dir / "settings.json").read_text(encoding="utf-8"))

        for source_name, target_name in ARTIFACTS.items():
            source_file = source_dir / source_name
            if source_file.is_file():
                shutil.copy2(source_file, target / target_name)

        audit_path = target / "audit.json"
        if audit_path.is_file():
            audit_path.write_text(
                json.dumps(
                    sanitize_audit(json.loads(audit_path.read_text(encoding="utf-8"))),
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )

        clean_settings = public_settings(settings, request_id)
        (target / "settings.json").write_text(
            json.dumps(clean_settings, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if request_id in QUALITATIVE_REQUEST_IDS:
            iso = source_dir / "tmp_toprightiso.png"
            if not iso.is_file():
                raise FileNotFoundError(f"Missing qualitative render for {request_id}")
            shutil.copy2(iso, qualitative_dir / f"{request_id}.png")

        status = str(settings.get("completion_status", ""))
        token_counts = settings.get("token_counts") or {}
        cost = float(token_counts.get("cost_estimate", 0.0))
        total_cost += cost
        accepted += int(status == "accepted_complete")
        files = {
            path.name: {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in sorted(target.iterdir())
            if path.is_file()
        }
        index[request_id] = {
            "completion_status": status,
            "edit_applied": bool(settings.get("edit_applied")),
            "applied_operation": settings.get("applied_operation"),
            "token_counts": token_counts,
            "metrics": metrics[request_id],
            "files": files,
        }

    aggregate = {
        metric: sum(row["metrics"][metric] for row in index.values()) / len(index)
        for metric in METRIC_KEYS
    }
    manifest = {
        "schema_version": "huskyforge-submission-1.0",
        "team": "Parametric Husky",
        "framework": "HuskyForge",
        "public_user_id": PUBLIC_USER_ID,
        "request_count": len(index),
        "accepted_complete": accepted,
        "explicit_source_fallbacks": len(index) - accepted,
        "provider_cost_usd": total_cost,
        "aggregate_metrics": aggregate,
        "qualitative_request_ids": list(QUALITATIVE_REQUEST_IDS),
        "requests": index,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        "# HuskyForge 48-request output bundle\n\n"
        "This directory contains the exact score-bearing STEP and STL outputs for "
        "Team Parametric Husky. `manifest.json` records per-request official metrics, "
        "completion state, provider usage, and SHA-256 hashes.\n\n"
        f"- Requests: {len(index)}\n"
        f"- Accepted complete: {accepted}\n"
        f"- Explicit source fallbacks: {len(index) - accepted}\n"
        f"- Chamfer similarity: {aggregate['chamfer_similarity_norm']:.6f}\n"
        f"- Volume F1: {aggregate['volume_f1']:.6f}\n"
        f"- Diff F1: {aggregate['diff_f1']:.6f}\n"
        f"- Recorded provider cost: ${total_cost:.4f}\n",
        encoding="utf-8",
    )
    print(
        f"Packaged {len(index)} requests: accepted={accepted}, "
        f"Diff F1={aggregate['diff_f1']:.6f}, cost=${total_cost:.4f}"
    )


if __name__ == "__main__":
    main()
