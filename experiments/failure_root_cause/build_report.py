#!/usr/bin/env python3
"""Build the Milestone 16 visual root-cause report."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
    orbit_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT / "experiments/failure_root_cause/artifacts/"
    "milestone16_failure_root_cause_v1"
)
REPORT = REPO_ROOT / "reports/edit-failure-root-cause-v1"
ASSETS = REPORT / "assets"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else REPO_ROOT / path


def _render_views(
    step_path: Path,
    instruction: str,
    request_id: str,
    name: str,
) -> dict[str, Path]:
    output = ARTIFACT / "report_renders" / name
    expected = {
        camera.name: output / f"{camera.sequence_index:02d}_{camera.name}.png"
        for camera in canonical_camera_set()
    }
    if all(path.is_file() for path in expected.values()):
        return expected
    packet = build_grounded_view_packet(
        EditTask(
            request_id=f"{request_id}-{name}",
            instruction=instruction,
            step_path=step_path,
        ),
        canonical_camera_set(),
        output,
        marker_mode="none",
        width=1000,
        height=1000,
    )
    return {view.camera.spec.name: Path(view.plain_path) for view in packet.views}


def _copy(source: Path, name: str) -> str:
    destination = ASSETS / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return str(destination.relative_to(REPORT))


def _render_front_target() -> Path:
    evidence = _load(REPO_ROOT / "reports/semantic-contract-hand-v1/evidence.json")
    front_case = evidence["cases"][0]
    selected_handle = front_case["applied_parameters"]["selected_finish_handle"]
    output = ARTIFACT / "report_renders/front-target-highlight"
    expected = output / "00_orbit_000_handles.png"
    if expected.is_file():
        return expected
    packet = build_grounded_view_packet(
        EditTask(
            request_id=f"{front_case['request_id']}-target-highlight",
            instruction=front_case["instruction"],
            step_path=_resolve(front_case["source_step"]),
        ),
        orbit_camera_set(),
        output,
        marker_mode="handles",
        candidate_handles=[selected_handle],
        candidate_colors_rgb=[(0.94, 0.16, 0.12)],
        width=1200,
        height=900,
    )
    selected = next(
        Path(view.grounded_path)
        for view in packet.views
        if view.camera.spec.name == "orbit_000" and view.grounded_path is not None
    )
    return selected


def main() -> None:
    if (REPORT / "index.html").exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT / 'index.html'}")
    summary_path = ARTIFACT / "summary.json"
    posthoc_path = ARTIFACT / "posthoc.json"
    summary = _load(summary_path)
    posthoc = _load(posthoc_path)
    variants = {item["label"]: item for item in summary["variants"]}
    source = _resolve(summary["source_step"])
    wrong = _resolve(variants["wrong-target-tg09"]["candidate_step"])
    corrected = _resolve(variants["rear-target-framed-placement"]["candidate_step"])
    reference = _resolve(posthoc["reference_step"])
    renders = {
        "source": _render_views(
            source,
            summary["instruction"],
            summary["request_id"],
            "source",
        ),
        "wrong": _render_views(
            wrong,
            summary["instruction"],
            summary["request_id"],
            "wrong-target",
        ),
        "corrected": _render_views(
            corrected,
            summary["instruction"],
            summary["request_id"],
            "corrected-contract",
        ),
        "reference": _render_views(
            reference,
            summary["instruction"],
            summary["request_id"],
            "human-reference-posthoc",
        ),
    }
    asset_paths = {
        "coffee_source_back": _copy(
            renders["source"]["back"], "coffee-source-back.png"
        ),
        "coffee_source_iso": _copy(
            renders["source"]["toprightiso"], "coffee-source-iso.png"
        ),
        "coffee_wrong_back": _copy(
            renders["wrong"]["back"], "coffee-tg09-wrong-back.png"
        ),
        "coffee_wrong_iso": _copy(
            renders["wrong"]["toprightiso"], "coffee-tg09-wrong-iso.png"
        ),
        "coffee_corrected_back": _copy(
            renders["corrected"]["back"], "coffee-corrected-back.png"
        ),
        "coffee_reference_back": _copy(
            renders["reference"]["back"], "coffee-reference-back.png"
        ),
        "old_front_comparison": _copy(
            REPO_ROOT / "reports/semantic-contract-hand-v1/assets/"
            "front-center-finish-close-comparison.png",
            "front-old-nondiagnostic-comparison.png",
        ),
        "front_focus_a": _copy(
            REPO_ROOT / "reports/active-perception-round2-focus-confirmation-v1/assets/"
            "fillet-to-chamfer-r2-model-input-01.png",
            "front-target-hypotheses-a.png",
        ),
        "front_focus_b": _copy(
            REPO_ROOT / "reports/active-perception-round2-focus-confirmation-v1/assets/"
            "fillet-to-chamfer-r2-model-input-02.png",
            "front-target-hypotheses-b.png",
        ),
        "front_target_highlight": _copy(
            _render_front_target(),
            "front-selected-fillet-oblique.png",
        ),
    }
    wrong_parameters = variants["wrong-target-tg09"]["applied_parameters"]
    corrected_parameters = variants["rear-target-framed-placement"][
        "applied_parameters"
    ]
    placement = summary["placement_derivation"]
    request = html.escape(summary["instruction"])
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 16 · Why the edits failed</title>
<style>
:root{{--ink:#162033;--muted:#5d6878;--line:#c5d0de;--paper:#f3f6fa;--panel:#fff;--blue:#2459d3;--teal:#087b71;--amber:#a75a00;--red:#ad2831}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}}header{{background:#111a2d;color:#fff;padding:56px max(4vw,24px)}}header>div,main{{max-width:1500px;margin:auto}}h1{{font-size:clamp(40px,5vw,68px);line-height:1.05;margin:.15em 0}}h2{{font-size:34px;margin:.1em 0 .5em}}h3{{font-size:23px;margin:.2em 0}}.dek{{font-size:21px;max-width:1050px;color:#d2dcee}}main{{padding:32px max(2.5vw,18px) 80px}}section{{background:var(--panel);border:1px solid var(--line);border-radius:15px;padding:30px;margin:0 0 28px;box-shadow:0 7px 25px #15233d0d}}.eyebrow{{font-size:13px;font-weight:800;letter-spacing:.12em;color:#536785}}.request{{border-left:7px solid var(--blue);background:#edf3ff;padding:16px 22px;margin:18px 0 24px}}.request b{{display:block;color:var(--blue);font-size:13px;letter-spacing:.1em;text-transform:uppercase}}.request p{{font-size:20px;margin:.3em 0}}.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#eef2f7}}figure img{{display:block;width:100%;height:auto}}figcaption{{padding:13px 16px;background:#fff;color:var(--muted)}}figcaption strong{{display:block;color:var(--ink);font-size:18px}}.finding{{border-left:6px solid #687990;background:#f3f6fa;padding:16px 20px;margin:18px 0}}.finding.bad{{border-color:var(--red);background:#fff0f1}}.finding.warn{{border-color:var(--amber);background:#fff7e9}}.finding.good{{border-color:var(--teal);background:#edf9f7}}.pipeline{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}}.pipeline>div{{border:1px solid #b8c7dd;border-radius:11px;padding:17px;background:#f8fbff}}.pipeline b{{display:block;font-size:18px;margin-bottom:6px}}.pipeline .fail{{border-color:#db8c91;background:#fff0f1}}.pipeline .pass{{border-color:#70b4a9;background:#edf9f7}}table{{width:100%;border-collapse:collapse}}td,th{{border-bottom:1px solid var(--line);padding:12px;text-align:left;vertical-align:top}}code{{background:#e8edf5;border-radius:4px;padding:2px 6px}}.schematic{{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#f8fbff;margin:18px 0}}.priority{{font-size:19px}}.priority li{{margin:.75em 0}}footer{{color:var(--muted);padding:20px 5px}}@media(max-width:900px){{.grid2,.pipeline{{grid-template-columns:1fr}}section{{padding:21px}}}}
</style></head><body>
<header><div><div class="eyebrow" style="color:#8fb7ff">MILESTONE 16 · CAUSAL FAILURE DIAGNOSIS</div><h1>The hand worked. The target contract did not.</h1><p class="dek">Coffee failed before the kernel: an occluded front/underside face was labelled as “back,” then the profile lacked a view-relative orientation and lower placement. The fillet case is different—the geometry is supported, but the report used the opposite, face-on camera and made the edit effectively invisible.</p></div></header>
<main>
<section><div class="eyebrow">CORRECTION TO MILESTONE 15</div><h2>Coffee was not primarily a cut-depth failure</h2><div class="finding bad"><b>Retired conclusion.</b> The previous report prioritized cut extent and owner scope. Those remain residual issues, but they were not why no rear opening appeared. TG09 was the wrong physical face.</div><div class="pipeline"><div><b>Marker projection</b>3D face center → 2D pixel</div><div class="fail"><b>Missing visibility test</b>No ray/depth/occlusion check</div><div class="fail"><b>Wrong semantic claim</b>Front-side TG09 appeared labelled on a rear image</div><div class="pass"><b>Kernel obeyed</b>It cut exactly the selected wrong face</div></div></section>

<section><div class="eyebrow">CASE 1 · COFFEE MACHINE</div><h2>One request, three distinct contracts</h2><div class="request"><b>Full request</b><p>{request}</p></div>
<div class="grid2"><figure><img src="{asset_paths["coffee_source_back"]}" alt="Coffee source rear view"><figcaption><strong>Source · actual rear view</strong>The exterior rear shell is intact.</figcaption></figure><figure><img src="{asset_paths["coffee_wrong_back"]}" alt="Wrong TG09 candidate rear view"><figcaption><strong>Milestone 15 · TG09</strong>No rear opening because TG09 faces +Z and belongs to the front/underside region.</figcaption></figure></div>
<div class="finding bad"><b>Where the material actually changed.</b> The TG09 cut removed {abs(float(wrong_parameters["operation_volume_delta_mm3"])):,.0f} mm³ from the front underside. The rear camera cannot see it.</div>
<div class="grid2"><figure><img src="{asset_paths["coffee_source_iso"]}" alt="Coffee source isometric view"><figcaption><strong>Source · underside</strong>The lower brewing-head enclosure is intact.</figcaption></figure><figure><img src="{asset_paths["coffee_wrong_iso"]}" alt="Isometric view revealing wrong Coffee cut"><figcaption><strong>Wrong candidate · same camera</strong>The new rectangular boundary is on the lower brewing-head enclosure, not on the rear shell.</figcaption></figure></div>
<div class="grid2" style="margin-top:18px"><figure><img src="{asset_paths["coffee_corrected_back"]}" alt="Corrected Coffee contract rear view"><figcaption><strong>Causal correction · no new kernel</strong>TG01 rear shell, width along back-camera horizontal, and a source-derived lower anchor.</figcaption></figure><figure><img src="{asset_paths["coffee_reference_back"]}" alt="Human Coffee reference rear view"><figcaption><strong>Human reference · post-hoc</strong>The visible opening placement and orientation are now closely reproduced.</figcaption></figure></div>
<table><tr><th>Contract field</th><th>Milestone 15</th><th>Causal correction</th></tr><tr><td>Host face</td><td>TG09; normal +Z</td><td>TG01 rear exterior; normal −Z</td></tr><tr><td>Profile orientation</td><td>Kernel-default tangent axis</td><td>Back-camera horizontal/vertical: global X/Y</td></tr><tr><td>Placement</td><td>UV center 0.5/0.5</td><td>Lower center y={placement["realized_center_y_mm"]:.2f} mm; bottom margin ≈ side margin {placement["side_margin_mm"]:.2f} mm</td></tr><tr><td>Removed volume</td><td>{abs(float(wrong_parameters["operation_volume_delta_mm3"])):,.0f} mm³</td><td>{abs(float(corrected_parameters["operation_volume_delta_mm3"])):,.0f} mm³ ({posthoc["corrected_fraction_of_reference_removal"]:.1%} of human)</td></tr></table>
<div class="finding good"><b>Causal result.</b> Holding the existing typed hand fixed while correcting target, orientation, and anchor creates the requested rear rectangle. This separates eye/contract failure from kernel capability.</div><div class="finding warn"><b>Residual hand question.</b> The human edit removes {posthoc["reference_removed_volume_mm3"]:,.0f} mm³ versus {posthoc["corrected_removed_volume_mm3"]:,.0f} mm³ here. The remaining {posthoc["remaining_removed_volume_gap_mm3"]:,.0f} mm³ may be through-all/owner scope; it is secondary because the visible opening now exists.</div></section>

<section><div class="eyebrow">CASE 2 · FRONT-CENTER FILLET → CHAMFER</div><h2>The edit is a full circular transition, viewed from the wrong side</h2><div class="request"><b>Full request</b><p>Hi , Please remove the fillet at the front center and add a 1 millimeter chamfer instead</p></div>
<figure><img src="{asset_paths["old_front_comparison"]}" alt="Old non-diagnostic face-on comparison"><figcaption><strong>Why the old report was unreadable</strong>It used the +Y face-on camera. TG03 lies at y≈−4.50 mm on the opposite side, and a 1 mm cross-section change barely alters the circular silhouette.</figcaption></figure>
<div class="grid2" style="margin-top:18px"><figure><img src="{asset_paths["front_focus_a"]}" alt="Front center candidate markers first view"><figcaption><strong>Candidate markers · view 1</strong>C03/TG03 represents the entire concentric toroidal face; its marker is only a surface witness, not a tiny local corner.</figcaption></figure><figure><img src="{asset_paths["front_focus_b"]}" alt="Front center candidate markers second view"><figcaption><strong>Candidate markers · oblique view</strong>The orange/blue/green witnesses distinguish overlapping concentric finish surfaces, but do not explain their cross-sections.</figcaption></figure></div>
<figure style="margin-top:18px"><img src="{asset_paths["front_target_highlight"]}" alt="Selected front-center source fillet highlighted red from its physical side"><figcaption><strong>The selected source fillet · target-side oblique</strong>The red surface is the complete 360° toroidal transition around the central hub. The point marker is only one witness on that surface.</figcaption></figure>
<svg class="schematic" viewBox="0 0 1200 430" role="img" aria-label="Cross-section explanation of fillet replacement"><defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#2459d3"/></marker></defs><text x="35" y="48" font-size="27" font-weight="700" fill="#162033">Source cross-section · rounded transition</text><path d="M65 320 H300 Q390 320 390 230 V105" fill="none" stroke="#162033" stroke-width="18"/><path d="M300 320 Q390 320 390 230" fill="none" stroke="#e5484d" stroke-width="13"/><text x="110" y="375" font-size="22" fill="#ad2831">TG03 torus continues 360° around the hub</text><line x1="500" y1="215" x2="680" y2="215" stroke="#2459d3" stroke-width="7" marker-end="url(#arrow)"/><text x="510" y="185" font-size="22" fill="#2459d3">replace finish</text><text x="720" y="48" font-size="27" font-weight="700" fill="#162033">Candidate · straight 1 mm bevel</text><path d="M745 320 H975 L1065 230 V105" fill="none" stroke="#162033" stroke-width="18"/><path d="M975 320 L1065 230" fill="none" stroke="#087b71" stroke-width="13"/><text x="810" y="375" font-size="22" fill="#087b71">Chamfer is visible in section/oblique view</text></svg>
<div class="finding good"><b>What is actually supported.</b> TG03 is a torus between one plane and one cone. The hand healed it, found the full circular successor edge, and produced a verified 1.0 mm replacement surface. Candidate and human reference have identical solid/face/edge counts and differ by only 0.0787 mm³.</div><div class="finding warn"><b>Evidence limit.</b> The target-side overlay now makes the removed source fillet auditable, and the cross-section explains the operation. A highlighted successor chamfer or true section render is still needed to make the 1 mm result directly visible rather than relying on topology and volume.</div></section>

<section><div class="eyebrow">NEXT ITERATION · PRIORITY ORDER</div><h2>Validate semantic success, not merely kernel activity</h2><ol class="priority"><li><b>Occlusion-aware target evidence.</b> A marker may be shown only when its face is visible from that camera; otherwise label it hidden or omit it.</li><li><b>Host + local region + frame contract.</b> A face ID is insufficient for profile edits. Bind horizontal/vertical axes and placement constraints such as lower, centered, or equal margins.</li><li><b>Request-camera postcondition.</b> “Add an opening on the back” must prove a new closed boundary/open region in the back-facing exterior, not only negative volume.</li><li><b>Then resolve extent and owner scope.</b> Compare blind, through-host, and through-all only after target and placement pass.</li><li><b>Operation-specific report cameras.</b> Fillet/chamfer reports must use target-side oblique or section views; face-on silhouette views are rejected as non-diagnostic.</li></ol></section>
<footer>Both Coffee candidates were generated without opening the human edit. The human reference was loaded only after their hashes were frozen. This is a post-diagnosis causal experiment, not a blind benchmark score.</footer>
</main></body></html>"""
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence = {
        "title": "Milestone 16 · Why the edits failed",
        "summary_sha256": file_sha256(summary_path),
        "posthoc_sha256": file_sha256(posthoc_path),
        "source_only_candidates_frozen_before_reference": summary[
            "candidate_freeze_precedes_reference_access"
        ],
        "marker_projection_visibility_gate_present": summary[
            "marker_projection_visibility_gate_present"
        ],
        "variants": summary["variants"],
        "posthoc": posthoc,
        "asset_sha256": {
            str(path.relative_to(REPORT)): file_sha256(path)
            for path in sorted(ASSETS.glob("*"))
            if path.is_file()
        },
    }
    (REPORT / "evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(REPORT / "index.html")


if __name__ == "__main__":
    main()
