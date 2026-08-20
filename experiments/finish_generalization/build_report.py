#!/usr/bin/env python3
"""Build the visual Milestone 13 generalization report."""

from __future__ import annotations

import html
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_ROOT = Path(
    "experiments/finish_generalization/artifacts/milestone13_finish_generalization_v2"
)
SCORES_PATH = ARTIFACT_ROOT / "posthoc_scores/scores.json"
REPORT_INPUTS = ARTIFACT_ROOT / "report_inputs"
REPORT_DIR = Path("reports/finish-generalization-v1")


@dataclass(frozen=True)
class VisualCase:
    label: str
    title: str
    instruction: str
    source_images: dict[str, str]
    candidate_step: str | None
    candidate_label: str
    views: tuple[str, ...]
    focus_crop: tuple[float, float, float, float] | None = None
    focus_marker: tuple[float, float] | None = None


CASES = (
    VisualCase(
        label="heatbreak-chamfer",
        title="Heatbreak chamfer",
        instruction=(
            "Add chamfer to main/biggest cylindrical section of Heatbreak "
            "body/component. The chamfer should be same size as present on top "
            "of the part, but should be added to the lower edge of the cylinder. "
            "This should allow easier insertion of the part during assembly."
        ),
        source_images={
            "toprightiso": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v1/batch_b/runs/"
                "heatbreak-chamfer/target_audit_attempt_01/01_S1_01/"
                "00_toprightiso_targets.png"
            )
        },
        candidate_step=(
            "experiments/finish_generalization/artifacts/"
            "milestone13_finish_generalization_v1/batch_b/runs/"
            "heatbreak-chamfer/candidate.step"
        ),
        candidate_label="Accepted Batch B candidate",
        views=("toprightiso",),
        focus_crop=(0.36, 0.43, 0.72, 0.79),
        focus_marker=(0.53, 0.595),
    ),
    VisualCase(
        label="bracket-hole-chamfer",
        title="Bracket hole chamfer",
        instruction="Add 0.2 mm chamfer to the hole edges to improve fitting.",
        source_images={
            "toprightiso": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v1/batch_b/runs/"
                "bracket-hole-chamfer/target_audit_attempt_02/01_S01_01/"
                "00_toprightiso_targets.png"
            )
        },
        candidate_step=(
            "experiments/finish_generalization/artifacts/"
            "milestone13_finish_generalization_v1/batch_b/runs/"
            "bracket-hole-chamfer/candidate.step"
        ),
        candidate_label="Accepted, but over-broad",
        views=("toprightiso",),
    ),
    VisualCase(
        label="coffee-opening",
        title="Coffee-machine opening",
        instruction=(
            "Add rectangular openining to the lower back of the coffee machine, "
            "which might serve as draft location for plug and main ON/OFF switch. "
            "Opening should be 20cm x 10cm and 3cm deep rectangle with roundend "
            "corners (radius 1cm). Position should be more or less equally "
            "distanced from bottom and sides of the device."
        ),
        source_images={
            "back": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_b/runs/coffee-opening/"
                "target_audit_attempt_01/01_S1_01/02_back_targets.png"
            ),
            "bottom": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_b/runs/coffee-opening/"
                "target_audit_attempt_01/01_S1_01/04_bottom_targets.png"
            ),
        },
        candidate_step=(
            "experiments/finish_generalization/artifacts/"
            "milestone13_finish_generalization_v2/batch_b/runs/coffee-opening/"
            "execution_attempt_01/candidate.step"
        ),
        candidate_label="Rejected wrong-side candidate",
        views=("back", "bottom"),
    ),
    VisualCase(
        label="wheel-slot-fillet",
        title="Scrolling-wheel slot fillet",
        instruction=(
            "Add a 2 millimetre fillet to the edges of the scrolling wheel slot "
            "to ensure a smooth surface."
        ),
        source_images={
            "toprightiso": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_c/planner_views/"
                "wheel-slot-fillet/00_toprightiso_handles.png"
            ),
            "front": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_c/planner_views/"
                "wheel-slot-fillet/01_front_handles.png"
            ),
        },
        candidate_step=(
            "experiments/finish_generalization/artifacts/"
            "milestone13_finish_generalization_v2/posthoc_diagnostics/"
            "wheel-slot-schema-salvage/candidate.step"
        ),
        candidate_label="Same response, schema-normalized",
        views=("toprightiso", "front"),
    ),
    VisualCase(
        label="fillet-to-chamfer",
        title="Front-center fillet replacement",
        instruction=(
            "Hi , Please remove the fillet at the front center and add a 1 "
            "millimeter chamfer instead"
        ),
        source_images={
            "toprightiso": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_c/runs/"
                "fillet-to-chamfer/target_audit_attempt_01/01_S01_01/"
                "00_toprightiso_targets.png"
            ),
            "front": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_c/runs/"
                "fillet-to-chamfer/target_audit_attempt_01/01_S01_01/"
                "01_front_targets.png"
            ),
        },
        candidate_step=None,
        candidate_label="No candidate — stopped at removal",
        views=("toprightiso", "front"),
    ),
    VisualCase(
        label="all-edge-rounds",
        title="All-edge rounds",
        instruction="Add rounds to all edges of the part. R=0,2mm",
        source_images={
            "toprightiso": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_c/runs/"
                "all-edge-rounds/target_audit_attempt_01/01_S01_01/"
                "00_toprightiso_targets.png"
            ),
            "front": (
                "experiments/finish_generalization/artifacts/"
                "milestone13_finish_generalization_v2/batch_c/runs/"
                "all-edge-rounds/target_audit_attempt_01/01_S01_01/"
                "01_front_targets.png"
            ),
        },
        candidate_step=(
            "experiments/finish_generalization/artifacts/"
            "milestone13_finish_generalization_v2/posthoc_diagnostics/"
            "all-edge-topology-complete/checkpoints/step_01.step"
        ),
        candidate_label="Rejected 28-edge partial",
        views=("toprightiso", "front"),
    ),
)


def font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(
        str(Path("/usr/share/fonts/truetype/dejavu") / name), size=size
    )


def render_packet(
    *, label: str, role: str, instruction: str, step_path: Path
) -> dict[str, Path]:
    output = REPORT_INPUTS / "renders" / label / role
    cameras = canonical_camera_set()
    existing = {
        camera.name: output / f"{camera.sequence_index:02d}_{camera.name}.png"
        for camera in cameras
    }
    if all(path.is_file() for path in existing.values()):
        return existing
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Incomplete render cache must be preserved: {output}")
    packet = build_grounded_view_packet(
        EditTask(
            request_id=f"{label}-{role}-posthoc",
            instruction=instruction,
            step_path=step_path,
        ),
        cameras,
        output,
        marker_mode="none",
        width=1100,
        height=1100,
    )
    return {view.camera.spec.name: Path(view.plain_path) for view in packet.views}


def placeholder(message: str, size: tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, "#f1f5f9")
    draw = ImageDraw.Draw(image)
    draw.rectangle((1, 1, size[0] - 2, size[1] - 2), outline="#cbd5e1", width=3)
    draw.text((50, 70), "NO CAD CANDIDATE", font=font(30, bold=True), fill="#991b1b")
    words = message.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if len(" ".join([*current, word])) > 46:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    for index, line in enumerate(lines):
        draw.text((50, 145 + index * 36), line, font=font(23), fill="#334155")
    return image


def board(
    *,
    source: Path,
    candidate: Path | None,
    reference: Path,
    candidate_label: str,
    destination: Path,
    focus_crop: tuple[float, float, float, float] | None = None,
    focus_marker: tuple[float, float] | None = None,
) -> None:
    panel_size = (700, 700)
    label_height = 58
    gap = 20
    margin = 24
    columns = (
        ("1 · Source + selected target", source, None),
        (f"2 · {candidate_label}", candidate, "Stopped before a STEP was produced."),
        ("3 · Human reference (post-hoc)", reference, None),
    )
    canvas = Image.new(
        "RGB",
        (margin * 2 + panel_size[0] * 3 + gap * 2, margin * 2 + label_height + 700),
        "#e8edf3",
    )
    draw = ImageDraw.Draw(canvas)
    colors = ("#1d4ed8", "#0f766e" if candidate else "#991b1b", "#6d28d9")
    for index, ((heading, path, missing), color) in enumerate(zip(columns, colors)):
        x = margin + index * (panel_size[0] + gap)
        y = margin
        draw.rectangle((x, y, x + panel_size[0], y + label_height), fill=color)
        draw.text((x + 18, y + 15), heading, font=font(22, bold=True), fill="white")
        if path is None:
            tile = placeholder(missing or "No output.", panel_size)
        else:
            original = Image.open(path).convert("RGB")
            if focus_crop is None:
                tile = ImageOps.pad(
                    original,
                    panel_size,
                    method=Image.Resampling.LANCZOS,
                    color="white",
                )
            else:
                left, top, right, bottom = focus_crop
                crop_box = (
                    round(left * original.width),
                    round(top * original.height),
                    round(right * original.width),
                    round(bottom * original.height),
                )
                focused = original.crop(crop_box)
                tile = ImageOps.pad(
                    focused,
                    panel_size,
                    method=Image.Resampling.LANCZOS,
                    color="white",
                )
                overview = ImageOps.pad(
                    original,
                    (210, 210),
                    method=Image.Resampling.LANCZOS,
                    color="white",
                )
                inset_x, inset_y = panel_size[0] - 232, panel_size[1] - 232
                tile_draw = ImageDraw.Draw(tile)
                tile_draw.rectangle(
                    (inset_x - 5, inset_y - 5, inset_x + 215, inset_y + 215),
                    fill="white",
                    outline="#475569",
                    width=3,
                )
                tile.paste(overview, (inset_x, inset_y))
                tile_draw.rectangle((16, 16, 255, 56), fill="#ffffff")
                tile_draw.text(
                    (26, 24),
                    "LOCAL TARGET ZOOM",
                    font=font(18, bold=True),
                    fill="#334155",
                )
                tile_draw.rectangle(
                    (inset_x, inset_y - 30, inset_x + 166, inset_y),
                    fill="#ffffff",
                )
                tile_draw.text(
                    (inset_x + 8, inset_y - 25),
                    "FULL ASSEMBLY",
                    font=font(14, bold=True),
                    fill="#334155",
                )
                if focus_marker is not None:
                    marker_x, marker_y = focus_marker
                    marker_local_x = (marker_x - left) / (right - left)
                    marker_local_y = (marker_y - top) / (bottom - top)
                    center_x = round(marker_local_x * panel_size[0])
                    center_y = round(marker_local_y * panel_size[1])
                    radius = 48
                    tile_draw.ellipse(
                        (
                            center_x - radius,
                            center_y - radius,
                            center_x + radius,
                            center_y + radius,
                        ),
                        outline="#f97316",
                        width=5,
                    )
        canvas.paste(tile, (x, y + label_height))
        draw.rectangle(
            (x, y + label_height, x + panel_size[0], y + label_height + 700),
            outline="#94a3b8",
            width=2,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, optimize=True)


def metric_line(scores: dict[str, float]) -> str:
    return (
        f"Diff F1 {scores['diff_f1']:.6f} · "
        f"Volume F1 {scores['volumetric_f1']:.6f} · "
        f"Chamfer {scores['normalized_chamfer_similarity']:.6f}"
    )


def request_block(instruction: str) -> str:
    return f'<div class="request"><b>Full request</b><p>{html.escape(instruction)}</p></div>'


def case_section(
    case: VisualCase,
    boards: list[Path],
    score_record: dict[str, Any],
) -> str:
    board_html = "".join(
        f'<figure><img src="assets/{path.name}" alt="{html.escape(case.title)} '
        f'comparison"><figcaption>Camera: {html.escape(view)}. The source panel '
        "shows the exact target evidence available to the planner; the human "
        "reference was opened only after candidate/failure freeze.</figcaption></figure>"
        for path, view in zip(boards, case.views, strict=True)
    )
    source_score = score_record["scores"]["no_edit_source"]
    if case.label == "heatbreak-chamfer":
        body = f"""
<div class="verdict mixed"><b>Executed; benchmark-blind.</b> The harness selected the lower edge of the large heatbreak cylinder and added the same conical R0.2 finish found in the human reference. The new cone has the same center, bounds, and area in both files. Yet no-edit and candidate both score Diff F1 1.0 because this sub-millimeter edit vanishes at the metric's voxel resolution.</div>
<div class="facts"><div><b>Candidate</b><span>{metric_line(score_record["scores"]["frozen_batch_b_candidate"])}</span></div><div><b>No edit</b><span>{metric_line(source_score)}</span></div><div><b>Exact geometry</b><span>Candidate volume Δ −0.198141 mm³; reference Δ −0.425461 mm³; the requested new cone matches.</span></div></div>
"""
    elif case.label == "bracket-hole-chamfer":
        body = f"""
<div class="verdict warn"><b>Hand succeeded; target scope was too broad.</b> The harness chamfered 12 rims across six holes. Post-hoc topology shows the human reference changed only C09–C12: both mouths of the two lug holes. The four base holes were preserved. The phrase “the hole edges” does not encode that mechanical prior.</div>
<div class="facts"><div><b>Candidate</b><span>{metric_line(score_record["scores"]["frozen_batch_b_candidate"])}</span></div><div><b>Reference scope</b><span>4 conical faces on the two lug holes.</span></div><div><b>Harness scope</b><span>12 conical faces on lug + base holes.</span></div></div>
"""
    elif case.label == "coffee-opening":
        body = f"""
<div class="verdict bad"><b>Wrong side, correctly rejected.</b> Both attempts cut a bottom plate. The lower rear shell remained unchanged. Luna's Boolean semantic review caught this before publication; both wrong-side candidates score Diff F1 0.0.</div>
<div class="facts"><div><b>Candidate attempt 1</b><span>{metric_line(score_record["scores"]["rejected_wrong_side_attempt_1"])}</span></div><div><b>Candidate attempt 2</b><span>{metric_line(score_record["scores"]["rejected_wrong_side_attempt_2"])}</span></div><div><b>Root cause</b><span>Primary: eye/semantic side grounding. Secondary: the correct rear casing is nonplanar while the current profile-cut hand is planar-only.</span></div></div>
"""
    elif case.label == "wheel-slot-fillet":
        body = f"""
<div class="verdict good"><b>Semantically correct; schema-only frozen failure.</b> Terra selected the only exact 12-edge host-side slot group, excluded the wheel, and preserved R2 mm. The schema rejected the response solely because it repeated the true count. Normalizing that redundant field—without another model call—executes 12/12 edges exactly and reaches Diff F1 0.931298.</div>
<div class="facts"><div><b>Strict Batch C</b><span>Stopped at schema; no candidate published.</span></div><div><b>Same-response salvage</b><span>{metric_line(score_record["scores"]["posthoc_schema_salvage"])}</span></div><div><b>Fix</b><span>Exact groups now accept matching count/scope evidence and reject contradictions at resolution.</span></div></div>
"""
    elif case.label == "fillet-to-chamfer":
        body = f"""
<div class="verdict bad"><b>Eye, hand, and metric all fail on one case.</b> Terra selected C01/TG01, a cylinder that survives unchanged in the human reference. Post-hoc comparison proves the edited feature is C03/TG03, the only torus that disappears and is replaced by a cone. The current removal hand supports two planar rails; C03 joins a plane and a cone, so no valid candidate can be produced. No-edit still scores Diff F1 1.0 despite a −12.504217 mm³ reference change.</div>
<div class="facts"><div><b>Target grounding</b><span>Wrong: C01 cylinder. Reference changed C03 torus.</span></div><div><b>Execution</b><span>Stopped before STEP: nonplanar support reconstruction is not implemented.</span></div><div><b>No edit</b><span>{metric_line(source_score)}</span></div></div>
"""
    else:
        body = f"""
<div class="verdict warn"><b>Correct plan; kernel ceiling.</b> The planner selected all 36 source edges and preserved exact R0.2. OpenCascade rejected the atomic operation. A diagnostic scheduler found 28 individually feasible edges; eight fail alone, and after the 28-edge batch four sharp edges remain and still fail individually. The completeness gate correctly withheld the partial result.</div>
<div class="facts"><div><b>Strict Batch C</b><span>Execution failure; no final candidate.</span></div><div><b>Rejected partial</b><span>{metric_line(score_record["scores"]["posthoc_rejected_partial_28_of_36"])}</span></div><div><b>Reference</b><span>Volume Δ −0.190087 mm³; partial Δ −0.021094 mm³.</span></div></div>
"""
    return f"""
<section id="{case.label}">
  <div class="section-head"><span class="case-id">{html.escape(case.label)}</span><h2>{html.escape(case.title)}</h2></div>
  {request_block(case.instruction)}
  {board_html}
{body}
</section>
"""


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    if REPORT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite report: {REPORT_DIR}")
    scores = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
    score_by_label = {record["label"]: record for record in scores["cases"]}
    REPORT_DIR.mkdir(parents=True)
    assets = REPORT_DIR / "assets"
    assets.mkdir()
    shutil.copy2(REPORT_INPUTS / "pipeline-bottlenecks.svg", assets)
    shutil.copy2(REPORT_INPUTS / "pipeline-bottlenecks.png", assets)

    sections: list[str] = []
    visual_manifest: list[dict[str, Any]] = []
    for index, case in enumerate(CASES, start=1):
        print(f"[{index}/{len(CASES)}] Rendering {case.label}", flush=True)
        score_record = score_by_label[case.label]
        reference_step = REPO_ROOT / score_record["human_reference_step"]
        reference_views = render_packet(
            label=case.label,
            role="human-reference",
            instruction=case.instruction,
            step_path=reference_step,
        )
        candidate_views = (
            render_packet(
                label=case.label,
                role="candidate",
                instruction=case.instruction,
                step_path=REPO_ROOT / case.candidate_step,
            )
            if case.candidate_step is not None
            else {}
        )
        boards: list[Path] = []
        for view in case.views:
            destination = assets / f"{case.label}-{view}.png"
            board(
                source=REPO_ROOT / case.source_images[view],
                candidate=candidate_views.get(view),
                reference=reference_views[view],
                candidate_label=case.candidate_label,
                destination=destination,
                focus_crop=case.focus_crop,
                focus_marker=case.focus_marker,
            )
            boards.append(destination)
        sections.append(case_section(case, boards, score_record))
        visual_manifest.append(
            {
                "label": case.label,
                "request": case.instruction,
                "boards": [str(path) for path in boards],
                "candidate_step": case.candidate_step,
                "human_reference_step": score_record["human_reference_step"],
                "scores": score_record["scores"],
            }
        )

    nav = "".join(
        f'<a href="#{case.label}">{html.escape(case.title)}</a>' for case in CASES
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 13 · Finish-operation generalization</title>
<style>
:root{{--ink:#172033;--muted:#526078;--line:#d7dee8;--surface:#f5f7fa;--blue:#1d4ed8;--teal:#0f766e;--red:#991b1b;--amber:#a16207;--violet:#6d28d9}}
*{{box-sizing:border-box}} body{{margin:0;color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif;background:white}} header{{background:#111827;color:white;padding:58px max(32px,calc((100vw - 1480px)/2)) 44px}} header h1{{font-size:clamp(38px,5vw,72px);line-height:1.02;margin:0 0 20px;max-width:1100px}} header p{{max-width:1050px;font-size:22px;color:#dbe4f0}} nav{{position:sticky;top:0;z-index:4;display:flex;gap:8px;overflow:auto;padding:12px max(20px,calc((100vw - 1480px)/2));background:#fff;border-bottom:1px solid var(--line)}} nav a{{white-space:nowrap;text-decoration:none;color:#334155;background:#eef2f7;padding:8px 12px;border-radius:7px;font-size:14px}} main{{max-width:1480px;margin:auto;padding:44px 28px 90px}} h2{{font-size:38px;line-height:1.15;margin:6px 0 20px}} h3{{font-size:24px}} .lead{{font-size:24px;max-width:1180px}} .summary{{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;margin:30px 0}} .summary>div,.facts>div{{border:1px solid var(--line);border-radius:10px;padding:20px;background:var(--surface)}} .summary b{{display:block;font-size:34px;color:var(--blue)}} .summary span,.facts span{{display:block;color:var(--muted);margin-top:5px}} .diagram{{margin:38px 0;padding:20px;border:1px solid var(--line);border-radius:12px;background:#fff}} .diagram img{{display:block;width:100%}} section{{padding:62px 0;border-top:1px solid var(--line)}} .section-head{{display:flex;align-items:baseline;gap:16px}} .case-id{{font:700 13px/1 ui-monospace,monospace;color:var(--blue);text-transform:uppercase}} .request{{border-left:6px solid var(--blue);background:#eef5ff;padding:18px 24px;margin:12px 0 28px}} .request b{{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#1e40af}} .request p{{font-size:22px;line-height:1.45;margin:7px 0 0}} figure{{margin:26px 0}} figure img{{display:block;width:100%;border:1px solid var(--line);border-radius:10px}} figcaption{{color:var(--muted);font-size:14px;margin-top:8px}} .verdict{{padding:20px 24px;border-radius:9px;margin:24px 0;font-size:19px}} .verdict b{{font-size:22px}} .good{{background:#e9f8f1;border-left:6px solid var(--teal)}} .mixed{{background:#eef5ff;border-left:6px solid var(--blue)}} .warn{{background:#fff7df;border-left:6px solid var(--amber)}} .bad{{background:#fff0f0;border-left:6px solid var(--red)}} .facts{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}} .matrix{{width:100%;border-collapse:collapse;margin:24px 0}} .matrix th,.matrix td{{padding:13px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} .matrix th{{background:#eef2f7}} .priority{{display:grid;grid-template-columns:repeat(2,1fr);gap:18px}} .priority>div{{border:1px solid var(--line);border-top:5px solid var(--blue);border-radius:9px;padding:22px}} code{{background:#eef2f7;padding:2px 5px;border-radius:4px}} footer{{max-width:1480px;margin:auto;padding:30px 28px 70px;color:var(--muted);border-top:1px solid var(--line)}}
@media(max-width:900px){{.summary,.facts,.priority{{grid-template-columns:1fr}} header{{padding:42px 24px}} main{{padding:28px 16px}} h2{{font-size:30px}}}}
</style></head><body>
<header><div class="case-id" style="color:#93c5fd">MILESTONE 13 · FROZEN BATCH C + POST-HOC DIAGNOSIS</div><h1>Finish-operation generalization: what failed, and where</h1><p>The strict confirmation result is 0/3, but that headline hides four separable causes: semantic target errors, one brittle schema rule, missing inverse-feature operations, and a kernel ceiling. Two reference edits are also invisible to the current Diff F1 resolution.</p></header>
<nav><a href="#summary">Summary</a>{nav}<a href="#next">Next priorities</a></nav>
<main><section id="summary" style="border-top:0;padding-top:10px"><h2>Bottom line</h2><p class="lead">The harness idea generalizes, but the current implementation does not yet generalize as a submission system. Camera coverage is not the dominant ceiling. The main recoverable work is relation-aware target grounding, feasibility-aware operation routing, and broader reconstruction primitives. The benchmark needs a local-edit supplement.</p>
<div class="summary"><div><b>0 / 3</b><span>strict frozen Batch C completed edits</span></div><div><b>1 / 3</b><span>becomes executable by normalizing one redundant schema field</span></div><div><b>2 / 6</b><span>reference edits where no-edit Diff F1 incorrectly equals 1.0</span></div><div><b>92</b><span>repository tests after schema regression and contradiction guards</span></div></div>
<div class="diagram"><img src="assets/pipeline-bottlenecks.svg" alt="Pipeline stages and measured bottlenecks"></div>
<table class="matrix"><thead><tr><th>Case</th><th>Eye / target</th><th>Interface</th><th>Hand / kernel</th><th>Benchmark</th></tr></thead><tbody>
<tr><td>Heatbreak</td><td>Correct relation</td><td>Good</td><td>Executed</td><td><b>Blind</b>: no-edit = 1.0</td></tr>
<tr><td>Bracket holes</td><td>Over-broad; missing mechanical prior</td><td>Good</td><td>Executed</td><td>Diff F1 0.706 exposes extras</td></tr>
<tr><td>Coffee opening</td><td><b>Wrong side</b></td><td>Good</td><td>Correct curved face unsupported</td><td>Diff F1 0.0 catches error</td></tr>
<tr><td>Wheel slot</td><td>Correct exact group</td><td><b>Redundant count rejected</b></td><td>Executes after normalization</td><td>Diff F1 0.931</td></tr>
<tr><td>Fillet → chamfer</td><td><b>C01 selected; GT changed C03</b></td><td>Good</td><td>Plane+cone removal unsupported</td><td><b>Blind</b>: no-edit = 1.0</td></tr>
<tr><td>All-edge rounds</td><td>Correct all-36 scope</td><td>Good</td><td><b>Exact kernel failure</b></td><td>Rejected partial Diff F1 0.590</td></tr>
</tbody></table></section>
{"".join(sections)}
<section id="next"><h2>Next priorities</h2><div class="priority">
<div><h3>P1 · Feasibility-aware target groups</h3><p>Do not show the planner candidates that the current hand cannot execute. Preflight each group against operation topology; expose “supported,” “requires reconstruction,” or “unsupported” explicitly.</p></div>
<div><h3>P2 · Mechanical relation grounding</h3><p>Represent hole-family roles, functional mating holes, front/rear regions, and finish surface type. Bracket and C03 show that geometric proximity alone is insufficient.</p></div>
<div><h3>P3 · Nonplanar finish replacement</h3><p>Add a bounded plane+cone / torus-to-chamfer reconstruction path. This is a common inverse-feature operation and the largest concrete hand gap exposed here.</p></div>
<div><h3>P4 · Kernel-aware scheduling</h3><p>Retain exact obligations, but schedule compatible edge groups across fresh topology. If an edge remains individually infeasible, emit a controlled partial or alternate-construction route—never silent omission.</p></div>
<div><h3>P5 · Local metric supplement</h3><p>Report official scores, but add adaptive/local changed-region checks. Heatbreak and fillet replacement prove that global 128-voxel Diff F1 can score a real no-edit as perfect.</p></div>
<div><h3>P6 · Next untouched holdout</h3><p>Freeze these fixes, then evaluate new Batch D cases once. Do not rerun Batch C and relabel it as confirmation; its failures are now development evidence.</p></div>
</div></section></main>
<footer>Generated from frozen source-only traces. Human references were mapped through request.user → requestor edit → brep_end and opened only after candidate/failure freeze. Post-hoc salvage and rejected partials are labeled explicitly and are not counted as strict Batch C successes.</footer>
</body></html>"""
    (REPORT_DIR / "index.html").write_text(page + "\n", encoding="utf-8")
    (REPORT_DIR / "evidence.json").write_text(
        json.dumps(
            {
                "experiment": "milestone13_finish_generalization_v2",
                "strict_batch_c_status": "0_of_3_completed",
                "posthoc_schema_salvage": "wheel-slot-fillet",
                "visuals": visual_manifest,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(REPORT_DIR / "index.html", flush=True)


if __name__ == "__main__":
    main()
