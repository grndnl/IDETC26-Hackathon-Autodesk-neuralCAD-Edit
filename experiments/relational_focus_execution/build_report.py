#!/usr/bin/env python3
"""Build the visual technical report for the relational-focus iterations."""

from __future__ import annotations

import html
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, cast

import cadquery as cq
from PIL import Image, ImageDraw, ImageFont

from experiments.relational_focus_execution.protocol import REPORT_ROOT
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.observer import _shape_records

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_BASE = Path("experiments/relational_focus_execution/artifacts")
V1 = ARTIFACT_BASE / "milestone24_relational_focus_execution_v1"
V2 = ARTIFACT_BASE / "milestone24_relational_focus_execution_v2"
V3 = ARTIFACT_BASE / "milestone24_relational_focus_execution_v3"
V4 = ARTIFACT_BASE / "milestone24_relational_focus_execution_v4"
V5 = ARTIFACT_BASE / "milestone24_relational_focus_execution_v5"


def main() -> None:
    report_root = (REPO_ROOT / REPORT_ROOT).resolve()
    if report_root.exists():
        raise FileExistsError(f"Report directory already exists: {report_root}")
    assets = report_root / "assets"
    assets.mkdir(parents=True)
    v1 = _load(V1 / "summary.json")
    v2 = _load(V2 / "summary.json")
    v3 = _load(V3 / "summary.json")
    v4 = _load(V4 / "summary.json")
    v5 = _load(V5 / "summary.json")
    old_whistle = _case(v1, "whistle-missing-radii")
    whistle = _case(v5, "whistle-missing-radii")
    lever = _case(v4, "lever-extension")

    copied: dict[str, str] = {}
    copied["old_whistle"] = _copy(
        Path(old_whistle["focus_views"][0]["path"]),
        assets / "whistle-v1-stem-focus.png",
    )
    for index, view in enumerate(whistle["focus_views"], start=1):
        copied[f"whistle_{index}"] = _copy(
            Path(view["path"]),
            assets / f"whistle-v5-candidate-{index}.png",
        )
    for index, view in enumerate(lever["focus_views"], start=1):
        copied[f"lever_{index}"] = _copy(
            Path(view["path"]),
            assets / f"lever-v4-candidate-{index}.png",
        )
    copied["lever_shared_scale"] = _render_shared_scale_lever(
        lever,
        assets / "lever-before-after-shared-scale.png",
    )

    selected_whistle = whistle["selected_groups"][0]
    selected_lever = lever["selected_groups"][0]
    lever_applied = lever["execution"]["steps"][0]["applied_parameters"]
    whistle_rationale = whistle["focus_decisions"][-1]["rationale"]
    lever_rationale = lever["focus_decisions"][-1]["rationale"]
    checks = lever["postconditions"]
    all_checks = all(item["passed"] for item in checks)

    report_root.joinpath("index.html").write_text(
        _page(
            copied,
            old_whistle,
            whistle,
            lever,
            selected_whistle,
            selected_lever,
            whistle_rationale,
            lever_rationale,
            lever_applied,
            all_checks,
        ),
        encoding="utf-8",
    )
    evidence = {
        "report": "relational-focus-execution-v5",
        "source_only": True,
        "ground_truth_opened": False,
        "reference_edit_opened": False,
        "iterations": {
            "v1": v1["summary_sha256"],
            "v2": v2["summary_sha256"],
            "v3": v3["summary_sha256"],
            "v4": v4["summary_sha256"],
            "v5": v5["summary_sha256"],
        },
        "v4_coffee_model": v4["model"],
        "v5_whistle_model": v5["model"],
        "whistle_selected_group": selected_whistle["group_id"],
        "lever_selected_group": selected_lever["group_id"],
        "lever_all_postconditions_passed": all_checks,
        "assets": copied,
    }
    report_root.joinpath("evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(report_root)


def _page(
    copied: dict[str, str],
    old_whistle: dict[str, Any],
    whistle: dict[str, Any],
    lever: dict[str, Any],
    selected_whistle: dict[str, Any],
    selected_lever: dict[str, Any],
    whistle_rationale: str,
    lever_rationale: str,
    lever_applied: dict[str, Any],
    all_checks: bool,
) -> str:
    whistle_cards = "".join(
        _image_card(
            copied[f"whistle_{index}"],
            f"Candidate board {index}",
            whistle["focus_views"][index - 1]["group_ids"][0],
        )
        for index in range(1, len(whistle["focus_views"]) + 1)
    )
    lever_cards = "".join(
        _image_card(
            copied[f"lever_{index}"],
            f"Component candidate {index}",
            lever["focus_views"][index - 1]["group_ids"][0],
        )
        for index in range(1, len(lever["focus_views"]) + 1)
    )
    checks = "".join(
        f"<tr><td>{html.escape(item['code'])}</td>"
        f"<td class='pass'>{'PASS' if item['passed'] else 'FAIL'}</td>"
        f"<td>{html.escape(str(item['observed']))}</td></tr>"
        for item in lever["postconditions"]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Relational focus → selected execution</title>
<style>
:root{{--ink:#172033;--muted:#5d687c;--line:#d7dde8;--panel:#f5f7fb;--blue:#2563eb;--orange:#f97316;--green:#15803d;--red:#b91c1c}}
*{{box-sizing:border-box}} body{{margin:0;background:#fff;color:var(--ink);font:16px/1.55 Inter,Segoe UI,Arial,sans-serif}}
main{{max-width:1240px;margin:auto;padding:44px 32px 80px}} h1{{font-size:42px;line-height:1.08;margin:0 0 12px}} h2{{font-size:28px;margin:56px 0 18px}} h3{{font-size:18px;margin:0 0 8px}} p{{max-width:900px}} .lede{{font-size:20px;color:var(--muted);max-width:980px}}
.status{{display:inline-flex;gap:10px;align-items:center;padding:8px 12px;border:1px solid #bbf7d0;background:#f0fdf4;border-radius:8px;color:#166534;font-weight:700}}
.request{{border-left:5px solid var(--blue);background:#eff6ff;padding:18px 22px;font-size:19px;margin:20px 0 24px}}
.grid{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}} .grid.two{{grid-template-columns:repeat(2,minmax(0,1fr))}}
.card{{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;box-shadow:0 4px 18px #1720330d}} .card img{{display:block;width:100%;height:auto;background:white}} .caption{{padding:12px 14px;color:var(--muted)}} .caption b{{color:var(--ink)}}
.pipeline{{display:grid;grid-template-columns:1fr 34px 1fr 34px 1fr 34px 1fr;align-items:stretch;margin:26px 0}} .node{{border:1px solid var(--line);border-top:5px solid var(--blue);border-radius:10px;padding:16px;background:var(--panel)}} .node.orange{{border-top-color:var(--orange)}} .arrow{{display:grid;place-items:center;font-size:28px;color:#8b97aa}}
.compare{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} .callout{{padding:16px 18px;border-radius:10px;background:#fff7ed;border:1px solid #fed7aa}} .callout.red{{background:#fef2f2;border-color:#fecaca}} .callout.green{{background:#f0fdf4;border-color:#bbf7d0}}
table{{border-collapse:collapse;width:100%;max-width:820px}} th,td{{border-bottom:1px solid var(--line);padding:10px;text-align:left}} th{{background:var(--panel)}} .pass{{color:var(--green);font-weight:800}} code{{background:#eef2f7;padding:2px 5px;border-radius:4px}}
.priority{{display:grid;grid-template-columns:64px 1fr;gap:12px;margin:12px 0}} .p{{font-weight:900;color:var(--blue);font-size:20px}} .small{{color:var(--muted);font-size:14px}} footer{{margin-top:64px;border-top:1px solid var(--line);padding-top:20px;color:var(--muted)}}
@media(max-width:850px){{.grid,.grid.two,.compare{{grid-template-columns:1fr}}.pipeline{{grid-template-columns:1fr}}.arrow{{transform:rotate(90deg);height:34px}}main{{padding:28px 16px}}}}
</style></head><body><main>
<div class="status">Source-only v5 · no GT opened · {"coffee execution checks pass; whistle remains eye-only" if all_checks else "check failure"}</div>
<h1>From “the eye saw something” to an auditable CAD edit</h1>
<p class="lede">The old result mixed two different failures. The whistle eye was shown the wrong region. The coffee eye saw plausible objects, but the candidate/visibility contract was false and the selected object was not connected to a typed hand. Five frozen iterations separate and repair those faults: v3 looked straight down the handle axis, and v4 looked along the whistle relation axis so one side hid the other.</p>

<h2>What changed in the pipeline</h2>
<div class="pipeline">
 <div class="node"><h3>1 · Semantic region</h3><div>Understand “bigger part” or “protruding lever” before ranking topology.</div></div><div class="arrow">→</div>
 <div class="node"><h3>2 · Visual context</h3><div>Show the whole component or target/reference pair; exact edit faces remain private.</div></div><div class="arrow">→</div>
 <div class="node orange"><h3>3 · Target lock</h3><div>The VLM-selected group is the only group the compiler may bind.</div></div><div class="arrow">→</div>
 <div class="node"><h3>4 · Deterministic hand</h3><div>Execute exact dimensions and verify fresh STEP geometry.</div></div>
</div>

<h2>Whistle: the old marker was genuinely unhelpful</h2>
<div class="request"><b>Human request</b><br>{html.escape(whistle["instruction"])}</div>
<div class="compare">
 <div class="card"><img src="{copied["old_whistle"]}" alt="Old whistle focus"><div class="caption"><b>Iteration 1 — rejected.</b> The marker follows the long stem. Different relation hypotheses even reused that same longest edge, so extra camera views could not recover the missing target.</div></div>
 <div class="callout red"><h3>Why it failed</h3><p>The candidate seam collapsed semantics into “long connected edge.” It never first represented the <em>bigger part</em>. The VLM therefore chose among geometrically legal but semantically misplaced options.</p><p><b>Correction:</b> a 12-slice source analysis finds a high-cross-section region at <code>X=0…100 mm</code>. Only then are both <code>Y</code> and <code>Z</code> opposite-side hypotheses generated.</p></div>
</div>
<h3 style="margin-top:28px">Iteration 5 — target and reference stay visible together</h3>
<div class="grid two">{whistle_cards}</div>
<div class="callout green" style="margin-top:20px"><b>Current eye result:</b> {html.escape(selected_whistle["group_id"])}, {html.escape(str(selected_whistle["source_evidence"]["target_side"]))}-{html.escape(str(selected_whistle["source_evidence"]["relation_axis"]))} within the large-body region. Model rationale: “{html.escape(whistle_rationale)}”</div>
<p><b>Honest boundary:</b> this milestone improves target evidence; it does not yet apply the copied radius. Human review of the three boards is still the semantic truth test.</p>

<h2>Coffee machine: three different objects, finally shown separately</h2>
<div class="request"><b>Human request</b><br>{html.escape(lever["instruction"])}</div>
<div class="grid two">{lever_cards}</div>
<div class="callout"><b>VLM choice:</b> {html.escape(selected_lever["group_id"])}. “{html.escape(lever_rationale)}”<br><span class="small">The source STEP render has no black material cue, so the decision is based on object form and manipulation role—not color.</span></div>

<h3 style="margin-top:30px">Before / after: one camera and one scale</h3>
<div class="card" style="max-width:1100px"><img src="{copied["lever_shared_scale"]}" alt="Lever before and after at one scale"><div class="caption"><b>Orange = source · Blue = candidate.</b> The selected owner solid is isolated only for explanation; both rows share one CAD scene, one orthographic camera, and one FitAll scale. The leftward blue-only segment is the requested 50 mm addition.</div></div>
<div class="callout green" style="margin-top:18px"><b>Why this replaces the old screenshots:</b> independently auto-fitted before/after views can visually erase a length change. This comparison makes rescaling impossible.</div>

<h3 style="margin-top:30px">Deterministic postconditions</h3>
<table><thead><tr><th>Check</th><th>Result</th><th>Observed</th></tr></thead><tbody>{checks}</tbody></table>
<p>The applied operation used <code>{lever_applied["extension_mm"]} mm</code> requested owner-extent change, direction <code>{html.escape(str(lever_applied["direction_xyz"]))}</code>, and added <code>{lever_applied["added_volume_mm3"]:.3f} mm³</code>. No pixel measurement was used.</p>

<h2>What this teaches the general pipeline</h2>
<div class="priority"><div class="p">P0</div><div><b>Candidate recall is not enough; candidate visibility must be true.</b> A group is no longer called covered unless its own marker is visible in its own board.</div></div>
<div class="priority"><div class="p">P1</div><div><b>Separate semantic object context from the exact edit face.</b> The VLM sees a whole lever or a target/reference pair; the compiler receives the private face binding.</div></div>
<div class="priority"><div class="p">P2</div><div><b>Semantic region must precede topology ranking.</b> “Bigger part” narrows the whistle before edge length enters the ranking.</div></div>
<div class="priority"><div class="p">P3</div><div><b>Use deterministic geometry for dimensions.</b> The VLM chooses meaning; the kernel proves 50 mm, validity, connectivity, and solid count.</div></div>

<h2>Next work — in priority order</h2>
<div class="priority"><div class="p">1</div><div><b>Execute the whistle relation.</b> Compile the selected target/reference group into <code>copy_edge_finish</code>: derive radius from the reference side, apply it only to target edges, then re-observe.</div></div>
<div class="priority"><div class="p">2</div><div><b>Add the semantic postcondition for copied finishes.</b> Prove target sharp edges disappeared, new radii match the reference family, and non-target geometry is unchanged.</div></div>
<div class="priority"><div class="p">3</div><div><b>Generalization probe.</b> Run the object-context/target-face seam on 4–6 new Batch B/C requests before adding more operation catalog code.</div></div>
<div class="priority"><div class="p">4</div><div><b>Return to free-space construction.</b> The coffee opening and whistle rope ring still need a separate “construct a new feature on a semantic host” path; they are not target-edge edits.</div></div>

<footer>Milestone 24 · whistle v5 + coffee v4 · live model: gpt-5.6-terra · source-only · no requestor edit or benchmark ground truth opened.</footer>
</main></body></html>"""


def _image_card(path: str, title: str, caption: str) -> str:
    return (
        f'<div class="card"><img src="{html.escape(path)}" alt="{html.escape(title)}">'
        f'<div class="caption"><b>{html.escape(title)}</b><br>{html.escape(caption)}</div></div>'
    )


def _copy(source: Path, destination: Path) -> str:
    resolved = (REPO_ROOT / source).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    shutil.copy2(resolved, destination)
    return f"assets/{destination.name}"


def _render_shared_scale_lever(
    lever: dict[str, Any],
    destination: Path,
) -> str:
    source = cq.importers.importStep(str(REPO_ROOT / lever["source_step"])).val()
    candidate = cq.importers.importStep(str(REPO_ROOT / lever["candidate_step"])).val()
    if not isinstance(source, cq.Shape) or not isinstance(candidate, cq.Shape):
        raise TypeError("Lever comparison requires two CAD shapes")
    step = lever["execution"]["steps"][0]
    target_handle = cast(str, step["target_handles"][0])
    added_volume = float(step["applied_parameters"]["added_volume_mm3"])
    source_faces = {
        handle: shape
        for handle, _, shape in _shape_records("face", list(source.Faces()))
    }
    target_face = source_faces[target_handle]
    owners = [
        solid
        for solid in source.Solids()
        if any(face.isSame(target_face) for face in solid.Faces())
    ]
    if len(owners) != 1:
        raise ValueError("Selected lever face must belong to one source solid")
    source_owner = owners[0]
    candidate_owners = [
        solid
        for solid in candidate.Solids()
        if abs(solid.Volume() - source_owner.Volume() - added_volume) <= 1e-3
    ]
    if len(candidate_owners) != 1:
        raise ValueError("Could not uniquely recover the edited lever owner")
    candidate_owner = candidate_owners[0]
    source_extent = source_owner.BoundingBox().zlen
    candidate_extent = candidate_owner.BoundingBox().zlen
    if not abs(candidate_extent - source_extent - 50.0) <= 1e-6:
        raise ValueError("Shared-scale render does not contain the verified 50 mm edit")

    with tempfile.TemporaryDirectory(prefix="neuralcad-lever-report-") as temporary:
        temporary_root = Path(temporary)
        assembly = cq.Assembly(name="lever-before-after")
        assembly.add(
            source_owner.translate((0.0, 35.0 - source_owner.Center().y, 0.0)),
            name="before",
            color=cq.Color(0.95, 0.45, 0.08),
        )
        assembly.add(
            candidate_owner.translate((0.0, -35.0 - candidate_owner.Center().y, 0.0)),
            name="after",
            color=cq.Color(0.08, 0.55, 0.95),
        )
        comparison_step = temporary_root / "comparison.step"
        assembly.save(str(comparison_step))
        packet = build_grounded_view_packet(
            EditTask(
                request_id="lever-shared-scale-report",
                instruction="Compare the selected lever before and after.",
                step_path=comparison_step,
            ),
            canonical_camera_set(),
            temporary_root / "views",
            marker_mode="none",
            width=1200,
            height=800,
        )
        left = next(view for view in packet.views if view.camera.spec.name == "left")
        image = Image.open(left.plain_path).convert("RGB")
        annotated = Image.new("RGB", (image.width, image.height + 100), "white")
        annotated.paste(image, (0, 0))
        draw = ImageDraw.Draw(annotated)
        font = _report_font(24)
        bold = _report_font(29)
        draw.rounded_rectangle((24, 24, 380, 72), 8, fill="#fff7ed")
        draw.text(
            (38, 32),
            f"BEFORE  {source_extent:.0f} mm",
            fill="#9a3412",
            font=bold,
        )
        draw.rounded_rectangle((24, 716, 380, 764), 8, fill="#eff6ff")
        draw.text(
            (38, 724),
            f"AFTER   {candidate_extent:.0f} mm",
            fill="#1d4ed8",
            font=bold,
        )
        draw.rectangle((0, image.height, image.width, annotated.height), fill="#172033")
        draw.text(
            (34, image.height + 32),
            f"SAME CAMERA + SAME SCALE     {source_extent:.0f} mm → "
            f"{candidate_extent:.0f} mm     Δ = +50 mm",
            fill="white",
            font=font,
        )
        annotated.save(destination)
    return f"assets/{destination.name}"


def _report_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return (
        ImageFont.truetype(str(path), size=size)
        if path.is_file()
        else ImageFont.load_default()
    )


def _load(path: Path) -> dict[str, Any]:
    return json.loads((REPO_ROOT / path).read_text())


def _case(summary: dict[str, Any], label: str) -> dict[str, Any]:
    return next(item for item in summary["results"] if item["label"] == label)


if __name__ == "__main__":
    main()
