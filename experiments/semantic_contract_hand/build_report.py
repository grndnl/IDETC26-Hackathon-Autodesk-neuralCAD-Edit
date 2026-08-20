#!/usr/bin/env python3
"""Build the visual Milestone 15 technical report from frozen artifacts."""

from __future__ import annotations

import html
import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

from experiments.semantic_contract_hand.run_experiment import REAL_CASES
from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT / "experiments/semantic_contract_hand/artifacts/"
    "milestone15_semantic_contract_hand_v1"
)
REPORT = REPO_ROOT / "reports/semantic-contract-hand-v1"
ASSETS = REPORT / "assets"
BATCH_MANIFEST = REPO_ROOT / "experiments/bottleneck_study/batches/requests.csv"
UPSTREAM_EVIDENCE = (
    REPO_ROOT / "reports/active-perception-round2-focus-confirmation-v1/evidence.json"
)


def _path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _development_provenance() -> dict[str, Any]:
    with BATCH_MANIFEST.open(encoding="utf-8", newline="") as stream:
        batch_by_request = {
            row["request_id"]: row["batch"] for row in csv.DictReader(stream)
        }
    cases: dict[str, Any] = {}
    for case in REAL_CASES:
        cases[case.label] = {
            "request_id": case.request_id,
            "batch": batch_by_request[case.request_id],
            "choice_provenance": "known_postdiagnosis_choice_injected_for_mechanism_test",
            "initial_selected_group_ids": list(case.initial_selected),
            "chosen_group_id": case.chosen_group,
            "focus_context": [
                {
                    "path": relative,
                    "sha256": file_sha256(REPO_ROOT / relative),
                }
                for relative in case.focus_assets
            ],
        }
    return {
        "batch_manifest": str(BATCH_MANIFEST.relative_to(REPO_ROOT)),
        "batch_manifest_sha256": file_sha256(BATCH_MANIFEST),
        "upstream_active_perception_evidence": str(
            UPSTREAM_EVIDENCE.relative_to(REPO_ROOT)
        ),
        "upstream_active_perception_evidence_sha256": file_sha256(UPSTREAM_EVIDENCE),
        "cases": cases,
        "batch_d_accessed": any(case["batch"] == "D" for case in cases.values()),
    }


def _font(size: int, *, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    return (
        ImageFont.truetype(str(path), size)
        if path.is_file()
        else ImageFont.load_default()
    )


def _render_views(
    step_path: Path,
    instruction: str,
    request_id: str,
    output_dir: Path,
) -> dict[str, Path]:
    cached = {
        camera.name: output_dir / f"{camera.sequence_index:02d}_{camera.name}.png"
        for camera in canonical_camera_set()
    }
    if all(path.is_file() for path in cached.values()):
        return cached
    packet = build_grounded_view_packet(
        EditTask(
            request_id=request_id,
            instruction=instruction,
            step_path=step_path,
        ),
        canonical_camera_set(),
        output_dir,
        marker_mode="none",
        width=1000,
        height=1000,
    )
    return {view.camera.spec.name: Path(view.plain_path) for view in packet.views}


def _copy(source: Path, name: str) -> str:
    destination = ASSETS / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return f"assets/{name}"


def _panel(image: Image.Image, label: str, width: int = 560) -> Image.Image:
    body = ImageOps.contain(
        image.convert("RGB"), (width, width), Image.Resampling.LANCZOS
    )
    canvas = Image.new("RGB", (width, width + 62), "white")
    canvas.paste(body, ((width - body.width) // 2, 62 + (width - body.height) // 2))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, width, 62), fill="#172033")
    draw.text((18, 17), label, fill="white", font=_font(24, bold=True))
    return canvas


def _triptych(
    images: tuple[Path, ...],
    labels: tuple[str, ...],
    destination: Path,
    *,
    crop_fraction: float | None = None,
    crop_center_y: float = 0.5,
) -> None:
    opened = [Image.open(path).convert("RGB") for path in images]
    if crop_fraction is not None:
        cropped = []
        for image in opened:
            side = round(min(image.size) * crop_fraction)
            left = (image.width - side) // 2
            center_y = round(image.height * crop_center_y)
            top = max(0, min(image.height - side, center_y - side // 2))
            cropped.append(image.crop((left, top, left + side, top + side)))
        opened = cropped
    panels = [_panel(image, label) for image, label in zip(opened, labels, strict=True)]
    gap = 18
    canvas = Image.new(
        "RGB",
        (
            sum(panel.width for panel in panels) + gap * (len(panels) - 1),
            panels[0].height,
        ),
        "#dbe3ef",
    )
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width + gap
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def _difference_board(
    source: Path,
    candidate: Path,
    reference: Path,
    destination: Path,
) -> None:
    source_image = Image.open(source).convert("RGB")
    source_lines = ImageOps.grayscale(source_image).point(
        lambda value: 255 if value < 105 else 0
    )
    changed = []
    for path, label in (
        (candidate, "Candidate change vs source"),
        (reference, "Human change vs source"),
    ):
        target = Image.open(path).convert("RGB")
        target_lines = ImageOps.grayscale(target).point(
            lambda value: 255 if value < 105 else 0
        )
        difference = ImageChops.difference(source_lines, target_lines)
        difference = difference.filter(ImageFilter.MaxFilter(5))
        colored = ImageOps.colorize(difference, black="#08111f", white="#ff5a36")
        changed.append(_panel(colored, label, width=700))
    canvas = Image.new(
        "RGB",
        (changed[0].width * 2 + 20, changed[0].height),
        "#dbe3ef",
    )
    canvas.paste(changed[0], (0, 0))
    canvas.paste(changed[1], (changed[0].width + 20, 0))
    canvas.save(destination)


def _render_case_assets(
    case: dict[str, Any],
    posthoc: dict[str, Any] | None,
) -> dict[str, Any]:
    label = case["label"]
    render_root = ARTIFACT / "report_renders" / label
    source = _path(case["source_step"])
    candidate = _path(case["candidate_step"])
    source_views = _render_views(
        source,
        case["instruction"],
        case["request_id"],
        render_root / "source",
    )
    candidate_views = _render_views(
        candidate,
        case["instruction"],
        case["request_id"],
        render_root / "candidate",
    )
    if posthoc is None:
        camera = "toprightiso"
        comparison = ASSETS / f"{label}-comparison.png"
        _triptych(
            (source_views[camera], candidate_views[camera]),
            ("Source", "Typed-hand candidate"),
            comparison,
        )
        return {
            "comparison": f"assets/{comparison.name}",
            "camera": camera,
        }

    reference = _path(posthoc["reference_step"])
    reference_views = _render_views(
        reference,
        case["instruction"],
        case["request_id"],
        render_root / "reference",
    )
    camera = "top" if label == "front-center-finish" else "back"
    full = ASSETS / f"{label}-full-comparison.png"
    _triptych(
        (source_views[camera], candidate_views[camera], reference_views[camera]),
        ("Source", "Typed-hand candidate", "Human reference · post-hoc"),
        full,
    )
    close = ASSETS / f"{label}-close-comparison.png"
    _triptych(
        (source_views[camera], candidate_views[camera], reference_views[camera]),
        ("Source detail", "Candidate detail", "Human detail · post-hoc"),
        close,
        crop_fraction=0.56 if label == "front-center-finish" else 0.72,
        crop_center_y=0.5 if label == "front-center-finish" else 0.68,
    )
    difference = ASSETS / f"{label}-pixel-change.png"
    _difference_board(
        source_views[camera],
        candidate_views[camera],
        reference_views[camera],
        difference,
    )

    return {
        "camera": camera,
        "full": f"assets/{full.name}",
        "close": f"assets/{close.name}",
        "difference": f"assets/{difference.name}",
    }


def _case_html(
    case: dict[str, Any],
    posthoc: dict[str, Any] | None,
    assets: dict[str, Any],
) -> str:
    request = html.escape(case["instruction"])
    if posthoc is None:
        applied = case["applied_parameters"]
        return f"""
<section class="case" id="{case["label"]}">
  <div class="eyebrow">HAND-ONLY CONTROL</div><h2>Curved-edge profile sweep</h2>
  <div class="request"><span>Full request</span><p>{request}</p></div>
  <img class="hero" src="{assets["comparison"]}" alt="Source and swept-rib candidate comparison">
  <div class="finding good"><b>What passed.</b> One closed {applied["path_length_mm"]:.2f} mm source edge received an exact {applied["radius_mm"]} mm circular sweep. The tool intersected its owner, added {applied["operation_volume_delta_mm3"]:.2f} mm³, and re-imported as one valid solid.</div>
  <div class="finding neutral"><b>Limit.</b> This is a synthetic single-edge circle sweep. It does not prove arbitrary tangent chains, rectangular paths, or real-request target localization.</div>
</section>"""

    scores = posthoc["candidate_scores"]
    source_scores = posthoc["source_scores"]
    applied = case["applied_parameters"]
    tickets = " → ".join(
        candidate["group_id"] for candidate in case["clarification_candidates"]
    )
    if case["label"] == "front-center-finish":
        volume_gap = abs(
            posthoc["candidate_stats"]["volume_mm3"]
            - posthoc["reference_stats"]["volume_mm3"]
        )
        diagnosis = f"""
  <div class="finding good"><b>Hand result.</b> TG03 was a toroidal fillet between a plane and a cone. The operation healed those supports, found the circular successor, and verified an exact 1 mm chamfer after STEP re-import. Candidate and human reference have identical solid/face/edge counts; their total volume differs by only {volume_gap:.4f} mm³.</div>
  <div class="finding bad"><b>Benchmark contradiction.</b> No-edit source Diff F1 is {source_scores["diff_f1"]:.1f}, while the near-matching edited candidate is {scores["diff_f1"]:.1f}. Chamfer similarity improves slightly ({source_scores["normalized_chamfer_similarity"]:.6f} → {scores["normalized_chamfer_similarity"]:.6f}). Diff F1 is not trustworthy for this case.</div>"""
    else:
        theoretical = (
            applied["width_mm"] * applied["height_mm"]
            - (4.0 - math.pi) * applied["corner_radius_mm"] ** 2
        ) * applied["depth_mm"]
        ratio = abs(applied["operation_volume_delta_mm3"]) / theoretical
        reference_removed = (
            posthoc["source_stats"]["volume_mm3"]
            - posthoc["reference_stats"]["volume_mm3"]
        )
        candidate_removed = abs(applied["operation_volume_delta_mm3"])
        bar_scale = max(theoretical, reference_removed)
        diagnosis = f"""
  <div class="bars" aria-label="Removed-volume comparison"><div><span>Candidate local cut</span><i style="width:{candidate_removed / bar_scale:.1%}"></i><b>{candidate_removed:,.0f} mm³</b></div><div><span>Nominal requested prism</span><i style="width:{theoretical / bar_scale:.1%}"></i><b>{theoretical:,.0f} mm³</b></div><div><span>Human reference</span><i style="width:{reference_removed / bar_scale:.1%}"></i><b>{reference_removed:,.0f} mm³</b></div></div>
  <div class="finding warn"><b>Local-check false green.</b> The hand received 200×100×30 mm and R10, but the source intersection removed only {abs(applied["operation_volume_delta_mm3"]):,.0f} mm³—{ratio:.1%} of the nominal profile-prism volume. The human edit removes {reference_removed:,.0f} mm³. The checks prove a valid nonzero local cut, not request satisfaction. The missing contract is cut extent/owner scope, or the prior TG09 target mapping is insufficient; this run cannot decide between them.</div>
  <div class="finding bad"><b>Benchmark provides little signal.</b> Diff F1 is {source_scores["diff_f1"]:.1f} for no edit and {scores["diff_f1"]:.1f} for the candidate. Volumetric F1 changes only {source_scores["volumetric_f1"]:.6f} → {scores["volumetric_f1"]:.6f} despite a visibly and volumetrically different human operation.</div>"""
    return f"""
<section class="case" id="{case["label"]}">
  <div class="eyebrow">REAL POST-DIAGNOSIS CASE</div><h2>{"Front-center finish replacement" if case["label"] == "front-center-finish" else "Coffee-machine lower-back opening"}</h2>
  <div class="request"><span>Full request</span><p>{request}</p></div>
  <div class="route"><div><small>Old visual result</small><b>{", ".join(case["initial_selected_group_ids"])}</b></div><i>→</i><div><small>Finite ticket</small><b>{tickets}</b></div><i>→</i><div><small>Chosen target</small><b>{case["chosen_group_id"]}</b></div><i>→</i><div><small>Typed hand</small><b>{case["operation"]}</b></div></div>
  <img class="hero" src="{assets["full"]}" alt="Matched source candidate and human-reference views">
  <p class="caption">Matched {assets["camera"]} camera. The request is shown immediately above the comparison; the human reference is post-hoc and was not used during execution.</p>
  <img class="hero" src="{assets["close"]}" alt="Closer matched comparison">
  <img class="hero" src="{assets["difference"]}" alt="Pixel change maps against source">
  {diagnosis.lstrip()}
</section>"""


def main() -> None:
    if (REPORT / "index.html").exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT / 'index.html'}")
    summary = json.loads((ARTIFACT / "summary.json").read_text(encoding="utf-8"))
    posthoc_payload = json.loads(
        (ARTIFACT / "posthoc.json").read_text(encoding="utf-8")
    )
    posthoc_by_label = {case["label"]: case for case in posthoc_payload["cases"]}
    REPORT.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    sections = []
    asset_records: dict[str, Any] = {}
    for case in summary["cases"]:
        posthoc = posthoc_by_label.get(case["label"])
        rendered = _render_case_assets(case, posthoc)
        asset_records[case["label"]] = rendered
        sections.append(_case_html(case, posthoc, rendered))

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Milestone 15 · Semantic target contract + typed hand</title>
<style>
:root{{--ink:#172033;--muted:#5c687b;--line:#c8d2df;--paper:#f4f7fb;--panel:#fff;--blue:#2459d3;--teal:#087c75;--amber:#a45b00;--red:#a62c32}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}} header{{background:#111b2f;color:#fff;padding:62px max(5vw,28px)}} header>div,main{{max-width:1500px;margin:auto}} h1{{font-size:clamp(38px,5vw,72px);line-height:1.04;margin:.15em 0}} h2{{font-size:34px;margin:.15em 0 .5em}} h3{{font-size:23px}} .dek{{max-width:950px;font-size:21px;color:#cbd7eb}} main{{padding:38px max(3vw,20px) 80px}} section{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:34px;margin:0 0 30px;box-shadow:0 8px 30px #1b2a4610}} .eyebrow{{font-weight:800;letter-spacing:.12em;color:#527; font-size:13px}} .metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:0 0 30px}} .metric{{background:white;border:1px solid var(--line);border-radius:12px;padding:22px}} .metric b{{display:block;font-size:31px}} .metric span,small,.caption{{color:var(--muted)}} .pipeline,.route{{display:flex;align-items:stretch;gap:12px;overflow:auto;margin:22px 0}} .pipeline div,.route div{{min-width:190px;flex:1;border:1px solid #b8c7df;border-radius:12px;padding:18px;background:#f8fbff}} .pipeline b,.route b{{display:block;font-size:19px}} .pipeline i,.route i{{align-self:center;font-size:30px;color:var(--blue);font-style:normal}} .request{{border-left:7px solid var(--blue);background:#eef4ff;padding:16px 22px;margin:18px 0 22px}} .request span{{font-size:12px;font-weight:800;letter-spacing:.1em;color:var(--blue)}} .request p{{font-size:20px;margin:.3em 0}} .hero{{display:block;width:100%;max-height:none;border:1px solid var(--line);border-radius:10px;margin:18px 0;background:#e6edf6}} .bars{{display:grid;gap:12px;margin:22px 0;padding:20px;border:1px solid var(--line);border-radius:12px;background:#f8fbff}} .bars div{{display:grid;grid-template-columns:190px 1fr 145px;align-items:center;gap:14px}} .bars i{{display:block;height:22px;min-width:3px;background:var(--blue);border-radius:4px}} .bars b{{text-align:right}} .finding{{border-left:6px solid #60738d;background:#f4f7fa;padding:17px 20px;margin:17px 0}} .finding.good{{border-color:var(--teal);background:#edf9f7}} .finding.warn{{border-color:var(--amber);background:#fff7e9}} .finding.bad{{border-color:var(--red);background:#fff0f1}} .finding.neutral{{border-color:#697b96}} table{{width:100%;border-collapse:collapse}} td,th{{border-bottom:1px solid var(--line);padding:12px;text-align:left;vertical-align:top}} code{{background:#e8edf5;padding:2px 6px;border-radius:4px}} footer{{color:var(--muted);padding:25px 5px}} @media(max-width:900px){{.metrics{{grid-template-columns:1fr 1fr}}.pipeline,.route{{display:grid;grid-template-columns:1fr}}.pipeline i,.route i{{display:none}}.bars div{{grid-template-columns:1fr}}.bars b{{text-align:left}}section{{padding:22px}}}}
</style></head><body>
<header><div><div class="eyebrow" style="color:#8fb7ff">MILESTONE 15 · DEVELOPMENT EVIDENCE</div><h1>From “look here” to an auditable CAD edit</h1><p class="dek">The new layer freezes target meaning before planning, asks one finite clarification instead of guessing, and routes the locked target into a typed CAD hand. Two real cases expose both the improvement and the next bottleneck.</p></div></header>
<main>
<section><div class="eyebrow">SUPERSEDED INTERPRETATION</div><div class="finding bad"><b>Milestone 16 corrected the Coffee diagnosis.</b> TG09 was a front/underside face whose marker had been projected through the assembly onto the rear view. Cut extent is a secondary residual, not the reason no rear opening appeared. <a href="../../reports/edit-failure-root-cause-v1/index.html">Open the causal failure report.</a></div></section>
<div class="metrics"><div class="metric"><b>2 / 2</b><span>known target choices replayed through finite tickets</span></div><div class="metric"><b>3 / 3</b><span>typed kernels passed local geometry checks</span></div><div class="metric"><b>1 / 2</b><span>real candidates close to human intent</span></div><div class="metric"><b>0</b><span>new paid model calls</span></div></div>
<section><div class="eyebrow">WHAT CHANGED</div><h2>The planner no longer gets to reinterpret the target</h2><div class="pipeline"><div><small>Active eye</small><b>1–3 marked hypotheses</b><span>Source-only views and opaque group IDs</span></div><i>→</i><div><small>Semantic contract</small><b>Frame · role · topology · operation</b><span>No B-rep handles in the remote-model prompt</span></div><i>→</i><div><small>Finite stop</small><b>Choose one or abstain</b><span>Ticket is source- and request-bound</span></div><i>→</i><div><small>Locked planner</small><b>Cannot switch group, operation, or exact members</b><span>Compiler binds hidden exact topology</span></div><i>→</i><div><small>Typed hand</small><b>Execute + deterministic proof</b><span>Fresh STEP re-import before acceptance</span></div></div><div class="finding warn"><b>What this does not solve.</b> A clarification choice can establish which marked region the user means; it does not invent missing cut extent, owner scope, assembly semantics, or mechanical intent.</div></section>
{"".join(sections)}
<section><div class="eyebrow">BOTTOM LINE</div><h2>One bottleneck moved; another became visible</h2>
<table><tr><th>Layer</th><th>What is now effective</th><th>What remains weak</th></tr><tr><td>Eye → target</td><td>A finite ticket can prevent the planner from silently changing a chosen target.</td><td>Marker projection lacks an occlusion test, so a hidden face can appear labelled on the opposite view.</td></tr><tr><td>Planner/harness</td><td>The semantic lock prevents changing target group or operation after clarification. Conditional parameters stop at compilation when incomplete.</td><td>A face alone does not encode the requested local region or request-relative profile frame.</td></tr><tr><td>Hand</td><td>Plane–cone inverse finish, non-planar local cuts, and one curved-edge sweep execute through the public harness.</td><td>Extent and affected-owner scope remain secondary questions after the target and local frame are correct.</td></tr><tr><td>Benchmark</td><td>Chamfer and volumetric scores remain available post-hoc.</td><td>Diff F1 reverses the correct front-center result and cannot distinguish coffee no-edit from the candidate.</td></tr></table>
<div class="finding good"><b>Revised next task — visible target contracts.</b> Gate markers by face visibility; bind host, local region, and request-relative frame; then require a request-facing postcondition before tuning cut extent.</div>
<div class="finding neutral"><b>Secondary.</b> Add the clarification UI/agent turn and cache expensive large-model re-observation. Those improve usability and latency but do not repair the coffee semantic gap.</div></section>
<footer>Source-only candidates were frozen before post-hoc references were opened. Real target choices are known post-diagnosis injections; the report evidence binds their replayed focus images and the B/C batch manifest. This is mechanism evidence, not a blind success rate.</footer>
</main></body></html>"""
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence = {
        "title": "Milestone 15 · Semantic target contract + typed hand",
        "summary_sha256": file_sha256(ARTIFACT / "summary.json"),
        "posthoc_sha256": file_sha256(ARTIFACT / "posthoc.json"),
        "cases": summary["cases"],
        "posthoc": posthoc_payload,
        "real_request_match": {
            "front-center-finish": True,
            "coffee-lower-back-opening": False,
        },
        "development_provenance": _development_provenance(),
        "rendered_assets": asset_records,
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
