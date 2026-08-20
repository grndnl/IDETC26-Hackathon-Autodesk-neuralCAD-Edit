#!/usr/bin/env python3
"""Build three progressive technical HTML reports for Milestone 14."""

from __future__ import annotations

import html
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

from src.harnesses.neuralcad import (
    EditTask,
    build_grounded_view_packet,
    canonical_camera_set,
)
from src.harnesses.neuralcad.trace import file_sha256

from experiments.active_perception.protocol import (
    ROUND_SPECS,
    Round,
    artifact_dir,
    round_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIRS = {
    Round.SCOUT: REPO_ROOT / ROUND_SPECS[Round.SCOUT].report_target,
    Round.FOCUS_CONFIRMATION: REPO_ROOT
    / ROUND_SPECS[Round.FOCUS_CONFIRMATION].report_target,
    Round.GROUNDED_PLANNING: REPO_ROOT
    / ROUND_SPECS[Round.GROUNDED_PLANNING].report_target,
}
CASE_TITLES = {
    "fillet-to-chamfer": "Front-center fillet replacement",
    "coffee-opening": "Coffee-machine lower-back opening",
    "bracket-hole-chamfer": "Bracket hole-edge chamfer",
    "wheel-slot-fillet": "Scrolling-wheel slot fillet",
    "all-edge-rounds": "All-edge rounds",
}
CASE_ORDER = tuple(CASE_TITLES)
GLOBAL_CAMERAS = {
    "fillet-to-chamfer": ("top", "front"),
    "coffee-opening": ("right", "back"),
    "bracket-hole-chamfer": ("toprightiso", "top"),
    "wheel-slot-fillet": ("toprightiso", "top"),
    "all-edge-rounds": ("toprightiso", "front"),
}
M13_REFERENCE_IMAGES = {
    "fillet-to-chamfer": REPO_ROOT
    / "reports/finish-generalization-v1/assets/fillet-to-chamfer-toprightiso.png",
    "coffee-opening": REPO_ROOT
    / "reports/finish-generalization-v1/assets/coffee-opening-back.png",
    "bracket-hole-chamfer": REPO_ROOT
    / "reports/finish-generalization-v1/assets/bracket-hole-chamfer-toprightiso.png",
}


def _load_manifest(round_id: Round) -> dict[str, Any]:
    path = artifact_dir(REPO_ROOT, ROUND_SPECS[round_id]) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _cases(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {case["label"]: case for case in manifest["cases"]}


def _source_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _copy_asset(source: Path, report_dir: Path, name: str) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination = report_dir / "assets" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return f"assets/{name}"


def _global_assets(
    case: dict[str, Any],
    report_dir: Path,
) -> list[tuple[str, str]]:
    wanted = GLOBAL_CAMERAS[case["label"]]
    by_name = {view["name"]: view for view in case["global_views"]}
    assets = []
    for name in wanted:
        view = by_name[name]
        asset = _copy_asset(
            _source_path(view["grounded_path"]),
            report_dir,
            f"{case['label']}-global-{name}.png",
        )
        assets.append((asset, f"Global source view: world camera {name}."))
    return assets


def _focus_assets(
    case: dict[str, Any],
    report_dir: Path,
    *,
    prefix: str,
    reused_from: str | None = None,
) -> list[tuple[str, str]]:
    assets = []
    for index, view in enumerate(case.get("focus_views", ()), start=1):
        source = _source_path(view["image_path"])
        asset = _copy_asset(
            source,
            report_dir,
            f"{case['label']}-{prefix}-{index:02d}.png",
        )
        provenance = (
            f" Reused frozen {reused_from} source evidence; SHA-256 "
            f"{file_sha256(source)[:12]}…."
            if reused_from is not None
            else ""
        )
        assets.append(
            (
                asset,
                f"{view['name']}: candidate groups "
                f"{', '.join(view['group_ids'])}.{provenance}",
            )
        )
    return assets


def _reference_asset(
    label: str,
    report_dir: Path,
) -> tuple[str, str] | None:
    source = M13_REFERENCE_IMAGES.get(label)
    if source is None:
        return None
    return (
        _copy_asset(source, report_dir, f"{label}-m13-reference.png"),
        "POST-HOC M13 source / candidate / human-reference comparison; not shown to the model.",
    )


def _provider_input_paths(case: dict[str, Any]) -> list[Path]:
    paths: list[Path] = []
    for raw_record in case.get("provider_calls", ()):
        record_path = _source_path(raw_record)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        paths.extend(Path(raw).resolve() for raw in record.get("image_paths", ()))
    return paths


def _provider_records(case: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        json.loads(_source_path(raw).read_text(encoding="utf-8"))
        for raw in case.get("provider_calls", ())
    ]


def _planner_input_paths(case: dict[str, Any]) -> list[Path]:
    raw_trace = case.get("trace_dir")
    if not isinstance(raw_trace, str):
        return []
    trace_dir = _source_path(raw_trace)
    paths: list[Path] = []
    for record_path in sorted(trace_dir.glob("**/*_planner_model_call_*.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        paths.extend(Path(raw).resolve() for raw in record.get("image_paths", ()))
    return paths


def _planner_records(case: dict[str, Any]) -> list[dict[str, Any]]:
    raw_trace = case.get("trace_dir")
    if not isinstance(raw_trace, str):
        return []
    trace_dir = _source_path(raw_trace)
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(trace_dir.glob("**/*_planner_model_call_*.json"))
    ]


def _input_contact_sheet(
    paths: list[Path],
    report_dir: Path,
    *,
    label: str,
    prefix: str,
) -> str:
    if not paths:
        return (
            '<p class="input-ledger"><b>Model-input ledger:</b> no model call '
            "was made at this stage.</p>"
        )
    figures = []
    for index, path in enumerate(paths, start=1):
        asset = _copy_asset(
            path,
            report_dir,
            f"{label}-{prefix}-model-input-{index:02d}.png",
        )
        figures.append(
            f'<figure><img loading="lazy" src="{html.escape(asset)}" '
            f'alt="Model input {index}"><figcaption>Input {index:02d} · '
            f"SHA-256 {file_sha256(path)[:12]}…</figcaption></figure>"
        )
    return (
        f'<details class="input-ledger"><summary>Complete model-input contact '
        f'sheet · {len(paths)} images</summary><div class="contact-grid">'
        + "".join(figures)
        + "</div></details>"
    )


def _figure_grid(assets: list[tuple[str, str]]) -> str:
    return (
        '<div class="visual-grid">'
        + "".join(
            (
                f'<figure><img loading="lazy" src="{html.escape(path)}" '
                f'alt="{html.escape(caption)}">'
                f"<figcaption>{html.escape(caption)}</figcaption></figure>"
            )
            for path, caption in assets
        )
        + "</div>"
    )


def _request(text: str) -> str:
    return (
        '<div class="request"><span>Full human request</span>'
        f"<p>{html.escape(text)}</p></div>"
    )


def _tag(text: str, tone: str = "neutral") -> str:
    return f'<span class="tag {tone}">{html.escape(text)}</span>'


def _metric(value: str, label: str) -> str:
    return f'<div class="metric"><b>{html.escape(value)}</b><span>{html.escape(label)}</span></div>'


def _pipeline(nodes: tuple[tuple[str, str], ...]) -> str:
    parts = []
    for index, (title, detail) in enumerate(nodes):
        if index:
            parts.append('<div class="arrow">→</div>')
        parts.append(
            '<div class="pipe-node">'
            f"<b>{html.escape(title)}</b><span>{html.escape(detail)}</span></div>"
        )
    return '<div class="pipeline">' + "".join(parts) + "</div>"


def _page(title: str, kicker: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
:root{{--ink:#0f172a;--muted:#475569;--line:#cbd5e1;--panel:#fff;--bg:#f1f5f9;--blue:#2563eb;--green:#047857;--amber:#b45309;--red:#b91c1c}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
header{{background:#0b1220;color:white;padding:58px max(5vw,32px) 46px}} header .kicker{{color:#93c5fd;font-weight:800;letter-spacing:.12em;text-transform:uppercase;font-size:14px}} header h1{{font-size:clamp(38px,5vw,68px);line-height:1.03;margin:12px 0 16px;max-width:1200px}} header p{{max-width:1050px;color:#cbd5e1;font-size:20px;margin:0}}
main{{max-width:1500px;margin:0 auto;padding:40px 28px 90px}} section,article{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:28px;margin:0 0 28px;box-shadow:0 10px 28px rgba(15,23,42,.06)}}
h2{{font-size:30px;margin:0 0 12px}} h3{{font-size:21px;margin:22px 0 8px}} p{{margin:8px 0 14px}} .metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin-bottom:28px}} .metric{{background:#e2e8f0;border-radius:12px;padding:18px}} .metric b{{display:block;font-size:34px;line-height:1.1}} .metric span{{display:block;color:var(--muted);margin-top:5px}}
.pipeline{{display:flex;align-items:stretch;gap:14px;overflow-x:auto;padding:18px 0}} .pipe-node{{min-width:220px;flex:1;border:2px solid #93c5fd;background:#eff6ff;border-radius:14px;padding:22px}} .pipe-node b{{display:block;font-size:20px}} .pipe-node span{{display:block;color:#334155;margin-top:8px}} .arrow{{font-size:36px;display:flex;align-items:center;color:var(--blue)}}
.tag{{display:inline-block;background:#e2e8f0;border-radius:999px;padding:5px 11px;margin:0 7px 8px 0;font-size:14px;font-weight:750}} .tag.good{{background:#d1fae5;color:#065f46}} .tag.warn{{background:#fef3c7;color:#92400e}} .tag.bad{{background:#fee2e2;color:#991b1b}} .request{{border-left:6px solid var(--blue);background:#eff6ff;padding:17px 20px;margin:22px 0 18px}} .request span{{font-size:13px;text-transform:uppercase;letter-spacing:.1em;font-weight:850;color:#1d4ed8}} .request p{{font-size:20px;line-height:1.45;margin:7px 0 0}}
.visual-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(520px,100%),1fr));gap:22px;margin:0 0 20px}} figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#f8fafc}} figure img{{display:block;width:100%;height:auto;max-height:900px;object-fit:contain;background:white}} figcaption{{padding:12px 15px;color:var(--muted);font-size:14px;border-top:1px solid var(--line)}}
.input-ledger{{display:block;margin:18px 0;padding:14px 16px;border:1px dashed #94a3b8;border-radius:10px;background:#f8fafc}} .input-ledger summary{{cursor:pointer;font-weight:800}} .contact-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:14px}} .contact-grid figure img{{height:170px;object-fit:contain}} .contact-grid figcaption{{font-size:12px;padding:8px}}
.finding{{border-radius:12px;padding:18px 20px;margin:16px 0;background:#f8fafc;border:1px solid var(--line)}} .finding.good{{border-left:6px solid var(--green)}} .finding.warn{{border-left:6px solid var(--amber)}} .finding.bad{{border-left:6px solid var(--red)}} .finding b{{font-size:18px}} .matrix{{display:grid;grid-template-columns:180px repeat(4,1fr);border:1px solid var(--line);border-radius:12px;overflow:hidden}} .matrix>*{{padding:12px;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}} .matrix .head{{background:#e2e8f0;font-weight:800}} code{{background:#e2e8f0;padding:2px 6px;border-radius:5px}} footer{{color:var(--muted);font-size:14px;padding:20px 0}}
@media(max-width:760px){{.arrow{{display:none}}.pipeline{{flex-direction:column}}.matrix{{display:block}}header{{padding:40px 24px}}main{{padding:24px 14px}}section,article{{padding:20px}}}}
</style></head><body><header><div class="kicker">{html.escape(kicker)}</div><h1>{html.escape(title)}</h1><p>Post-diagnosis mechanism replay. Ground-truth group labels were already known from M13; these five cases test the harness mechanism and are not a blind accuracy estimate.</p></header><main>{body}<footer>Milestone 14 · source-only active perception before planning · report inputs and copied assets are bound by SHA-256 in evidence.json.</footer></main></body></html>"""


def _write_report(
    round_id: Round,
    title: str,
    kicker: str,
    body: str,
    manifest: dict[str, Any],
) -> None:
    report_dir = REPORT_DIRS[round_id]
    if (report_dir / "index.html").exists() or (report_dir / "evidence.json").exists():
        raise FileExistsError(f"Refusing to overwrite report: {report_dir}")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "index.html").write_text(
        _page(title, kicker, body),
        encoding="utf-8",
    )
    evidence = _report_evidence(round_id, manifest)
    (report_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _report_evidence(
    round_id: Round,
    manifest: dict[str, Any],
    *,
    upstream: tuple[Round, ...] = (),
) -> dict[str, Any]:
    report_dir = REPORT_DIRS[round_id]
    manifest_path = artifact_dir(REPO_ROOT, ROUND_SPECS[round_id]) / "manifest.json"
    if round_id == Round.SCOUT:
        input_counts = {
            case["label"]: len(_provider_input_paths(case))
            for case in manifest["cases"]
        }
    elif round_id == Round.FOCUS_CONFIRMATION:
        input_counts = {
            case["label"]: len(_provider_input_paths(case))
            for case in manifest["cases"]
        }
    else:
        input_counts = {
            case["label"]: len(_planner_input_paths(case)) for case in manifest["cases"]
        }
    call_records = {
        case["label"]: (
            _planner_records(case)
            if round_id == Round.GROUNDED_PLANNING
            else _provider_records(case)
        )
        for case in manifest["cases"]
    }
    upstream_evidence = {}
    for upstream_round in upstream:
        path = artifact_dir(REPO_ROOT, ROUND_SPECS[upstream_round]) / "manifest.json"
        upstream_evidence[upstream_round.value] = {
            "path": str(path.relative_to(REPO_ROOT)),
            "file_sha256": file_sha256(path),
        }
    implementation_paths = (
        REPO_ROOT / "src/harnesses/neuralcad/active_perception.py",
        REPO_ROOT / "src/harnesses/neuralcad/active_perception_models.py",
        REPO_ROOT / "src/harnesses/neuralcad/focused_views.py",
        REPO_ROOT / "src/harnesses/neuralcad/runner.py",
        REPO_ROOT / "experiments/active_perception/protocol.py",
        REPO_ROOT / "experiments/active_perception/run_experiment.py",
        REPO_ROOT / "experiments/active_perception/build_reports.py",
    )
    return {
        "round": round_id.value,
        "manifest_path": str(manifest_path.relative_to(REPO_ROOT)),
        "manifest_file_sha256": file_sha256(manifest_path),
        "manifest_canonical_sha256": _json_sha(manifest),
        "manifest": manifest,
        "observed_model_input_count_by_case": input_counts,
        "model_call_records_by_case": call_records,
        "raw_manifest_declared_image_budget": manifest["protocol"]["image_budget"],
        "corrected_protocol_image_budget": round_payload(ROUND_SPECS[round_id])[
            "image_budget"
        ],
        "protocol_accounting_note": (
            "The frozen run manifest retained a stale scaffold image-budget declaration. "
            "Observed provider-call records are authoritative for this report; no "
            "static-versus-active cost comparison is claimed."
        ),
        "run_provenance_limitation": (
            "The paid replay ran in a dirty pre-commit worktree whose git diff hash "
            "omitted then-untracked files. Round 3 run.json preserves the aggregate "
            "harness-code hash, but the manifest alone cannot reconstruct the exact "
            "experiment driver. Treat this as development evidence, not a bit-for-bit "
            "benchmark release."
        ),
        "current_report_source_sha256": {
            str(path.relative_to(REPO_ROOT)): file_sha256(path)
            for path in implementation_paths
        },
        "upstream_manifests": upstream_evidence,
        "asset_sha256": {
            str(path.relative_to(report_dir)): file_sha256(path)
            for path in sorted((report_dir / "assets").glob("**/*"))
            if path.is_file()
        },
    }


def _build_round1(manifest: dict[str, Any]) -> None:
    report_dir = REPORT_DIRS[Round.SCOUT]
    cases = _cases(manifest)
    body = '<div class="metrics">'
    body += _metric("5 / 5", "oracle target retained in shortlist")
    body += _metric("3", "multi-candidate cases sent to focus")
    body += _metric("2", "single-group controls resolved immediately")
    body += _metric("5", "paid target-only VLM calls") + "</div>"
    body += "<section><h2>What Round 1 tested</h2>"
    body += _pipeline(
        (
            ("Seven global views", "Static full-object evidence with source markers"),
            ("Target-only scout", "No CAD plan and no operation choice"),
            ("Top-3 shortlist", "Retain uncertainty instead of forcing one target"),
            ("Camera request", "Ask the renderer to inspect only those groups"),
        )
    )
    body += '<div class="finding good"><b>Result:</b> the scout retained the post-hoc target in every case. The old monolithic planner chose TG01 for Front-center; the isolated scout ranked the actual TG03 first.</div>'
    body += '<div class="finding warn"><b>Self-review:</b> the first focus renderer only enlarged a canonical crop. On Front-center it enlarged an edge-on view and the labels, not the useful geometry. Round 2 therefore replaces crop-only focus with target-axis / target-normal cameras.</div></section>'
    body += '<section><h2>Input-accounting and provenance correction</h2><div class="finding warn"><b>Observed input:</b> every scout call received all seven global images. The frozen manifest retained an earlier 2-global + 3-focus scaffold declaration; that declaration is wrong for the run. This report uses provider-call records as authority and makes no static-versus-active visual-cost comparison.</div><p>The paid replay also ran before the new files were committed, so its dirty-worktree hash omitted then-untracked files. Round 3 retains an aggregate harness-code hash, but these artifacts are development evidence rather than a bit-for-bit benchmark release.</p></section>'
    for label in CASE_ORDER:
        case = cases[label]
        assets = _global_assets(case, report_dir)
        if case.get("focus_views"):
            assets.extend(_focus_assets(case, report_dir, prefix="crop-request")[:1])
        tags = _tag(case["outcome"], "good" if case["contains_oracle"] else "bad")
        tags += _tag("shortlist: " + ", ".join(case["shortlist_group_ids"]))
        body += f"<article><h2>{html.escape(CASE_TITLES[label])}</h2>{tags}"
        body += _request(case["instruction"])
        body += _figure_grid(assets)
        body += _input_contact_sheet(
            _provider_input_paths(case),
            report_dir,
            label=label,
            prefix="r1",
        )
        body += (
            '<div class="finding good"><b>Scout decision:</b> '
            + html.escape(case["rationale"])
            + "</div>"
        )
        body += (
            "<p><b>Post-hoc check:</b> oracle "
            + html.escape(", ".join(case["oracle_group_ids"]))
            + (" was retained." if case["contains_oracle"] else " was missed.")
            + "</p></article>"
        )
    _write_report(
        Round.SCOUT,
        "Round 1 — Can a target-only scout find where to look?",
        "Active perception · global scout",
        body,
        manifest,
    )


def _build_round2(manifest: dict[str, Any]) -> None:
    report_dir = REPORT_DIRS[Round.FOCUS_CONFIRMATION]
    cases = _cases(manifest)
    body = '<div class="metrics">'
    body += _metric("3", "unique confirmations")
    body += _metric("2", "honest ambiguous confirmations")
    body += _metric("1", "unique but wrong confirmation")
    body += _metric("3", "paid confirmation calls") + "</div>"
    body += "<section><h2>Round 1 changed the design</h2>"
    body += _pipeline(
        (
            ("Scout shortlist", "Only 1–3 source-frozen groups survive"),
            ("Read local geometry", "Cylinder/torus axis, plane or surface normal"),
            (
                "Aim + crop",
                "One face-on and one oblique orientation, then a local crop",
            ),
            ("Contrastive confirm", "Choose one group or remain ambiguous"),
        )
    )
    body += '<div class="finding good"><b>Visibility fixed:</b> Front-center is now face-on, with TG anchors on different physical surfaces and a global context inset.</div>'
    body += '<div class="finding bad"><b>Semantic identity not fixed:</b> the model still chose TG01 while the human edit changed TG03. Better camera evidence removed an imaging defect but did not supply the human author’s hidden notion of “front-center.”</div>'
    body += '<div class="finding warn"><b>Next change:</b> Round 3 adds a cross-stage consistency gate. A confident focus answer cannot execute if it contradicts the scout’s first choice; ambiguity becomes a typed stop, not a guessed edit.</div></section>'
    body += "<section><h2>Observed model inputs</h2><p>Each of the three contrastive confirmation calls received exactly two target-oriented crop boards. Wheel and All-edge already had one source-frozen group, so they used deterministic passthrough and made no second VLM call.</p></section>"
    for label in CASE_ORDER:
        case = cases[label]
        assets = _focus_assets(case, report_dir, prefix="target-aligned")
        reference = _reference_asset(label, report_dir)
        if reference is not None:
            assets.append(reference)
        tone = (
            "good"
            if case["exact_oracle"]
            else ("warn" if case["outcome"] == "ambiguous" else "bad")
        )
        tags = _tag(case["outcome"], tone)
        tags += _tag("selected: " + ", ".join(case["selected_group_ids"]))
        body += f"<article><h2>{html.escape(CASE_TITLES[label])}</h2>{tags}"
        body += _request(case["instruction"])
        body += _figure_grid(assets)
        body += _input_contact_sheet(
            _provider_input_paths(case),
            report_dir,
            label=label,
            prefix="r2",
        )
        body += f'<div class="finding {tone}"><b>Confirmation:</b> {html.escape(case["rationale"])}</div>'
        if label == "fillet-to-chamfer":
            body += "<p><b>Interpretation:</b> this is a false-confidence eye failure, not a kernel result. No CAD edit has run in this round.</p>"
        elif label == "coffee-opening":
            body += "<p><b>Interpretation:</b> the target camera shows the surfaces, but the source model does not encode which casing side the requester calls “back.”</p>"
        elif label == "bracket-hole-chamfer":
            body += "<p><b>Interpretation:</b> the two hole families are visible. Choosing the lug holes requires mechanical-role prior, not a sharper image.</p>"
        body += "</article>"
    _write_report(
        Round.FOCUS_CONFIRMATION,
        "Round 2 — Does a target-aligned camera resolve the shortlist?",
        "Active perception · focused confirmation",
        body,
        manifest,
    )


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    return (
        ImageFont.truetype(str(path), size)
        if path.is_file()
        else ImageFont.load_default()
    )


def _difference_board(
    source: Path,
    candidate: Path,
    destination: Path,
) -> None:
    source_image = Image.open(source).convert("RGB")
    candidate_image = Image.open(candidate).convert("RGB")
    if source_image.size != candidate_image.size:
        raise ValueError("Difference-board renders must have identical dimensions")
    difference = ImageChops.difference(source_image, candidate_image)
    gray = ImageOps.grayscale(difference)
    mask = gray.point(lambda value: 255 if value > 8 else 0)
    ImageDraw.Draw(mask).rectangle((0, 0, mask.width, 70), fill=0)
    raw_bbox = mask.getbbox()
    if raw_bbox is None:
        raw_bbox = (0, 70, source_image.width, source_image.height)
    x0, y0, x1, y1 = raw_bbox
    margin = max(55, round(max(x1 - x0, y1 - y0) * 0.45))
    x0 = max(0, x0 - margin)
    y0 = max(70, y0 - margin)
    x1 = min(source_image.width, x1 + margin)
    y1 = min(source_image.height, y1 + margin)
    crop_box = (x0, y0, x1, y1)

    panel_size = 720
    header = 64
    board = Image.new("RGB", (panel_size * 3, panel_size + header), "#e2e8f0")
    draw = ImageDraw.Draw(board)
    difference_crop = gray.crop(crop_box).resize(
        (panel_size, panel_size), Image.Resampling.LANCZOS
    )
    heat_mask = difference_crop.point(lambda value: min(255, value * 7))
    heat = Image.new("RGB", (panel_size, panel_size), "white")
    heat.paste(Image.new("RGB", heat.size, "#ef4444"), mask=heat_mask)
    for index, (image, title, color) in enumerate(
        (
            (source_image.crop(crop_box), "SOURCE CLOSE-UP", "#1d4ed8"),
            (candidate_image.crop(crop_box), "EXECUTED CANDIDATE", "#047857"),
            (heat, "AMPLIFIED RENDER DIFFERENCE", "#b91c1c"),
        )
    ):
        image = image.copy()
        image.thumbnail((panel_size, panel_size), Image.Resampling.LANCZOS)
        x = index * panel_size + (panel_size - image.width) // 2
        y = header + (panel_size - image.height) // 2
        board.paste(image, (x, y))
        draw.rectangle(
            (index * panel_size, 0, (index + 1) * panel_size, header), fill=color
        )
        draw.text((index * panel_size + 24, 16), title, fill="white", font=_font(28))
    destination.parent.mkdir(parents=True, exist_ok=True)
    board.save(destination)


def _wheel_execution_asset(
    r1_case: dict[str, Any],
    r3_case: dict[str, Any],
    report_dir: Path,
) -> tuple[str, str]:
    source_top = next(
        _source_path(view["plain_path"])
        for view in r1_case["global_views"]
        if view["name"] == "top"
    )
    candidate_step = _source_path(r3_case["output_step"])
    _copy_asset(
        candidate_step,
        report_dir,
        "wheel-slot-executed-candidate.step",
    )
    with tempfile.TemporaryDirectory(prefix="neuralcad-r3-report-") as raw:
        render_dir = Path(raw) / "candidate"
        packet = build_grounded_view_packet(
            EditTask(
                request_id=r3_case["request_id"],
                instruction=r3_case["instruction"],
                step_path=candidate_step,
            ),
            canonical_camera_set(),
            render_dir,
            marker_mode="none",
            width=1200,
            height=1200,
        )
        candidate_top = next(
            Path(view.plain_path)
            for view in packet.views
            if view.camera.spec.name == "top"
        )
        destination = report_dir / "assets" / "wheel-slot-execution-comparison.png"
        _difference_board(source_top, candidate_top, destination)
    return (
        "assets/wheel-slot-execution-comparison.png",
        "Matched top-view close-up and amplified render difference. The deterministic trace, not pixel color, confirms all 12 slot edges received the exact R2 fillet.",
    )


def _build_round3(
    manifest: dict[str, Any],
    round1: dict[str, Any],
    round2: dict[str, Any],
) -> None:
    report_dir = REPORT_DIRS[Round.GROUNDED_PLANNING]
    cases = _cases(manifest)
    r1_cases = _cases(round1)
    r2_cases = _cases(round2)
    report_dir.mkdir(parents=True)
    wheel_comparison = _wheel_execution_asset(
        r1_cases["wheel-slot-fillet"],
        cases["wheel-slot-fillet"],
        report_dir,
    )
    body = '<div class="metrics">'
    body += _metric("3", "stopped before planner")
    body += _metric("1", "complete typed execution")
    body += _metric("1", "deterministic kernel failure")
    body += _metric("0", "wrong-target edits published") + "</div>"
    body += "<section><h2>The closed loop</h2>"
    body += _pipeline(
        (
            ("Global scout", "First target ranking from full-object views"),
            ("Focused confirm", "Second target decision from aimed cameras"),
            ("Consistency gate", "Disagreement or non-unique answer stops"),
            (
                "Constrained planner",
                "Only the stable group remains in candidate metadata",
            ),
            ("Typed executor", "Kernel result is checked independently"),
        )
    )
    body += '<div class="finding good"><b>Main result:</b> active perception is useful as a target gate, not as a guarantee that a VLM can recover unstated mechanical intent. In this replay it withheld three unstable targets while allowing the wheel-slot control to execute.</div>'
    body += '<div class="finding warn"><b>Observed planner input:</b> the two stable cases each sent seven frozen global views plus two reused Round 2 focus views (nine images). The three unstable cases stopped before any planner call. The raw manifest retained an obsolete five-image scaffold budget; no visual-cost comparison is claimed.</div>'
    body += '<div class="matrix"><div class="head">Case</div><div class="head">Eye</div><div class="head">Planner</div><div class="head">Hand</div><div class="head">Conclusion</div>'
    rows = (
        (
            "Front-center",
            "unstable TG03→TG01",
            "not called",
            "not called",
            "visual confidence is not target truth",
        ),
        (
            "Coffee opening",
            "TG09/TG11 ambiguous",
            "not called",
            "known nonplanar gap",
            "orientation semantics + hand",
        ),
        (
            "Bracket holes",
            "TG01/TG02 ambiguous",
            "not called",
            "capable",
            "mechanical prior missing",
        ),
        ("Wheel slot", "stable TG01", "correct", "executed 12/12", "full loop works"),
        ("All edges", "stable TG01", "correct", "kernel failed", "hand/kernel ceiling"),
    )
    for row in rows:
        body += "".join(f"<div>{html.escape(cell)}</div>" for cell in row)
    body += "</div></section>"
    for label in CASE_ORDER:
        case = cases[label]
        if label == "wheel-slot-fillet":
            assets = _focus_assets(
                r2_cases[label],
                report_dir,
                prefix="r3-focus",
                reused_from="Round 2",
            )[:1]
            assets.append(wheel_comparison)
        else:
            assets = _focus_assets(
                r2_cases[label],
                report_dir,
                prefix="r3-focus",
                reused_from="Round 2",
            )
        tone = (
            "good"
            if case["status"] == "executed"
            else "warn"
            if case["status"] == "localization_ambiguous"
            else "bad"
        )
        tags = _tag(case["status"], tone)
        tags += _tag(case["consensus_rule"])
        body += f"<article><h2>{html.escape(CASE_TITLES[label])}</h2>{tags}"
        body += _request(case["instruction"])
        body += _figure_grid(assets)
        body += _input_contact_sheet(
            _planner_input_paths(case),
            report_dir,
            label=label,
            prefix="r3-planner",
        )
        if case["status"] == "localization_ambiguous":
            body += f'<div class="finding warn"><b>Stopped at eye/grounding:</b> {html.escape(case["error"])}</div>'
        elif case["status"] == "executed":
            body += '<div class="finding good"><b>Executed:</b> the focused group was the only candidate supplied to planning; the planner selected it, emitted <code>fillet_edges</code>, and the typed executor completed the exact target set. The integrated harness now also rejects selectors that bypass this group; that guard was added after this replay. <a href="assets/wheel-slot-executed-candidate.step">Download the executed STEP.</a></div>'
        else:
            body += f'<div class="finding bad"><b>Stopped at hand/kernel:</b> {html.escape(case["error"] or "Execution failed")}</div>'
        body += "</article>"
    body += '<section><h2>What to build next</h2><div class="finding good"><b>P1 — semantic target contracts:</b> ask one compact clarification when “front-center,” “back,” or “hole edges” remains unstable; include mechanical-role choices such as lug holes versus mounting holes.</div><div class="finding warn"><b>P2 — hand breadth:</b> add nonplanar profile attachment/cut and plane+cone inverse-finish reconstruction. Active vision cannot rescue a target that the executor cannot modify.</div><div class="finding"><b>P3 — camera follow-up:</b> keep target-axis/normal views and add group-isolated contrast panels only for concentric or overlapping candidates. Do not spend another global seven-view call.</div><p>The next broad experiment should freeze these three typed outcomes—stable, ambiguous, unsupported—and run them on untouched requests. The current five cases are development evidence, not a held-out success rate.</p></section>'
    evidence = _report_evidence(
        Round.GROUNDED_PLANNING,
        manifest,
        upstream=(Round.SCOUT, Round.FOCUS_CONFIRMATION),
    )
    (report_dir / "index.html").write_text(
        _page(
            "Round 3 — Gate unstable targets, then execute the stable ones",
            "Active perception · consensus-gated CAD loop",
            body,
        ),
        encoding="utf-8",
    )
    (report_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _json_sha(value: object) -> str:
    import hashlib

    payload = json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def main() -> None:
    if Path.cwd().resolve() != REPO_ROOT:
        raise RuntimeError(f"Run from repository root: {REPO_ROOT}")
    round1 = _load_manifest(Round.SCOUT)
    round2 = _load_manifest(Round.FOCUS_CONFIRMATION)
    round3 = _load_manifest(Round.GROUNDED_PLANNING)
    for report_dir in REPORT_DIRS.values():
        if report_dir.exists():
            raise FileExistsError(f"Refusing to overwrite report: {report_dir}")
    _build_round1(round1)
    _build_round2(round2)
    _build_round3(round3, round1, round2)
    for report_dir in REPORT_DIRS.values():
        print(report_dir / "index.html")


if __name__ == "__main__":
    main()
