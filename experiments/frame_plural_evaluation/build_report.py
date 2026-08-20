#!/usr/bin/env python3
"""Build the large-visual Milestone 30 frame/plural recovery report."""

from __future__ import annotations

import html
import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

from src.harnesses.neuralcad.trace import canonical_sha256, file_sha256

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "experiments/host_frame_recovery/artifacts/m30_host_frame_recovery_v1"
PLURAL = (
    ROOT
    / "experiments/plural_feature_recovery/artifacts/m30_plural_feature_recovery_v1"
)
EVAL = ROOT / "experiments/frame_plural_evaluation/artifacts/m30_frame_plural_v1"
REPORT = ROOT / "reports/frame-plural-recovery-v1"
ASSETS = REPORT / "assets"


def main() -> None:
    if REPORT.exists():
        raise FileExistsError(f"Refusing to replace report: {REPORT}")
    ASSETS.mkdir(parents=True)
    host = _read(HOST / "summary.json")
    plural = _read(PLURAL / "summary.json")
    posthoc = _read(EVAL / "posthoc.json")
    renders = _read(EVAL / "renders/manifest.json")
    score_by_label = {case["label"]: case for case in posthoc["cases"]}
    render_by_label = {case["label"]: case for case in renders["cases"]}
    selected_views = {
        "rope-ring": "right",
        "red-platform-holes": "toprightiso",
    }
    assets = {}
    for label, view in selected_views.items():
        for role in ("source", "candidate", "reference"):
            source = Path(render_by_label[label]["views"][role][view]["path"])
            assets[f"{label}_{role}"] = _copy_asset(f"{label}-{role}", source)
    document = _document(host, plural, score_by_label, assets)
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    evidence: dict[str, Any] = {
        "title": "Milestone 30 · Host-frame and plural-feature recovery",
        "host_summary_sha256": file_sha256(HOST / "summary.json"),
        "plural_summary_sha256": file_sha256(PLURAL / "summary.json"),
        "posthoc_sha256": file_sha256(EVAL / "posthoc.json"),
        "render_manifest_sha256": file_sha256(EVAL / "renders/manifest.json"),
        "host_case_count": host["case_count"],
        "host_candidate_count": host["candidate_count"],
        "plural_candidate_valid": plural["execution_valid"],
        "plural_compiled_step_count": plural["compiled_step_count"],
        "compiler_lines": len(
            (ROOT / "src/harnesses/neuralcad/compiler.py").read_text().splitlines()
        ),
        "assets": {
            relative: file_sha256(REPORT / relative)
            for relative in sorted(assets.values())
        },
    }
    evidence["summary_sha256"] = canonical_sha256(evidence)
    (REPORT / "summary.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(REPORT / "index.html")


def _document(
    host: dict[str, Any],
    plural: dict[str, Any],
    scores: dict[str, dict[str, Any]],
    assets: dict[str, str],
) -> str:
    rope = scores["rope-ring"]
    platform = scores["red-platform-holes"]
    host_rows = "".join(_host_row(record) for record in host["records"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Milestone 30 · Frame and Plural Recovery</title><style>
:root{{--ink:#142638;--muted:#5d6d7c;--line:#c5d1dc;--paper:#edf2f6;--panel:#fff;--blue:#1769e0;--green:#087b63;--amber:#a15c00;--red:#b42318;--violet:#6941c6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 Inter,Segoe UI,Arial,sans-serif}}main{{max-width:1740px;margin:auto;padding:40px 26px 100px}}h1{{font-size:clamp(43px,5vw,72px);line-height:1.02;margin:.14em 0 .26em}}h2{{font-size:32px;margin:0 0 12px}}h3{{font-size:21px;margin:0 0 8px}}p{{max-width:1180px}}.eyebrow{{font-size:12px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:var(--blue)}}.lead{{font-size:21px;max-width:1250px}}.panel{{background:#fff;border:1px solid var(--line);border-radius:16px;padding:26px;margin:22px 0}}.metrics{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:20px 0}}.metric{{border:1px solid var(--line);border-top:6px solid var(--blue);border-radius:10px;padding:14px;background:#f8fafc}}.metric b{{display:block;font-size:29px}}.metric span{{color:var(--muted)}}.request{{font-size:19px;background:#eaf2ff;border-left:7px solid var(--blue);padding:15px 18px;border-radius:8px;margin:15px 0 19px}}.request b{{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.1em;color:#174ea6}}.triple{{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}}figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#f7f9fb}}figure img{{display:block;width:100%;height:500px;object-fit:contain;background:#fff}}figcaption{{padding:12px 14px;background:#fff;color:var(--muted)}}figcaption strong{{display:block;color:var(--ink);font-size:18px}}.finding{{padding:16px 19px;border-left:7px solid var(--blue);background:#edf4ff;border-radius:8px;margin:17px 0}}.good{{border-color:var(--green);background:#eaf8f4}}.warn{{border-color:var(--amber);background:#fff7e6}}.bad{{border-color:var(--red);background:#fff0f0}}.scoregrid{{display:grid;grid-template-columns:repeat(3,1fr);gap:11px;margin:16px 0}}.score{{border:1px solid var(--line);border-radius:9px;padding:13px;background:#f8fafc}}.score b{{font-size:24px;display:block}}.score small{{color:var(--muted)}}.diagram{{width:100%;height:auto;border:1px solid var(--line);border-radius:12px;background:#fbfdff}}table{{width:100%;border-collapse:collapse;margin:18px 0}}th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:#536474}}.priority{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}}.priority>div{{border-top:7px solid var(--blue);background:#f8fafc;border-radius:9px;padding:17px}}.priority b{{font-size:19px;display:block;margin-bottom:5px}}code{{background:#e8edf3;padding:2px 6px;border-radius:4px}}@media(max-width:1100px){{.metrics,.scoregrid{{grid-template-columns:repeat(2,1fr)}}.triple{{grid-template-columns:1fr}}figure img{{height:630px}}.priority{{grid-template-columns:1fr}}}}@media(max-width:700px){{main{{padding:24px 12px 70px}}.metrics,.scoregrid{{grid-template-columns:1fr}}figure img{{height:390px}}}}
</style></head><body><main>
<div class="eyebrow">Milestone 30 · zero-model frozen-plan replays</div><h1>One semantic host.<br>One executable step.</h1><p class="lead">A human view name is not a kernel axis, and a plural semantic target is not a multi-host kernel call. The harness now resolves an explicitly authorized local frame from the selected face normal and lowers plural construction into independent transactional steps.</p>

<section class="panel"><h2>Outcome</h2><div class="metrics"><div class="metric"><b>1 / 4</b><span>host-frame candidates produced</span></div><div class="metric"><b>1 / 1</b><span>plural public replay valid</span></div><div class="metric"><b>8</b><span>host-local platform steps</span></div><div class="metric"><b>0</b><span>model calls in replays</span></div><div class="metric"><b>1,886</b><span>compiler.py lines, down from 1,989</span></div></div><svg class="diagram" viewBox="0 0 1500 330" role="img" aria-label="Frame rebinding and plural lowering"><rect width="1500" height="330" fill="#fbfdff"/><text x="60" y="55" font-size="30" font-weight="700" fill="#142638">Two different compiler problems, two local repairs</text><g transform="translate(80 100)"><rect width="300" height="130" rx="12" fill="#eaf2ff" stroke="#1769e0" stroke-width="5"/><text x="25" y="47" font-size="24" font-weight="700">Declared view: front</text><text x="25" y="84" font-size="21">Selected face normal: +Y</text><text x="25" y="114" font-size="21">Strict alignment fails</text></g><path d="M410 165 H575" stroke="#1769e0" stroke-width="9"/><path d="M575 165 l-28 -18 v36 z" fill="#1769e0"/><g transform="translate(610 100)"><rect width="300" height="130" rx="12" fill="#d9f4ea" stroke="#087b63" stroke-width="5"/><text x="25" y="47" font-size="24" font-weight="700">Resolved frame: top</text><text x="25" y="84" font-size="21">Same semantic host</text><text x="25" y="114" font-size="21">Policy recorded in trace</text></g><g transform="translate(1010 100)"><rect width="390" height="130" rx="12" fill="#f0eaff" stroke="#6941c6" stroke-width="5"/><text x="25" y="45" font-size="24" font-weight="700">1 plural step → 2 host steps</text><text x="25" y="82" font-size="21">Reimport and rebind after each hole</text><text x="25" y="112" font-size="21">Never widen the kernel operation</text></g></svg><div class="finding"><b>Safety boundary.</b> Frame rebinding is opt-in. Strict mode still rejects a genuinely wrong host. Plural lowering applies only to <code>construct_feature</code> with explicit source-frozen candidate groups and matching count.</div></section>

<section class="panel"><h2>Rope Ring: valid construction, alternate placement</h2><div class="request"><b>Full request</b>{html.escape(rope["instruction"])}</div><div class="triple"><figure><a href="{assets["rope-ring_source"]}"><img src="{assets["rope-ring_source"]}" alt="Rope ring source"></a><figcaption><strong>Source</strong>No external rope attachment exists.</figcaption></figure><figure><a href="{assets["rope-ring_candidate"]}"><img src="{assets["rope-ring_candidate"]}" alt="Rope ring candidate"></a><figcaption><strong>Harness candidate</strong>A Ø40/Ø20 × 30 mm ring is centered and embedded into the selected large vertical face.</figcaption></figure><figure><a href="{assets["rope-ring_reference"]}"><img src="{assets["rope-ring_reference"]}" alt="Rope ring reference"></a><figcaption><strong>Human reference · post-hoc</strong>The human instead attaches the ring at the whistle tail.</figcaption></figure></div>{_scores(rope)}<div class="finding warn"><b>Disposition: valid alternate.</b> The candidate satisfies the literal dimensions, connectivity, preserved opening, tangency, parallel-axis, and centering clauses. It does not match the human's unspoken “tail ring” convention, so official similarity metrics decrease.</div></section>

<section class="panel"><h2>Red Platforms: plural lowering executes the delegated design</h2><div class="request"><b>Full request</b>{html.escape(platform["instruction"])}</div><div class="triple"><figure><a href="{assets["red-platform-holes_source"]}"><img src="{assets["red-platform-holes_source"]}" alt="Platform source"></a><figcaption><strong>Source</strong>Two broad platform faces and no distributed relief-hole pattern.</figcaption></figure><figure><a href="{assets["red-platform-holes_candidate"]}"><img src="{assets["red-platform-holes_candidate"]}" alt="Platform candidate"></a><figcaption><strong>Harness candidate</strong>Four Ø6 mm holes per platform, compiled as eight host-local steps.</figcaption></figure><figure><a href="{assets["red-platform-holes_reference"]}"><img src="{assets["red-platform-holes_reference"]}" alt="Platform reference"></a><figcaption><strong>Human reference · post-hoc</strong>The human chooses a much denser pattern.</figcaption></figure></div>{_scores(platform)}<div class="finding good"><b>Disposition: request-valid autonomous choice.</b> The prompt explicitly delegates the amount to the editor. Four holes on each platform are not the human's choice, but they are a complete, symmetric, source-feasible interpretation; the metric penalizes design disagreement rather than missing execution.</div></section>

<section class="panel"><h2>Host-frame replay ledger</h2><table><thead><tr><th>Request</th><th>Frame result</th><th>Terminal result</th><th>Next bottleneck</th></tr></thead><tbody>{host_rows}</tbody></table></section>

<section class="panel"><h2>Next priority</h2><div class="priority"><div><b>Profile-fit recovery</b>Button Pair and Sliding Switch now reach host geometry but their declared profiles exceed the selected bounded faces. Generate two or three size/host variants and retain only contained footprints.</div><div><b>Attachment connectivity</b>Radiator Ports reach ring construction but fail one-solid connectivity. Resolve an attachment face/embedding relation before retrying.</div><div><b>Semantic postconditions</b>Rope Ring proves that deterministic validity cannot decide an implicit mechanical convention. Surface the chosen “centered side ring” assumption in the final response.</div></div><div class="finding good"><b>Recommended next experiment.</b> Run bounded profile-fit variants for Button Pair and Sliding Switch. The compiler and plural execution path no longer need expansion for these cases.</div></section>
</main></body></html>"""


def _host_row(record: dict[str, Any]) -> str:
    if record["execution_valid"] is True:
        result = "valid/complete STEP"
        next_step = "Qualitative placement review"
    else:
        result = str(record["error"])
        next_step = (
            "Bounded profile-size/host variants"
            if "does not fit" in result
            else "Attachment relation and embed-depth variants"
        )
    applied = record["applied_steps"]
    frame = (
        f"{applied[0]['applied_parameters']['declared_reference_view']} → "
        f"{applied[0]['applied_parameters']['resolved_reference_view']}"
        if applied
        else "rebind occurred before later failure"
    )
    return f"""<tr><td><b>{html.escape(record["label"])}</b><br>{html.escape(record["instruction"])}</td><td>{html.escape(frame)}</td><td>{html.escape(result)}</td><td>{html.escape(next_step)}</td></tr>"""


def _scores(case: dict[str, Any]) -> str:
    candidate = case["candidate_scores"]
    source = case["source_scores"]
    labels = (
        ("Diff F1", "diff_f1"),
        ("Volume F1", "volumetric_f1"),
        ("Normalized Chamfer", "normalized_chamfer_similarity"),
    )
    return (
        '<div class="scoregrid">'
        + "".join(
            f'<div class="score"><small>{label}</small><b>{float(candidate[key]):.3f}</b>'
            f"<span>no-edit {float(source[key]):.3f} · Δ "
            f"{float(candidate[key]) - float(source[key]):+.3f}</span></div>"
            for label, key in labels
        )
        + "</div>"
    )


def _copy_asset(name: str, source: Path) -> str:
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = source.read_bytes()
    digest = sha256(payload).hexdigest()[:12]
    destination = ASSETS / f"{name}-{digest}{source.suffix.lower()}"
    shutil.copy2(source, destination)
    return f"assets/{destination.name}"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(path)
    return value


if __name__ == "__main__":
    main()
