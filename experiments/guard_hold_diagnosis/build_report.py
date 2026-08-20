"""Build the visual explanation of eleven holds and the fillet failure."""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = (
    REPO_ROOT
    / "experiments/guard_hold_diagnosis/artifacts"
    / "milestone20b_guard_hold_fillet_diagnosis_v1"
)
REPORT = REPO_ROOT / "reports/guard-hold-fillet-diagnosis-v1"
ASSETS = REPORT / "assets"

GROUP_LABELS = {
    "design_choice": "Needs a bounded design choice",
    "semantic_grounding": "Target or reference relation is not locked",
    "missing_hand": "CAD hand is missing",
}
GROUP_CLASSES = {
    "design_choice": "choice",
    "semantic_grounding": "grounding",
    "missing_hand": "hand",
}
IMAGE_NAMES = {
    "Platform lightening-hole pattern": "platform.png",
    "Spanner cutout shallowing": "spanner.png",
    "Bearing pin": "bearing.png",
    "Missing blade-edge radius": "blade.png",
    "Opposite contour-matched covers": "covers.png",
    "Nozzle threaded-end shortening": "nozzle.png",
    "Whistle opposite-side rounding": "whistle.png",
    "Bracket hole-edge chamfers": "bracket.png",
    "Front black-lever extension": "lever.png",
    "Front-panel button pair": "buttons.png",
    "Coffee-machine lower-back opening": "coffee.png",
}
FILLET_IMAGES = {
    "all-edge-source.png": (
        "reports/intent-repair-batch-c-v1/assets/all-edge-source.png"
    ),
    "all-edge-failures.png": (
        "reports/intent-repair-batch-c-v1/assets/all-edge-failures.png"
    ),
}


def _load() -> dict[str, Any]:
    value = json.loads((ARTIFACT / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Milestone 20B summary must be an object")
    return value


def _copy(source_path: str, name: str) -> str:
    source = Path(source_path)
    if not source.is_absolute():
        source = REPO_ROOT / source
    destination = ASSETS / name
    shutil.copy2(source, destination)
    return f"assets/{name}"


def _request_block(instruction: str) -> str:
    return (
        '<div class="request"><span>FULL REQUEST</span><p>'
        + html.escape(instruction)
        + "</p></div>"
    )


def _case_cards(holds: list[dict[str, Any]], images: dict[str, str]) -> str:
    cards: list[str] = []
    for index, item in enumerate(holds, start=1):
        group = item["group"]
        cards.append(
            f"""
<article class="case-card {GROUP_CLASSES[group]}">
  <div class="case-heading"><span>{index:02d}</span><div><small>{html.escape(GROUP_LABELS[group])}</small><h3>{html.escape(item["label"])}</h3></div></div>
  {_request_block(item["instruction"])}
  <div class="case-layout">
    <figure><img src="{images[item["label"]]}" alt="Source CAD context for {html.escape(item["label"])}"><figcaption>Source CAD context from the prior frozen evidence</figcaption></figure>
    <div class="three-step">
      <div class="known"><b>1 · The system already knows</b><p>{html.escape(item["system_knows"])}</p></div>
      <div class="blocked"><b>2 · Exact blocker</b><p>{html.escape(item["specific_blocker"])}</p></div>
      <div class="unlock"><b>3 · What unlocks execution</b><p>{html.escape(item["unlock"])}</p></div>
    </div>
  </div>
</article>
""".strip()
        )
    return "\n".join(cards)


def _retry_rows(attempts: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for index, attempt in enumerate(attempts, start=1):
        radius = float(attempt["parameters"]["radius_mm"])
        rows.append(
            "<tr>"
            f"<td>{index}</td><td>{radius:.6f} mm</td>"
            '<td><span class="fail-pill">FAILED</span></td>'
            f"<td>{html.escape(str(attempt['error']))}</td>"
            "</tr>"
        )
    return "".join(rows)


def _sweep_rows(sweep: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for item in sweep:
        valid = bool(item["valid"])
        status = "VALID" if valid else "FAILED / INVALID"
        css_class = "pass-pill" if valid else "fail-pill"
        error = item["error"] or "valid one-solid fillet result"
        rows.append(
            "<tr>"
            f"<td>{float(item['radius_mm']):.6f} mm</td>"
            f'<td><span class="{css_class}">{status}</span></td>'
            f"<td>{html.escape(str(error))}</td>"
            "</tr>"
        )
    return "".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if REPORT.exists():
        if not args.replace:
            raise FileExistsError(f"Refusing to replace frozen report: {REPORT}")
        shutil.rmtree(REPORT)
    ASSETS.mkdir(parents=True)

    summary = _load()
    holds = summary["holds"]
    counts = summary["hold_group_counts"]
    fillet = summary["fillet_diagnostic"]
    images = {
        item["label"]: _copy(item["image_source"], IMAGE_NAMES[item["label"]])
        for item in holds
    }
    for name, source in FILLET_IMAGES.items():
        _copy(source, name)
    shutil.copy2(ARTIFACT / "summary.json", REPORT / "evidence.json")

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Why Eleven Guards Stop — and Why R0.2 Still Fails</title>
<style>
:root{{--ink:#17212b;--muted:#5e6b76;--line:#c9d3dc;--panel:#f4f7f9;--choice:#b16800;--ground:#2166d1;--hand:#7b42a8;--bad:#b42318;--good:#087a55}}
*{{box-sizing:border-box}} body{{margin:0;background:#e7edf1;color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}} main{{max-width:1500px;margin:auto;background:#fff;min-height:100vh;padding:56px 66px 100px}}
h1{{font-size:48px;line-height:1.06;margin:0 0 16px;max-width:1100px}} h2{{font-size:31px;margin:66px 0 20px;border-top:3px solid var(--ink);padding-top:18px}} h3{{font-size:24px;margin:3px 0 0}} p{{max-width:1080px}} .lede{{font-size:22px;color:#354554;max-width:1150px}}
.headline{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:34px 0}} .metric{{border:1px solid var(--line);border-top:8px solid var(--accent);border-radius:12px;padding:22px;background:var(--panel)}} .metric strong{{font-size:43px;display:block}} .metric span{{color:var(--muted)}} .choice{{--accent:var(--choice)}} .grounding{{--accent:var(--ground)}} .hand{{--accent:var(--hand)}}
.callout{{border:2px solid #7c8b98;border-radius:12px;padding:20px 24px;background:#f8fafb;margin:24px 0}} .warning{{border-color:var(--choice);background:#fff8ed}} .verdict{{border-color:var(--good);background:#effaf6}}
.diagram{{width:100%;min-height:430px;border:1px solid var(--line);border-radius:14px;background:#fbfcfd;padding:12px}} .arrow{{stroke:#627487;stroke-width:4;fill:none;marker-end:url(#arrow)}} .d-title{{font:700 24px Segoe UI,Arial;fill:#17212b}} .d-copy{{font:16px Segoe UI,Arial;fill:#40505f}} .d-count{{font:800 42px Segoe UI,Arial;fill:#fff}}
.request{{border-left:8px solid var(--ground);background:#edf4ff;padding:17px 21px;margin:18px 0 22px}} .request span{{font-size:12px;font-weight:850;letter-spacing:.12em;color:#174e9f}} .request p{{font-size:20px;font-weight:650;margin:6px 0 0;max-width:none}}
.case-card{{border:1px solid var(--line);border-left:9px solid var(--accent);border-radius:12px;padding:22px;margin:24px 0;background:#fff}} .case-heading{{display:flex;align-items:center;gap:16px}} .case-heading>span{{display:grid;place-items:center;width:52px;height:52px;border-radius:50%;background:var(--accent);color:#fff;font-weight:850;font-size:21px}} .case-heading small{{color:var(--accent);font-weight:800;text-transform:uppercase;letter-spacing:.06em}}
.case-layout{{display:grid;grid-template-columns:minmax(360px,.9fr) 1.1fr;gap:24px;align-items:start}} figure{{margin:0;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#fff}} figure img{{display:block;width:100%;max-height:540px;object-fit:contain;background:#f6f8fa}} figcaption{{padding:11px 14px;background:var(--panel);font-weight:650}}
.three-step{{display:grid;gap:12px}} .three-step>div{{border:1px solid var(--line);border-left:7px solid #8795a3;border-radius:9px;padding:15px 17px}} .three-step p{{margin:6px 0 0}} .three-step .known{{border-left-color:var(--good);background:#f1faf6}} .three-step .blocked{{border-left-color:var(--bad);background:#fff3f2}} .three-step .unlock{{border-left-color:var(--ground);background:#f0f6ff}}
.image-grid{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:22px 0}} table{{width:100%;border-collapse:collapse;font-size:14px;margin:16px 0 28px}} th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}} th{{background:#edf1f4}} .fail-pill,.pass-pill{{display:inline-block;color:#fff;border-radius:999px;padding:4px 8px;font-weight:800;white-space:nowrap}} .fail-pill{{background:var(--bad)}} .pass-pill{{background:var(--good)}}
.radius-track{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin:20px 0}} .radius-track div{{padding:15px 8px;border-radius:9px;text-align:center;background:#fff0ef;border:1px solid #e6aaa5}} .radius-track b{{display:block;font-size:18px}} .radius-track span{{font-size:12px;color:var(--bad);font-weight:800}} code,.trace{{font:13px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}}
@media(max-width:900px){{main{{padding:30px 20px}} h1{{font-size:36px}} .headline,.case-layout,.image-grid{{grid-template-columns:1fr}} .radius-track{{grid-template-columns:1fr 1fr}}}}
</style></head><body><main>
<p><b>neuralCAD-Edit harness · Milestone 20B · 2026-08-17</b></p>
<h1>Eleven holds are not eleven CAD failures.</h1>
<p class="lede">The previous report collapsed three different situations into one label. This report separates them and then tests the proposed numerical-retry explanation for the only known kernel failure.</p>
<div class="headline">
  <div class="metric choice"><strong>{counts["design_choice"]}</strong><span>need a bounded human or variant choice</span></div>
  <div class="metric grounding"><strong>{counts["semantic_grounding"]}</strong><span>have a hand, but lack a locked target/reference</span></div>
  <div class="metric hand"><strong>{counts["missing_hand"]}</strong><span>actually lack the required CAD operation</span></div>
</div>
<div class="callout warning"><b>What “hold” means here:</b> under the current strict gate, the harness should not publish an edit because a required decision or binding is absent. These eleven rows are classifications of frozen evidence, not eleven fresh model runs.</div>

<h2>1. Where the eleven requests stop</h2>
<svg class="diagram" viewBox="0 0 1400 430" role="img" aria-label="Three distinct pre-execution hold groups">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#627487"/></marker></defs>
<rect x="25" y="140" width="210" height="140" rx="16" fill="#fff" stroke="#627487" stroke-width="2"/><text x="130" y="190" text-anchor="middle" class="d-title">REQUEST</text><text x="130" y="225" text-anchor="middle" class="d-copy">human language</text><text x="130" y="252" text-anchor="middle" class="d-copy">+ source CAD</text>
<path d="M235 210 H320" class="arrow"/>
<rect x="320" y="45" width="310" height="330" rx="18" fill="#edf4ff" stroke="#2166d1" stroke-width="3"/><circle cx="375" cy="105" r="39" fill="#2166d1"/><text x="375" y="120" text-anchor="middle" class="d-count">6</text><text x="430" y="100" class="d-title">TARGET / RELATION</text><text x="350" y="160" class="d-copy">Spanner · Blade · Nozzle</text><text x="350" y="190" class="d-copy">Whistle rounding · Bracket</text><text x="350" y="220" class="d-copy">Black lever</text><text x="350" y="275" class="d-copy">The operation exists.</text><text x="350" y="305" class="d-copy">The exact CAD entity does not.</text><text x="350" y="335" class="d-copy">Stop before kernel execution.</text>
<rect x="675" y="45" width="310" height="330" rx="18" fill="#fff7e9" stroke="#b16800" stroke-width="3"/><circle cx="730" cy="105" r="39" fill="#b16800"/><text x="730" y="120" text-anchor="middle" class="d-count">4</text><text x="785" y="100" class="d-title">DESIGN CHOICE</text><text x="705" y="160" class="d-copy">Platform · Bearing pin</text><text x="705" y="190" class="d-copy">Buttons · Coffee opening</text><text x="705" y="250" class="d-copy">Several edits satisfy the words.</text><text x="705" y="280" class="d-copy">Need clarification or bounded</text><text x="705" y="310" class="d-copy">assumption-explicit variants.</text>
<rect x="1030" y="45" width="340" height="330" rx="18" fill="#f7f0fc" stroke="#7b42a8" stroke-width="3"/><circle cx="1085" cy="105" r="39" fill="#7b42a8"/><text x="1085" y="120" text-anchor="middle" class="d-count">1</text><text x="1140" y="100" class="d-title">MISSING HAND</text><text x="1060" y="165" class="d-copy">Contour-matched covers</text><text x="1060" y="235" class="d-copy">Need history-free outer-contour</text><text x="1060" y="265" class="d-copy">extraction and reconstruction.</text><text x="1060" y="320" class="d-copy">This is the only true catalog gap.</text>
</svg>
<div class="callout verdict"><b>Direct conclusion:</b> ten of eleven do not justify adding another CAD operation. Six need better semantic grounding; four need a controlled decision policy. Only contour-matched covers require a new hand.</div>

<h2>2. Every hold, in plain language</h2>
{_case_cards(holds, images)}

<h2>3. The R0.2 all-edge fillet: retry already exists</h2>
{_request_block(fillet["instruction"])}
<div class="image-grid">
  <figure><img src="assets/all-edge-source.png" alt="All-edge fillet source CAD"><figcaption>Source CAD · all 36 source edges are selected</figcaption></figure>
  <figure><img src="assets/all-edge-failures.png" alt="Eight individually infeasible source edges"><figcaption>Eight marked edges reject R0.2 mm even when attempted individually</figcaption></figure>
</div>
<p>The current executor already implements the proposed fallback. It tries the requested value and four progressively smaller decimal perturbations, never exceeding a 1% change, and validates every returned shape before publication.</p>
<div class="radius-track">
  <div><b>0.200000</b><span>NOT DONE</span></div><div><b>0.199998</b><span>INVALID</span></div><div><b>0.199980</b><span>INVALID</span></div><div><b>0.199800</b><span>INVALID</span></div><div><b>0.198000</b><span>INVALID</span></div>
</div>
<h3>Fresh public-harness retry trace</h3>
<table><thead><tr><th>Attempt</th><th>Radius</th><th>Kernel result</th><th>Recorded evidence</th></tr></thead><tbody>{_retry_rows(fillet["kernel_attempts"])}</tbody></table>
<h3>Independent radius sweep on the same 36-edge set</h3>
<table><thead><tr><th>Radius</th><th>Validated result</th><th>Kernel evidence</th></tr></thead><tbody>{_sweep_rows(fillet["radius_sweep"])}</tbody></table>
<div class="callout warning"><b>Why more decimal jitter will not fix this case:</b> every tested value from 0.198 to 0.2001 mm fails or returns invalid geometry. The whole set first becomes valid at 0.075 mm in this sweep, and 8 of 36 edges fail individually at the requested 0.2 mm. This is a local-feasibility/topology problem, not a one-off floating-point miss.</div>
<div class="callout verdict"><b>Policy retained:</b> keep the existing bounded numerical retry and full trace. Do not silently replace 0.2 mm with 0.075 or 0.05 mm; that would produce geometry, but not the requested geometry. A future topology-aware partition/reconstruction fallback is separate work.</div>

<h2>4. Revised priorities</h2>
<ol>
  <li><b>Semantic target/reference grounding:</b> solve the six cases with focused target locks, component identity, and typed correspondence.</li>
  <li><b>Bounded decision routing:</b> expose the four underdetermined requests as two or three explicit variants or one clarification.</li>
  <li><b>One missing hand:</b> add history-free outer-contour extraction for the cover request.</li>
  <li><b>Fillet later:</b> retain numerical jitter now; investigate topology-aware staged fillets only if benchmark breadth shows repeated failures.</li>
</ol>
<p class="trace">Ground truth opened by this run: false · Model calls: 0 · Source M20 evidence SHA-256: {html.escape(summary["source_m20_summary_sha256"])} · Harness code SHA-256: {html.escape(summary["harness_code_sha256"])}</p>
</main></body></html>"""
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps({"report": str(REPORT / "index.html")}, indent=2))


if __name__ == "__main__":
    main()
