"""Build the technical visual report for the interaction-policy replay."""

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
    / "experiments/interaction_policy/artifacts"
    / "milestone21_interaction_policy_v1"
)
REPORT = REPO_ROOT / "reports/interaction-policy-v1"
ASSETS = REPORT / "assets"


def _read() -> dict[str, Any]:
    value = json.loads((ARTIFACT / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Interaction-policy summary must be an object")
    return value


def _copy(source: str, name: str) -> str:
    path = Path(source)
    if not path.is_absolute():
        path = REPO_ROOT / path
    destination = ASSETS / name
    shutil.copy2(path, destination)
    return f"assets/{name}"


def _request(instruction: str) -> str:
    return (
        '<div class="request"><span>FULL REQUEST</span><p>'
        + html.escape(instruction)
        + "</p></div>"
    )


def _case_cards(
    cases: list[dict[str, Any]],
    images: dict[str, str],
    *,
    design: bool,
) -> str:
    cards: list[str] = []
    for index, case in enumerate(cases, start=1):
        status = "ROUTING PATH READY" if design else "TARGET RESOLVER STILL REQUIRED"
        status_class = "ready" if design else "remaining"
        cards.append(
            f"""
<article class="case">
  <header><span class="index">{index:02d}</span><div><small>{html.escape(case["batch"])} · {int(case["source_solids"])} solids · {int(case["source_faces"])} faces</small><h3>{html.escape(case["label"])}</h3></div><b class="status {status_class}">{status}</b></header>
  {_request(case["instruction"])}
  <div class="case-grid">
    <figure><img src="{images[case["label"]]}" alt="Source CAD for {html.escape(case["label"])}"><figcaption>Actual source context from prior frozen evidence</figcaption></figure>
    <div class="case-evidence">
      <section><b>Why it held</b><p>{html.escape(case["specific_blocker"])}</p></section>
      <section><b>Interaction ON</b><p>{html.escape(case["interaction_on"])}</p></section>
      <section><b>Interaction OFF</b><p>{html.escape(case["interaction_off"])}</p></section>
      <section class="boundary"><b>What this replay does not prove</b><p>{"The protocol no longer has to stop, but request-specific candidates were not regenerated in this run." if design else "The ticket and fallback behavior work, but the system still needs a stable source-only candidate/reference generator for this geometry."}</p></section>
    </div>
  </div>
</article>
""".strip()
        )
    return "\n".join(cards)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if REPORT.exists():
        if not args.replace:
            raise FileExistsError(f"Refusing to replace frozen report: {REPORT}")
        shutil.rmtree(REPORT)
    ASSETS.mkdir(parents=True)

    summary = _read()
    design_control = summary["controls"]["design"]
    target_control = summary["controls"]["target"]
    control_images = {
        "design_source": _copy(
            design_control["views"]["source"], "control-design-source.png"
        ),
        "one-copy": _copy(
            design_control["views"]["one-copy"], "control-design-one.png"
        ),
        "two-copies": _copy(
            design_control["views"]["two-copies"], "control-design-two.png"
        ),
        "target_board": _copy(
            target_control["target_board"], "control-target-board.png"
        ),
    }
    cases = summary["cases"]
    case_images = {
        case["label"]: _copy(
            case["image_source"],
            f"case-{index:02d}.png",
        )
        for index, case in enumerate(cases, start=1)
    }
    design_cases = [case for case in cases if case["group"] == "design_choice"]
    grounding_cases = [case for case in cases if case["group"] == "semantic_grounding"]
    shutil.copy2(ARTIFACT / "summary.json", REPORT / "evidence.json")

    design_trials = design_control["autonomous"]["variant_trials"]
    one = next(item for item in design_trials if item["variant_id"] == "one-copy")
    two = next(item for item in design_trials if item["variant_id"] == "two-copies")
    target_trials = target_control["autonomous"]["variant_trials"]

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interaction Policy v1 — Four Paths Open, Six Resolvers Remain</title>
<style>
:root{{--ink:#14202b;--muted:#566574;--line:#c7d2dc;--paper:#fff;--bg:#e9eef2;--blue:#1769d2;--teal:#087d6a;--orange:#b45e00;--red:#b3261e;--purple:#6f46b8;--soft:#f4f7f9}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 Inter,Segoe UI,Arial,sans-serif}} main{{max-width:1540px;margin:auto;background:var(--paper);min-height:100vh;padding:54px 64px 110px}}
h1{{font-size:50px;line-height:1.05;max-width:1200px;margin:8px 0 16px}} h2{{font-size:33px;line-height:1.15;margin:70px 0 24px;padding-top:18px;border-top:4px solid var(--ink)}} h3{{font-size:24px;margin:0}} p{{max-width:1100px}} .lede{{font-size:22px;color:#334656;max-width:1200px}}
.verdict{{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:34px 0}} .verdict>div{{border:2px solid var(--line);border-top:10px solid var(--accent);border-radius:14px;padding:24px;background:var(--soft)}} .verdict strong{{font-size:52px;display:block;line-height:1}} .verdict b{{font-size:20px}} .verdict p{{margin-bottom:0}} .open{{--accent:var(--teal)}} .blocked{{--accent:var(--orange)}}
.boundary-note{{border:2px solid var(--orange);background:#fff7ea;border-radius:12px;padding:18px 22px;margin:24px 0}} .good-note{{border:2px solid var(--teal);background:#effaf7;border-radius:12px;padding:18px 22px;margin:24px 0}}
.flow{{display:grid;grid-template-columns:1.05fr 70px 1fr 70px 1.2fr;gap:12px;align-items:stretch;min-height:600px;margin:28px 0}} .flow-node{{border:2px solid var(--line);border-radius:16px;padding:25px;background:#f9fbfc;display:flex;flex-direction:column;justify-content:center}} .flow-node h3{{font-size:27px;margin-bottom:14px}} .flow-node b{{font-size:20px}} .flow-node ul{{padding-left:22px}} .flow-node li{{margin:10px 0}} .arrow{{display:grid;place-items:center;font-size:52px;color:#6a7b89;font-weight:700}} .split{{display:grid;gap:18px}} .lane{{border:3px solid var(--accent);border-radius:15px;padding:22px;background:#fff}} .lane.on{{--accent:var(--purple)}} .lane.off{{--accent:var(--blue)}} .rank{{counter-reset:item;list-style:none;padding:0}} .rank li{{counter-increment:item;display:flex;gap:12px;align-items:center;border-bottom:1px solid var(--line);padding:10px 0}} .rank li:before{{content:counter(item);display:grid;place-items:center;background:var(--ink);color:#fff;width:34px;height:34px;border-radius:50%;font-weight:800}}
.request{{border-left:9px solid var(--blue);background:#edf4ff;padding:17px 21px;margin:18px 0 23px}} .request span{{font-size:12px;font-weight:900;letter-spacing:.12em;color:#174f9f}} .request p{{font-size:20px;font-weight:700;max-width:none;margin:5px 0 0}}
.visual-row{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:22px 0}} figure{{margin:0;border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff}} figure img{{display:block;width:100%;height:420px;object-fit:contain;background:#f5f7f8}} figcaption{{padding:12px 15px;background:var(--soft);font-weight:700}} .selected{{outline:5px solid var(--teal)}}
.trial-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:20px 0}} .trial{{border:1px solid var(--line);border-radius:12px;padding:20px}} .trial.good{{border:3px solid var(--teal);background:#effaf7}} .check{{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--line)}} .pass{{color:var(--teal);font-weight:850}} .fail{{color:var(--red);font-weight:850}} .muted{{color:var(--muted)}}
.ticket-demo{{display:grid;grid-template-columns:1fr 1fr;gap:20px}} .ticket{{border:2px solid var(--purple);border-radius:14px;padding:22px;background:#f7f3ff}} .resume{{border:2px solid var(--teal);border-radius:14px;padding:22px;background:#effaf7}} code{{font:14px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere}}
.case{{border:1px solid var(--line);border-radius:14px;margin:26px 0;padding:23px;background:#fff}} .case header{{display:grid;grid-template-columns:58px 1fr auto;gap:15px;align-items:center}} .index{{display:grid;place-items:center;width:54px;height:54px;border-radius:50%;background:var(--ink);color:#fff;font-weight:850;font-size:21px}} .case header small{{color:var(--muted);font-weight:750}} .status{{font-size:12px;letter-spacing:.07em;padding:8px 11px;border-radius:999px;color:#fff}} .status.ready{{background:var(--teal)}} .status.remaining{{background:var(--orange)}} .case-grid{{display:grid;grid-template-columns:minmax(400px,.95fr) 1.05fr;gap:24px}} .case-grid figure img{{height:520px}} .case-evidence{{display:grid;gap:12px}} .case-evidence section{{border:1px solid var(--line);border-left:7px solid var(--blue);border-radius:9px;padding:14px 17px}} .case-evidence section p{{margin:5px 0 0}} .case-evidence .boundary{{border-left-color:var(--orange);background:#fff8ef}}
.priority{{display:grid;grid-template-columns:56px 1fr;gap:16px;margin:17px 0;align-items:start}} .priority span{{display:grid;place-items:center;width:52px;height:52px;border-radius:12px;background:var(--blue);color:#fff;font-size:22px;font-weight:900}} .priority p{{margin:5px 0}}
.trace{{font:13px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--muted);overflow-wrap:anywhere}}
@media(max-width:980px){{main{{padding:30px 20px}} h1{{font-size:38px}} .verdict,.visual-row,.trial-grid,.ticket-demo,.case-grid{{grid-template-columns:1fr}} .flow{{grid-template-columns:1fr;min-height:0}} .arrow{{transform:rotate(90deg)}} .case header{{grid-template-columns:58px 1fr}} .status{{grid-column:1/-1;width:max-content}} figure img,.case-grid figure img{{height:auto;max-height:600px}}}}
</style></head><body><main>
<p><b>neuralCAD-Edit harness · Milestone 21 · 2026-08-17</b></p>
<h1>The interaction framework opens four paths. It does not solve the six eye problems.</h1>
<p class="lede">The previous 4+6 split mixed a missing decision policy with missing target understanding. This run implements the global switch, executes bounded variants, tests pause/resume, and then replays all ten real source records against the new boundary.</p>
<div class="verdict">
  <div class="open"><strong>4</strong><b>design-choice framework holds removed</b><p>Interaction ON can ask; interaction OFF can execute and compare 2–3 explicit variants. The four real edits were not regenerated in this run.</p></div>
  <div class="blocked"><strong>6</strong><b>semantic grounding gaps remain</b><p>The switch can route ambiguity, but it cannot invent a good target/reference candidate set. These six need deeper source analysis.</p></div>
</div>
<div class="boundary-note"><b>Evidence boundary:</b> the protocol controls below are real `Harness.run` executions on synthetic geometry. The ten cards are route replays bound to the actual source STEP hashes and prior frozen images. No human reference geometry and no model calls were used.</div>

<h2>1. The implemented decision flow</h2>
<div class="flow" role="img" aria-label="Interaction policy and autonomous variant selection flow">
  <div class="flow-node"><h3>Request + source CAD</h3><ul><li>Active perception remains before planning</li><li>Exact topology stays private</li><li>Missing fact is classified as target or design ambiguity</li></ul></div>
  <div class="arrow">→</div>
  <div class="split">
    <div class="lane on"><h3>Interaction ON</h3><p>Return a serializable, hash-bound ticket.</p><b>≤3 questions × ≤3 rounds</b><p>Answer → immutable contract<br>Decline/no response → OFF lane</p></div>
    <div class="lane off"><h3>Interaction OFF · default</h3><p>The model must make the missing decision explicit.</p><b>2–3 variants</b><p>Every variant states its assumptions.</p></div>
  </div>
  <div class="arrow">→</div>
  <div class="flow-node"><h3>Execute, check, select</h3><ol class="rank"><li>Hard constraints</li><li>Deterministic geometry</li><li>Semantic postconditions</li><li>VLM review</li><li>Minimal edit</li></ol><p><b>Valid but uncertified</b> stays deliverable as best effort; it is never called request-complete.</p></div>
</div>

<h2>2. Control A — a design ambiguity is no longer a dead end</h2>
{_request(design_control["request"])}
<div class="visual-row">
  <figure><img src="{control_images["design_source"]}" alt="Design control source"><figcaption>Source</figcaption></figure>
  <figure><img src="{control_images["one-copy"]}" alt="One-copy variant"><figcaption>Variant 1 · one copy · valid but semantically uncertified</figcaption></figure>
  <figure class="selected"><img src="{control_images["two-copies"]}" alt="Two-copy selected variant"><figcaption>Variant 2 · two copies · selected and certified</figcaption></figure>
</div>
<div class="trial-grid">
  <div class="trial"><h3>one-copy</h3><div class="check"><span>Hard constraints</span><b class="pass">PASS</b></div><div class="check"><span>Deterministic geometry</span><b class="pass">PASS</b></div><div class="check"><span>Semantic postcondition</span><b class="fail">FAIL</b></div><div class="check"><span>Edit magnitude</span><b>{float(one["edit_magnitude_mm3"]):,.0f} mm³</b></div></div>
  <div class="trial good"><h3>two-copies · selected</h3><div class="check"><span>Hard constraints</span><b class="pass">PASS</b></div><div class="check"><span>Deterministic geometry</span><b class="pass">PASS</b></div><div class="check"><span>Semantic postcondition</span><b class="pass">PASS</b></div><div class="check"><span>Edit magnitude</span><b>{float(two["edit_magnitude_mm3"]):,.0f} mm³</b></div></div>
</div>
<div class="good-note"><b>Why the larger edit wins:</b> minimal edit is the last tie-breaker. The smaller candidate is geometrically valid, but it fails the declared two-copy semantic predicate.</div>
<div class="ticket-demo"><div class="ticket"><h3>Interaction ON pauses</h3><p><b>{html.escape(design_control["interactive"]["ticket"]["questions"][0]["prompt"])}</b></p><code>{html.escape(design_control["interactive"]["ticket"]["ticket_id"])}</code></div><div class="resume"><h3>Requester answer resumes</h3><p>{html.escape(design_control["answer"])}</p><p>The answer is copied into the executable plan invariant with requester provenance; the resumed candidate certifies.</p></div></div>

<h2>3. Control B — target ambiguity remains visible</h2>
{_request(target_control["request"])}
<div class="case-grid"><figure><img src="{control_images["target_board"]}" alt="Two marker-linked target choices"><figcaption>Handle-free target board · C01 and C02 choices</figcaption></figure><div class="case-evidence"><section><b>Interaction ON</b><p>Returns a target-grounding ticket with TG01/TG02 options and this image. Choosing TG02 resumes and locks that group before planning.</p></section><section><b>Interaction OFF</b><p>Executes both target branches. Both are valid; neither has a request-level semantic predicate, so the deterministic tie selects the first and exposes its assumption.</p></section><section class="boundary"><b>Correct output label</b><p><code>{html.escape(target_control["autonomous"]["candidate_disposition"])}</code>, request_complete = {str(target_control["autonomous"]["request_complete"]).lower()}. The framework does not pretend the first edge is semantically correct.</p></section></div></div>
<div class="trial-grid">{"".join(f'<div class="trial"><h3>{html.escape(item["variant_id"])}</h3><div class="check"><span>Geometry</span><b class="pass">PASS</b></div><div class="check"><span>Semantic proof</span><b class="fail">MISSING</b></div><div class="check"><span>Selected</span><b>{str(item["selected"]).upper()}</b></div></div>' for item in target_trials)}</div>

<h2>4. The four design-choice requests</h2>
<p>These no longer need to terminate merely because the prompt omits one design policy. The framework route is ready; actual candidates still need a live planner and request-specific semantic predicates.</p>
{_case_cards(design_cases, case_images, design=True)}

<h2>5. The six eye/reference requests</h2>
<p>These remain the higher-priority bottleneck. Asking a human can choose among good hypotheses; it cannot repair a bad hypothesis set. Interaction OFF has the same ceiling.</p>
{_case_cards(grounding_cases, case_images, design=False)}

<h2>6. Next work, in priority order</h2>
<div class="priority"><span>1</span><div><h3>Build semantic candidate/reference generators for the six</h3><p>Start with the blade unmatched-edge family and bracket hole-boundary family because both have explicit geometry and existing hands. Then add nozzle component identity, spanner paired surfaces, whistle opposite-side correspondence, and lever spatial-role identity.</p></div></div>
<div class="priority"><span>2</span><div><h3>Attach semantic postconditions to each generated candidate</h3><p>A target branch without a target-specific predicate can only be best effort, as Control B demonstrates.</p></div></div>
<div class="priority"><span>3</span><div><h3>Run the four real design cases with 2–3 live variants</h3><p>Use the new fixed ranking, preserve every candidate, and report assumptions. This requires paid model calls and should follow the resolver work, not precede it.</p></div></div>
<div class="priority"><span>4</span><div><h3>Keep two separate holds</h3><p>Contour-matched covers still need the missing history-free contour hand. The all-edge R0.2 fillet remains a kernel/topology hold; decimal jitter is already exhausted.</p></div></div>
<p class="trace">Ground truth opened: false · Model calls: 0 · Actual source records: {int(summary["case_count"])} · Harness SHA-256: {html.escape(summary["harness_code_sha256"])}</p>
</main></body></html>"""
    (REPORT / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps({"report": str(REPORT / "index.html")}, indent=2))


if __name__ == "__main__":
    main()
