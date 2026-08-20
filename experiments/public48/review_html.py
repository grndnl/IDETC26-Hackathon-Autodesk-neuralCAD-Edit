#!/usr/bin/env python3
"""The reviewer-facing page for one Public-48 run.

Every card puts the verbatim request first, then the source object, then the
whole-part source/candidate pair through one shared camera matrix, then the
changed-region callout and its zoomed pair, then the decision record.  The page
also carries the reviewer's own tools: verdict radios, per-card comments, and
localStorage persistence keyed by the run directory name, or by an explicit
key so an iterative loop keeps one set of comments across many run directories.

When the caller supplies them, each card additionally carries the human's
earlier verdict on a *previous* round's candidate and the round-over-round
score history for that request; both come from
``experiments/public48/review_history.py``.
"""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.public48 import changed_region as cr
from experiments.public48 import review_history as rh
from experiments.public48.review_records import (
    MAX_MARKERS_PER_IMAGE,
    CardVisuals,
    CaseRecord,
    TrialRow,
    bbox_extent,
    clip_text,
    millimetres,
    number_text,
    seconds_text,
    thousands,
)

STYLE = """
:root {
  color-scheme: light; --ink: #14181d; --muted: #5b6672; --line: #c7cdd4;
  --panel: #ffffff; --page: #eef1f4; --accent: #123a63; --ok: #17603a;
  --warn: #8a5a00; --bad: #8c2020;
}
* { box-sizing: border-box; }
html { max-width: 100%; }
body {
  margin: 0; padding: 0 0 4rem; background: var(--page); color: var(--ink);
  font: 15px/1.5 "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
  overflow-x: hidden;
}
a { color: var(--accent); }
.wrap { max-width: 1220px; margin: 0 auto; padding: 0 20px; }
header.board {
  background: var(--ink); color: #f4f6f8; padding: 22px 0 18px;
  border-bottom: 3px solid var(--accent);
}
header.board h1 { margin: 0 0 4px; font-size: 21px; letter-spacing: .01em; }
header.board .sub { color: #b9c3cd; font-size: 13px; }
.statgrid {
  display: grid; gap: 12px; margin-top: 16px;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
}
.stat {
  background: #1e242b; border: 1px solid #313a44; border-radius: 4px;
  padding: 10px 12px;
}
.stat .k {
  font-size: 11px; letter-spacing: .09em; text-transform: uppercase;
  color: #93a1af;
}
.stat .v {
  font-size: 19px; font-weight: 650; margin-top: 2px; overflow-wrap: anywhere;
}
.stat ul { margin: 6px 0 0; padding-left: 0; list-style: none; font-size: 12.5px; }
.stat li { display: flex; justify-content: space-between; gap: 10px; color: #d6dde4; }
.caseindex { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }
.caseindex a {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px;
  border: 1px solid #3a444f; border-radius: 3px; background: #1e242b;
  color: #d9e0e7; text-decoration: none; font-size: 12px; font-weight: 600;
}
.caseindex a:hover { border-color: #7f8d9b; }
.caseindex .dot { width: 8px; height: 8px; border-radius: 50%; background: #8894a1; }
.caseindex .dot.applied { background: #4cc38a; }
.caseindex .dot.partial, .caseindex .dot.unknown { background: #e5b04b; }
.caseindex .dot.absent, .caseindex .dot.wrong_feature { background: #e06c6c; }
.legend {
  background: var(--panel); border: 1px solid var(--line); border-radius: 4px;
  padding: 12px 14px; margin: 20px 0 0; font-size: 13px; color: var(--muted);
}
.legend b { color: var(--ink); }
.card {
  background: var(--panel); border: 1px solid var(--line); border-radius: 5px;
  margin: 20px 0; overflow: hidden;
}
.card > .head {
  display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px;
  padding: 12px 16px; border-bottom: 1px solid var(--line); background: #f7f9fb;
}
.card > .head .idx { font-size: 19px; font-weight: 700; }
.card > .head .title { font-size: 15px; font-weight: 600; }
.card > .head .rid {
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 11.5px; color: var(--muted); overflow-wrap: anywhere;
}
.badge {
  display: inline-block; border: 1px solid var(--line); border-radius: 3px;
  background: #fff; padding: 2px 8px; font-size: 11.5px; font-weight: 600;
  letter-spacing: .03em; text-transform: uppercase;
}
.badge.applied { border-color: #b4d6c2; background: #e9f6ee; color: var(--ok); }
.badge.partial, .badge.unknown {
  border-color: #e0cfa4; background: #fdf6e6; color: var(--warn);
}
.badge.absent, .badge.wrong_feature {
  border-color: #e2b6b6; background: #fbeded; color: var(--bad);
}
.request {
  margin: 0; padding: 16px 18px; background: #fffdf3;
  border-bottom: 1px solid var(--line); border-left: 5px solid var(--accent);
}
.request .lbl {
  font-size: 11px; letter-spacing: .1em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 6px;
}
.request q, .request .text {
  display: block; font-size: 17.5px; line-height: 1.45; font-weight: 500;
  white-space: pre-wrap; overflow-wrap: anywhere;
}
.visuals { padding: 16px 18px 4px; }
.figrow {
  display: grid; gap: 14px; margin-bottom: 14px;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
}
.figrow.single { grid-template-columns: minmax(280px, 520px); }
figure {
  margin: 0; border: 1px solid var(--line); border-radius: 4px; background: #fbfcfd;
}
figure img { display: block; width: 100%; height: auto; background: #fff; }
figcaption { padding: 8px 10px; border-top: 1px solid var(--line); font-size: 12.5px; }
figcaption .role {
  display: block; font-weight: 700; letter-spacing: .04em; font-size: 11px;
  text-transform: uppercase; color: var(--accent);
}
figcaption .role.ref { color: #7a3d00; }
figcaption .note { color: var(--muted); overflow-wrap: anywhere; }
figcaption .note {color:var(--muted); overflow-wrap:anywhere; display:block; background:none; border:0; border-radius:0; padding:0; margin:4px 0 0; font-size:12.5px; line-height:1.45}
.camline {
  font-size: 12.5px; color: var(--muted); border-top: 1px dashed var(--line);
  padding-top: 10px; margin-bottom: 12px; overflow-wrap: anywhere;
}
.callout {
  margin: 0 0 14px; padding: 11px 13px; background: #f4f8fb;
  border: 1px solid var(--line); border-left: 5px solid var(--accent);
  border-radius: 4px;
}
.callout.subvoxel { background: #fdf8ec; border-left-color: var(--warn); }
.callout .what {
  font-size: 11px; letter-spacing: .1em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 5px;
}
.callout .lead { font-size: 14px; font-weight: 650; margin-bottom: 5px; }
.callout .flag {
  display: inline-block; margin: 0 0 6px; padding: 2px 8px; font-size: 11px;
  font-weight: 700; letter-spacing: .06em; text-transform: uppercase;
  color: var(--warn); background: #fdf6e6; border: 1px solid #e0cfa4;
  border-radius: 3px;
}
.callout .detail { font-size: 13px; color: var(--ink); margin-bottom: 9px; }
.callout .kv .row .k { min-width: 168px; }
.zoomnote {
  font-size: 12.5px; color: var(--muted); margin: -4px 0 14px;
  overflow-wrap: anywhere;
}
.zoomnote b { color: var(--ink); }
.zoomnote.missing { color: var(--warn); }
.camline b { color: var(--ink); }
.nochange {
  background: #fbeded; border: 1px solid #e2b6b6; color: var(--bad);
  border-radius: 4px; padding: 9px 12px; font-weight: 600; font-size: 13.5px;
  margin-bottom: 12px;
}
.verdictbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
  margin: 0 18px 16px; padding: 12px 14px; border: 2px solid var(--accent);
  border-radius: 4px; background: #f3f7fb;
}
.verdictbar .ask { font-weight: 700; font-size: 14px; }
.verdictbar .opts { display: flex; gap: 8px; flex-wrap: wrap; }
.verdictbar label {
  display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px;
  border: 1px solid var(--line); background: #fff; border-radius: 3px;
  font-weight: 600; font-size: 13px; cursor: pointer;
}
.verdictbar label.accept { color: var(--ok); }
.verdictbar label.reject { color: var(--bad); }
.verdictbar label.unsure { color: var(--warn); }
.verdictbar .comment { flex: 1 1 100%; }
.verdictbar .comment textarea {
  width: 100%; min-height: 44px; padding: 6px 8px; border-radius: 3px;
  border: 1px solid var(--line);
  font: 12px/1.4 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
#vb {
  position: fixed; bottom: 0; left: 0; right: 0; z-index: 9999;
  display: flex; gap: 14px; align-items: center; padding: 10px 16px;
  background: #111; color: #eee; border-top: 2px solid #444;
  font: 13px/1.4 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
#vb button { padding: 6px 12px; cursor: pointer; }
#vb #vb-dl { font-weight: 700; }
#vb-msg { opacity: .75; }
#vb-out {
  position: fixed; bottom: 46px; left: 16px; right: 16px; height: 150px;
  display: none; z-index: 9999;
  font: 12px/1.35 ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
}
.section { padding: 0 18px 16px; }
.section h3 {
  font-size: 11.5px; letter-spacing: .11em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 8px; border-bottom: 1px solid var(--line);
  padding-bottom: 5px;
}
.kv {
  display: grid; gap: 8px 18px;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
}
.kv .row { font-size: 13.5px; display: flex; gap: 8px; }
.kv .row .k { color: var(--muted); min-width: 118px; }
.kv .row .v { font-weight: 600; overflow-wrap: anywhere; }
.evidence {
  margin-top: 10px; padding: 9px 12px; background: #f4f6f8;
  border-left: 3px solid var(--line); font-size: 13.5px;
}
.tablewrap { overflow-x: auto; border: 1px solid var(--line); border-radius: 4px; }
table { border-collapse: collapse; width: 100%; min-width: 900px; font-size: 12.5px; }
th, td {
  padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: left;
  vertical-align: top;
}
th {
  background: #f2f5f8; font-size: 11px; letter-spacing: .06em;
  text-transform: uppercase; color: var(--muted); white-space: nowrap;
}
tr.win td { background: #eef6f1; }
td.mono, .mono {
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 11.5px; overflow-wrap: anywhere;
}
td .why { color: var(--muted); display: block; margin-top: 3px; max-width: 460px; }
.err {
  margin: 0 18px 16px; padding: 9px 12px; border: 1px solid #e2b6b6;
  background: #fbeded; color: var(--bad); border-radius: 4px; font-size: 13px;
  overflow-wrap: anywhere;
}
.note {
  margin: 0 18px 16px; padding: 9px 12px; border: 1px solid #e0cfa4;
  background: #fdf6e6; color: var(--warn); border-radius: 4px; font-size: 13px;
}
footer.board { color: var(--muted); font-size: 12.5px; padding-top: 18px; }
"""

# Round history and prior-review styling lives with the records it renders.
STYLE += rh.STYLE


# The reviewer's own working tools: verdict radios, per-card comments, and
# localStorage persistence.  These were hand-injected into a rendered board
# while a review was in progress; folding them into the generator keeps a
# regenerated board usable, and the storage keys are unchanged so verdicts
# already recorded in a browser survive the rebuild.
VERDICT_TOOLS = """
<div id="vb">
 <span id="vb-count">0 / __COUNT__ judged</span>
 <span id="vb-changed"></span>
 <button id="vb-dl">Download verdicts</button><button id="vb-export">Copy verdicts</button>
 <button id="vb-clear">Clear</button>
 <span id="vb-msg"></span></div>
<textarea id="vb-out" readonly></textarea>
<script>
(function(){
  var KEY="__KEY__", NKEY=KEY+"-notes", FKEY=KEY+"-fingerprints";
  // Fingerprint of the candidate geometry each card currently displays.
  var FP=__FINGERPRINTS__;
  var saved=JSON.parse(localStorage.getItem(KEY)||"{}");
  var notes=JSON.parse(localStorage.getItem(NKEY)||"{}");
  var fps=JSON.parse(localStorage.getItem(FKEY)||"{}");
__CLASSIFY__
  var state=classifyVerdicts(FP,saved,notes,fps);
  saved=state.saved; notes=state.notes; fps=state.fingerprints;
  function persist(){
    localStorage.setItem(KEY,JSON.stringify(saved));
    localStorage.setItem(NKEY,JSON.stringify(notes));
    localStorage.setItem(FKEY,JSON.stringify(fps));
  }
  if(state.stale.length) persist();
  function mark(ids,cls,text){
    for(var i=0;i<ids.length;i++){
      var id=ids[i];
      var card=document.getElementById("case-"+id);
      if(card) card.classList.add(cls);
      var slot=document.querySelector('[data-review-state="'+id+'"]');
      if(slot){slot.className="reviewstate "+cls;slot.textContent=text;slot.hidden=false;}
      var chip=document.querySelector('a[href="#case-'+id+'"]');
      if(chip&&cls==="needs-review") chip.classList.add("changed");
    }
  }
  mark(state.stale,"needs-review",
       "CHANGED SINCE YOUR LAST REVIEW - this candidate is new geometry, your "+
       "earlier verdict and comment on it were cleared. Re-review this card.");
  mark(state.standing,"standing",
       "Unchanged since your last review - identical candidate geometry, your "+
       "verdict below still stands.");
  mark(state.unreviewed,"unreviewed",
       "Not yet reviewed in this browser.");
  var changed=document.getElementById("vb-changed");
  changed.textContent=state.stale.length+" of "+Object.keys(FP).length+
    " changed since your last review"+
    (state.unreviewed.length?" \u00b7 "+state.unreviewed.length+" never reviewed":"");
  if(state.stale.length) changed.className="some";
  var radios=document.querySelectorAll('input[type=radio][name^="verdict-"]');
  radios.forEach(function(r){
    if(saved[r.name]===r.value) r.checked=true;
    r.addEventListener("change",function(){
      var id=r.name.replace("verdict-","");
      saved[r.name]=r.value; if(FP[id]!==undefined) fps[id]=FP[id];
      persist();render();});
  });
  document.querySelectorAll("textarea[data-note]").forEach(function(t){
    var id=t.getAttribute("data-note"); if(notes[id]) t.value=notes[id];
    t.addEventListener("input",function(){
      notes[id]=t.value; if(FP[id]!==undefined) fps[id]=FP[id];
      persist();});
  });
  function render(){
    document.getElementById("vb-count").textContent=Object.keys(saved).length+" / __COUNT__ judged";
    document.querySelectorAll('a[href^="#case-"]').forEach(function(a){
      var v=saved["verdict-"+a.getAttribute("href").replace("#case-","")];
      a.style.outline=v?("2px solid "+(v==="accept"?"#3a3":v==="reject"?"#c33":"#ca3")):"";
    });
  }
  document.getElementById("vb-export").addEventListener("click",function(){
    var out={};Object.keys(saved).sort().forEach(function(k){out[k.replace("verdict-","")]={verdict:saved[k]};});
    Object.keys(notes).forEach(function(id){ if(notes[id].trim()){out[id]=out[id]||{};out[id].note=notes[id].trim();} });
    var ta=document.getElementById("vb-out");ta.style.display="block";
    ta.value="PUBLIC48_VERDICTS_JSON "+JSON.stringify(out);ta.select();
    try{document.execCommand("copy");document.getElementById("vb-msg").textContent="copied - paste to Claude";}
    catch(e){document.getElementById("vb-msg").textContent="select the box and copy";}
  });
  document.getElementById("vb-clear").addEventListener("click",function(){
    if(confirm("Clear all verdicts and comments?")){saved={};notes={};fps={};
      localStorage.removeItem(KEY);localStorage.removeItem(NKEY);localStorage.removeItem(FKEY);
      radios.forEach(function(r){r.checked=false;});
      document.querySelectorAll("textarea[data-note]").forEach(function(t){t.value="";});render();}
  });
  document.getElementById("vb-dl").addEventListener("click",function(){
    var out={};Object.keys(saved).sort().forEach(function(k){out[k.replace("verdict-","")]={verdict:saved[k]};});
    Object.keys(notes).forEach(function(id){ if(notes[id].trim()){out[id]=out[id]||{};out[id].note=notes[id].trim();} });
    var blob=new Blob([JSON.stringify(out,null,1)],{type:"application/json"});
    var a=document.createElement("a");a.href=URL.createObjectURL(blob);
    a.download="public48_verdicts.json";document.body.appendChild(a);a.click();
    setTimeout(function(){URL.revokeObjectURL(a.href);a.remove();},1000);
    document.getElementById("vb-msg").textContent="saved public48_verdicts.json to Downloads";
  });
  render();
})();
</script>
"""


def verdict_storage_key(run_dir: Path) -> str:
    """Default localStorage key for one run's verdicts.

    Derived from the run directory name, so a board rebuilt from the same run
    finds the verdicts already in the browser.  An iterative loop that writes a
    new run directory every round must pass an explicit key instead
    (``review_board.py --verdict-key``), otherwise each round starts the human's
    comments from nothing.
    """

    return f"public48-verdicts-{run_dir.name}"


def _verdict_tools_html(
    card_count: int, storage_key: str, fingerprints: dict[str, str]
) -> str:
    """Reviewer tools bound to this run's storage key and card fingerprints."""

    payload = json.dumps(fingerprints, sort_keys=True).replace("</", "<\\/")
    return (
        VERDICT_TOOLS.replace("__COUNT__", str(card_count))
        .replace("__KEY__", storage_key)
        .replace("__FINGERPRINTS__", payload)
        .replace("__CLASSIFY__", rh.VERDICT_INVALIDATION_JS)
    )


def render_html(
    records: Sequence[CaseRecord],
    visuals: Sequence[CardVisuals],
    *,
    totals: dict[str, Any],
    run_dir: Path,
    with_reference: bool,
    verdict_key: str | None = None,
    prior_reviews: dict[int, rh.PriorReview] | None = None,
    histories: dict[int, rh.CaseHistory] | None = None,
    fingerprints: dict[int, str] | None = None,
) -> str:
    """Render the reviewer's page.

    ``verdict_key`` overrides the localStorage key so an iterative loop can
    write every round's verdicts and comments to one stable key instead of
    losing them each time the run directory changes name.  ``fingerprints``
    carries the content hash of each card's candidate geometry so the page can
    clear a verdict the reviewer recorded against a different candidate; it is
    derived from the records when the caller does not supply it.
    """

    reviews = prior_reviews or {}
    history_by_index = histories or {}
    prints = dict(fingerprints) if fingerprints is not None else {}
    for record in records:
        prints.setdefault(record.index, rh.candidate_fingerprint(record.candidate_step))
    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Public-48 review board - {html.escape(run_dir.name)}</title>",
        f"<style>{STYLE}</style></head><body>",
        _header_html(
            totals,
            records=records,
            run_dir=run_dir,
            with_reference=with_reference,
            storage_key=verdict_key or verdict_storage_key(run_dir),
        ),
        '<main class="wrap">',
        _legend_html(with_reference=with_reference),
    ]
    for record, rendered in zip(records, visuals, strict=True):
        parts.append(
            _card_html(
                record,
                rendered,
                with_reference=with_reference,
                prior=reviews.get(record.index),
                history=history_by_index.get(record.index),
                show_prior=bool(reviews) or bool(history_by_index),
                fingerprint=prints[record.index],
            )
        )
    parts.append(
        '<footer class="board">Generated by experiments/public48/review_board.py. '
        "Verify with experiments/public48/verify_review_board.py --board &lt;dir&gt;."
        "</footer>"
    )
    parts.append("</main>")
    parts.append(
        _verdict_tools_html(
            len(records),
            verdict_key or verdict_storage_key(run_dir),
            {rh.card_id(record.index): prints[record.index] for record in records},
        )
    )
    parts.append("</body></html>")
    return "\n".join(parts)


def _header_html(
    totals: dict[str, Any],
    *,
    records: Sequence[CaseRecord],
    run_dir: Path,
    with_reference: bool,
    storage_key: str,
) -> str:
    tokens = totals.get("model_tokens") or {}
    cost = totals.get("model_cost_usd")
    cost_value = f"${float(cost):,.2f}" if isinstance(cost, (int, float)) else "n/a"
    cost_note = (
        "from the run summary"
        if isinstance(cost, (int, float))
        else "not recorded in this run"
    )
    return "".join(
        [
            '<header class="board"><div class="wrap">',
            "<h1>Public-48 human review board</h1>",
            f'<div class="sub">run <span class="mono">{html.escape(str(run_dir))}'
            f"</span> &middot; condition "
            f'<span class="mono">{html.escape(str(totals.get("condition") or "unknown"))}'
            "</span> &middot; "
            + (
                "post-hoc human reference ENABLED"
                if with_reference
                else "no ground truth on this board"
            )
            + "</div>",
            '<div class="sub">verdicts and comments persist in this browser under '
            f'<span class="mono">{html.escape(storage_key)}</span></div>',
            '<div class="statgrid">',
            _stat("Cases on board", str(totals.get("cards", 0))),
            _stat_list("Winning route", totals.get("winning_route_counts") or {}),
            _stat_list("Visual verdict", totals.get("visual_verdict_counts") or {}),
            _stat_list("Review camera", totals.get("camera_provenance_counts") or {}),
            _stat(
                "Changed-region zooms",
                f"{int(totals.get('zoom_pairs') or 0)}/"
                f"{int(totals.get('callouts') or 0)}",
                f"{int(totals.get('sub_voxel_changes') or 0)} comparisons below "
                "metric resolution<br>"
                f"{int(totals.get('zoom_unavailable') or 0)} without a zoom, each "
                "with its reason on the card",
            ),
            _stat(
                "Model cost",
                cost_value,
                f"{cost_note}<br>{thousands(tokens.get('input_tokens'))} in / "
                f"{thousands(tokens.get('output_tokens'))} out tokens",
            ),
            "</div>",
            _case_index_html(records),
            "</div></header>",
        ]
    )


def _case_index_html(records: Sequence[CaseRecord]) -> str:
    chips = "".join(
        f'<a href="#case-{record.index:02d}" '
        f'title="{html.escape(record.title)} - verdict {html.escape(record.verdict)}">'
        f'<span class="dot {html.escape(record.verdict)}"></span>'
        f"#{record.index:02d}</a>"
        for record in records
    )
    return f'<nav class="caseindex">{chips}</nav>'


def _stat(key: str, value: str, extra: str | None = None) -> str:
    tail = f"<ul><li><span>{extra}</span></li></ul>" if extra else ""
    return (
        f'<div class="stat"><div class="k">{html.escape(key)}</div>'
        f'<div class="v">{html.escape(value)}</div>{tail}</div>'
    )


def _stat_list(key: str, counts: dict[str, Any]) -> str:
    ordered = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    rows = (
        "".join(
            f"<li><span>{html.escape(str(name))}</span><span>{int(value)}</span></li>"
            for name, value in ordered
        )
        or "<li><span>none</span></li>"
    )
    headline = (
        f"{ordered[0][0]} {int(ordered[0][1])}/"
        f"{sum(int(value) for _, value in ordered)}"
        if ordered
        else "0"
    )
    return (
        f'<div class="stat"><div class="k">{html.escape(key)}</div>'
        f'<div class="v">{html.escape(headline)}</div><ul>{rows}</ul></div>'
    )


def _legend_html(*, with_reference: bool) -> str:
    reference_note = (
        " <b>Post-hoc human reference</b> panels are the request author's own edit; "
        "they were opened only after the candidate was produced and are never part "
        "of any prompt."
        if with_reference
        else " Ground-truth geometry is not on this board."
    )
    return (
        '<div class="legend">Each card shows the verbatim request, then the source '
        "object in its original STEP colours, then the source and the harness "
        "candidate rendered through <b>one shared camera matrix</b>. Cameras come "
        "from the harness camera families only "
        '(<span class="mono">focused_views.target_camera_set</span> and '
        '<span class="mono">grounded_views.canonical_camera_set</span>); no view '
        "is chosen by keyword. Images carry no drawn markers, so every image is "
        "well inside the 3-marker cap. Each card then carries a "
        "<b>changed-region callout</b>: the measured volume, solid and face "
        "deltas, where the change sits, how big it is against one metric voxel, "
        "and a zoomed pair cropped from that same matched camera. A change "
        "smaller than one metric voxel (min(source, ground-truth bbox diagonal) "
        "/ 128, the resolution of the Volume F1 and Diff F1 grids) is flagged "
        "<b>below metric resolution</b>: the official scores cannot see it, so "
        "only the zoom and the numbers can settle those cards."
        + reference_note
        + "</div>"
    )


def _card_html(
    record: CaseRecord,
    visuals: CardVisuals,
    *,
    with_reference: bool,
    prior: rh.PriorReview | None = None,
    history: rh.CaseHistory | None = None,
    show_prior: bool = False,
    fingerprint: str = rh.NO_CANDIDATE_FINGERPRINT,
) -> str:
    verdict_class = record.verdict if record.verdict else "unknown"
    parts = [
        f'<section class="card" id="case-{record.index:02d}" '
        f'data-fingerprint="{html.escape(fingerprint)}">',
        # Filled in by the page's script once it has compared this card's
        # candidate fingerprint against the one the reviewer last judged.
        f'<div class="reviewstate" data-review-state="{record.index:02d}" hidden>'
        "</div>",
        '<div class="head">',
        f'<span class="idx">#{record.index:02d}</span>',
        f'<span class="title">{html.escape(record.title)}</span>',
        f'<span class="rid">{html.escape(record.request_id)}</span>',
        f'<span class="badge">batch {html.escape(record.batch or "?")}</span>',
        f'<span class="badge">{html.escape(record.difficulty or "difficulty ?")}'
        "</span>",
        f'<span class="badge">route {html.escape(record.winning_route or "none")}'
        "</span>",
        f'<span class="badge {html.escape(verdict_class)}">'
        f"verdict {html.escape(record.verdict)}</span>",
        "</div>",
        # The verbatim request must precede every visual on the card.
        '<div class="request"><div class="lbl">Verbatim user request</div>'
        f'<q class="text">{html.escape(record.instruction)}</q></div>',
    ]
    if history is not None:
        parts.append(rh.trend_banner_html(history))
        parts.append(rh.history_table_html(history))
    parts.append(_visuals_html(record, visuals, with_reference=with_reference))
    if show_prior:
        parts.append(rh.prior_review_html(prior, index=record.index))
    parts.append(_verdict_bar_html(record))
    parts.append(_decision_html(record, visuals))
    parts.append(_trials_html(record))
    for note in record.notes:
        parts.append(f'<div class="note">{html.escape(note)}</div>')
    for message in visuals.errors:
        parts.append(f'<div class="err">Render note: {html.escape(message)}</div>')
    parts.append("</section>")
    return "".join(parts)


def _visuals_html(
    record: CaseRecord, visuals: CardVisuals, *, with_reference: bool
) -> str:
    parts = ['<div class="visuals">']
    if visuals.context_image:
        parts.append(
            '<div class="figrow single">'
            + _figure(
                visuals.context_image,
                "Object context - source geometry",
                f"Original STEP assembly colours. {visuals.context_policy}.",
            )
            + "</div>"
        )
    if visuals.camera_provenance == "no_change":
        finer = (
            visuals.candidate_callout is not None
            and visuals.candidate_callout.region.changed
        )
        threshold = (
            millimetres(visuals.change.threshold_mm) if visuals.change else "n/a"
        )
        if finer:
            parts.append(
                '<div class="nochange">The camera-choosing diff found no change at '
                f"its {threshold} threshold, so this card uses the canonical "
                "isometric camera. The finer changed-region measurement below "
                "does find a difference: read the callout, not this line.</div>"
            )
        else:
            parts.append(
                '<div class="nochange">No geometric change: the published candidate '
                "is indistinguishable from the source at the diff threshold "
                f"({threshold}). The two images below are expected to look "
                "identical.</div>"
            )
    if (
        visuals.change is not None
        and visuals.change.changed
        and visuals.change_visible is False
    ):
        parts.append(
            '<div class="nochange">Geometry changed but the edit is not visible: '
            f"the diff found {visuals.change.added_points} added and "
            f"{visuals.change.removed_points} removed sample points, yet only "
            f"{(visuals.pixel_difference or 0.0) * 100:.2f}% of pixels differ across "
            f"the {len(visuals.cameras_tried)} camera(s) tried. The change is most "
            "likely internal or below the render resolution; judge it from the "
            "numbers below, not from the images.</div>"
        )
    if visuals.pair_source and visuals.pair_candidate:
        route = record.winning_route or "unknown route"
        parts.append(
            '<div class="figrow">'
            + _figure(
                visuals.pair_source,
                "Source geometry (harness input)",
                "Unedited input STEP.",
            )
            + _figure(
                visuals.pair_candidate,
                f"Harness candidate - route {route}",
                "Published candidate STEP for this request.",
            )
            + "</div>"
        )
        parts.append(_camera_line(visuals))
    else:
        parts.append(
            '<div class="nochange">No matched source/candidate pair could be '
            "rendered for this request.</div>"
        )
    parts.append(
        _callout_html(
            visuals.candidate_callout,
            "Changed region: source vs harness candidate",
        )
    )
    parts.append(
        _zoom_html(
            visuals.zoom_source,
            visuals.zoom_candidate,
            visuals.candidate_zoom,
            source_role="Source geometry, zoomed to the changed region",
            other_role=(
                "Harness candidate, zoomed to the changed region - route "
                f"{record.winning_route or 'unknown'}"
            ),
        )
    )
    if with_reference and visuals.reference_source and visuals.reference_image:
        parts.append(
            '<div class="figrow">'
            + _figure(
                visuals.reference_source,
                "Source geometry (harness input)",
                "Rendered again inside the reference pair so both reference panels "
                "share one camera matrix.",
            )
            + _figure(
                visuals.reference_image,
                "Post-hoc human reference",
                "The request author's own edit. Opened after candidate generation, "
                "for judgement only.",
                reference=True,
            )
            + "</div>"
        )
        if visuals.reference_camera_note:
            parts.append(
                f'<div class="camline">Reference pair camera: '
                f"{html.escape(visuals.reference_camera_note)}.</div>"
            )
    if with_reference:
        parts.append(
            _callout_html(
                visuals.reference_callout,
                "Changed region: source vs post-hoc human reference",
            )
        )
        parts.append(
            _zoom_html(
                visuals.reference_zoom_source,
                visuals.reference_zoom_image,
                visuals.reference_zoom,
                source_role="Source geometry, zoomed to the changed region",
                other_role=("Post-hoc human reference, zoomed to the changed region"),
                reference=True,
            )
        )
    parts.append("</div>")
    return "".join(parts)


def _callout_html(callout: cr.ChangeCallout | None, title: str) -> str:
    """The always-present numeric callout for one comparison."""

    if callout is None:
        return (
            f'<div class="callout"><div class="what">{html.escape(title)}</div>'
            '<div class="lead">Not measured: this comparison has no geometry on '
            "this board, or its measurement failed. Any failure is recorded in "
            "the render notes at the foot of this card.</div></div>"
        )
    flag = (
        '<div class="flag">below metric resolution</div>'
        if callout.below_metric_resolution
        else ""
    )
    rows = "".join(
        f'<div class="row"><span class="k">{html.escape(key)}</span>'
        f'<span class="v">{html.escape(value)}</span></div>'
        for key, value in callout.rows
    )
    classes = "callout subvoxel" if callout.below_metric_resolution else "callout"
    return (
        f'<div class="{classes}"><div class="what">{html.escape(title)}</div>'
        f'{flag}<div class="lead">{html.escape(callout.headline)}</div>'
        f'<div class="detail">{html.escape(callout.detail)}</div>'
        f'<div class="kv">{rows}</div></div>'
    )


def _zoom_html(
    source_image: str | None,
    other_image: str | None,
    zoom: cr.ZoomPair | None,
    *,
    source_role: str,
    other_role: str,
    reference: bool = False,
) -> str:
    """The zoomed pair, or a stated reason why the whole-part pair is all there is."""

    if zoom is None:
        return ""
    if not zoom.produced or not source_image or not other_image:
        return (
            '<div class="zoomnote missing"><b>No zoomed view:</b> '
            f"{html.escape(zoom.reason)}.</div>"
        )
    fingerprints = (
        zoom.source_orientation_sha256 == zoom.other_orientation_sha256
        and zoom.source_projection_sha256 == zoom.other_projection_sha256
        and zoom.matched is True
    )
    matched_text = (
        "both images share one fitted camera: identical orientation "
        f"{html.escape((zoom.source_orientation_sha256 or 'n/a')[:12])} and "
        f"projection {html.escape((zoom.source_projection_sha256 or 'n/a')[:12])} "
        "matrices, and the identical pixel window was cropped from both"
        if fingerprints
        else "MATRIX MISMATCH - treat this zoom as invalid"
    )
    visibility = ""
    if (zoom.pixel_difference or 0.0) <= 0.0005:
        visibility = (
            " The two zoomed images are effectively identical, so the change is "
            "not visible from this direction even at this magnification."
        )
    return (
        '<div class="figrow">'
        + _figure(source_image, source_role, "Unedited input STEP, same window.")
        + _figure(
            other_image,
            other_role,
            "Same window, same camera matrices.",
            reference=reference,
        )
        + "</div>"
        + '<div class="zoomnote"><b>Zoom</b> '
        + f"{zoom.magnification or 0.0:.1f}x linear, cropped "
        + f"{zoom.crop_px[2] if zoom.crop_px else 0} px out of a "
        + f"{zoom.render_px} px render at camera "
        + f'<span class="mono">{html.escape(zoom.camera_name or "n/a")}</span>; '
        + matched_text
        + " &middot; "
        + f"{(zoom.pixel_difference or 0.0) * 100:.2f}% of pixels differ inside "
        + "the zoom &middot; framed on the padded changed-region box "
        + f"{_point(zoom.box_min_mm)} to {_point(zoom.box_max_mm)}."
        + html.escape(visibility)
        + "</div>"
    )


def _point(point: tuple[float, float, float] | None) -> str:
    if point is None:
        return "n/a"
    return f"({point[0]:.2f}, {point[1]:.2f}, {point[2]:.2f}) mm"


def _figure(src: str, role: str, note: str, *, reference: bool = False) -> str:
    role_class = "role ref" if reference else "role"
    return (
        f'<figure><img src="{html.escape(src)}" alt="{html.escape(role)}">'
        f'<figcaption><span class="{role_class}">{html.escape(role)}</span>'
        f'<span class="note">{html.escape(note)}</span></figcaption></figure>'
    )


def _camera_line(visuals: CardVisuals) -> str:
    match_text = (
        "identical orientation and projection matrices (checked by the renderer)"
        if visuals.cameras_match
        else "MATRIX MISMATCH - treat this pair as invalid"
    )
    change = visuals.change
    change_text = ""
    if (
        change is not None
        and change.changed
        and change.bbox_min_mm
        and change.bbox_max_mm
    ):
        extent = bbox_extent(change)
        change_text = (
            " &middot; changed region "
            f"{millimetres(extent[0])} x {millimetres(extent[1])} x "
            f"{millimetres(extent[2])} at "
            f"({millimetres(change.centroid_mm[0]) if change.centroid_mm else '?'}, "
            f"{millimetres(change.centroid_mm[1]) if change.centroid_mm else '?'}, "
            f"{millimetres(change.centroid_mm[2]) if change.centroid_mm else '?'}), "
            f"{change.added_points} added / {change.removed_points} removed sample "
            "points"
        )
    tried_text = (
        f" &middot; cameras tried {html.escape(', '.join(visuals.cameras_tried))}"
        if len(visuals.cameras_tried) > 1
        else ""
    )
    pixel_text = (
        f" &middot; {visuals.pixel_difference * 100:.2f}% of pixels differ between "
        "the two images"
        if visuals.pixel_difference is not None
        else ""
    )
    return (
        '<div class="camline"><b>Shared camera</b> '
        f'<span class="mono">{html.escape(visuals.camera_name or "n/a")}</span> '
        f"({html.escape(visuals.camera_provenance)}) &middot; "
        f"{html.escape(visuals.camera_policy)} &middot; {match_text} &middot; "
        f'orientation <span class="mono">'
        f"{html.escape((visuals.orientation_sha256 or 'n/a')[:12])}</span> "
        f'projection <span class="mono">'
        f"{html.escape((visuals.projection_sha256 or 'n/a')[:12])}</span> &middot; "
        f"markers drawn {visuals.markers_drawn}/{MAX_MARKERS_PER_IMAGE}"
        f"{pixel_text}{tried_text}{change_text}.</div>"
    )


def _verdict_bar_html(record: CaseRecord) -> str:
    name = f"verdict-{record.index:02d}"
    options = (
        ("accept", "Accept - satisfies the request"),
        ("reject", "Reject - does not satisfy the request"),
        ("unsure", "Unsure - evidence insufficient"),
    )
    buttons = "".join(
        f'<label class="{key}"><input type="radio" name="{name}" value="{key}">'
        f"{html.escape(label)}</label>"
        for key, label in options
    )
    note_id = f"{record.index:02d}"
    return (
        '<div class="verdictbar"><span class="ask">Does this candidate satisfy the '
        f'request?</span><span class="opts">{buttons}</span>'
        f'<div class="comment"><textarea data-note="{note_id}" '
        'placeholder="comment (optional)"></textarea></div></div>'
    )


def _decision_html(record: CaseRecord, visuals: CardVisuals) -> str:
    rows = [
        ("Winning route", record.winning_route or "none"),
        ("Disposition", record.disposition or "none"),
        ("Deciding rule", record.selection_rule or record.deciding_rule or "none"),
        ("Visual verdict", record.verdict),
        (
            "source_similarity",
            number_text(record.source_similarity),
        ),
        ("Case status", record.status),
        ("Causal class", record.causal_class or "none"),
        ("Failure stage", record.failure_stage or "none"),
        (
            "Review camera",
            f"{visuals.camera_name or 'n/a'} ({visuals.camera_provenance})",
        ),
        (
            "Model calls",
            f"{record.model_calls.get('count', 0)} calls, "
            f"{thousands(record.model_calls.get('input_tokens'))} in / "
            f"{thousands(record.model_calls.get('output_tokens'))} out tokens",
        ),
    ]
    body = "".join(
        f'<div class="row"><span class="k">{html.escape(key)}</span>'
        f'<span class="v">{html.escape(str(value))}</span></div>'
        for key, value in rows
    )
    evidence = (
        f'<div class="evidence"><b>Visual verdict evidence:</b> '
        f"{html.escape(record.evidence)}</div>"
        if record.evidence
        else '<div class="evidence">No visual verdict evidence was recorded for the '
        "winning route.</div>"
    )
    error = (
        f'<div class="evidence"><b>Case error:</b> '
        f'<span class="mono">{html.escape(record.error)}</span></div>'
        if record.error
        else ""
    )
    return (
        '<div class="section"><h3>Decision evidence</h3>'
        f'<div class="kv">{body}</div>{evidence}{error}</div>'
    )


def _trials_html(record: CaseRecord) -> str:
    if not record.trials:
        return (
            '<div class="section"><h3>Route trials</h3>'
            "<p>No route trials were recorded for this request.</p></div>"
        )
    headers = (
        "Route",
        "Status",
        "Disposition",
        "Verdict",
        "Rank",
        "source_sim",
        "Oblig.",
        "Hard pred.",
        "Calls",
        "Tokens in/out",
        "Time",
        "What it produced, or why not",
    )
    head = "".join(f"<th>{html.escape(name)}</th>" for name in headers)
    rows = []
    for trial in record.trials:
        outcome = _trial_outcome(trial)
        rows.append(
            "<tr class='win'>" if trial.route == record.winning_route else "<tr>"
        )
        rows.append(
            f'<td class="mono">{html.escape(trial.route)}'
            + (
                ' <span class="badge">winner</span>'
                if trial.route == record.winning_route
                else ""
            )
            + "</td>"
            f"<td>{html.escape(trial.status)}</td>"
            f"<td>{html.escape(trial.disposition)}</td>"
            f'<td><span class="badge {html.escape(trial.verdict)}">'
            f"{html.escape(trial.verdict)}</span></td>"
            f"<td>{'' if trial.rank is None else trial.rank}</td>"
            f"<td>{html.escape(number_text(trial.source_similarity))}</td>"
            f"<td>{html.escape(trial.obligations)}</td>"
            f"<td>{html.escape(trial.predicates)}</td>"
            f"<td>{trial.model_calls}</td>"
            f"<td>{thousands(trial.input_tokens)}/"
            f"{thousands(trial.output_tokens)}</td>"
            f"<td>{seconds_text(trial.duration_ms)}</td>"
            f"<td>{outcome}</td>"
        )
        rows.append("</tr>")
    return (
        '<div class="section"><h3>Per-route trials</h3>'
        f'<div class="tablewrap"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div></div>"
    )


def _trial_outcome(trial: TrialRow) -> str:
    if trial.status == "produced":
        lead = "Produced candidate geometry."
        if trial.evidence:
            lead += f'<span class="why">{html.escape(trial.evidence)}</span>'
        if trial.drop_reason:
            lead += (
                f'<span class="why">dropped: {html.escape(trial.drop_reason)}</span>'
            )
        return lead
    lead = "Produced nothing."
    if trial.failure_stage:
        lead += f" Failed at stage <b>{html.escape(trial.failure_stage)}</b>."
    if trial.drop_reason:
        lead += (
            f'<span class="why">drop reason: {html.escape(trial.drop_reason)}</span>'
        )
    if trial.error:
        lead += (
            f'<span class="why mono">{html.escape(clip_text(trial.error, 320))}</span>'
        )
    return lead
