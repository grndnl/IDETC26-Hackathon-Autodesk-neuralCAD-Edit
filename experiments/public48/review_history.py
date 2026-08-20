#!/usr/bin/env python3
"""Round-over-round history and prior human review for the review board.

The iterative loop re-runs a small set of requests every round, so a card has
to answer two questions the run artifacts alone cannot: *what did the human
already say about this request*, and *is the score moving in the right
direction*.  Both answers are assembled here and rendered as card fragments by
``review_html.py``.

Nothing in this module opens ground-truth geometry.  It reads only

* the post-hoc score files that ``experiments/public48/score.py`` already wrote
  (``artifacts/argus5_r<N>/scores/scores.json``), and
* the human's exported verdict file, whose contents are the human's own words.

The round-0 baseline below is the condition ``portfolio_normalized`` row of
``experiments/public48/artifacts/final48_merged/scores/scores.json``.  That
directory is a local artifact and is not committed, so the five numbers every
later round is compared against are pinned here instead of re-read.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_ROOT = ROOT / "experiments/public48/artifacts"

#: The five requests the organizers judge qualitatively, in ledger order.
ARGUS5_INDICES: tuple[int, ...] = (2, 12, 21, 22, 29)

#: Where the human's exported verdicts land when they press "Download verdicts".
DEFAULT_PRIOR_REVIEWS = Path("/mnt/c/Users/xarthurx/Downloads/public48_verdicts.json")

#: Round directories are ``argus5_r<N>``; round 0 is the pinned baseline below.
ROUND_DIR_GLOB = "argus5_r*"
_ROUND_NUMBER = re.compile(r"^argus5_r(\d+)$")

#: Deltas below this are reported as unchanged rather than as a direction.
DELTA_EPSILON = 1e-4

#: Fingerprint for a card whose candidate geometry does not exist on disk.
NO_CANDIDATE_FINGERPRINT = "no-candidate"

METRIC_KEYS: tuple[str, ...] = ("diff_f1", "vol_f1", "chamfer")
METRIC_LABELS: tuple[tuple[str, str], ...] = (
    ("diff_f1", "Diff F1"),
    ("vol_f1", "Vol F1"),
    ("chamfer", "Chamfer"),
)


@dataclass(frozen=True, slots=True)
class RoundMetrics:
    """One request's three official metrics in one round."""

    diff_f1: float | None
    vol_f1: float | None
    chamfer: float | None
    produced: bool = True

    def value(self, key: str) -> float | None:
        return getattr(self, key)


@dataclass(frozen=True, slots=True)
class Round:
    """One scored round: a label, where it came from, and its per-case rows."""

    label: str
    number: int
    run_dir: Path | None
    condition: str
    rows: dict[int, RoundMetrics]


@dataclass(frozen=True, slots=True)
class HistoryRow:
    """One row of a card's history table, already compared against round 0."""

    label: str
    condition: str
    run_dir: str
    metrics: RoundMetrics
    deltas: dict[str, float | None]
    is_baseline: bool

    def direction(self, key: str) -> str:
        """``up``, ``down``, ``flat``, or ``none`` for one metric's delta."""

        if self.is_baseline:
            return "none"
        delta = self.deltas.get(key)
        if delta is None:
            return "none"
        if delta > DELTA_EPSILON:
            return "up"
        if delta < -DELTA_EPSILON:
            return "down"
        return "flat"


@dataclass(frozen=True, slots=True)
class CaseHistory:
    """Every scored round for one request, baseline first."""

    index: int
    rows: tuple[HistoryRow, ...]

    @property
    def latest(self) -> HistoryRow | None:
        return self.rows[-1] if len(self.rows) > 1 else None

    def regressions(self) -> tuple[str, ...]:
        """Metrics on which the newest round sits below round 0."""

        latest = self.latest
        if latest is None:
            return ()
        return tuple(
            label for key, label in METRIC_LABELS if latest.direction(key) == "down"
        )

    def improvements(self) -> tuple[str, ...]:
        latest = self.latest
        if latest is None:
            return ()
        return tuple(
            label for key, label in METRIC_LABELS if latest.direction(key) == "up"
        )


@dataclass(frozen=True, slots=True)
class PriorReview:
    """One verdict the human recorded on an earlier round's candidate."""

    index: int
    verdict: str
    note: str
    source: str


# --------------------------------------------------------------------------- #
# Round 0 - the pinned baseline every later round is measured against
# --------------------------------------------------------------------------- #

BASELINE_LABEL = "round 0"
BASELINE_CONDITION = "portfolio_normalized"
BASELINE_RUN_DIR = "experiments/public48/artifacts/final48_merged"

ROUND0_BASELINE: dict[int, RoundMetrics] = {
    2: RoundMetrics(0.7564, 0.9950, 0.9849),
    12: RoundMetrics(0.0010, 0.7749, 0.9546),
    21: RoundMetrics(0.0023, 0.9795, 0.9872),
    22: RoundMetrics(0.7979, 0.9998, 0.9854),
    29: RoundMetrics(0.0177, 0.8399, 0.9848),
}

#: Which route won each case in round 0, for the card's context line only.
ROUND0_ROUTE: dict[int, str] = {
    2: "script",
    12: "script",
    21: "script",
    22: "typed_focused",
    29: "script",
}


def baseline_round() -> Round:
    return Round(
        label=BASELINE_LABEL,
        number=0,
        run_dir=ROOT / BASELINE_RUN_DIR,
        condition=BASELINE_CONDITION,
        rows=dict(ROUND0_BASELINE),
    )


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_prior_reviews(path: Path | None) -> dict[int, PriorReview]:
    """Read the human's exported verdicts; an absent or broken file is empty.

    The exported keys are zero-padded ledger indices (``"01"``, ``"29"``).
    Anything that is not an integer key mapping to an object is skipped rather
    than raising: the file is written by a browser download and the board must
    still build without it.
    """

    if path is None:
        return {}
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}

    source = str(path)
    reviews: dict[int, PriorReview] = {}
    for key, value in payload.items():
        try:
            index = int(str(key))
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        verdict = str(value.get("verdict") or "").strip()
        note = str(value.get("note") or "").strip()
        if not verdict and not note:
            continue
        reviews[index] = PriorReview(
            index=index, verdict=verdict or "unrecorded", note=note, source=source
        )
    return reviews


def discover_rounds(
    artifacts_root: Path | None = None, *, include_baseline: bool = True
) -> list[Round]:
    """Every scored ``argus5_r<N>`` round, oldest first, baseline optional."""

    root = Path(artifacts_root) if artifacts_root is not None else ARTIFACTS_ROOT
    rounds: list[Round] = [baseline_round()] if include_baseline else []
    if not root.is_dir():
        return rounds

    found: list[Round] = []
    for scores_path in sorted(root.glob(f"{ROUND_DIR_GLOB}/scores/scores.json")):
        run_dir = scores_path.parent.parent
        match = _ROUND_NUMBER.match(run_dir.name)
        if match is None:
            continue
        loaded = load_round(scores_path, number=int(match.group(1)))
        if loaded is not None:
            found.append(loaded)
    found.sort(key=lambda item: (item.number, item.label))
    return rounds + found


def load_round(
    scores_path: Path, *, number: int, label: str | None = None
) -> Round | None:
    """Read one ``scores.json`` into a round, or ``None`` if it is unusable."""

    try:
        payload = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_rows = payload.get("rows")
    if not isinstance(raw_rows, list):
        return None

    rows: dict[int, RoundMetrics] = {}
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        index = _int_or_none(row.get("index"))
        if index is None:
            continue
        rows[index] = RoundMetrics(
            diff_f1=_float_or_none(row.get("diff_f1")),
            vol_f1=_float_or_none(row.get("vol_f1")),
            chamfer=_float_or_none(row.get("chamfer")),
            produced=bool(row.get("produced")),
        )
    run_dir = Path(scores_path).parent.parent
    return Round(
        label=label or f"round {number}",
        number=number,
        run_dir=run_dir,
        condition=str(payload.get("condition") or "unknown"),
        rows=rows,
    )


def case_history(index: int, rounds: Sequence[Round]) -> CaseHistory | None:
    """Assemble one card's history, or ``None`` when no round scored it."""

    baseline: RoundMetrics | None = None
    for entry in rounds:
        if entry.number == 0 and index in entry.rows:
            baseline = entry.rows[index]
            break

    rows: list[HistoryRow] = []
    for entry in rounds:
        metrics = entry.rows.get(index)
        if metrics is None:
            continue
        is_baseline = entry.number == 0
        deltas = {
            key: _delta(metrics.value(key), baseline.value(key) if baseline else None)
            for key in METRIC_KEYS
        }
        rows.append(
            HistoryRow(
                label=entry.label,
                condition=entry.condition,
                run_dir=_display_path(entry.run_dir),
                metrics=metrics,
                deltas={} if is_baseline else deltas,
                is_baseline=is_baseline,
            )
        )
    if not rows:
        return None
    return CaseHistory(index=index, rows=tuple(rows))


def case_histories(
    indices: Iterable[int], rounds: Sequence[Round]
) -> dict[int, CaseHistory]:
    output: dict[int, CaseHistory] = {}
    for index in indices:
        history = case_history(int(index), rounds)
        if history is not None:
            output[int(index)] = history
    return output


# --------------------------------------------------------------------------- #
# Candidate fingerprints and verdict invalidation
# --------------------------------------------------------------------------- #


def candidate_fingerprint(candidate_step: Path | None) -> str:
    """Content hash of the candidate geometry one card displays.

    The reviewer's verdict is a judgement about *this geometry*, so the thing
    that invalidates it is the geometry changing - not the round number and not
    a timestamp.  Two rounds that emit byte-identical STEP for a request are
    the same candidate and the verdict on it still stands.
    """

    if candidate_step is None:
        return NO_CANDIDATE_FINGERPRINT
    path = Path(candidate_step)
    if not path.is_file():
        return NO_CANDIDATE_FINGERPRINT
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def card_id(index: int) -> str:
    """The zero-padded id the page and localStorage use for one case."""

    return f"{int(index):02d}"


@dataclass(frozen=True, slots=True)
class VerdictState:
    """What happened to the reviewer's stored verdicts on this page load."""

    saved: dict[str, str]
    notes: dict[str, str]
    fingerprints: dict[str, str]
    stale: tuple[str, ...]
    standing: tuple[str, ...]
    unreviewed: tuple[str, ...]


def classify_verdicts(
    current: dict[str, str],
    saved: dict[str, str],
    notes: dict[str, str],
    fingerprints: dict[str, str],
) -> VerdictState:
    """Decide which stored verdicts still describe the candidate on the page.

    This is the specification the page's own JavaScript implements verbatim;
    ``VERDICT_INVALIDATION_JS`` below is the shipped copy and
    ``tests/test_review_board.py`` runs both against the same scenarios.

    ``current`` maps card id -> the fingerprint of the candidate now rendered.
    ``saved`` is keyed ``verdict-<id>`` because that is the radio group name the
    page has always used; ``notes`` and ``fingerprints`` are keyed by card id.

    A card whose stored fingerprint matches keeps its verdict and note.  A card
    whose fingerprint differs - including one stored by an older page that
    recorded no fingerprint at all - is cleared and reported stale.  Ids absent
    from ``current`` are never touched: a round that re-ran only some requests
    must not cost the reviewer their standing verdicts on the rest.
    """

    saved = dict(saved)
    notes = dict(notes)
    fingerprints = dict(fingerprints)
    stale: list[str] = []
    standing: list[str] = []
    unreviewed: list[str] = []

    for identifier in sorted(current):
        key = f"verdict-{identifier}"
        reviewed = bool(saved.get(key)) or bool(
            str(notes.get(identifier) or "").strip()
        )
        if not reviewed:
            unreviewed.append(identifier)
            fingerprints.pop(identifier, None)
            continue
        if fingerprints.get(identifier) == current[identifier]:
            standing.append(identifier)
            continue
        stale.append(identifier)
        saved.pop(key, None)
        notes.pop(identifier, None)
        fingerprints.pop(identifier, None)

    return VerdictState(
        saved=saved,
        notes=notes,
        fingerprints=fingerprints,
        stale=tuple(stale),
        standing=tuple(standing),
        unreviewed=tuple(unreviewed),
    )


#: The shipped implementation of :func:`classify_verdicts`, embedded in the
#: page.  Kept as its own constant so a test can run exactly these bytes.
VERDICT_INVALIDATION_JS = """
function classifyVerdicts(current,saved,notes,fps){
  var stale=[],standing=[],unreviewed=[],ids=Object.keys(current).sort();
  for(var i=0;i<ids.length;i++){
    var id=ids[i],key="verdict-"+id;
    var reviewed=!!(saved[key]||(notes[id]&&String(notes[id]).trim()));
    if(!reviewed){unreviewed.push(id);delete fps[id];continue;}
    if(fps[id]===current[id]){standing.push(id);continue;}
    stale.push(id);delete saved[key];delete notes[id];delete fps[id];
  }
  return {saved:saved,notes:notes,fingerprints:fps,
          stale:stale,standing:standing,unreviewed:unreviewed};
}
"""


# --------------------------------------------------------------------------- #
# Card fragments
# --------------------------------------------------------------------------- #

STYLE = """
.history { margin: 0 18px 16px; }
.history h3 {
  margin: 14px 0 8px; font-size: 12px; letter-spacing: .09em;
  text-transform: uppercase; color: var(--muted);
}
.history table { width: 100%; border-collapse: collapse; font-size: 13px; }
.history th, .history td {
  border: 1px solid var(--line); padding: 5px 8px; text-align: right;
  white-space: nowrap;
}
.history th { background: #f2f5f8; font-weight: 650; }
.history th.lbl, .history td.lbl { text-align: left; }
.history tr.baseline td { background: #f7f9fb; color: var(--muted); }
.history td .d { font-size: 11.5px; display: block; margin-top: 1px; }
.history td.up { background: #e9f6ee; }
.history td.up .d { color: var(--ok); font-weight: 650; }
.history td.down { background: #fbeded; border-color: #d78a8a; }
.history td.down .d { color: var(--bad); font-weight: 750; }
.history td.flat .d { color: var(--muted); }
.history .src {
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 11px; color: var(--muted); overflow-wrap: anywhere;
  white-space: normal;
}
.trend {
  margin: 0 18px 12px; padding: 9px 12px; border-radius: 4px; font-size: 13.5px;
  border: 1px solid var(--line); background: #f7f9fb; color: var(--muted);
}
.trend b { letter-spacing: .04em; text-transform: uppercase; font-size: 12px; }
.trend.regression {
  border: 2px solid var(--bad); background: #fbeded; color: var(--bad);
  font-weight: 650;
}
.trend.improvement { border-color: #b4d6c2; background: #e9f6ee; color: var(--ok); }
.prior {
  margin: 0 18px 16px; padding: 10px 12px; border: 1px dashed #9aa6b2;
  border-left: 5px solid #6d7a87; border-radius: 4px; background: #f4f6f8;
}
.prior .lbl {
  font-size: 11px; letter-spacing: .1em; text-transform: uppercase;
  color: var(--muted); margin-bottom: 6px;
}
.prior .who { font-size: 12.5px; color: var(--muted); margin-bottom: 6px; }
.prior .text { margin: 0; font-size: 14px; line-height: 1.5; }
.prior .none { color: var(--muted); font-style: italic; font-size: 13px; }

/* Per-case verdict invalidation.  The state classes are applied by the page's
   own script once it has compared stored fingerprints against the rendered
   ones, so a card carries no state until the browser has decided. */
.card.needs-review {
  border: 3px solid var(--bad); box-shadow: 0 0 0 4px rgba(140, 32, 32, .12);
}
.card.needs-review > .head { background: #fbeded; }
.card.standing { border-left: 6px solid #4cc38a; }
.card.unreviewed { border-left: 6px solid #e5b04b; }
.reviewstate {
  margin: 0; padding: 11px 18px; font-size: 14px; font-weight: 650;
  border-bottom: 1px solid var(--line);
}
.reviewstate.stale {
  background: var(--bad); color: #fff; letter-spacing: .02em; font-size: 15px;
}
.reviewstate.standing { background: #e9f6ee; color: var(--ok); font-weight: 600; }
.reviewstate.unreviewed { background: #fdf6e6; color: var(--warn); font-weight: 600; }
.caseindex a.changed { border-color: #e06c6c; background: #4a1f1f; }
.caseindex a.changed .dot { background: #e06c6c; }
#vb-changed { font-weight: 750; }
#vb-changed.some { color: #ff9b9b; }
"""


def trend_banner_html(history: CaseHistory | None) -> str:
    """A one-line verdict on the newest round against round 0."""

    if history is None or history.latest is None:
        return ""
    latest = history.latest
    regressions = history.regressions()
    improvements = history.improvements()
    if regressions:
        tone = "regression"
        headline = "Regression vs round 0"
    elif improvements:
        tone = "improvement"
        headline = "Improvement vs round 0"
    else:
        tone = ""
        headline = "Unchanged vs round 0"
    detail = " &middot; ".join(
        f"{label} {_signed(latest.deltas.get(key))}"
        for key, label in METRIC_LABELS
        if latest.deltas.get(key) is not None
    )
    classes = f"trend {tone}".strip()
    return (
        f'<div class="{classes}"><b>{html.escape(headline)}</b> '
        f"({html.escape(latest.label)}): {detail or 'no comparable metrics'}.</div>"
    )


def history_table_html(history: CaseHistory | None) -> str:
    """The full per-round table, round 0 first, every delta measured against it."""

    if history is None:
        return ""
    header = "".join(f"<th>{html.escape(label)}</th>" for _, label in METRIC_LABELS)
    body: list[str] = []
    for row in history.rows:
        cells = []
        for key, _ in METRIC_LABELS:
            direction = row.direction(key)
            delta = row.deltas.get(key)
            delta_html = (
                f'<span class="d">{_arrow(direction)} {_signed(delta)}</span>'
                if delta is not None and not row.is_baseline
                else ""
            )
            cells.append(
                f'<td class="{direction}">{_metric(row.metrics.value(key))}'
                f"{delta_html}</td>"
            )
        produced = "" if row.metrics.produced else " &middot; no candidate produced"
        body.append(
            f'<tr class="{"baseline" if row.is_baseline else "round"}">'
            f'<td class="lbl"><b>{html.escape(row.label)}</b>'
            f'<span class="src">{html.escape(row.condition)}{produced}<br>'
            f"{html.escape(row.run_dir)}</span></td>" + "".join(cells) + "</tr>"
        )
    return (
        '<div class="history"><h3>Round history - official metrics, '
        "delta against round 0</h3><table><thead><tr>"
        f'<th class="lbl">Round</th>{header}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def prior_review_html(prior: PriorReview | None, *, index: int) -> str:
    """The human's earlier verdict, labelled as being about an earlier candidate."""

    if prior is None:
        return (
            '<div class="prior"><div class="lbl">Earlier human review</div>'
            f'<div class="none">Request #{index:02d} was never reviewed in an '
            "earlier round.</div></div>"
        )
    note = (
        f'<p class="text">{html.escape(prior.note)}</p>'
        if prior.note
        else '<p class="none">No comment was recorded with that verdict.</p>'
    )
    return (
        '<div class="prior"><div class="lbl">Earlier human review - on a '
        "PREVIOUS round&#x27;s candidate, not the one shown above</div>"
        f'<div class="who">verdict '
        f'<span class="badge {html.escape(_verdict_class(prior.verdict))}">'
        f"{html.escape(prior.verdict)}</span> &middot; from "
        f'<span class="mono">{html.escape(prior.source)}</span></div>'
        f"{note}</div>"
    )


# --------------------------------------------------------------------------- #
# Plain-text report, for the refresh script's stdout
# --------------------------------------------------------------------------- #


def history_text(histories: dict[int, CaseHistory], titles: dict[int, str]) -> str:
    """The same table as text, one block per case."""

    lines: list[str] = []
    for index in sorted(histories):
        history = histories[index]
        lines.append(f"#{index:02d} {titles.get(index, '')}".rstrip())
        lines.append(
            f"  {'round':<10}{'Diff F1':>10}{'Δ':>10}"
            f"{'Vol F1':>10}{'Δ':>10}{'Chamfer':>10}{'Δ':>10}"
        )
        for row in history.rows:
            cells = []
            for key, _ in METRIC_LABELS:
                cells.append(f"{_metric(row.metrics.value(key)):>10}")
                delta = row.deltas.get(key)
                cells.append(
                    f"{'-':>10}"
                    if row.is_baseline or delta is None
                    else f"{_signed_text(delta, row.direction(key)):>10}"
                )
            lines.append(f"  {row.label:<10}" + "".join(cells))
        flags = history.regressions()
        if flags:
            lines.append(f"  REGRESSION vs round 0 on: {', '.join(flags)}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n" if lines else "no scored rounds yet\n"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _signed(delta: float | None) -> str:
    if delta is None:
        return "n/a"
    if abs(delta) <= DELTA_EPSILON:
        return "0.0000"
    return f"{delta:+.4f}"


def _signed_text(delta: float, direction: str) -> str:
    marker = {"up": "+", "down": "-", "flat": " "}.get(direction, " ")
    if direction == "flat":
        return "0.0000"
    return f"{marker}{abs(delta):.4f}"


def _arrow(direction: str) -> str:
    return {"up": "&#9650;", "down": "&#9660;", "flat": "&#61;"}.get(direction, "")


def _delta(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return value - baseline


def _verdict_class(verdict: str) -> str:
    return {
        "accept": "applied",
        "reject": "absent",
        "unsure": "unknown",
    }.get(verdict, "unknown")


def _display_path(path: Path | None) -> str:
    if path is None:
        return "unknown"
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return None if number != number else number
