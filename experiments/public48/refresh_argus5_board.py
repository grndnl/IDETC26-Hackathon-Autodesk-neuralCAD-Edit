#!/usr/bin/env python3
"""Rebuild the live review board for the five qualitatively judged requests.

One command per improvement round.  It finds the newest ``argus5_r<N>`` run,
scores it if nobody has, rebuilds the board restricted to requests #2, #12,
#21, #22 and #29 with the post-hoc human reference on, writes it to one stable
path so the reviewer can keep a single browser tab open, and prints the
round-over-round table.

The board is written to ``experiments/public48/artifacts/argus5_live`` and the
reviewer's verdicts persist under one stable browser key
(``--verdict-key``), so a new run directory never wipes their comments.  A
verdict is cleared only when the candidate geometry on the card actually
changed; see ``review_history.classify_verdicts``.

Ground truth is opened twice here, both times post hoc and never in a
generation path: ``score.py`` computes the official metrics, and the board
renders the request author's own edit as a clearly labelled reference.

Usage::

    uv run python experiments/public48/refresh_argus5_board.py
    uv run python experiments/public48/refresh_argus5_board.py --round 3
    uv run python experiments/public48/refresh_argus5_board.py \\
        --run-dir experiments/public48/artifacts/final48_merged

Rendering needs a display: prefix with ``DISPLAY=:0``.

Observed once in 8 runs: the ground-truth case loader (``cases.load_cases``,
reached only under the post-hoc reference) segfaults inside ``mongita``'s
deepcopy.  It happens before the board directory is cleared, so the previous
board is still on disk and the fix is to run the command again.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.public48 import review_history as rh
from experiments.public48.review_board import RENDER_CARDS_PER_PROCESS, build_board

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "experiments/public48/artifacts"
LIVE_BOARD = ARTIFACTS / "argus5_live"
VERDICT_KEY = "public48-verdicts-argus5"
ROUND_NUMBER = re.compile(r"^argus5_r(\d+)$")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--round",
        type=int,
        default=None,
        help="Round number to publish. Default: the newest argus5_r<N> directory.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Publish this run directory instead of an argus5_r<N> round.",
    )
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=ARTIFACTS,
        help="Where the argus5_r<N> round directories live.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=LIVE_BOARD,
        help="Stable board directory the reviewer keeps open.",
    )
    parser.add_argument(
        "--verdict-key",
        default=VERDICT_KEY,
        help="Stable localStorage key for verdicts and comments across rounds.",
    )
    parser.add_argument(
        "--prior-reviews",
        type=Path,
        default=rh.DEFAULT_PRIOR_REVIEWS,
        help="Earlier human verdict export to surface on each card.",
    )
    parser.add_argument(
        "--no-prior-reviews",
        action="store_true",
        help="Do not read any earlier human review file.",
    )
    parser.add_argument(
        "--only-index",
        type=int,
        action="append",
        default=None,
        help=(
            "Restrict the board to these ledger indices (repeatable). Default: "
            f"{', '.join(str(index) for index in rh.ARGUS5_INDICES)}."
        ),
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Do not render the post-hoc human reference. Default is to show it.",
    )
    parser.add_argument(
        "--skip-score",
        action="store_true",
        help="Never score, even when scores/scores.json is missing.",
    )
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Score the run even when scores/scores.json already exists.",
    )
    parser.add_argument(
        "--cards-per-process",
        type=int,
        default=RENDER_CARDS_PER_PROCESS,
        help="Recycle the renderer process after this many cards.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    artifacts_root = args.artifacts_root.resolve()

    try:
        run_dir = resolve_run_dir(
            run_dir=args.run_dir, round_number=args.round, artifacts_root=artifacts_root
        )
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    indices = tuple(args.only_index) if args.only_index else rh.ARGUS5_INDICES
    print(f"run     {run_dir}")
    print(f"cases   {', '.join(f'#{index:02d}' for index in indices)}")

    scores_path = run_dir / "scores" / "scores.json"
    if args.rescore or not scores_path.is_file():
        if args.skip_score:
            print("scores  missing, --skip-score given; history omits this round")
        else:
            print(f"scores  writing {scores_path} (post-hoc, ground truth)")
            score_run_dir(run_dir)
    else:
        print(f"scores  reusing {scores_path}")

    payload = build_board(
        run_dir,
        args.out.resolve(),
        with_reference=not args.no_reference,
        only_index=indices,
        cards_per_process=int(args.cards_per_process),
        verdict_key=args.verdict_key,
        prior_reviews_path=None if args.no_prior_reviews else args.prior_reviews,
        rounds_root=artifacts_root,
    )

    index_html = Path(payload["board_dir"]) / "index.html"
    print(f"board   {index_html}")
    print(
        json.dumps(
            {
                "cards": payload["totals"]["cards"],
                "render_errors": len(payload["render_errors"]),
                "prior_reviews_shown": payload["prior_reviews_shown"],
                "rounds_on_board": [
                    entry["label"] for entry in payload["rounds_on_board"]
                ],
                "verdict_storage_key": payload["verdict_storage_key"],
                "with_reference": payload["with_reference"],
            },
            sort_keys=True,
        )
    )
    for message in payload["render_errors"]:
        print(f"render error #{message['index']:02d}: {message['error']}")

    print()
    print(
        round_over_round_text(payload, artifacts_root=artifacts_root, indices=indices)
    )
    return 0


def resolve_run_dir(
    *, run_dir: Path | None, round_number: int | None, artifacts_root: Path
) -> Path:
    """Explicit directory, a named round, or the newest ``argus5_r<N>``."""

    if run_dir is not None:
        resolved = run_dir.resolve()
        if not (resolved / "cases").is_dir():
            raise FileNotFoundError(f"No cases directory under {resolved}")
        return resolved
    if round_number is not None:
        resolved = artifacts_root / f"argus5_r{int(round_number)}"
        if not (resolved / "cases").is_dir():
            raise FileNotFoundError(f"No cases directory under {resolved}")
        return resolved
    rounds = round_directories(artifacts_root)
    if not rounds:
        raise FileNotFoundError(
            f"No argus5_r<N> run directory under {artifacts_root}; pass --run-dir"
        )
    return rounds[-1][1]


def round_directories(artifacts_root: Path) -> list[tuple[int, Path]]:
    """Every ``argus5_r<N>`` directory holding cases, oldest round first."""

    if not artifacts_root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for path in artifacts_root.glob("argus5_r*"):
        match = ROUND_NUMBER.match(path.name)
        if match is not None and (path / "cases").is_dir():
            found.append((int(match.group(1)), path))
    found.sort()
    return found


def score_run_dir(run_dir: Path) -> None:
    """Score one run in place; imported lazily so the board needs no open3d."""

    from experiments.public48.score import score_run  # noqa: PLC0415

    payload = score_run(run_dir, run_dir / "scores")
    print(
        "scores  "
        + json.dumps(
            {
                "condition": payload["condition"],
                "n_produced": payload["n_produced"],
                "means": payload["means"],
            },
            sort_keys=True,
        )
    )


def round_over_round_text(
    payload: dict[str, Any], *, artifacts_root: Path, indices: Sequence[int]
) -> str:
    """The per-case round-over-round table, plus a one-line regression roll-up."""

    titles = {
        int(card["index"]): str(card.get("title") or "")
        for card in payload.get("cards", [])
    }
    rounds = rh.discover_rounds(artifacts_root)
    histories = rh.case_histories(indices, rounds)
    text = rh.history_text(histories, titles)
    regressions = {
        index: history.regressions()
        for index, history in histories.items()
        if history.regressions()
    }
    if regressions:
        rolled = "; ".join(
            f"#{index:02d} {', '.join(flags)}"
            for index, flags in sorted(regressions.items())
        )
        return f"{text}\nREGRESSIONS vs round 0: {rolled}\n"
    return f"{text}\nNo regression against round 0.\n"


if __name__ == "__main__":
    raise SystemExit(main())
