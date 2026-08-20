# Public-48 measurement spine

This directory provides one reproducible path from the canonical 48 edit requests
to source-only harness traces, post-hoc geometry scores, and a comparison table.
Ground truth is opened only by `reference_baselines.py` and `score.py`, after
candidate generation.

Build the cached reference and compare it:

```bash
uv run python experiments/public48/reference_baselines.py --from-cache --out experiments/public48/artifacts/reference/
uv run python experiments/public48/compare.py --reference experiments/public48/artifacts/reference/reference.json
```

Run the offline plumbing condition, then score and compare it:

```bash
uv run python experiments/public48/run_all.py --condition observe_only --output-dir experiments/public48/artifacts/observe_only_v1
uv run python experiments/public48/score.py --run-dir experiments/public48/artifacts/observe_only_v1 --out experiments/public48/artifacts/observe_only_v1/posthoc
uv run python experiments/public48/compare.py --reference experiments/public48/artifacts/reference/reference.json --scores experiments/public48/artifacts/observe_only_v1/posthoc/scores.json
```

The live M28 replay is opt-in and requires `GPT_API_KEY` or `OPENAI_API_KEY`:

```bash
uv run python experiments/public48/run_all.py --condition m28_replay --output-dir experiments/public48/artifacts/m28_replay_v1 --allow-live-models
```

## The five qualitatively judged requests

Requests #2, #12, #21, #22 and #29 are reviewed by hand every improvement round.
One command rebuilds their board from the newest `argus5_r<N>` run, scores it if
nobody has, and prints the round-over-round table:

```bash
DISPLAY=:0 uv run python experiments/public48/refresh_argus5_board.py
DISPLAY=:0 uv run python experiments/public48/refresh_argus5_board.py --round 3
DISPLAY=:0 uv run python experiments/public48/refresh_argus5_board.py \
    --run-dir experiments/public48/artifacts/final48_merged
```

The board always lands at `experiments/public48/artifacts/argus5_live/index.html`,
so one browser tab can stay open across rounds, and every round writes verdicts
to the one browser key `public48-verdicts-argus5`.  A card whose candidate
geometry changed since the reviewer last judged it clears its own verdict and
says so; a card whose candidate is byte-identical keeps it.  Round 0 is the
pinned baseline in `review_history.py`; later rounds are discovered by globbing
`artifacts/argus5_r*/scores/scores.json`.

Run the Phase 0 verifier with:

```bash
uv run python experiments/public48/verify_public48.py
uv run python -m unittest experiments.public48.test_cases -v
```

Run artifacts are ignored under `experiments/public48/artifacts/`; the three
`_seed/*.json` files remain immutable regression fixtures.
