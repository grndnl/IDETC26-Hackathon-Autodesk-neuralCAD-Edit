# Public-48 breadth run

Milestone 28 runs the current harness once across all 48 public edit requests.
It is a causal triage run, not the final competition submission: one semantic
interpretation, one scout sample, at most one confirmation sample, and one
planner attempt are allowed per request. Candidate visual review and
certification repair are disabled so failures retain their first terminal cause.

Raw calls, renders, and STEP candidates stay ignored under `artifacts/`. Every
request uses an immutable `run_NN` directory; interrupted cases resume in a new
run directory without overwriting partial evidence.

## Result

- 48/48 requests reached a terminal source-only record.
- 11 valid STEP candidates were produced: Batch A 0, B 5, C 5, D 1.
- The 37 stops split into 12 planner/target/feature-contract failures, 9
  semantic recall/coverage failures, 8 under-specified design choices, 7
  geometry/safety failures, and 1 pure kernel-feasibility failure.
- Post-hoc qualitative review labels the 11 candidates as 7 strong, 2
  plausible but visually small, 1 defensible alternate interpretation, and 1
  wrong-target reject.

The technical report is `reports/public48-breadth-v1/index.html`. It shows the
full request before every source/candidate/human-reference comparison and keeps
the source-only run separate from post-hoc scoring.

## Reproduction order

```bash
uv run python experiments/public48_breadth/run_batch.py --batch A \
  --output-dir experiments/public48_breadth/artifacts/m28_batch_A_v1 \
  --env-file .env --allow-live-models
# Repeat for B, C, and D.
uv run python experiments/public48_breadth/aggregate.py
uv run python experiments/public48_breadth/score_posthoc.py
uv run python experiments/public48_breadth/render_quickviews.py
uv run python experiments/public48_breadth/build_report.py
uv run python experiments/public48_breadth/verify_experiment.py
```
