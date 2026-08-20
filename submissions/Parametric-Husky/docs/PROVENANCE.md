# HuskyForge provenance and evidence custody

## Public identity

| Field | Value |
| :--- | :--- |
| Team | Parametric Husky |
| Framework | HuskyForge |
| Tagline | From Intent to Verified Geometry. |
| Public benchmark user ID | `Parametric-Husky_HuskyForge` |
| Proposed branch | `Parametric-Husky/final-submission` |
| Proposed PR title | `[Parametric Husky] Final submission` |
| Video filename | `Parametric-Husky.mp4` |

## Frozen score-bearing source

The public output bundle is derived from the completed internal run
`v2_deep_repair_10att_e83`. That identifier is retained here solely to make the
submission auditable against the research workspace. It does not appear as the
framework name, presentation title, public output user ID, or reviewer-facing
method label.

| Evidence | Workspace source |
| :--- | :--- |
| Exact generated outputs | `data/model_outputs/edit_v2/cadquery_script/v2_deep_repair_10att_e83/val_edit_text/` |
| Official per-request metrics | `data/edit_192_external/results/all_results.json` |
| Aggregate leaderboard context | `solutions_full/experiments/reports/e73_full/leaderboard_all.json` |
| Autonomous benchmark narrative | `E73_FINAL_AUTONOMOUS_BENCHMARK_REPORT.md` |
| Core production runner | `src/scripts/run_v2_hybrid_full_dataset.py` |
| Governed harness | `solutions/harness_v2/` |
| Full-system ablations | `solutions_full/experiments/reports/` |
| Autonomous launchers | `solutions_autonomous/experiments/` |

## Packaging transformation

`scripts/package_submission.py` selects the latest settings record for each of
the 48 request IDs. It copies the exact STEP, exact scored STL, audit record, and
accepted CadQuery function. The script changes presentation metadata only:

- `userId` becomes `Parametric-Husky_HuskyForge`;
- `edit_id` receives the same public prefix;
- absolute local file paths become submission-relative paths;
- public `team` and `framework` fields are added.

STEP and STL bytes are not rewritten. `outputs/HuskyForge-48/manifest.json`
stores SHA-256 hashes and sizes for every packaged artifact, plus official
per-request metrics and token records.

## Score definitions and sources

The submission reports only the current automatic metrics named by the
organizer: normalized Chamfer similarity, Volume F1, and Diff F1. Raw Chamfer,
IoU, CLIP, DINO, and automatic VLM rating are not presented as current pipeline
scores because the upstream README states they are no longer computed.

The GPT-5.2 and expert-human comparisons use the 48-request aggregate
leaderboard. HuskyForge scores are recomputed from the 48 per-request values in
`all_results.json`. The score figure and report use fixed numeric snapshots, not
live database queries.

## Data-quality decisions

The final run contains 45 controller-accepted outputs and three explicit source
fallbacks. A previous report summarized 44 real validated edits, but its row did
not provide a filter or request-level reconciliation. Direct settings inspection
found 45 `accepted_complete` records, all with `edit_applied: true`. The public
submission therefore uses 45 as the controller acceptance count and avoids
claiming a separately verified “real edit” count.

The incomplete grand-ensemble directory contains only 36 request directories,
no final STL set, and no official score. It is excluded from the final output and
all performance claims.

## Cost evidence

The $0.7934 HuskyForge total is the sum of `token_counts.cost_estimate` from the
latest 48 settings records. The $71.14 GPT-5.2 comparison is the stored baseline
total reported by the benchmark narrative. Cost depends on recorded provider
pricing and is not an official organizer metric; all public material labels it
as reported or recorded cost.

## Rebuild commands

```bash
uv run python submissions/Parametric-Husky/scripts/package_submission.py
uv run python submissions/Parametric-Husky/scripts/build_score_figure.py
```

The generated HTML technical report is built from
`results/report/artifact.json`. The PDF presentation is exported from the
deterministic HTML deck in `presentation/Parametric-Husky-HuskyForge.html`.
