# Milestone 12D v6: finish-obligation pipeline

This experiment executes the complete three-clause whistle rebuild through the
public `Harness.run` seam. It isolates four mechanisms:

1. source-only legacy-finish coverage with explicit functional-surface exclusions;
2. reference-rail reconstruction and relational face levelling;
3. target re-resolution after every STEP checkpoint; and
4. topology-aware ordering of exact R20 and R5 fillets.

The execution script does not read the human edit. The scoring script is the
only stage that opens the mapped requestor STEP, after the candidate path and
SHA-256 have been frozen. Because the policy was developed after earlier human
diagnosis, the score is a mechanism diagnostic rather than a holdout estimate.

Run from the repository root:

```bash
uv run python experiments/finish_obligation_pipeline/run_experiment.py
uv run python experiments/finish_obligation_pipeline/score_posthoc.py
uv run python experiments/finish_obligation_pipeline/build_report.py
uv run python experiments/finish_obligation_pipeline/verify_experiment.py
```

Raw traces and geometry are written under
`artifacts/milestone12d_finish_obligation_pipeline_v6/`. The visual report is
generated under `reports/finish-obligation-pipeline-v6/`.

The earlier v1 and v2 runs are retired because their 19 analyst seeds missed one
exterior R10 source fillet. V3 enabled completion but stopped at the second R5
stage. V4 completed geometry but retained a coordinate-specific O1 report gate;
V5 retained coarse relation provenance and an over-broad bridge-created counter.
These versions are retained only as diagnostic history; none is the final run.
