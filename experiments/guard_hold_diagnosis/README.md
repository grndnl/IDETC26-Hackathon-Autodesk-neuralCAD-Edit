# Milestone 20B: explain the holds and test the fillet retry

This diagnostic corrects two communication failures in the Milestone 20 report.

1. The eleven pre-execution holds are split into four underdetermined design
   choices, six semantic target/reference grounding gaps, and one missing CAD
   hand. Each record states what is already known, the exact blocker, and the
   module that would unlock it.
2. The all-edge R0.2 mm failure is freshly replayed through `Harness.run`. The
   executor's existing five bounded radius attempts are preserved, followed by
   an independent radius sweep and individual-edge feasibility check.

The run opens no human reference geometry and makes no model calls.

```bash
uv run python experiments/guard_hold_diagnosis/run_experiment.py --replace
uv run python experiments/guard_hold_diagnosis/build_report.py --replace
uv run python experiments/guard_hold_diagnosis/verify_experiment.py
```
