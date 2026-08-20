# Typed-execution coverage pilot

This experiment extends the two-task typed-execution probe with four Batch A
requests selected before execution. Candidate generation uses only request text,
source STEP geometry, and source renders. It does not import the database,
ground-truth edit geometry, or scoring code.

The frozen source-only run exercises three executable policies and one deliberate
abstention:

- a source-relative cylindrical-hole grid on two platform solids;
- an explicit 10 mm spanner slot-depth reduction with a preserved 20 mm gap;
- two source-contour-derived covers with explicit 2.54 mm thickness;
- clarification for an open-ended hook locking mechanism.

Run candidate generation first:

```bash
uv run python experiments/coverage_pilot/run_source_only.py
```

Only after the source-only manifest exists, run post-hoc scoring and verification:

```bash
uv run python experiments/coverage_pilot/score_posthoc.py
uv run python experiments/coverage_pilot/verify_coverage_pilot.py
```
