# Milestone 7A: closed-loop replay

[KNOWN] This experiment connects typed execution to fresh candidate rendering,
source-only review, repair feedback, benchmark-compatible packaging, and post-hoc
official metrics through the existing `Harness.run(EditTask, output_dir)` seam.

## Frozen integration smoke test

- [KNOWN] Two stored Batch C semantic plans are replayed with zero new model calls.
- [KNOWN] A deterministic completeness reviewer exercises the reviewer adapter but
  does not claim visual or semantic judgment.
- [KNOWN] Source and candidate views are rendered before any reference path is
  opened.
- [KNOWN] Only an accepted candidate is copied into the benchmark package.
- [KNOWN] Human geometry is opened only by `score_posthoc.py`, after the source-only
  manifest freezes the candidate policy and hashes.

## Commands

Each generated location is immutable. Use a new versioned directory for a new run.

```bash
rtk uv run python experiments/closed_loop/run_source_only.py
rtk uv run python experiments/closed_loop/score_posthoc.py
rtk uv run python experiments/closed_loop/build_report.py
rtk uv run python experiments/closed_loop/verify_closed_loop.py
```

## Result

- [COMPUTED] The complete wheel-slot candidate passed the deterministic gate and
  scored `0.931298` Diff F1.
- [COMPUTED] The all-edge candidate was valid but partial, so the strict reviewer
  withheld it and the benchmark submission score became zero.
- [COMPUTED] Post-hoc diagnostic scoring of that rejected candidate produced
  `0.590376` Diff F1.
- [INFERRED] A competition-oriented loop should preserve and submit valid partial
  geometry with explicit warnings rather than equating semantic incompleteness
  with a missing candidate. This policy must be tested on Batch B before adoption.

## Remaining gap

[KNOWN] This milestone proves loop mechanics, not live multimodal performance. The
next run needs a live planner adapter and a live source/candidate reviewer adapter
on four diverse Batch B requests.
