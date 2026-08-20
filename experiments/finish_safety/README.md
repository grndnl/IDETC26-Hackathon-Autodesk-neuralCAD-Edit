# Milestone 12C — Finish Transition Reconstruction

This experiment separates two finish-edit failure modes:

1. `remove_edge_finish` derives a plane from each finish's tangent rails and
   classifies the local support directions. Same-side supports use corner
   sharpening; opposite-side supports receive a source-derived planar bridge;
   ambiguous topology still stops before publication.
2. `copy_edge_finish` copies a compound subtractive finish family through an
   explicit symmetry relation inside a bounded target region. It does not ask a
   model to reduce the source geometry to a guessed scalar radius.

The actual whistle-removal case replays the same 19 targets used in Milestone 12.
It now executes with nine corner anchors, two planar bridges, eight inherited
chain members, and no ambiguous transition. The synthetic control and actual
Whistle Rounding case also execute through `Harness.run`.

The rounding policy was designed after inspecting the human reference. Its
post-hoc score is therefore a mechanism diagnostic, not an unbiased benchmark
result or holdout estimate.

Run from the repository root:

```bash
uv run python experiments/finish_safety/run_experiment.py
uv run python experiments/finish_safety/score_posthoc.py
uv run python experiments/finish_safety/build_report.py
uv run python experiments/finish_safety/verify_experiment.py
```

Raw evidence is under
`experiments/finish_safety/artifacts/milestone12c_finish_transition_v1/`. The
visual report is under `reports/finish-transition-reconstruction-v1/`. The
Milestone 12B controlled-refusal artifact remains alongside it as historical
evidence of the failure before reconstruction existed.
