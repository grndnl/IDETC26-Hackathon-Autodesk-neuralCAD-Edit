# Milestone 6: executable semantic editing

[KNOWN] This experiment connects the frozen Batch C semantic-plan output to
real CAD execution through the public `Harness.run(EditTask, output_dir)` seam.

## Question

[FRAME] Can the aiShapeGrammar pattern—model-authored declarative structure,
deterministic interpretation, retained diagnostics, and engine-owned
geometry—produce inspectable neuralCAD edits without free-form model code?

## Frozen vertical slice

- [KNOWN] `wheel-slot-fillet` replays the stored routed response for “Add a 2
  millimetre fillet to the edges of the scrolling wheel slot.”
- [KNOWN] `all-edge-rounds` replays the stored routed response for “Add rounds
  to all edges of the part. R=0,2mm.”
- [KNOWN] The run makes zero new model calls and does not open the requestor
  edit or any ground-truth-derived measurement.
- [KNOWN] Each stored response is passed through the same planner protocol used
  by live adapters; the harness owns semantic compilation, typed execution,
  STEP validation, and trace recording.

## Run

Every output directory is immutable. Move an old generated directory aside
before intentionally reproducing the experiment.

```bash
rtk uv run python experiments/executable_editing/run_vertical_slice.py
rtk uv run python experiments/executable_editing/build_report.py
rtk uv run python experiments/executable_editing/verify_executable_editing.py
```

## Artifact contract

- `artifacts/run_v1/manifest.json` records the model-response hashes, compiled
  and applied target counts, explicit parameters, exact/partial status, and
  every human-facing visual.
- Each task trace contains the raw response, semantic draft, compiler evidence,
  exact typed plan, kernel attempts, fresh-imported execution record, STEP, and
  STL.
- `reports/executable-editing-v1/` contains the large-image technical report.

## Scope limit

[KNOWN] Milestone 6 compiles two fillet recipe forms only: every source edge,
and the host-side wheel-slot perimeter around a smaller wheel solid. It is a
working architectural slice, not an operation-complete CAD system and not a
benchmark-level performance claim.
