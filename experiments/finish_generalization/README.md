# Milestone 13: finish-operation generalization

This experiment tests whether the harness mechanisms developed around the
whistle case generalize to six different requests without exposing exact B-rep
handles to the planner. Deterministic source inspection constructs semantic
target groups; the multimodal planner selects a group and an operation; typed
code binds and executes the hidden members.

## Frozen protocol

Batch B is the development slice:

1. Heatbreak chamfer — copy an existing axial finish to the opposite end.
2. Bracket hole chamfer — cover complete through-hole rim clusters.
3. Coffee opening — negative control for semantic side selection and a rounded
   profile cut.

One bounded Batch B revision was permitted after the first run: redundant visual
markers matching a selected group are accepted, explicit profile frames are
honored, and the coffee candidate receives a Boolean semantic-location review.

Batch C is the frozen confirmation slice:

1. Scrolling-wheel slot fillet — relational slot-perimeter selection.
2. Front-center fillet replacement — inverse finish plus deferred chamfer.
3. All-edge rounds — complete quantified selection.

Batch C receives one model attempt per request. Ground-truth geometry remains
closed until every Batch C candidate or terminal failure is frozen.

## Result

The strict frozen Batch C result is 0/3 completed edits, with three different
causes rather than one generic model failure:

1. Scrolling-wheel slot fillet: the planner chose the correct exact 12-edge
   group, but the schema rejected a redundant matching `count=12`. Replaying the
   same response after normalizing that field executes all 12 edges and scores
   `0.931298` Diff F1. The regression is fixed without another model call.
2. Front-center fillet replacement: the planner chose the wrong candidate
   finish, while the actual reference edit changes a torus joined to a planar
   and conical support. That topology is also outside the current removal hand.
3. All-edge rounds: the planner selected all 36 edges at the requested exact
   radius. OpenCascade cannot execute eight source edges individually; a
   28-edge diagnostic partial still leaves four individually infeasible sharp
   edges, so the completeness gate correctly rejects it.

The three Batch B development cases add two more findings. Heatbreak target
grounding and local finish construction are correct, but the official Diff F1
scores both the edited candidate and no-edit source as `1.0`. Bracket execution
is valid but over-selects all six hole families; the human edit changes only the
two lug holes. Both coffee attempts cut the underside instead of the lower rear
and are correctly rejected by semantic review.

Across all six cases, no-edit Diff F1 is incorrectly perfect for two references
with proven local topology changes. Keep the official metrics, but supplement
them with changed-region topology and adaptive local geometry checks.

The human-facing report is under `reports/finish-generalization-v1/`. Raw Batch C
traces remain frozen; the schema salvage and rejected kernel partial are labeled
post-hoc diagnostics and are not counted as confirmation successes.

## Run

```bash
uv run python experiments/finish_generalization/run_experiment.py batch-c \
  --allow-live-models \
  --planner-model gpt-5.6-terra
```

Raw artifacts are written below `artifacts/` and excluded from Git because the
duplicated STEP/STL and render files are large. The final root-level report keeps
the compact manifest, candidate hashes, selected views, and post-hoc scores.

Generate post-hoc scores only after the frozen run:

```bash
uv run python experiments/finish_generalization/score_posthoc.py
```

The report builder expects those local artifacts and refuses to overwrite an
existing report:

```bash
uv run python experiments/finish_generalization/build_report.py
```
