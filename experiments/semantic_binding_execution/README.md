# Milestone 23 — semantic binding plus controlled execution

This experiment tests the full `meaning -> candidates -> active focus -> typed edit`
path without asking the text planner to rediscover operations already explicit in the
requests. The VLM owns semantic interpretation and target choice. A small deterministic
action adapter binds the selected candidate group to the explicit operation and numeric
parameter. Geometry-specific postconditions decide success.

The three execution cases are Spanner, Blade, and Volcano Nozzle. Whistle, Bracket, and
Lever are replayed as binding-only controls after the candidate-recall fixes. V1 is retained
as a failed orchestration diagnostic; V2 aligns the renderer with the two-view focus budget
and retries one malformed provider response. V3 preserves scout rationale during confirmation
and replaces single-face Nozzle offsetting with whole-end component trimming. No reference edit
is opened while targets, operations, or parameters are selected.

```bash
uv run python experiments/semantic_binding_execution/run_experiment.py \
  --allow-live-models
uv run --with drawsvg python \
  experiments/semantic_binding_execution/build_diagrams.py
uv run python experiments/semantic_binding_execution/build_report.py
uv run python experiments/semantic_binding_execution/verify_experiment.py
```

The frozen report is under `reports/semantic-binding-execution-v3/`. Its main
causal findings are:

- Spanner v2 lost the correct scout rationale during confirmation; preserving that
  evidence keeps the correct terminal target and the semantic compiler lock prevents
  silent face substitution.
- Nozzle v2 and v3 select the same threaded terminal. A face offset leaves the owner
  component at 21 mm, while `trim_component_end` reduces its measured extent to 20 mm.
- Blade selects the global 381 mm edge. Exact R6.35 fails in OpenCascade; the second
  bounded attempt at R6.3499365 succeeds and stays within the registered 0.0001 mm
  tolerance.
- Whistle, Bracket, and Lever are binding-only controls. They still require typed
  execution before they can be called completed edits.
