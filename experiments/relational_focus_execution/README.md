# Relational focus and selected-lever execution

This immutable, source-only experiment revisits two human-audited failures from
Milestone 23:

- the whistle candidate generator previously collapsed all opposite-side
  hypotheses to one global axis and rendered no explicit reference side;
- the coffee-machine eye selected the lever, but the selected group never entered
  an execution adapter.

The run preserves exact topology privately, opens no requestor edit or benchmark
ground truth, and uses the live model only for semantic interpretation and visual
target selection. Frozen v4 compiles the selected lever into a deterministic 50 mm
owner-extent change and verifies it after STEP export/re-import. Frozen v5 reruns
only the whistle because its transverse relation cameras are the only code path
changed after v4.

Run:

```bash
uv run python -m experiments.relational_focus_execution.run_experiment \
  --allow-live-models --model gpt-5.6-terra
```
