# Batch C Intent Repair

This is the frozen confirmation experiment for Milestone 5.1. It compares the
original single-plan prompt with an ambiguity-aware contract that has deterministic
route precedence and at most one structured repair turn.

## Frozen decision rule

The first applicable route wins:

1. `concept_branches` — an unresolved choice changes topology, mechanism,
   attachment, load path, or architecture.
2. `bounded_variants` — the concept is fixed, but a small parameter or layout
   choice remains.
3. `geometry_grounded` — all remaining choices can be copied or measured from
   the source CAD.
4. `direct` — the instruction explicitly determines one edit.

Concept and bounded routes require two or three variants. Geometry-grounded and
direct routes require one. A route/count contradiction receives one structured
repair prompt; the original response is never overwritten.

## Protocol

- Batch C contains 12 requests and is used once after the Batch B design choice.
- Conditions are `raw_single` and `routed_repair`.
- Three fresh `gpt-5.6-sol` authors receive eight items each through a Latin-square
  assignment.
- Authors receive the same seven source views and compact source inventory for a
  request.
- Audit labels, manifests, requestor edits, and ground-truth geometry are excluded
  from generation prompts.
- Final plans are reviewed condition-blind. Model-assisted scores do not replace
  human review or geometry metrics.

## Commands

```bash
uv run python experiments/intent_repair/run_batch_c.py prepare
# Fill attempt_01 response paths from the three author batches.
uv run python experiments/intent_repair/run_batch_c.py validate-initial
# Fill only generated attempt_02 paths from the repair batches.
uv run python experiments/intent_repair/run_batch_c.py validate-final
uv run python experiments/intent_repair/run_batch_c.py blind
# Fill the three reviewer batches.
uv run python experiments/intent_repair/run_batch_c.py analyze
uv run python experiments/intent_repair/replay_batch_b.py
uv run python experiments/intent_repair/run_execution_gate.py
uv run python experiments/intent_repair/diagnose_all_edge_fillet.py
uv run python experiments/intent_repair/render_execution_diagnostic.py
uv run python experiments/intent_repair/build_report.py
uv run python experiments/intent_repair/verify_intent_repair.py
```

Every command refuses to overwrite a frozen stage. Use a new output directory for
a new run.

## Recorded result

- Batch C produced valid first responses for all 24 condition/request pairs, so no
  live repair turn was needed.
- Condition-blind model-assisted review averaged `7.667/10` for raw single plans
  and `8.917/10` for routed plans; fatal errors fell from three to one.
- These are planning scores, not CAD geometry scores. Ground truth remained closed,
  and the 24 Batch C plans were not executed.
- The typed all-edge gate correctly resolved all 36 source edges but could not apply
  the explicit `0.2 mm` radius as one fillet. Eight edges failed individually at the
  requested radius; the full group passed only at `0.05 mm` or below.
- The next experiment should diagnose compatible edge subsets and return an honest
  partial/clarification outcome instead of silently shrinking an explicit radius.
