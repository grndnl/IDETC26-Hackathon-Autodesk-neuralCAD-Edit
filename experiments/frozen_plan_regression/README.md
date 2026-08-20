# Frozen-plan regression

This zero-model-call suite discovers every tracked
`experiments/*/artifacts/**/attempt_NN_raw.json` with a tracked sibling
`task.json`. Each response is replayed independently through the public typed
`Harness` with one attempt, execution enabled, and audited plan normalization
enabled. Source-view paths are removed and target-audit rendering is disabled;
the frozen task instruction, source STEP, metadata, and raw planner payload are
otherwise retained.

`manifest.json` separates three facts:

- the original artifact's terminal status;
- the plain current-harness replay baseline;
- the post-normalization expected status used by the regression gate.

The Milestone 9 lever is the registered recovery: its plain Phase-3 baseline is
`failed@schema`, while its expected normalized status is `executed`. For all
other entries, the completed replay is a valid plain baseline only when no
normalization fired. The manifest refresh command enforces that condition.

`fixtures/contract_v1/` additionally preserves five raw Public-48
`typed_focused` planner contracts that were rejected before any CAD execution.
Each fixture stores the capture path and SHA-256, the contract-only SHA-256,
the exact expected pre-normalization validator failure, the normalized route,
and the ordered normalizations. Replay proves that each is rejected by the
unchanged strict validator before normalization and parses after normalization;
this pure contract check opens no STEP data, makes no model calls, and renders
nothing.

Run and verify:

```bash
uv run python experiments/frozen_plan_regression/replay.py \
  --out experiments/frozen_plan_regression/artifacts/contract_v1
uv run python experiments/frozen_plan_regression/verify_frozen_plans.py
```

Refresh the manifest only after recording a complete baseline table:

```bash
uv run python experiments/frozen_plan_regression/replay.py \
  --refresh-manifest \
  --baseline-table experiments/frozen_plan_regression/artifacts/baseline_v1/replay_table.json \
  --manifest-only
```

Ground-truth geometry is never opened by replay or verification. Published
Diff F1 values are copied from existing post-hoc score artifacts; the five
Phase-3 baseline scores supplied with this experiment are retained separately.
