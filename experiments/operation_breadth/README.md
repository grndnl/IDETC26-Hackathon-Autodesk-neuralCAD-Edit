# Operation breadth experiment

This experiment measures whether the source-only harness can translate every Batch B
request into the shared typed operation catalog, execute the result, and verify it without
opening a reference edit or ground truth.

Build the static A-C coverage matrix:

```bash
uv run python experiments/operation_breadth/build_coverage_matrix.py
```

Render the deterministic catalog gallery used to separate planner failures from
executor capability:

```bash
uv run python experiments/operation_breadth/run_catalog_gallery.py
```

Prepare all source evidence without making model calls:

```bash
uv run python experiments/operation_breadth/run_batch_b.py --prepare-only
```

Run the paid Batch B loop:

```bash
uv run python experiments/operation_breadth/run_batch_b.py \
  --allow-live-models \
  --planner-model gpt-5.6-terra \
  --reviewer-model gpt-5.6-luna
```

To isolate the typed catalog from the ambiguity-contract schema, run the same
pipeline with a single `PlanDraft` output into a new directory:

```bash
uv run python experiments/operation_breadth/run_batch_b.py \
  --allow-live-models \
  --planner-output-schema plan_draft \
  --reuse-planner-evidence experiments/operation_breadth/artifacts/batch_b_terra_luna_v1 \
  --output-dir experiments/operation_breadth/artifacts/batch_b_plan_draft_v2
```

Every output directory is append-forbidden: use a new output path for a rerun. The
manifest records exact requests, plans, operations, deterministic checks, model calls,
and report-facing source/candidate packets. Ground truth remains post-hoc only.

## Interpreting terminal stages

The manifest's terminal stage records where an attempt stopped, not the underlying
reason. In this run:

- `planner` includes both cross-field response-schema rejection and model completion
  budget exhaustion before any JSON was emitted;
- `grounding` includes both selector-to-feature resolution and required-parameter
  binding;
- `execution` includes CAD-kernel failures and planner/compiler parameter-shape
  mismatches;
- pipeline `executed` still requires a separate request-completeness and semantic
  target audit.

The revised HTML report gives each case a more specific root cause. It also records
the human-feedback re-audit: only nozzle shortening remains plausibly complete;
whistle rounding is target-unverified, and whistle rebuild is a false acceptance.

Verify the frozen artifacts:

```bash
uv run python experiments/operation_breadth/verify_operation_breadth.py
```

## Milestone 11A: offline stored-plan replay

Milestone 11A replays the final stored direct `PlanDraft` response for every Batch B
request through the updated compiler and executor. It makes no provider calls and does
not open requestor geometry, ground truth, or Batch D. The request-obligation mapping
is an analyst-authored diagnostic layer; it is not model output or benchmark truth.

Run all 12 stored plans into a new append-only artifact directory:

```bash
uv run python experiments/operation_breadth/run_offline_replay.py \
  --output-dir experiments/operation_breadth/artifacts/<new-run-name>
```

Run one focused case with the same immutable response:

```bash
uv run python experiments/operation_breadth/run_offline_replay.py \
  --task button-pair \
  --output-dir experiments/operation_breadth/artifacts/<new-button-run-name>
```

Rebuild and verify the request-first visual report:

```bash
uv run python experiments/operation_breadth/build_milestone11a_report.py
uv run python experiments/operation_breadth/verify_milestone11a.py
```

The primary replay is frozen under `milestone11a_offline_replay_v1`; the focused
button replay under `milestone11a_button_rebind_v2` records the STEP-round-trip
rebinding fix. Large derived STL meshes and intermediate STEP checkpoints are not
required by the verifier and can be regenerated from the stored source plans.
