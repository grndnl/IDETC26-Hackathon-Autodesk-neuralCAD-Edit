# Milestone 17: visible feature construction

This experiment separates three causes that were previously conflated in the
Coffee lower-back opening failure:

1. a marker can project inside an image while its source face is occluded;
2. a new feature needs request-relative placement, extent, and owner scope, not
   only a host-face handle;
3. a successful Boolean is insufficient unless the requested opening or
   connected addition exists after STEP re-import.

The public `Harness.run` path now accepts a typed `construct_feature` contract
covering openings, bosses, ribs, slots, grooves, flanges, and attached rings.
The Coffee control uses the analyst-frozen rear host from Milestone 16. It is a
post-diagnosis mechanism test, not a blind target-selection result.

## Frozen source-only protocol

- Both the correct rear host and the old wrong host are projected into the same
  request-back view. Ray/B-rep visibility must accept the rear host and classify
  the old host as occluded.
- The correct host must produce the declared 200 x 100 x 30 mm rounded opening
  while preserving assembly solid count and limiting the edit to one owner.
- The old host must fail request-facing surface grounding before Boolean
  execution.
- Synthetic controls exercise boss, rib, slot, groove, and flange construction
  through the same typed operation and semantic review path.
- Four source-only Batch A/C requests audit the next unsupported relations.
  Their ground-truth edits remain closed and Batch D is not accessed.

The frozen evidence is under
`artifacts/milestone17_feature_construction_v1/`. The human-facing report is
under `reports/feature-construction-generalization-v1/`.

## Commands

Generate a new source-only artifact directory:

```bash
uv run python experiments/feature_construction_generalization/run_experiment.py
```

The runner refuses to overwrite an existing artifact. Generate the report from
the frozen summary:

```bash
uv run python experiments/feature_construction_generalization/build_report.py
```

Verify frozen geometry evidence, semantic gates, and report asset hashes:

```bash
uv run python experiments/feature_construction_generalization/verify_experiment.py
```
