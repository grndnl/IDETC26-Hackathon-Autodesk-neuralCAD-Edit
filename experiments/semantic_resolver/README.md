# Semantic resolver experiment

This source-only experiment tests one narrow harness claim: exact B-rep geometry
can shrink a dense visual handle registry before a VLM makes the final target
choice.

The frozen tasks are the two target-selection failures diagnosed in the camera
ablation:

- bearing pin: retain internal coaxial bore surfaces and reject external bosses;
- blade fillet: rank long linear edges by exact length.

Run from the repository root:

```bash
uv run python experiments/semantic_resolver/run_semantic_resolver.py
uv run python experiments/semantic_resolver/score_semantic_resolver.py
uv run python experiments/semantic_resolver/verify_semantic_resolver.py
```

`run_semantic_resolver.py` never reads the oracle or human edit. The separate
scoring step opens `oracle.json`, which was derived from the already-frozen
post-hoc audit in `experiments/camera_ablation/model_run_v1/posthoc_gt/`.

This milestone proves candidate recall and visual simplification only. It does
not prove that a VLM chooses the right candidate or that the CAD edit executes.

## Deferred confirmation test

Status: intentionally deferred while the editing/execution bottleneck is tested.

Resume this test only if later failures still implicate target selection:

1. Reuse the six frozen dense-condition model plans.
2. Generate six sparse-candidate plans with the same model and instructions.
3. Blind-score exact target/group choice, fatal target error, and plan usefulness.
4. Keep execution out of this ablation so it remains an eye/localization test.
