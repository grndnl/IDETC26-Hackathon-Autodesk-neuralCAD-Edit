# Compact multimodal variants

[KNOWN] This Milestone 9 experiment uses two non-fillet Batch B requests from
the same 56-solid coffee-machine assembly. It is a targeted architecture test,
not a benchmark-wide performance claim.

## Evidence boundary

- [KNOWN] `run_live.py` uses only the request, source STEP, seven marked source
  renders, and deterministic source inventory.
- [KNOWN] Human edits are opened only by `score_posthoc.py` after
  `candidate_policy_frozen_before_posthoc=true` is written.
- [KNOWN] `run_reviewer_policy_probe.py` ran after post-hoc access, but its
  provider call contains only the frozen source/candidate views. Treat it as a
  diagnostic prompt-policy replay, not a primary result.

## Reproduction

Every output directory is immutable. Use a new version suffix when rerunning.

```bash
rtk uv run python experiments/compact_variants/run_recipe_ceiling.py \
  --output-dir experiments/compact_variants/artifacts/recipe_ceiling_v3

rtk uv run python experiments/compact_variants/run_live.py \
  --allow-live-models \
  --output-dir experiments/compact_variants/artifacts/live_terra_v2

# Update SOURCE_MANIFEST/POSTHOC_DIR before scoring a new frozen run.
rtk uv run python experiments/compact_variants/score_posthoc.py
rtk uv run python experiments/compact_variants/build_report.py
rtk uv run python experiments/compact_variants/verify_compact_variants.py
```

## Recorded result

- [COMPUTED] Compact inventory reduced serialized source evidence from 351,244
  to 10,446 characters on both requests.
- [COMPUTED] The lever candidate scored `0.995434` Diff F1.
- [COMPUTED] The button variants scored `0.695652`, `0.720000`, and `0.400000`
  Diff F1 at 15, 20, and 25 mm; the source-only router selected 20 mm.
- [COMPUTED] All four candidates passed 50/50 deterministic checks.
- [COMPUTED] The original button visual review was a false retry; the narrowed
  diagnostic reviewer policy accepted the same 14 images.

## Artifact storage

[KNOWN] The repository preserves live STEP candidates, manifests, model-call
records, camera packets, scores, and report images. Large STL files and duplicate
recipe-ceiling STEP/STL outputs are intentionally omitted because the scripts
regenerate them from the preserved plans and local source dataset.
