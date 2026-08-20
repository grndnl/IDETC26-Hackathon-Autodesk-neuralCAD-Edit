# OpenAI-only broader edit loop

This experiment removes the known all-edge fillet kernel failure from the active
evaluation and runs three non-fillet edits: a platform hole pattern, a constrained
spanner slot-depth fill, and two central-part covers.

The responsibility split is explicit:

- OpenAI text planning selects a handle-free semantic recipe.
- Harness-owned geometry code resolves targets and executes the recipe.
- Deterministic checks validate dimensions, counts, topology, completeness, and
  volume direction.
- OpenAI image review receives seven matched source/candidate pairs and answers
  only semantic visual questions. Its prompt contains no edit dimensions.

First establish that the compiler and executor can perform all three recipes:

```bash
uv run python experiments/openai_loop/run_recipe_ceiling.py
```

Then run the paid OpenAI-only loop:

```bash
uv run python experiments/openai_loop/run_broader_loop.py \
  --env-file /path/to/.env \
  --allow-live-models
```

Ground truth is not opened by either generation command.

The frozen active run is `artifacts/terra_terra_v3/`. It uses GPT-5.6 Terra for
both planning and visual review. `terra_terra_v1` preserves the rejected
Responses structured-output schema, and `terra_terra_v2` preserves the
JSON-object prompt run that omitted the explicit PlanDraft schema. Neither
failure reached CAD execution and neither is counted as model-quality evidence.

After candidate generation is frozen, score and verify it separately:

```bash
uv run python experiments/openai_loop/score_posthoc.py
uv run python experiments/openai_loop/verify_openai_loop.py
```

The visual report is under `reports/openai-loop-v1/`.
