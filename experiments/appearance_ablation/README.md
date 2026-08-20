# Appearance evidence ablation

Milestone 29 compares three source-only eye inputs on two public requests:

- `grey`: neutral geometry with handle markers;
- `color`: the original Autodesk appearance renders without handle markers;
- `dual`: one image per camera containing the original appearance beside the
  neutral handle-grounded render.

The black-lever request tests an appearance-dependent target. The red-platform
request is a second public control whose wording also names a source color. The
run freezes semantic and focus outputs before `score_ablation.py` applies any
post-hoc target label.

```bash
uv run python experiments/appearance_ablation/run_experiment.py \
  --env-file /path/to/.env --allow-live-models
uv run python experiments/appearance_ablation/score_ablation.py
```

## Result

- Color and aligned dual views identify the tall black lever semantically; the
  original terminal enumeration nevertheless removed its exposed end.
- Retaining both component terminals and source context makes the full harness
  select `face:0391:92d7755a43` and execute an exact 50 mm extension.
- The final lever candidate reaches `0.995434` Diff F1 versus `0` for no edit.
- Across two red-platform trials, color selected both broad platform faces in
  2/2 runs; grey-only did so in 1/2. This is directional small-n evidence, not a
  universal color-accuracy estimate.
