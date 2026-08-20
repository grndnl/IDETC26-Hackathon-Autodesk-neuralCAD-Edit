# M4X — ARGUS

**Team:** M4X
**System:** ARGUS
**Benchmark:** IDETC 2026 / Autodesk neuralCAD-Edit, the 48 public text-conditioned edit requests
**Condition:** `portfolio_argus`
**Run:** `experiments/public48/artifacts/final48_argus`
**Benchmark user id:** `M4X_ARGUS`

**Model:** `openai/gpt-5.6-terra`, served through OpenRouter. This is a **single-model run** —
every one of the 634 model calls the run recorded used that model, on every route and every
stage. Measured from the run's own call traces, not asserted (`manifest.json` →
`observed_models`):

| route | stage | model | calls |
|---|---|---|---|
| `typed_focused` | target grounding | `openai/gpt-5.6-terra` | 198 |
| `typed_direct` | planning | `openai/gpt-5.6-terra` | 116 |
| `cross_route_review` | cross-route visual review | `openai/gpt-5.6-terra` | 93 |
| `script` | CadQuery script generation | `openai/gpt-5.6-terra` | 92 |
| `typed_focused` | semantic interpretation | `openai/gpt-5.6-terra` | 59 |
| `typed_focused` | planning | `openai/gpt-5.6-terra` | 51 |
| `typed_direct` | candidate review | `openai/gpt-5.6-terra` | 25 |

---

## Scores

Means over all 48 requests, computed by `experiments/public48/score.py`, which calls the
organizers' own metric code in `src/utils/evals_diff.py` and
`src/utils/evals_feature_geometric.py`. Every one of the 48 requests is averaged; a missing or
unscorable edit counts **0.0** and is never dropped.

| system | Volumetric Difference F1 | Volumetric F1 | Surface Chamfer similarity | produced |
|---|---|---|---|---|
| **M4X / ARGUS** | **0.2681** | **0.8761** | **0.9690** | 48/48 |
| M4X / ARGUS, 19 Aug run (`portfolio_normalized`) | 0.2135 | 0.8757 | 0.9719 | 48/48 |
| no-op (submit the unedited source) | 0.0625 | 0.8994 | 0.9709 | 48/48 |
| `gpt-5.2` + organizers' CadQuery harness | 0.1836 | 0.8500 | 0.9677 | 48/48 |
| `gemini-3-pro` + organizers' CadQuery harness | 0.0906 | 0.4342 | 0.5104 | 29/48 |
| `claude-sonnet-4.5` + organizers' CadQuery harness | 0.0471 | 0.2030 | 0.3097 | 16/48 |

Reference rows are the frozen measurements in `experiments/public48/_seed/`, produced by
`experiments/public48/reference_baselines.py` with the same metric code over the same 48
requests, on the geometry shipped with the dataset.

ARGUS is **1.46×** the shipped `gpt-5.2` harness and **4.29×** the no-op baseline on the primary
metric, at **$0.39 per edit against `gpt-5.2`'s $1.54**.

By difficulty: easy 0.3846, medium 0.2264, hard 0.1933 Diff F1.
By winning route: `script` 21 requests (0.2240 mean, 36.5% of total Diff F1), `typed_focused` 7
(0.5431, 29.5%), `typed_direct` 10 (0.3365, 26.1%), `passthrough` 8 (0.0000, 0.0%), none 2
(0.5000, 7.8%).

- Machine-readable: `scores/scores.json` (verbatim `score.py` output), `scores/scores.csv`,
  `scores/scores_summary.json` (means, per-difficulty, per-route attribution).
- Human-readable: `SCORES.md` (headline table, per-difficulty, per-route, all 48 rows).
- Results figure: `metric_bar_facets.png`, produced by the organizers' own plotting code.
- Visual report, including a per-request before/after comparison against the 19 Aug run:
  `reports/public48-argus-final-v1/index.html`.

## Cost, measured

Every OpenRouter call trace carries the provider's own billed `usage.cost`. Summing all 634:

| | measured |
|---|---|
| total, 48 edits | **$18.5210** |
| per edit | **$0.3859** |
| input tokens | 5,140,834 (107,101 per edit) |
| output tokens | 696,926 (14,519 per edit) |
| model calls | 634 (26 errored) |

`settings.json` carries the per-request sum as `token_counts.cost_estimate`, which is the field
the benchmark's `cost_barplot.png` reads — so ARGUS has a real bar there, at $0.39 against
`gpt-5.2`'s $1.54, `gemini-3-pro`'s $1.28 and `claude-sonnet-4.5`'s $0.85. This is a billed
figure from the provider, not a list-price calculation.

---

## What is in this directory

```
submissions/M4X/
├── README.md                       this file
├── M4X-ARGUS-presentation.pdf      final presentation
├── metric_bar_facets.png           required results figure, from the organizers' pipeline
├── cost_barplot.png                the pipeline's cost plot
├── all_results.json                the pipeline's per-difficulty per-model score dump
├── SCORES.md                       scores, human readable
├── MODELS.md                       the 48 models, human readable
├── manifest.json                   every packaged file, its SHA-256, route, cost, and scores
├── models.csv                      per-request packaging index
├── scores/
│   ├── scores.json                 score.py output, verbatim
│   ├── scores.csv                  per-request scores
│   └── scores_summary.json         means, baselines, route attribution, difficulty split
├── models/                         all 48 edited models, flat and obviously named
│   ├── 01-3YH2WFSRM22W7DKT-1769773134-1453462.step
│   ├── 01-3YH2WFSRM22W7DKT-1769773134-1453462.stl
│   └── …                           48 × .step + 48 × .stl
└── model_outputs/                  the same 48 models in the organizers' ingestible layout
    └── M4X_ARGUS/
        └── <NN>-<request-id-slug>/
            └── brep_end/<end_time>/
                ├── tmp.step
                ├── tmp.stl
                ├── tmp_toprightiso.png
                ├── tmp_front.png  tmp_back.png  tmp_left.png
                ├── tmp_right.png  tmp_top.png   tmp_bottom.png
                └── settings.json
```

`models/<NN>-<slug>.<ext>` and the matching file under `model_outputs/` are the **same file**
(hard link, identical bytes and inode). The flat directory exists so a reader can map a model to
its `request_id` without opening anything; the nested directory exists because that is the
layout `src/scripts/build_instructions_db.py` ingests. `<slug>` is the `request_id` with `.`
and `_` replaced by `-`; `manifest.json` and `models.csv` carry the exact `request_id`.

**Size.** 588 files, 652 MB on disk: 172 MB of STEP, 500 MB of STL, 10 MB of view PNGs. The
STLs dominate because of the fine tessellation described in point 5 below. Because `models/`
and `model_outputs/` are hard links, git stores each blob once, but a fresh checkout
materializes both paths and therefore writes about 1.3 GB. Deleting `models/` costs nothing but
legibility — every file is still reachable through `model_outputs/` and named in
`manifest.json`.

### Matching the organizers' harness output

`model_outputs/` reproduces what `src/scripts_benchmark_inference/run_harness.py` writes and
what `example_data/` shows:

- one directory per edit containing `brep_end/<timestamp>/`;
- `tmp.step` and `tmp.stl` in that directory;
- the single top-right isometric view plus the six orthographic views, named
  `tmp_<view>.png` for `view` in `toprightiso, front, back, left, right, top, bottom` — the
  exact key set of `VIEW_PROJECTIONS` in `src/utils/cadquery_rendering.py`, rendered at
  1024×1024 by the organizers' own `src/scripts_preprocess/cadquery_convert.py` helpers;
- `settings.json` with `edit_request_id`, `edit_id`, `start_time`, `end_time`, `isHuman`,
  `userId`, `filename`, and `token_counts` — the same key set `run_harness.py` writes, plus one
  namespaced `argus` object carrying provenance (index, difficulty, winning route, condition,
  source SHA-256). Extra keys are ignored by the ingester.

`end_time` is the modification time of the published candidate STEP; `start_time` subtracts the
measured model-call duration for that request. The harness records per-request model time, not
wall-clock start and stop, so these are the closest real timestamps available and
`settings.json` says so.

---

## Reproducing the run

The harness is `src/harnesses/neuralcad/`, driven by `experiments/public48/run_all.py`.
`DISPLAY` must be set — every OpenCascade render fails without an X display.

```bash
DISPLAY=:0 uv run python -m experiments.public48.run_all \
    --condition portfolio_argus \
    --output-dir experiments/public48/artifacts/<tag> \
    --allow-live-models
```

This run was executed as eight concurrent shards and merged into
`experiments/public48/artifacts/final48_argus/`; `manifest.json` records the run directory and
the harness commit. Cases are bounded by `--case-timeout-seconds` (1500 s in this run).

## Reproducing the scores

```bash
# ground truth is opened here and nowhere else
uv run python -m experiments.public48.score \
    --run-dir experiments/public48/artifacts/final48_argus \
    --out experiments/public48/artifacts/final48_argus/scores
```

## Reproducing this package

```bash
DISPLAY=:0 uv run python -m experiments.public48.package_submission \
    --run-dir experiments/public48/artifacts/final48_argus
```

This copies the candidate geometry, renders the seven views per case, writes `settings.json`
with measured token counts and provider cost, joins the scores on, and verifies by SHA-256 that
the geometry being shipped is byte-for-byte the geometry that was scored (`manifest.json` →
`"geometry_verified": true`).

## Reproducing `metric_bar_facets.png`

The figure is written by `src/utils/visualise_results.py::faceted_bar_plot`, driven by
`src/scripts/run_all_benchmarks.py`, which iterates `config["benchmark_eval_users"]`. To make
that code draw an ARGUS bar, ARGUS is registered as a benchmark user:

```bash
PYTHONPATH=$(pwd) uv run python src/scripts/build_instructions_db.py \
    --config src/config/edit_192_external_m4x.json
DISPLAY=:0 PYTHONPATH=$(pwd) uv run python src/scripts/run_all_benchmarks.py \
    --config src/config/edit_192_external_m4x.json
cp data/edit_192_external_m4x/results/{metric_bar_facets.png,cost_barplot.png,all_results.json} \
   submissions/M4X/
```

`src/config/edit_192_external_m4x.json` is the shipped config with three changes:
`models_dir.paths` points at `submissions/M4X/model_outputs`, `benchmark_eval_users.edit` gains
`M4X_ARGUS`, and `storage_dir.path` points at `data/edit_192_external_m4x`. The first two of
those are also applied to the shipped `src/config/edit_192_external.json`, so a judge running
the standard pipeline picks up this submission without editing anything; only `storage_dir`
differs, and only so that our own run did not write into the shipped dataset.

**Why a separate storage directory.** `run_all_benchmarks.py` begins with
`dbm.clean_db_single_edit_per_user_per_request()`, which deletes every edit that is not the
newest for its `(request, user)` pair, together with that edit's B-rep document and all of its
ratings. Ingestion also copies files into `<storage_dir>/breps/`. Both are writes to the shipped
dataset. `data/edit_192_external_m4x/` is a working copy — `mongita_db/` copied, the large
immutable asset trees hard-linked — so the pipeline runs unmodified and the shipped
`data/edit_192_external/` is provably untouched (verified by a full 5,129-file inventory of
sizes and mtimes before and after every ingest and benchmark run).

The figure in this directory is that pipeline's output. It is not a hand-drawn lookalike: the
ARGUS bar is computed by the organizers' metric code from the STEP and STL files in this
directory, inside their database.

**Cross-check.** Averaging the pipeline's own `all_results.json` the way `faceted_bar_plot`
averages it gives Diff F1 **0.268114** and Volume F1 **0.876097** — identical to the last digit
to what `experiments/public48/score.py` reports — and Chamfer 0.968767 against score.py's
0.968956, a difference of 1.9e-4 because the Chamfer metric samples points and `score.py` seeds
the sampler while the pipeline does not. Its baseline rows also reproduce the frozen `_seed`
values (`gpt-5.2` 0.1836 / 0.8500 / 0.9677). Two independent paths through the same metric code
agree on the primary metric exactly.

Two things in the figure are not measurements of ours and should not be read as such:

- The `gpt-5.6-sol_openrouter_cadquery-script` bar sits at 0.00 in all three facets. That model
  is listed in the shipped config's `benchmark_eval_users` but has no edits in the database, so
  the plot draws its placeholder at zero.
- The dashed line is the plot's human baseline, the mean over `other human` edits: Diff F1
  0.5953, Volume F1 0.9058, Chamfer 0.9800. It is the ceiling in the room, and no automatic
  system here is close to it on Diff F1.

---

## What these numbers are, and what they are not

**They are** the three metrics the organizers score, computed by the organizers' code, over all
48 public requests, on the exact files in this directory.

**They are not** any of the following, and we would rather say so than have it discovered:

1. **Volume F1 and Chamfer are not a ranking of edit quality.** Submitting the unedited source
   scores 0.8994 and 0.9709 on them; this run is −0.0233 and −0.0019 against that — it is
   *behind* the no-op baseline on both. Both are
   dominated by the unedited bulk of the part, so a system that never damages the host solid
   sits near the ceiling whether or not it made the requested change. Volumetric Difference F1
   is the only one of the three that isolates the edit, which is why the organizers call it the
   most important metric, and it is the one we lead on.

2. **A third of the benchmark still contributes nothing to the primary metric.** 17 of the 48
   score exactly 0.0000 on Diff F1 and 19 score below 0.005 — improved from 25 and 27 in the
   19 Aug run, but not solved. 8 requests published the unedited source through the
   `passthrough` route and 10 carry the `source_fallback` disposition in total; 2 published a
   partial result from request decomposition; 2 never completed. Against the no-op baseline: 30
   requests better, 2 worse, the rest tied. `SCORES.md` and `scores/scores.csv` name the
   winning route for every request, and `reports/public48-argus-final-v1/index.html` labels
   every row.

3. **The headline gain hides ten regressions.** Against the 19 Aug run, 17 requests improved
   by more than 0.02 and 10 regressed by more than 0.02. Three regressed severely, and one of
   those three (#13) is the metric penalising capability rather than a defect: that request's
   reference edit changes zero voxels on the metric's own grid, so publishing nothing scores a
   perfect 1.0000 and making the requested chamfer scores 0.0000. The other two (#31, #40) are
   real losses, diagnosed from the run's own route-trial records in the report.

4. **These are not held-out results.** The public 48 are the requests the system was developed
   against. Read them as a measurement on known requests, not as an estimate of generalization.
   The model ablation in the report is five requests, not 48, and is labelled as such.

5. **The STL tessellation is not CadQuery's default.** `src/utils/mesh_export.py` exports at an
   absolute linear deflection of one metric voxel edge divided by 80, chosen so our own
   tessellation error falls below what the metric's 128-division voxel grid can resolve. The
   baseline rows above were measured on the meshes shipped with the dataset, which use
   CadQuery's edge-relative default. We ship our STLs, so re-scoring this submission reproduces
   our numbers.

6. **One 48-request run is one sample.** Four separate five-request runs of this same model and
   condition produced visibly different per-request scores. Treat the means as a measurement of
   this run, not as a converged estimate of the system.

7. **Human and VLM ratings are not included.** The organizers run those; this submission carries
   the three automatic metrics only.

---

## System summary

ARGUS runs four independent edit routes concurrently per request and publishes one candidate:

1. `typed_focused` — semantic target discovery, active-perception focus lock, typed plan, typed
   executor.
2. `typed_direct` — planner and reviewer straight into the typed executor, with no discovery or
   perception stage.
3. `script` — the model writes CadQuery, executed in a sandboxed subprocess with an audit hook
   and up to three traceback repairs.
4. `passthrough` — the unedited source, the publication floor.

`portfolio_argus` adds three layers on top of the 19 Aug configuration: plan normalization
(repair planner payloads the harness can derive instead of rejecting them), a cross-route visual
reviewer (one route-neutral verdict per candidate, so selection ranks on observed change rather
than route order — 93 of the 634 model calls), and request decomposition (split a multi-clause
request into ordered steps and checkpoint each, which is what the `partial` disposition records).

A source-only selector picks the winner. The rule it fired is recorded per request in
`manifest.json`; across the 48 it was `visual_verdict` 23 times, `disposition` 9, `predicates` 8,
`route_priority` 6, with 2 cases never reaching selection.

Ground truth is never available to any of this: it is opened only by
`experiments/public48/score.py` and `experiments/public48/reference_baselines.py`, both post
hoc. `SCORES.md` gives the per-route attribution of the final Diff F1.
