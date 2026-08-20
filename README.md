# CoDeFab — NeuralCAD Edit Harness

CAD editing harness and final competition submission for the IDETC 2026
Autodesk neuralCAD-Edit Hackathon.

The pipeline takes a STEP part plus a natural-language edit description, runs a
multimodal, state-driven editing harness (view QC → intent → CadQuery code →
execution → result QC), and produces a modified STEP/STL. Final competition
results and scoring artifacts live under `submission/`.

## Requirements

- Python 3.10+
- Linux or macOS
- An OpenAI-compatible API key, or a local ChatGPT/Codex OAuth login

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create the local environment file:

```bash
cp .env.example .env
```

For an OpenAI-compatible provider, edit `.env` and set:

```dotenv
DEFAULT_PROVIDER=openai_compat
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=your_api_base_url
MODEL_ID=your_model_id
```

To use an existing local ChatGPT/Codex login:

```dotenv
DEFAULT_PROVIDER=chatgpt_oauth
CHATGPT_AUTH_PATH=/path/to/auth.json
CHATGPT_MODEL=gpt-5.6-sol
CHATGPT_REASONING_EFFORT=medium
```

Do not commit `.env` or OAuth files.

## Repository layout

```text
config.yaml               Pipeline configuration (model, gates, feature probe, …)
src/harness/              Pipeline implementation
workspace/prompts/        Prompt templates used by each pipeline stage
scripts/                  Smoke tests and analysis helpers (see below)
submission/               Final competition submission (see below)
input/                    Competition data (gitignored; download from official repo)
```

## Input format

Place the competition data under `input/`, one case per subdirectory. Each case
must contain a STEP file and a text description:

```text
input/
└── easy_001/
    ├── input.step
    └── description.txt
```

Multiple cases may be placed under the same input directory:

```text
input/
├── easy_001/
├── easy_002/
├── medium_001/
└── hard_001/
```

`input/` is gitignored — the competition data is downloaded separately from the
official repository. To run a batch from a different root, pass `--inputs-dir`.

## Usage

List all discovered cases:

```bash
PYTHONPATH=src python -m harness.pipeline \
  --batch \
  --inputs-dir input \
  --list-cases
```

Run one case:

```bash
PYTHONPATH=src python -m harness.pipeline \
  --input input/easy_001/input.step \
  --description input/easy_001/description.txt \
  --run-id easy_001
```

Run every case in a directory:

```bash
PYTHONPATH=src python -m harness.pipeline \
  --batch \
  --inputs-dir input \
  --run-id evaluation
```

Continue processing after an individual case fails. Add `--stop-on-error` to
stop the batch at the first failure.

Use a different artifact directory:

```bash
PYTHONPATH=src python -m harness.pipeline \
  --batch \
  --inputs-dir input \
  --artifacts-root /path/to/artifacts \
  --run-id evaluation
```

Run without live model or image API calls:

```bash
PYTHONPATH=src python -m harness.pipeline \
  --input input/easy_001/input.step \
  --description input/easy_001/description.txt \
  --run-id offline_test \
  --stub \
  --stub-media
```

By default the pipeline uses the state-driven S2+ edit harness. Pass
`--legacy-s2` to fall back to the old linear S2 JSON → S3 code → exec → S4 QC
loop.

## Runtime artifacts

By default, results are written to:

```text
workspace/artifacts/<run-id>/
```

Each run contains:

```text
01_input/          Copied input STEP and description
02_views/          Input model renders
03_target_render/  Target reference renders
04_structure/      Structured edit data
05_code/           Generated CadQuery code and feature probe
06_output/         output.step and output.stl
07_result_verify/  Output renders and verification files
08_harness/        Iteration history and final report
manifest.json      Run status and artifact paths
usage.csv          Runtime and token usage
```

Batch mode also writes `usage.csv` and `_batch_summary.json` in the artifact
root.

## Submission

Final competition results are collected in `submission/`:

```text
submission/
├── cad/                                  One directory per request
│   └── <request_id>/
│       ├── output.step
│       └── output.stl
├── official_scores.csv                   Official scores per case
├── cost_barplot.png                      Cost / token usage analysis
├── metric_bar_facets.png                 Metric breakdown by case
└── IDETC-CIE-2026-Presentation-CoDeFab.pdf
```

`official_scores.csv` contains, for each of the 48 submitted cases (16 easy,
16 medium, 16 hard):

- `case_id`, `difficulty`, `request_id`
- `chamfer_similarity_norm` — normalized chamfer similarity vs. reference
- `volume_f1` — F1 of the edit-region volume change
- `diff_f1` — F1 of the edited-region difference

## Scripts

Run from the repository root with `PYTHONPATH=src`:

```bash
PYTHONPATH=src python scripts/smoke.py                 # offline smoke tests
PYTHONPATH=src python scripts/smoke.py --live-api      # + live OpenAI-compatible API
PYTHONPATH=src python scripts/smoke.py --live-oauth    # + live ChatGPT OAuth
```

Other helpers:

- `demo_feature_probe.py` — demo of the feature-probe agent on in-memory STEPs
  (no live LLM needed)
- `benchmark_feature_probe.py` — benchmark OCP + optional Palmetto feature
  probing over STEP files
- `calibrate_gates.py` — replay existing artifacts through the four-layer QC
  gates to recalibrate thresholds
- `analyze_low_f1.py` — relate low `diff_f1` to no-effect vs. changed-but-wrong
  outcomes

## Configuration

Edit `config.yaml` to change:

- model and reasoning effort (provider section);
- agent iteration/depth limits and context/handoff policy;
- HTTP tool limits and proxy settings;
- pipeline settings: retry counts, render size, execution timeout,
  feature-probe and Palmetto settings, QC gate thresholds;
- artifact and input directories;
- prompt templates (`pipeline.prompts_dir`, defaults to
  `workspace/prompts/cad_edit`).

To enable the optional Palmetto feature recognizer, set:

```bash
export PALMETTO_ENGINE_PATH=/path/to/palmetto_engine
```

or set `pipeline.feature_probe.palmetto_engine_path` in `config.yaml`.
