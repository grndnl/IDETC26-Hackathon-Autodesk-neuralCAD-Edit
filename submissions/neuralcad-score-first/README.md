# NeuralCAD Score-First Harness

This submission uses one target-blind, late-commitment CAD editing policy. A
persistent Engineer inspects the supplied STEP model and request in an
interactive CadQuery/OCC kernel, constructs detached candidate trials, and
records a compact intent. A fresh read-only Reviewer selects the better
interpretation and later verifies the exact selected geometry. The harness
owns promotion, structural validation, repair limits, output materialization,
and provenance.

## Frozen benchmark policy

- model: `gpt-5.6-sol`, high reasoning effort
- profile: `late_commitment_portfolio_v2`
- literal, localized editing with unrelated geometry preserved
- portfolio expansion disabled
- up to three Reviewer-directed repairs
- structurally valid best-candidate fallback if strict verification cannot
  finish within the bounded run
- USD 10 estimated API cost ceiling per case
- six generation cases in parallel
- evaluation deferred until generation is terminal
- organizer metrics evaluated serially at voxel divisor 128

No human target geometry, human edit history, or reference-derived feature is
included in an inference packet. The frozen campaign manifest records the
allowed input-field policy and hashes each task packet.

## Run one case

Set `OPENAI_API_KEY`, or store it in the GNOME keyring under service `openai`
and project `neuralcad-edit`. Then run:

```bash
scripts/run_openai_workbench.sh run \
  --task-json /path/to/task.json \
  --dataset-root /path/to/edit_192_external \
  --case-root /path/to/case
```

`NEURALCAD_PYTHON=/path/to/python` can select an existing Python 3.12 runtime.
Otherwise the launcher uses the repository `.venv` and then `uv`.

## Run the frozen 48-case campaign

First run `scripts/run_adaptive_campaign.py` without `--execute-paid` to create
the target-blind manifest. Re-run with `--execute-paid`, the printed manifest
SHA-256, `--parallel-runs 6`, and `--defer-evaluation`. The paid command rejects
a configuration or task-set mismatch with the frozen manifest.

After generation, `scripts/run_resource_limited_evaluation.py queue` performs
serial 128-resolution evaluation under a per-process memory limit.

## Outputs and evidence

Each case retains the source request, start-model inventory, executed Python
cells, detached trials, same-camera renders, Reviewer transcripts, token/cost
usage by role, exact promoted STEP/STL, seven required views, settings file,
terminal state, and failure/fallback provenance. Final benchmark CAD outputs,
metrics, and presentation assets are added under this directory after the
frozen campaign and organizer-compatible evaluation complete.
