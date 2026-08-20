# Parametric Husky | HuskyForge

> **From Intent to Verified Geometry.**

**HuskyForge** is an evidence-grounded, repair-driven VLM framework for safe
parametric CAD editing. It combines exact B-Rep measurements, seven canonical
views, deterministic typed operations, sandboxed CadQuery generation, bounded
self-repair, and geometry-aware acceptance gates.

This directory is Team **Parametric Husky's** final submission for the Autodesk
neuralCAD-Edit challenge at the IDETC 2026 Hackathon.

## Final result

All automatic scores use the organizer's 48-request benchmark. Higher is better.

| Method | Chamfer similarity | Volume F1 | Diff F1, primary | Recorded cost |
| :--- | ---: | ---: | ---: | ---: |
| Expert human | 0.9800 | 0.9058 | 0.5953 | n/a |
| Organizer GPT-5.2 baseline | 0.9676 | 0.8500 | **0.1836** | $71.14 |
| **HuskyForge** | **0.9665** | **0.8409** | **0.1816** | **$0.7934** |

HuskyForge reaches **98.9% of the GPT-5.2 baseline Diff F1** at **89.7x lower
reported provider cost**. It produced 45 controller-accepted edits and three
explicitly labeled source fallbacks across the 48 requests.

The cost comparison uses recorded provider usage and the pricing assumptions
stored with each run. It is an engineering-efficiency comparison, not an
organizer metric.

![Official score comparison](results/metric_bar_facets.png)

## What is different

The baseline asks a foundation model to iteratively author and repair a complete
CadQuery script from sparse context. HuskyForge turns that open-ended loop into a
governed editing system:

1. **Observe**: inspect the source STEP with OpenCASCADE and render seven labeled
   views before proposing an edit.
2. **Ground**: resolve the instruction against measured faces, edges, axes,
   radii, bounds, and feature candidates.
3. **Forge**: prefer deterministic typed operations; use generated CadQuery only
   when a typed route is unavailable.
4. **Repair**: feed bounded execution and geometry failures into targeted retries.
5. **Verify**: reject invalid solids, source mutation, equivalent no-ops, and
   unsafe candidates before declaring completion.

## Submission contents

| Path | Contents |
| :--- | :--- |
| `framework/huskyforge/` | Standalone HuskyForge implementation and frozen production profile |
| `scripts/run_huskyforge.py` | Public 48-request launcher |
| `scripts/package_submission.py` | Deterministic output and manifest builder |
| `outputs/HuskyForge-48/` | Exact score-bearing STEP/STL outputs and per-request audit data |
| `results/` | Official scores, clean score figure, and interactive technical report |
| `presentation/presentations.pdf` | Final 12-slide presentation PDF |
| `presentation/presentation_script.md` | Three-minute speaker script plus appendix notes |
| `presentation/assets/comparison_figures/` | Saved qualitative comparisons, Diff F1 data, and result plots |
| `docs/ARCHITECTURE.md` | Detailed pipeline and component design |
| `docs/BENCHMARK.md` | Metric definitions, baselines, variants, and limitations |
| `docs/PROVENANCE.md` | Internal-to-public artifact mapping and evidence custody |
| `docs/SUBMISSION_CHECKLIST.md` | Upstream requirement audit and submission commands |

## Reproduce the production run

From the upstream repository root:

```bash
uv sync
export OPENAI_API_KEY="..."
uv run python submissions/Parametric-Husky/scripts/run_huskyforge.py
```

The launcher uses six shards by default and writes the public model identity
`Parametric-Husky_HuskyForge`. It then exports benchmark assets, ingests the
results, and invokes the organizer's evaluation pipeline.

To package an existing frozen run without making provider calls:

```bash
uv run python submissions/Parametric-Husky/scripts/package_submission.py
```

## Design principle

HuskyForge never treats “the script ran” as evidence that the edit succeeded.
A candidate is complete only after the CAD kernel can re-import it, the result
is a valid non-empty solid, the source remained immutable, and the result is
measurably different from the input. If no candidate passes, the framework
records failure honestly and emits a clearly labeled source fallback for
denominator-complete evaluation.

## Citation

```bibtex
@inproceedings{perrett2026neuralcadedit,
  title={neuralCAD-Edit: An Expert Benchmark for Multimodal-Instructed 3D CAD Model Editing},
  author={Perrett, Toby and Bouchard, Matthew and McCarthy, William},
  booktitle={arXiv preprint arXiv:2604.16170},
  year={2026}
}
```

Framework: **HuskyForge**  
Team: **Parametric Husky**  
Proposed PR title: **`[Parametric Husky] Final submission`**
