# [Parametric Husky] Final submission: HuskyForge

## Team and framework

- Team: **Parametric Husky**
- Framework: **HuskyForge**
- Tagline: **From Intent to Verified Geometry.**
- Submission identity: `Parametric-Husky_HuskyForge`

## Method

HuskyForge is a governed VLM-to-parametric-edit pipeline. It measures and renders
the source B-Rep, grounds the instruction against measured geometry, attempts
typed deterministic operations, uses sandboxed CadQuery generation when needed,
repairs failures with bounded kernel feedback, and accepts completion only after
solid-integrity, source-immutability, and measurable-change checks pass.

## Automatic benchmark results

All values below are arithmetic means over the same 48 text-conditioned requests.

| Method | Chamfer similarity | Volume F1 | Diff F1 | Recorded cost |
|---|---:|---:|---:|---:|
| Organizer GPT-5.2 baseline | 0.9676 | 0.8500 | 0.1836 | $71.14 |
| **HuskyForge** | **0.9665** | **0.8409** | **0.1816** | **$0.7934** |

HuskyForge reaches 98.9% of the organizer baseline Diff F1 at 89.7x lower
recorded provider cost. We frame this as near parity, not superiority. The bundle
contains 45 controller-accepted edits and three explicit source fallbacks.

## Included deliverables

- Reproducible framework source and frozen production configuration
- Public launcher and output-packaging scripts
- 48 STEP outputs and 48 STL outputs
- Per-request settings and execution audits, generated functions for synthesis-path edits, and SHA-256 hashes
- Automatic scorecard and `metric_bar_facets.png`
- Final presentation PDF, including all five organizer-required examples
- Architecture, benchmark, provenance, and submission-checklist documentation

## External video

The three-minute presentation video is delivered separately through the
organizer's shared Drive as `Parametric-Husky.mp4`; it is not stored in this
repository bundle.
