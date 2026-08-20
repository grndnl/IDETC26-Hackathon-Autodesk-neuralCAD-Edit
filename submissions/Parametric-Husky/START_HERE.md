# Parametric Husky final submission bundle

This is the clean, self-contained submission copy prepared on August 20, 2026.

## Primary deliverables

- Final presentation: `presentation/presentations.pdf`
- Presentation script: `presentation/presentation_script.md`
- Five slide-ready qualitative comparisons: `presentation/assets/comparison_figures/`
- Per-case Diff F1 scores: `presentation/assets/comparison_figures/diff_f1_scores.csv`
- Saved result plots: `presentation/assets/comparison_figures/slide_08_token_consumption.*` and `slide_09_metric_comparison.png`
- Official result summary: `results/official_metrics.json`
- Submission metadata: `SUBMISSION_MANIFEST.json`
- Pull-request copy: `PULL_REQUEST.md`

## Bundle layout

- `docs/` — architecture, benchmark methodology, provenance, and checklist
- `framework/huskyforge/` — frozen public framework source and production configuration
- `outputs/HuskyForge-48/` — all 48 STEP/STL results, settings and audits, plus generated functions where applicable and the output checksum manifest
- `presentation/` — the final PDF, speaker script, and saved comparison/result figures
- `results/` — official metrics, scorecards, token accounting, and the interactive report
- `scripts/` — public runner, packager, result-figure generator, and comparison-figure generator

## Verified contents

- 48 request directories
- 48 STEP outputs
- 48 STL outputs
- 48 settings files
- 48 audit files
- 38 generated-function artifacts; remaining edits use typed operations or explicit fallbacks
- Five organizer-selected comparison figures
- 12-slide, 16:9 presentation PDF

## Deliberate cleanup

The bundle excludes only reproducible or superseded presentation artifacts:

- raw per-panel render caches used to compose the five final comparison PNGs
- failed report-render verification screenshots
- the superseded 18-slide HTML/PDF presentation
- Python bytecode caches and operating-system metadata

No benchmark outputs, framework source files, final figures, metrics, documentation,
or dependencies of the submitted PDF were removed.

## External item still required

The three-minute presentation video is not available locally. Upload it separately as `Parametric-Husky.mp4` according to `docs/SUBMISSION_CHECKLIST.md`.
