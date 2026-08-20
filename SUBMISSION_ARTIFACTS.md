# NeuralCAD Score-First Submission Artifacts

The final 48-case CAD outputs and organizer-code evaluation results are stored
as a split ZIP archive because the complete archive exceeds GitHub's 100 MB
per-file limit:

- `neuralcad-score-first-submission.z01`
- `neuralcad-score-first-submission.z02`
- `neuralcad-score-first-submission.zip`

Keep all three files in one directory. Most graphical archive tools can open
the `.zip` file directly. To reconstruct a conventional single-file archive
with Info-ZIP:

```bash
zip -s 0 neuralcad-score-first-submission.zip \
  --out neuralcad-score-first-submission-complete.zip
unzip -t neuralcad-score-first-submission-complete.zip
```

The archive contains 48 STEP files, 48 STL files, per-case and aggregate
machine-readable scores, the organizer evaluation summary,
`metric_bar_facets.png`, and an artifact hash manifest.

Aggregate scores across all 48 cases, averaging each case across both human
references:

| Metric | Score |
|---|---:|
| Surface Chamfer similarity | 0.9765575624 |
| Volumetric F1 | 0.8790365314 |
| Volumetric Difference F1 | 0.3581098841 |

The presentation is provided as both `autodesk_hackathon_slides.pptx` and
`autodesk_hackathon_slides.pdf`.
