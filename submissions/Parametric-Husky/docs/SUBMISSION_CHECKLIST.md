# Parametric Husky submission checklist

This checklist follows the upstream README as retrieved on August 19, 2026.

## Code pull request

- [x] Consistent descriptive team name: `Parametric Husky`
- [x] Clean submission directory: `submissions/Parametric-Husky/`
- [x] Public framework name: `HuskyForge`
- [x] Reproducible framework source and frozen production configuration
- [x] Public launcher and packaging script
- [x] Exact 48-request STEP outputs
- [x] Exact 48-request STL outputs
- [x] Per-request `settings.json` and audit records
- [x] Normalized Chamfer similarity score
- [x] Volume F1 score
- [x] Diff F1 score, treated as the primary metric
- [x] Clean `metric_bar_facets.png`
- [x] Final presentation PDF
- [x] One presentation slide containing all five required qualitative request IDs
- [x] Public artifact manifest with SHA-256 hashes

## Required qualitative request IDs

- [x] `SUJ2G2UMJQR7PMBX_1759209987.785593`
- [x] `3YH2WFSRM22W7DKT_1769773335.525203`
- [x] `B7A2N74ZJBF9MZHU_1770174133.012106`
- [x] `F332D3FXML85WLR2_1769607142.566352`
- [x] `ZK22J6VYRKQ2RTFD_1758874422.1403751`

## GitHub publication sequence

The GitHub workflow requires separate authorization for staging, committing,
pushing, and opening the pull request. Recommended values are:

```text
Fork remote: https://github.com/hoanganh-2704/IDETC26-Hackathon-Autodesk-neuralCAD-Edit.git
Branch: Parametric-Husky/final-submission
PR base: grndnl/IDETC26-Hackathon-Autodesk-neuralCAD-Edit:main
PR title: [Parametric Husky] Final submission
```

Only `submissions/Parametric-Husky/` should be staged for the submission commit.
The surrounding workspace contains unrelated active research changes.

## External video action

- [ ] Upload the three-minute presentation video to the organizer's shared Drive
- [ ] Name the video `Parametric-Husky.mp4`

The video upload is the only organizer deliverable that cannot be completed from
the local repository alone.
