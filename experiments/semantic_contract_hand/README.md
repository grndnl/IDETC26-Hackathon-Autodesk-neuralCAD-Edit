# Milestone 15: semantic target contract + typed hand

This development experiment joins three mechanisms behind the existing
`Harness.run` seam:

1. a handle-free semantic target contract between active perception and planning;
2. a finite two-or-three-choice clarification that stops instead of guessing;
3. typed execution for atomic finish replacement, non-planar profile cuts, and
   profile sweeps along source edges.

The two real cases are post-diagnosis mechanism checks. Their target choices were
learned in Milestones 13–14, so they are not a blind generalization score. The
execution itself remains source-only; held-back edits are opened only by the
separate post-hoc command.

```bash
uv run python experiments/semantic_contract_hand/run_experiment.py
uv run python experiments/semantic_contract_hand/score_posthoc.py
uv run python experiments/semantic_contract_hand/build_report.py
uv run python experiments/semantic_contract_hand/verify_experiment.py
```

Raw artifacts are written to `artifacts/milestone15_semantic_contract_hand_v1/`.
The compact technical report is generated at
`reports/semantic-contract-hand-v1/`.
