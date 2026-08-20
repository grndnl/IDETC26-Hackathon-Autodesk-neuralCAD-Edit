# Milestone 18: semantic coverage matrix

This experiment audits all 48 competition request texts against three independent
pipeline layers:

1. source or request-relative grounding;
2. typed CAD execution capability;
3. deterministic semantic post-condition coverage.

The audit decomposes the requests into 70 obligations. It is analyst-authored and
does not claim that any source target was resolved or any edit executed. Human
reference geometry and ground truth remain unopened.

## Batch boundary

The A-D batches are project-created stratified batches. They are not official
organizer splits. This milestone opens Batch D request text to complete the
48-request audit. Batch D source CAD and human edits remain closed, but Batch D can
no longer be described as an unseen-prompt holdout.

## Build

```bash
uv run python experiments/semantic_coverage/build_matrix.py --replace
uv run python experiments/semantic_coverage/build_report.py --replace
uv run python experiments/semantic_coverage/verify_experiment.py
```

Omit `--replace` after freezing the generated v1 artifact and report. A new audit
revision should use a new versioned directory rather than overwriting v1.

## Interpretation

- `certifiable_path`: grounding, hand, and required predicate types exist in the
  catalog; kernel feasibility and actual target resolution are still unproven.
- `execute_then_verify_partial`: execution is plausible, but grounding or a
  certification relation remains only partially generalized.
- `execute_but_uncertifiable`: a hand path exists, but a required deterministic
  semantic predicate is missing.
- `clarification_or_variants`: the request leaves a consequential design choice
  open; route a clarification or bounded assumption-explicit variants.
- `controlled_stop`: a required grounding or hand operation is absent.

The report is under `reports/semantic-coverage-matrix-v1/`. Every detailed card
shows the complete human request before its obligations.
