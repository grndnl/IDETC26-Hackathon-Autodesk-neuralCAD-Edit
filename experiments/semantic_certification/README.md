# Milestone 19: request-level semantic certification

This experiment separates two outcomes that earlier harness revisions conflated:

- **executed**: the typed hand produced a valid, fresh STEP candidate;
- **certified**: every declared request obligation is mapped to executed steps and
  every required deterministic semantic predicate passes.

The first predicate pack contains four reusable families:

1. `feature_exists_in_region`;
2. `reference_relation`;
3. `bounded_semantic_diff`;
4. `component_identity`.

The real Coffee lower-back opening is a source-only mechanism replay using the
already analyst-frozen rear target. Three synthetic positive controls isolate the
four predicate families. A fourth control deliberately asks for two copies while
executing one: its STEP remains valid and useful, but publication is held as
`uncertified`. No human reference geometry or ground truth is opened.

```bash
uv run python experiments/semantic_certification/run_experiment.py
uv run python experiments/semantic_certification/build_report.py
uv run python experiments/semantic_certification/verify_experiment.py
```

Generated evidence is frozen under
`experiments/semantic_certification/artifacts/milestone19_semantic_certification_v1/`.
The technical report is under `reports/semantic-certification-v1/`.
