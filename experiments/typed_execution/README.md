# Typed execution experiment

This experiment isolates the CAD editing “hand” after target localization. It
uses the frozen source-only resolver targets for two deliberately different
edits:

- blade fillet: a topology-changing operation at the CAD kernel's radius limit;
- bearing pin: a new, separate solid inferred from two coaxial bore surfaces.

The source-only phase reads no human edit and no oracle:

```bash
uv run python experiments/typed_execution/run_source_only.py
```

Only after those candidates are frozen, run the post-hoc scorer:

```bash
uv run python experiments/typed_execution/score_posthoc.py
uv run python experiments/typed_execution/verify_typed_execution.py
```

`score_posthoc.py` computes the repository's current three metrics. It also
creates one clearly labeled bearing oracle-parameter control to distinguish an
execution failure from an under-specified pin-length choice. That control is
diagnostic evidence, never a competition candidate.
