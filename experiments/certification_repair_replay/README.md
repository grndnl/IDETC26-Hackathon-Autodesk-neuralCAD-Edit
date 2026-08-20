# Milestone 20: bounded certification repair and regression replay

This experiment has two deliberately separate parts.

1. A fresh public-harness control proves that a failed semantic predicate can
   trigger exactly one planner repair while both CAD candidates remain frozen.
2. The 16-case Milestone 18 guard manifest is replayed as a normalized trace
   audit. Only the whistle rope-ring guard is freshly re-executed; the other 15
   rows classify their frozen historical evidence and current catalog state.

The trace replay is not a 16-case model benchmark and does not claim that 15 old
CAD edits were regenerated. It answers where each previously informative case
would stop under the stricter request-completion gate.

Human reference geometry is not opened by the run script. The rope-ring target
and placement are the previously analyst-frozen post-diagnosis mechanism.

```bash
uv run python experiments/certification_repair_replay/run_experiment.py --replace
uv run python experiments/certification_repair_replay/build_report.py --replace
uv run python experiments/certification_repair_replay/verify_experiment.py
```
