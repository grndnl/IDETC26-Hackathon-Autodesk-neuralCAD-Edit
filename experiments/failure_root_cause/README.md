# Milestone 16: edit-failure root-cause diagnosis

This experiment isolates the Coffee-machine failure by changing one contract
layer at a time. It first replays the TG09 execution, then holds the same typed
cut hand fixed while changing the target to the rear shell and deriving the
profile frame and lower placement from the request.

The source-only candidates are frozen before the human reference is opened:

```bash
uv run python experiments/failure_root_cause/run_experiment.py
uv run python experiments/failure_root_cause/score_posthoc.py
uv run python experiments/failure_root_cause/build_report.py
uv run python experiments/failure_root_cause/verify_experiment.py
```

The technical report is generated at `reports/edit-failure-root-cause-v1/`.
