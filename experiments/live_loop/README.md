# Milestone 7B — Live model loop

This experiment replaces the deterministic Milestone 7A review gate with a real
image-capable reviewer while keeping ground truth outside inference.

The first probe reuses two frozen source/candidate packets. It isolates the eye:
the model receives the edit instruction, the typed plan, and seven matched
source/candidate view pairs. It does not receive a reference edit, evaluator score,
or executor completeness flag.

```bash
uv run python experiments/live_loop/run_reviewer_probe.py \
  --env-file /path/to/.env \
  --allow-live-models
```

The default reviewer is `gpt-5.6-terra`. Pass `--models gpt-5.6-luna` for the
cost-focused ablation only after the Terra path is validated.

The closed-loop run uses DeepSeek V4 Flash for source-only semantic planning,
typed CadQuery execution, a deterministic completeness guard, and Terra for the
remaining visual judgment:

```bash
uv run python experiments/live_loop/run_closed_loop.py \
  --env-file /path/to/.env \
  --allow-live-models
```
