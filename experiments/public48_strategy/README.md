# Public-48 current status and strategy

This report consolidates the last complete 48-request run (Milestone 28) with
the targeted Milestone 29 and 30 replays. It deliberately separates:

- a comparable single-protocol result: Milestone 28;
- a current evidence overlay: later targeted repairs on selected cases;
- post-diagnosis mechanism demonstrations, which are not counted as autonomous
  request successes.

The operational categories are intended to schedule broad repair rounds, not to
claim a permanent taxonomy:

1. target/reference grounding (`eye`);
2. construction, attachment, geometry feasibility, and postconditions (`hand`);
3. autonomous completion of under-specified design choices (`intent`);
4. remaining typed-plan and owner/relation lowering (`compiler`).

`status_ledger.json` is a frozen, hash-linked extraction of ignored raw artifacts.
`build_report.py` depends only on that ledger and committed report assets.

## Rebuild

When the raw artifacts are available, regenerate the ledger by passing the M28
aggregate/post-hoc files, the M29 contract/lever/covers evidence, and the M30
host/plural/post-hoc evidence to `compile_ledger.py`. Then run:

```bash
uv run python experiments/public48_strategy/build_report.py
uv run python experiments/public48_strategy/verify_report.py
```

The report builder refuses to replace an existing report directory. Use a new
versioned report path when the evidence set changes.
