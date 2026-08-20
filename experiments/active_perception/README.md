# Milestone 14: active perception before CAD commitment

This experiment tests a narrow claim: when several source features could match a
request, the harness should actively aim a bounded set of cameras at those
features before planning an edit. It does not assume that extra views recover
unstated mechanical intent or make an unsupported kernel operation executable.

The public seam remains unchanged:

```python
Harness.run(EditTask, output_dir) -> HarnessResult
```

The new private seam sits before the planner:

```python
ActivePerception.perceive(task, snapshot, output_dir)
    -> PerceptionPacket
```

`PerceptionPacket` has three typed outcomes:

- `focused`: exactly one source-grounded target group may continue;
- `ambiguous`: the edit stops before planning;
- `unavailable`: source evidence or rendering failed, so the edit stops.

The scout judge sees an exact request, redacted candidate-group descriptions,
and source images. It never sees B-rep handles, a human-reference model, or a
changed-region label. The renderer receives the private handles only after the
scout has selected a bounded shortlist. When a confirmation judge is configured,
the same module renders the shortlist, asks the second judge to resolve it, and
returns one final typed outcome to `Harness.run`.

## Progressive rounds

| Round | Mechanism tested | Paid calls | Result | Design change for next round |
| --- | --- | ---: | --- | --- |
| `round1_scout` | Target-only scout over seven global views | 5 | The known target remained in the top-three shortlist for 5/5 cases. Three cases remained ambiguous. | Replace enlarged canonical crops with cameras derived from target axes and surface normals. |
| `round2_focus_confirmation` | Contrastive confirmation over two target-aligned views | 3 | Three unique answers, but Front-center was confidently wrong; Coffee and Bracket remained ambiguous. | Require scout/confirmation agreement and preserve non-unique answers as typed stops. |
| `round3_grounded_planning` | Cross-stage consistency gate, locked planner, typed executor | 2 | Three cases stopped before planning, Wheel executed, All-edge failed in the kernel. No wrong-target candidate was published. | Add semantic clarification contracts and broaden deterministic hand operations. |

All five cases were opened during Milestone 13 diagnosis. Their oracle target
groups measure this post-diagnosis mechanism; they are not a blind benchmark
score.

The raw manifests retained a stale five-image scaffold declaration. Actual
provider-call evidence is authoritative: Round 1 used seven global images per
call, Round 2 used two focused images for each of three confirmation calls, and
the two Round 3 planner calls used seven global plus two reused focused images.
No static-versus-active visual-cost comparison is claimed.

## What the three rounds establish

The useful role of active vision is a target gate:

```text
seven global views
    -> target-only shortlist
    -> target-axis / target-normal views
    -> contrastive confirmation
    -> consistency gate
    -> planner sees only one locked group
    -> typed execution
```

The causal split is visible in Round 3:

| Case | Eye / target grounding | Planner | Hand / kernel |
| --- | --- | --- | --- |
| Front-center finish | Scout and focus disagree | Not called | Not called |
| Coffee opening | Two casing surfaces remain plausible | Not called | Known nonplanar operation gap |
| Bracket hole chamfer | Lug and mounting-hole roles remain plausible | Not called | Existing chamfer operation is capable |
| Wheel slot fillet | Stable target | Correct typed fillet | Exact 12-edge execution completed |
| All-edge rounds | Stable target | Correct typed fillet | CadQuery/OCC fillet failed |

Better cameras fixed a real visibility defect, but they did not recover the
requester's hidden meanings of “front-center,” “back,” or the mechanically
relevant hole family. Those cases need a semantic target contract or one compact
clarification, not more global screenshots.

## Artifacts and reports

The immutable run artifacts are local because the repository ignores experiment
artifact roots:

```text
experiments/active_perception/artifacts/milestone14_active_perception_v1/
```

The tracked reports preserve the exact requests, copied image evidence, result
summaries, and report-side evidence records:

```text
reports/active-perception-round1-scout-v1/
reports/active-perception-round2-focus-confirmation-v1/
reports/active-perception-round3-grounded-planning-v1/
```

Every case places the full human request immediately before its image board. The
Round 3 Wheel comparison intentionally pairs a large visual target view with
deterministic execution evidence: a 2 mm curvature change is not treated as a
reliable VLM measurement task.

The paid replay ran in a dirty pre-commit worktree. Round 3 records an aggregate
harness-code hash, while the reports bind every current manifest and copied
asset by SHA-256. The historical replay is development evidence, not a
bit-for-bit benchmark release; future holdouts should start from a committed
implementation.

## Reproduction

Each round refuses to overwrite a non-empty artifact root. Use a fresh output
directory for a rerun and explicitly authorize paid model calls:

```bash
uv run python -m experiments.active_perception.run_experiment round1_scout \
  --allow-live-models --output-dir /tmp/neuralcad-active-r1
uv run python -m experiments.active_perception.run_experiment round2_focus_confirmation \
  --allow-live-models --output-dir /tmp/neuralcad-active-r2
uv run python -m experiments.active_perception.run_experiment round3_grounded_planning \
  --allow-live-models --output-dir /tmp/neuralcad-active-r3
```

The committed report builder reads the frozen default artifact paths and also
refuses to overwrite an existing report:

```bash
uv run python -m experiments.active_perception.build_reports
uv run python -m experiments.active_perception.verify_experiment
```

## Next experiment

Freeze the three outcomes `stable`, `ambiguous`, and `unsupported` and run them
on untouched requests. Before that holdout, add:

1. a semantic clarification contract for orientation and mechanical-role terms;
2. nonplanar profile attachment/cut and inverse-finish reconstruction;
3. group-isolated contrast panels only when target candidates overlap.
