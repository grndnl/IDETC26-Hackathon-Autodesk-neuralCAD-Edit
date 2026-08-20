# Milestone 21: interaction policy and bounded autonomous completion

This experiment tests the global ambiguity policy behind the existing
`Harness.run(EditTask, output_dir)` seam.

- Interaction off (default): a missing decision becomes two or three explicit
  variants. Every hard-valid variant executes independently and is ranked by
  deterministic geometry, semantic postconditions, optional visual review, and
  minimal edit magnitude, in that order.
- Interaction on: the harness returns a source-bound `InteractionTicket`. An
  external system can resume with an answer; answers become immutable plan
  constraints. Decline or no response falls back to autonomous completion.
- At most three questions are asked in each of at most three rounds. The module
  contains no UI and does not manage response time.

The 4+6 replay is an honest routing audit over the ten Milestone 20B holds. It
does not claim that all ten CAD edits now succeed. Four design-choice cases now
have a complete control path. Six semantic-grounding cases still need better
case-specific candidate generation or reference-relation discovery.

No model calls or human-reference geometry are used.

```bash
uv run python experiments/interaction_policy/run_experiment.py
uv run python experiments/interaction_policy/build_report.py
uv run python experiments/interaction_policy/verify_experiment.py
```
