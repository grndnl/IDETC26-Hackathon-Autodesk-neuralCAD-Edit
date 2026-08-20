# Milestone 22 — semantic-first eye

This source-only ablation tests the user's hypothesis that the harness has been
asking deterministic geometry to solve semantic recognition too early.

For six real benchmark requests, it records three successive conditions:

1. deterministic-first candidate discovery;
2. VLM semantic interpretation followed by generic geometry-query expansion;
3. marker-linked active focus and confirmation over the expanded candidates.

The run does not score against held-back target geometry and does not claim an
edit was executed.  The report separates recognition, topology binding, and
execution explicitly.
