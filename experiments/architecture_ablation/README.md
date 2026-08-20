# Architecture A/B

This source-only experiment compares the pre-refactor harness commit `e466219`
with the architecture-deepened commit `f5a7c3d` on the same six semantic-first
Edit Requests. Both conditions use GPT-5.6 Terra, identical source STEP files,
the same semantic interpreter/focus protocol, and the same deterministic action
adapters. No requestor edit or benchmark ground truth is opened.

Four requests attempt typed execution (Spanner, Blade, Volcano Nozzle, Lever).
Whistle and Bracket remain Grounding-only because this experiment isolates
architecture regression rather than adding new hands.

