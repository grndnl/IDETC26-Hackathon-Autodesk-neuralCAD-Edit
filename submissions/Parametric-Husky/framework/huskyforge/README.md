# HuskyForge framework source

This directory is the standalone, score-bearing implementation submitted by
Team Parametric Husky.

The public framework is **HuskyForge**. The internal `solutions.harness_v2`
package name is retained only because the Bubblewrap sandbox imports worker
modules through that package boundary. It is not an experiment identifier.

The production path is:

1. `src/scripts/huskyforge_benchmark.py` resolves the dataset request.
2. `solutions/harness_v2/observer.py` measures the source B-Rep and renders the
   requested views.
3. Typed primitives are attempted before generated code.
4. Generated CadQuery executes in `solutions/harness_v2/sandbox.py`.
5. `equivalence.py`, `validators.py`, and `selector.py` reject no-ops, invalid
   solids, and unsafe candidates.
6. The controller emits either `accepted_complete` or an explicit
   `source_fallback_failed` artifact.

The frozen production configuration is
`solutions/experiments/arms/huskyforge-production.json`. Run it through the
team-level `scripts/run_huskyforge.py` entry point.
