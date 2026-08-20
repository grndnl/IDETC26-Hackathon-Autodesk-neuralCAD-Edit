# Public-48 semantic repair

Milestone 27 repairs four public requests after human review exposed three false
conclusions: the flange used an end face instead of the open support footprint,
the front-center candidate list omitted the actual toroidal fillet, and the
Cyclops Aqua reference was already present in the source assembly.

`run_replay.py` re-executes the live-confirmed semantic groups through the public
`Harness.run` seam without another model call. Raw STEP, STL, and trace artifacts
remain ignored under `artifacts/`. The report builder copies only review assets
and concise evidence into `reports/public48-semantic-repair-v1/`.
