# Host-frame recovery

Milestone 30 replays four frozen public construction plans that previously passed
planning but failed because the selected face normal did not match the planner's
world-axis `reference_view`. The replay makes no model calls. An explicit task
policy permits the construction resolver to derive the closest axis-aligned local
frame from the already selected planar host; strict mode remains the default.

## Result

- Rope Ring produces one valid/complete STEP with a connected ring and preserved
  opening after `front → top` frame rebinding.
- Button Pair and Sliding Switch clear the frame check and stop at bounded-profile
  fit; Radiator Ports stops at ring/host connectivity.
- All four replays use frozen plans and zero model calls.
