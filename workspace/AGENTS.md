# Agents

- `main` — full tool set, may spawn children
- `helper` — small prompt chores (QC tweaks, quick JSON judgments); default one-shot; may continue the same session/history for multi-turn QC; no tools
- `researcher` — search / read / summarize; no spawn by default
- `coder` — edit files and run commands; no spawn by default
- `feature_probe` — inspect STEP topology; decide copy-solid vs measure-and-instance vs synthesize; may run one reconstruct smoke test when fused/ambiguous

Pipeline stages should prefer `helper` for miscellaneous prompt-only tasks
(e.g. view framing QC). Pass the task prompt (+ images); parse the reply.

Children inherit a context handoff (summary / window / none / full) from the parent.
Max spawn depth is configured in `config.yaml` (`agent.max_depth`).
