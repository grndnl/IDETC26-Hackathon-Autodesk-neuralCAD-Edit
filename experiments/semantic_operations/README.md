# Milestone 12: semantic CAD operations

This experiment isolates two missing hand capabilities through the existing
`Harness.run(EditTask, output_dir)` seam:

1. `construct_and_attach` builds a new ring in a selected host-face frame,
   establishes a declared material overlap, and fuses it to the host.
2. `remove_edge_finish` removes explicit fillet, chamfer, or mixed face groups
   and asks OpenCascade to extend and heal their support faces.

The run contains three synthetic controls plus two source-only whistle cases.
The whistle finish group is analyst-selected from source geometry and rendered
before execution. It is not an automatic target-grounding result. No human
reference geometry is opened or supplied to either operation.

Run from the repository root:

```bash
uv run python experiments/semantic_operations/run_experiment.py \
  --data-root data/edit_192_external
uv run python experiments/semantic_operations/verify_experiment.py
uv run python experiments/semantic_operations/build_report.py
```

The raw run is written to
`experiments/semantic_operations/artifacts/milestone12_semantic_operations_v1/`.
The visual report is written to `reports/semantic-operations-v1/`.
