# Milestone 5: ambiguity-aware intent contracts

[KNOWN] This experiment freezes a request-text audit before consulting any
requestor edit or reference geometry.

[FRAME] Each request is routed into exactly one intervention class:

- `direct`: the request identifies one edit without a free decision;
- `geometry_grounded`: missing values can be copied or measured from the source;
- `bounded_variants`: low-dimensional editor choices should produce 2-3 declared
  variants;
- `concept_branches`: a functional request leaves the mechanism or topology open.

[FRAME] The executable module remains behind
`Harness.run(EditTask, output_dir) -> HarnessResult`. A planner may now return an
`IntentProposal`; the harness rejects unresolved or source-invalid variants and
selects among feasible variants using only preflight validity, parameter
provenance coverage, and assumption count.

[KNOWN] This selector is not a semantic quality oracle and does not use human
ground truth.

Run the frozen audit:

```bash
uv run python experiments/intent_contract/audit_requests.py
```

## Batch B result

[COMPUTED] Three fresh `gpt-5.6-sol` authors produced 36 source-only plans under
`raw_single`, `contract_single`, and `contract_branch`; each request's three
conditions used different authors.

[COMPUTED] Condition-blinded model-assisted review means were `8.75/10`,
`9.00/10`, and `9.667/10`, respectively. The clean-provenance sensitivity means
were `8.556`, `8.800`, and `9.636` after excluding six author-02 files that may
have been rewritten following a mistaken JSON-check interpretation.

[COMPUTED] The routed condition had zero reviewed fatal errors and made the
audit-level branch/no-branch decision correctly for 10 of 12 requests.

[COMPUTED] Strict schema validity was only 7/12 for `contract_branch`: route and
free-parameter fields contradicted each other in three items, and two declared
concept routes emitted only one variant. Across both contract conditions, 12
items used `geometry_grounded` while also declaring free or missing choices.

[INFERRED] The contract improved reviewed plan usefulness but the model-authored
route remains brittle. Route precedence and a structured repair turn must be
tested before freezing Batch C.

[KNOWN] No requestor geometry or reference edit was opened, and no Batch B plan
was executed. These scores are plan-review evidence, not official CAD metrics.

Reproduce validation, blinding, analysis, and the report:

```bash
uv run python experiments/intent_contract/run_batch_b.py validate --allow-schema-errors
uv run python experiments/intent_contract/run_batch_b.py analyze
uv run python experiments/intent_contract/build_report.py
uv run python experiments/intent_contract/verify_intent_contract.py
```
