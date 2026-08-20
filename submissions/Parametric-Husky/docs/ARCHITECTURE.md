# HuskyForge architecture

## System overview

HuskyForge is a hybrid CAD-editing controller built around one invariant:
language-model output is a proposal, never proof of completion. Trusted geometry
code owns observation, execution, validation, and terminal state.

```mermaid
flowchart LR
    A[Source STEP + edit request] --> B[Exact B-Rep observer]
    B --> C[Seven canonical views]
    B --> D[Measured feature catalog]
    C --> E[Target grounding]
    D --> E
    E --> F{Typed route available?}
    F -->|yes| G[Deterministic primitive]
    F -->|no| H[Sandboxed CadQuery proposal]
    H --> I[Bounded repair loop]
    I --> H
    G --> J[Geometry and safety gates]
    H --> J
    J -->|pass| K[Accepted STEP/STL]
    J -->|retryable| I
    J -->|exhausted| L[Explicit source fallback]
```

## 1. Observation: exact geometry before language reasoning

`observer.py` imports the STEP with OpenCASCADE and emits a bounded report of
solids, faces, edges, surface/curve types, bounding box, mass properties, and
stable entity identifiers. `renderer.py` produces the top-right isometric view
plus front, back, left, right, top, and bottom views.

Observation runs in a bounded subprocess. The source hash is captured before
inspection and checked after inspection so the controller can detect mutation.
Large face and edge tables are compacted before provider calls to control token
cost while retaining the measurements needed for spatial grounding.

## 2. Grounding: instruction to measured entities

The framework separates semantic intent from executable geometry. It extracts
explicit request parameters, detects source features, and resolves phrases such
as “largest hole,” “both pin ends,” “front face,” and “through all” against the
measured source frame.

The production profile uses a dedicated localization stage for generated-code
tasks. The broader framework also includes semantic IR, source-grounded feature
selection, cardinality rules, scope analysis, and deterministic plan compilation.
These modules preserve a closed vocabulary: provider output may reference known
feature and parameter identifiers but may not invent trusted geometry facts.

## 3. Typed-first execution

When the request and source detector agree, HuskyForge bypasses code generation
and runs a deterministic operation. Production typed routes include through-all
cuts, hole-edge chamfers, pin heads, mirroring, hexagonal bores, and related
source-derived operations.

Typed operations reduce syntax failures and token usage. They still pass through
the same geometry and equivalence gates as generated code; deterministic does
not mean automatically accepted.

## 4. Sandboxed CadQuery generation and repair

Requests without a safe typed route move to generated CadQuery. The provider is
given the natural-language request, compact exact observation, labeled views,
and any localization hypothesis. It must return one function:

```python
def my_cad_function(args):
    ...
```

The function may load only `args["input_file"]`. It executes in a Bubblewrap
sandbox with a read-only source, isolated output directory, cleared environment,
bounded CPU/memory/process limits, no writable host paths, and blocked network
sockets. The production profile permits up to ten attempts with validator and
kernel feedback carried into each repair attempt.

## 5. Verification and honest terminal states

Every candidate is checked for:

- successful process completion within the timeout;
- output STEP existence and re-importability;
- finite, non-empty, valid solid geometry;
- source hash preservation;
- measurable geometric change under `geometric-equivalence-1.0`;
- bounded change and operation-specific assertions when available;
- candidate score and selection consistency when multiple candidates exist.

The controller owns completion. Provider self-report is advisory only. The two
production terminal states are `accepted_complete` and `no_valid_candidate`.
Failed tasks emit the original geometry solely as `source_fallback_failed`, so
the official denominator remains 48 without disguising a no-op as success.

## 6. Candidate selection

The selector is target-free: it does not inspect ground truth during inference.
It uses validity, equivalence evidence, scope and extent signals, operation
agreement, preservation behavior, and consensus when configured. Ground-truth
metrics are joined only after generation by the organizer's evaluator.

## 7. Reproducibility controls

The arm system freezes every behavior-changing parameter, hashes the resolved
configuration, and records a code identity. Claim files prevent concurrent
shards from spending twice on one request. Per-request settings preserve token
counts, cost, completion state, and operation; audit files preserve source
measurements and stage verdicts.

## Component map

| Component | Primary implementation |
| :--- | :--- |
| Production orchestrator | `framework/huskyforge/src/scripts/huskyforge_benchmark.py` |
| Frozen configuration | `framework/huskyforge/solutions/experiments/arms/huskyforge-production.json` |
| Observation | `solutions/harness_v2/observer.py`, `features.py` |
| Rendering | `solutions/harness_v2/renderer.py` |
| Typed operations | `solutions/harness_v2/primitives.py` |
| Semantic layer | `semantic_ir.py`, `semantic_grounding.py`, `plan_compiler.py` |
| Sandboxing | `sandbox.py`, `_candidate_worker.py`, `_sandbox_runner.py` |
| Equivalence and validation | `equivalence.py`, `validators.py` |
| Scope and selection | `scope.py`, `entity_scope.py`, `selector.py` |
| Audit and configuration | `arm.py`, `claim.py`, `hashing.py`, `candidate_store.py` |

## Known technical limits

The dominant remaining error is feature scope and edit extent, not simple
left/right localization. Blend and fillet requests can still encounter
OpenCASCADE failures on imported trimmed surfaces. Small edits can disappear at
the benchmark's voxel resolution, and the current selector has no access to
ground truth by design. These limits are reported in `BENCHMARK.md` rather than
hidden behind whole-shape similarity.
