# HuskyForge benchmark report

## Benchmark scope

The final score-bearing cohort is the organizer's full set of 48 text-conditioned
edit requests: 16 easy, 16 medium, and 16 hard. Failed or missing outputs count
as zero according to the current benchmark instructions.

## Metric definitions

**Chamfer similarity** compares prediction and ground-truth surfaces after
normalizing Chamfer distance by the ground-truth bounding-box diagonal.

**Volume F1** measures overlap between the final prediction and final
ground-truth volume.

**Diff F1** compares the changed voxels from source to prediction with the
changed voxels from source to ground truth. It is the primary competition metric
because whole-shape scores can remain high when an edit is missing.

## Final 48-request scorecard

| Method | Chamfer similarity | Volume F1 | Diff F1 | Diff F1 vs GPT-5.2 |
| :--- | ---: | ---: | ---: | ---: |
| Expert human | 0.980016 | 0.905817 | 0.595323 | +0.411727 |
| Organizer GPT-5.2 baseline | 0.967646 | 0.850043 | **0.183596** | reference |
| **HuskyForge** | **0.966525** | **0.840921** | **0.181633** | -0.001963 |

HuskyForge is within 0.0020 absolute Diff F1 of the organizer GPT-5.2 baseline.
Its Chamfer delta is -0.0011 and its Volume F1 delta is -0.0091. These results
support a near-parity claim, not a superiority claim.

## Difficulty profile exposes the remaining weakness

| Method | Easy Diff F1 | Medium Diff F1 | Hard Diff F1 | Overall |
| :--- | ---: | ---: | ---: | ---: |
| Organizer GPT-5.2 baseline | 0.2986 | 0.1547 | **0.0975** | **0.1836** |
| **HuskyForge** | **0.3375** | **0.1644** | 0.0430 | 0.1816 |

HuskyForge exceeds the GPT-5.2 baseline on easy and medium edits but loses most
of that gain on hard requests. Hard tasks often combine operations, require
precise subset selection, or trigger blend-kernel failures. The aggregate is
therefore close to baseline for two different reasons, and the difficulty cut
is essential to interpreting the result.

## Cost and completion

| Measure | HuskyForge | Organizer GPT-5.2 baseline |
| :--- | ---: | ---: |
| Recorded provider cost, 48 requests | $0.7934 | $71.14 |
| Cost per request | $0.0165 | $1.4821 |
| Controller-accepted outputs | 45 / 48 | not used for comparison |
| Explicit source fallbacks | 3 / 48 | not used for comparison |

The stored cost ratio is 89.7x. Provider prices, model routing, and token
accounting are not official benchmark metrics, so this comparison is labeled
as recorded engineering evidence rather than a competition score.

## Internal method selection

The three research trees were treated as one candidate pool. The table below
shows why the completed deep-repair profile was selected for public submission.

| Internal evidence class | Diff F1 | Submission decision |
| :--- | ---: | :--- |
| Completed deep-repair production profile | **0.1816** | Selected as HuskyForge |
| Best single full-system pass | 0.1776 | Retained as ablation evidence |
| Seven-view hybrid diagnostic | 0.1685 | Retained as observation evidence |
| B-Rep champion profile | 0.1669 | Retained as whole-shape evidence |
| Original governed hybrid | 0.1654 | Retained as architecture baseline |
| Three-pass full-system mean | 0.1640 | Retained as repeatability evidence |
| Seven-view multimodal profile | 0.1611 | Retained as modality ablation |
| High-attempt unconstrained profile | 0.1491 | Rejected for lower primary score |
| Autonomous production profile | 0.1144 | Superseded |
| Grand ensemble | unscored, incomplete | Excluded from final claims |

`solutions/` contains the governed harness and later scope/selection research.
`solutions_autonomous/` contains autonomous production launchers and the
score-bearing deep-repair run profile. `solutions_full/` contains router,
critic, candidate-selection, and repeated full-system ablations. Public code is
consolidated under `framework/huskyforge/`.

## Required qualitative examples

| Request ID | Chamfer | Volume F1 | Diff F1 |
| :--- | ---: | ---: | ---: |
| `SUJ2G2UMJQR7PMBX_1759209987.785593` | 0.990466 | 0.963132 | 0.174174 |
| `3YH2WFSRM22W7DKT_1769773335.525203` | 0.984784 | 0.996126 | **0.756406** |
| `B7A2N74ZJBF9MZHU_1770174133.012106` | 0.983103 | 0.942432 | 0.000000 |
| `F332D3FXML85WLR2_1769607142.566352` | 0.953925 | 0.810073 | 0.000000 |
| `ZK22J6VYRKQ2RTFD_1758874422.1403751` | 0.987356 | 0.986320 | 0.061638 |

The five-example slide intentionally includes both a strong match and failure
cases. High Chamfer with zero Diff F1 demonstrates why whole-shape appearance
cannot substitute for edit correctness.

## Robustness and data-quality notes

- Scores are arithmetic means over all 48 official requests.
- The public STEP/STL files are byte-identical copies of the score-bearing files.
- The output settings show 45 `accepted_complete` records and three
  `no_valid_candidate` records, with all 45 accepted records marking
  `edit_applied: true`.
- A prior narrative stated 44 real edits without documenting a secondary rule.
  The final submission uses the auditable 45 controller-accepted count and
  records the discrepancy in provenance.
- Diff F1 has a known sub-voxel blind spot for edits that disappear during STL
  tessellation and 128-voxel evaluation.
- The benchmark supports descriptive comparison. It does not establish
  statistical superiority over GPT-5.2; the difference is only 0.0020.
- Human evaluation remains organizer-owned and is not claimed here.

## Main failure modes

The direct error audit found that wrong scope and extent dominate. Typical
examples include editing every hole when only two are named, blending all edges
instead of one subset, or producing an edit volume far larger or smaller than
the reference. A tested symmetry-tolerant rescoring changed the mean by only
0.0006, refuting the earlier hypothesis that mirrored-side localization was the
main failure source.

OpenCASCADE blend failures remain important on trimmed imported surfaces. The
repair loop reduces total crashes, but hard multi-action requests can still lose
their primary edit when a downstream cosmetic operation fails.
