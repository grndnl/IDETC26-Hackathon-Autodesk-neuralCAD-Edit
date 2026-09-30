# Parametric Husky presentation script

This script matches `presentations.pdf`, updated August 20, 2026. Slides 1–8
form the approximately three-minute talk; slides 9–12 are backup material for
questions.

## Slide 1 — Title (0:00–0:12)

Hello, I’m Hoang Anh Nguyen from the University of Connecticut. This is
Parametric Husky: Observe, Ground, Forge, and Verify—a governed approach to
editing parametric CAD from natural-language requests.

## Slide 2 — Challenge (0:12–0:40)

The core difficulty is that a raw STEP file has no sketch history or feature
tree. Geometry identifiers can shift after an edit, images cannot provide exact
sub-millimeter measurements, and generated code may make unintended changes.
Our response is to recognize features deterministically, align them to persistent
datums, extract dimensions with the CAD kernel, and make completion depend on
kernel-level validation rather than a model claiming success.

## Slide 3 — System overview (0:40–0:58)

Our main idea is a control policy around generation, not generation alone. The
system combines B-Rep measurements and canonical views with GPT-5.6-luna for
cost-sensitive semantic decisions. Requests go through a typed operation path
when possible, or a sandboxed CadQuery path when necessary, and every result
must pass the controller gate before we emit STEP and STL files.

## Slide 4 — Efficient token usage (0:58–1:25)

We reserve model tokens for decisions that genuinely require semantic
reasoning. OpenCASCADE performs geometry analysis deterministically. The model
can select a compact typed operation, such as mirroring a measured through-hole,
instead of generating a full program. The controller—not another model
conversation—checks validity, real geometric change, and repair outcomes.

## Slide 5 — Current results (1:25–1:53)

Across all 48 requests, our Chamfer similarity is 0.9665, Volume F1 is 0.8409,
and the primary Diff F1 is 0.1816. That is 98.9 percent of the GPT-5.2 baseline
Diff F1, while our recorded provider cost is 79 cents versus 71 dollars. We also
use 48,274 mean tokens per request—11.4 times fewer than the original baseline.
The point is near metric parity with substantially lower inference cost, not a
claim that the task is solved.

## Slide 6 — Five selected requests (1:53–2:10)

These are the five organizer-selected qualitative cases. They span local edits,
feature additions, topology changes, and multi-clause instructions. Our strongest
two examples are the retaining-head edit, with Diff F1 0.7564, and the rounded-
to-spur gear edit, where we improve over the GPT-5.2 baseline from 0.0387 to
0.1742. Full side-by-side comparisons are included in the appendix.

## Slide 7 — Conclusions (2:10–2:47)

The main failure mode is scope resolution: selecting too many or too few
entities, rather than merely missing coordinates. The system performs best on
single-operation edits such as a through-hole, fillet, or text stamp, and it
degrades on sequential multi-clause instructions. Diff F1 makes this especially
visible: a precisely sized chamfer applied to four holes instead of two creates
false-positive changed volume and can drive the score close to zero. Our next
step is therefore better entity correspondence and clause-by-clause scope
control.

## Slide 8 — Q&A (2:47–3:00)

Thank you. Our takeaway is that reliable CAD editing comes from combining
semantic reasoning with deterministic measurement and controller-owned
verification. I’m happy to take questions.

## Backup: Slide 9 — Requests 1 and 2

Request 1 converts rounded gear edges to spur teeth: Human 0.8701, GPT-5.2
0.0387, and ours 0.1742. Request 2 adds retaining heads to the long pins: Human
0.5608, GPT-5.2 0.8642, and ours 0.7564. Each panel uses the same camera and
geometry framing for Ground Truth, Human Edit, GPT-5.2, and Ours.

## Backup: Slide 10 — Requests 3 and 4

Request 3 extends the front lever by 5 centimeters: Human 1.0000, while GPT-5.2
and ours both score 0.0000. Request 4 adds a third rotor blade and adjusts the
hub: Human 0.1496, while both automated methods score 0.0000. These cases show
why visible plausibility is not enough; the changed-volume overlap must match the
requested scope.

## Backup: Slide 11 — Request 5

Request 5 combines symmetry, lowering a plateau, and embossing TOP: Human
0.5310, GPT-5.2 0.0016, and ours 0.0616. Ours improves on the baseline but still
misses enough of the multi-clause target that the score remains low.

## Backup: Slide 12 — Detailed system view

This enlarged architecture view shows the two execution routes. Supported edits
use the closed typed registry. Unsupported edits use grounded CadQuery synthesis
inside a sandbox. Kernel diagnostics feed a bounded repair loop, and only the
controller gate can accept the final geometry.
