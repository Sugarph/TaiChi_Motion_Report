# Reference-relative assessment — first experiment closeout

Date: 2026-10-28. Canonical numerical packet:
[`20261028_v3`](../reports/reference_feedback/20261028_v3/).
Plan: [protocol](reference_relative_assessment_plan_2026-10-28.md).
Execution and revisions: [work log](reference_relative_assessment_work.md).

## Main finding

We can recover and describe controlled projected pose differences when the
correspondence is known. Excluding the assessed arm from explicit matching helps
some elbow-change controls, but is not a universal improvement. Real-pair
assessment remains strongly dependent on matching and on whether one direction
persists throughout an interval. Keep the operational S3 and alignment defaults.

This delivers an opt-in evidence report, not a technique judge. A difference may
reflect performance, projection/view, pose estimation, or correspondence. The
study does not uniquely decompose these causes or measure MediaPipe detection
error against ground-truth joint locations.

![Overview](../reports/reference_feedback/20261028_v3/findings_overview.png)

## What was tested

- 38 development controls from two 24-second windows in P01 recording
  `20231124_1334`.
- 114 reserved transformation controls from two windows in each of P01
  `20231124_1355`, P02 `20231124_1340`, and P02 `20231124_1346`.
- Window centers fixed at 25% and 65% of each recording. The recordings have
  appeared in earlier work: this is not an unseen-participant validation.
- Nineteen interventions per window: identity; 0.8/1.2 duration ratios;
  nonuniform timing; elbow +/-10 and +/-20 degrees; wrist image-y +/-0.1 and
  +/-0.2 body units; wrist excursion factors 0.7/0.85; timing plus elbow change;
  missing wrist observations; jitter; brief outlier.
- Four real directions: P01 and P02, both directions. Ninety-five reference S3
  intervals at least 2 seconds long, four components each, five mappings each:
  380 component-intervals / 1,900 measurement rows. These are not 380 independent
  people or movement-quality labels.

Measurement components: right/left projected elbow angles, right-wrist image x
and y. The left elbow is a negative control for right-arm interventions. Range
is an exploratory 5th-to-95th-percentile coordinate excursion on the reference
grid, not a separate validated automatic range-feedback classifier.

## Methods and fair comparisons

1. Existing explicit features with coarse global DTW, S3 candidate scopes and
   local DTW.
2. Same pipeline with right elbow/shoulder angle channels and right elbow/wrist
   coordinate channels removed from **both coarse and local** matching (18 of
   24 explicit dimensions remain).
3. Frozen TCC-DTW seeds 0/1/2, retaining the baseline explicit coarse scaffold.
   No retraining and no claim that the assessed limb was excluded from TCC.

Each recording's S3 segmentation is recomputed from its observations, then held
fixed across aligners. S3 still sees arm motion. Normalization is reused from the
stored pelvis-centered, torso-scaled 2D poses. Thus this tests matching-feature
exclusion, not complete statistical independence from the assessed limb.

The explicit baseline/exclusion comparison uses the same supported duration
per component, including truth. Each TCC method has its own method-versus-truth
common support; do not treat the TCC numbers as an identically supported ranking
against explicit methods. Full per-source-window results and failures are exported.

Known correspondence and a deliberate +0.4-second mismatch are controls. Truth
does not enter scope construction, matching, feature selection or model inference.
Forearm rotation preserves bone length and clamps angles to 5..175 degrees;
expected differences are derived from realized geometry, including collateral
wrist motion, rather than assuming the requested angle is always realized.

## How the numbers are calculated

- Signed difference: **query minus reference** under a supplied map. Smaller
  elbow interior angle means more bent. Image y increases downward; horizontal
  direction is not automatically an anatomical inward/outward instruction.
- Summaries: trapezoidal duration weighting over common continuous observations.
  No integration over missing native poses or reference-scope joins. Signed and
  absolute means are separate so opposing changes cannot cancel silently.
- Controlled difference MAE: weighted mean absolute error of the **estimated
  difference trace versus the known source-index difference trace**. This is
  not simply the size of the observed movement difference.
- Clock MAE: weighted mean absolute difference between estimated query time and
  the known transformed source time, in seconds, on the same component support.
- Duration ratio: mapped-query endpoint duration / reference endpoint duration,
  using original timestamps. Withhold on unsupported endpoints/continuity,
  reversals or backward raw joins. These are interior control windows, not just
  forced whole-sequence endpoints. On real data endpoint correctness is unproven.
- Persistence: at least 80% of supported duration beyond a signed reporting
  threshold, with at least 80% coverage. Thresholds: 5 degrees / 0.05 body units.
- Across-map stable description additionally requires the same persistent
  direction and signed-mean spread no larger than the component threshold.
  Agreement is a robustness check, not a confidence interval or accuracy proof.

All reporting conventions were frozen before evaluation. They are engineering
choices, not expert-approved technique tolerances. Dual feasibility gates require
adequate support, no backward correspondence, difference MAE <=3 degrees or
<=0.03 body units, and clock MAE <=0.2 seconds. A separate duration gate is
absolute ratio error <=0.1. Threshold sensitivity remains unmeasured.

## Controlled results

Known-map recovery passed all declared numerical checks. Maximum reserved error
was approximately **2.8e-8 degrees** and **2.8e-10 body units**. Such tiny errors
verify source-index geometry/interpolation consistency; they do not imply that
video pose estimation is that accurate.

Reserved explicit comparison on paired common support:

| Control family / assessed component | Cases | Baseline difference MAE | Exclude-arm difference MAE | Baseline dual gate | Exclude-arm dual gate |
|---|---:|---:|---:|---:|---:|
| Elbow changes, including timing combinations / right elbow | 36 | 0.964 degrees | 0.626 degrees | 31/36 | 34/36 |
| Wrist shifts / right wrist y | 24 | 0.000891 units | 0.000000 units | 24/24 | 24/24 |
| Timing-only / right wrist y | 18 | 0.031499 units | 0.032014 units | 9/18 | 8/18 |
| Reduced excursion / right wrist y | 12 | 0.001270 units | 0.000000 units | 12/12 | 12/12 |

Elbow-control clock MAE also improves from **0.0285 to 0.0143 seconds**; persistent
direction agrees with known correspondence in **35/36** for both explicit methods.
The 36 cases are six interventions applied to six source windows, not independent
subjects. This supports a bounded improvement, not a significance claim.
Right-arm-only perturbations deliberately preserve the other body's clock cues,
which favors exclusion. Real performers can differ in multiple limbs at once.
Interventions occur after pose extraction/normalization, so they neither simulate
the full detector nor guarantee physically realistic Tai Chi changes.

Timing-only mean duration-ratio errors are **0.00238 / 0.00289** (baseline /
exclusion), with 18/18 duration-gate passes each. Nevertheless, roughly half fail
the stricter wrist-difference gate: useful duration recovery does not guarantee
that pose residuals are uncontaminated by alignment/resampling.

For explicit methods, none of the 96 identity/timing component-cases or 72
unchanged-left-elbow component-cases produced an eligible persistent false
direction. This does not mean residuals were zero: the reporting rule is
deliberately conservative. TCC also produces zero eligible persistent false
directions on these declared controls, with eligibility denominators retained.

TCC elbow difference MAEs are **1.407 / 1.132 / 1.526 degrees**, with **25 / 27 /
25 of 36** dual-gate passes across seeds. Timing-only wrist MAEs are **0.0711 /
0.0698 / 0.0926 units**, with **0/18** dual-gate passes for each seed. These are
frozen-window results, not a general verdict on TCC; whole-window encoder
statistics and temporal resampling matter.

All six reserved missing-wrist cases are withheld by each method (some TCC
cases are classified invalid correspondence rather than insufficient support).
Deliberate reversed and unavailable maps are also withheld. Twelve reserved
wrong-shift component rows still have persistent direction under that one map:
**persistence alone cannot establish correct correspondence**.

An additional analytic repeated-motion probe uses a two-second periodic wrist
trajectory. Both source-index matching and a one-cycle offset give effectively
zero pose residual, despite a two-second source-clock offset. This is deliberate
non-identifiability, not a measured aligner failure: matching equivalent phases
requires context or independent events to establish which cycle is intended.
The probe is separate from the 152 real-pose-derived controls.

We replayed the original W2 synthetic case unchanged: the known 0.3000 wrist
displacement still measures **0.176022** under its estimated DTW. The new controls
do not erase that failure; they use different trajectories, features and scope
conditions. Do not claim the original general problem is solved.

## Real-case result and display

Across the five mapping alternatives, the 380 component-intervals divide into:

| Reporting outcome | Count |
|---|---:|
| Persistent direction stable under tested maps | 1 |
| Alignment-sensitive | 179 |
| Invalid correspondence in at least one tested map | 68 |
| No persistent direction (mixed or below threshold) | 132 |

This is a **strict whole-interval, all-five-maps rule**. One stable result is not
an estimate of system accuracy, and withheld results are not necessarily wrong
performances or useless measurements. A meaningful movement can change direction
inside an S3 interval. Disagreement can also reflect different aligner behavior.

The sole stable component is **right-wrist image x**, P01 `1355 -> 1334`, zero-based
interval 12 (reference 137.3–144.8 seconds): baseline signed mean +0.1863 body
units, common support 96%, positive-above-threshold duration fraction 90.3%.
Describe it as image-coordinate displacement relative to the torso, not an
anatomical inward/outward correction.

[Case cards](../reports/reference_feedback/20261028_v3/case_cards.md) include 16
systematic selections: largest/smallest wrist-y magnitude, largest available
duration departure, and lowest common support among measurable intervals, per
direction. Selection labels can refer to the same interval; they are not 16
independent examples. All eligible intervals remain in the CSV. Cards show
projected skeleton snapshots and traces, **not an independent RGB/video review**.
Case selection centers on wrist y, so the sole stable x result is described above.

Interval labels in this new native run are zero-based and recording-specific.
P01 interval 17 is not the old March-recording S17 reviewed by W3/W4. Existing
W3/W4 annotations remain contextual evidence for their original recordings only.

## What is ready, and what is not

Ready: reproducible reference-relative measurements, original-time duration
descriptors, support/matching-aware abstention, controlled validation, fixed-model
comparisons, and inspectable real-case evidence panels. Code is research-only.

Not ready: automatic technique grading; validated severity; centimeter/true-3D
claims; causal separation of detector versus performance versus matching error;
automatic corrective advice; or an automatic production alignment replacement.

Recommended next decision: retain evidence reports as the near-term deliverable.
If another experiment is warranted, test **localized persistent sub-intervals**
within S3 rather than relaxing thresholds until whole segments produce more
feedback. That would need a new frozen protocol and separate validation; it was
not run here. Independent correspondence events on a few selected real cases
would be more informative than full-video boundary annotation.

## Reproduction and provenance

Run from the repository with its Python 3.11 environment:

```text
python -m pytest tests/test_reference_feedback.py tests/test_w2_assessment_utility.py tests/test_w1_w2_reporting.py -q
python -m scripts.reference_relative_assessment --stage development
python -m scripts.reference_relative_assessment --stage reserved
python -m scripts.reference_relative_assessment --stage real
python -m scripts.report_reference_feedback
```

Generation commands deliberately refuse to overwrite existing stage directories.
For an independent numerical replay, select a fresh REPORT/BULK destination in
a copied runner and record that runner's hash; do not delete the canonical run.
The report/audit command can regenerate presentation artifacts without changing
inference or thresholds. `protocol.json` binds source files, conditioned input
tables and frozen encoder files. `bulk_manifest.json` hashes local map/diagnostic
packets; the audit compares every controlled packet field to its exported CSV.
The report tree preserves exact bytes in Git. A supplemental
`source_content_manifest.json` records LF-normalized hashes for unchanged
historical sources whose local CRLF bytes differ from Git's LF representation;
the original execution-time byte hashes remain intact.

Superseded development and interrupted evaluation evidence are retained locally,
with their lineage in the work log and compact manifest. Review-driven abstention
fixes were not matching-policy or threshold tuning. See the work log for final
test results and the Windows temporary-path workaround.

Verification: **1,376 passed, 1 skipped** in the final full-suite run with a short
Windows temporary path; the latest focused run passes **22 tests**, including
the subsequently added periodic ambiguity fixture. Fresh review and numerical
artifact audits passed. No production default was changed.
