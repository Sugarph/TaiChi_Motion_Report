# Weekly presentation material — understandable reference-relative feedback

Prepared November 16, 2026. Cycle: **2026-11-13_feedback**. This document supplies
content and backup evidence for later slide preparation; it is not a slide deck
or speaking script. No presentation date beyond this cycle is assumed.

Evidence baseline: implementation/closeout commit `71ebd6e`, template **1.1.0**,
[revised packet](../../../reports/feedback_text/v1_1/README.md).
The [original collaborator review](collaborator_review_2026-11-15.md) reviewed
1.0.0 at `a1dd08d`; its recommendations were integrated through
[PR #5](https://github.com/Sugarph/TaiChi_Motion_Experiment/pull/5) and the revision.
[Weekly closeout](closeout.md) records all dispositions.

## Main message

We turned existing qualified measurements into traceable descriptions of **what
was measured, how it differs, when it differs and why some observations are
withheld**. An internal collaborator review identified two clarity problems;
we corrected the text without changing the numerical results.

This is progress toward useful reference-relative feedback. It is not a validated
judgment of correct/incorrect Tai Chi, an overall score or a new detection method.

## Main material: what we did this week

| Step | Work completed | Evidence / meaning |
|---|---|---|
| Describe existing results | Deterministic templates for projected elbow angles, normalized wrist coordinates and withholding reasons | Every message links to its saved source record; no LLM generates the assessment at runtime |
| Check factual fidelity | Validate identity, numbers, signs, units, intervals, qualifications, exclusions and input provenance | Complete saved-packet audit plus deliberately corrupted-input tests |
| Obtain collaborator review | Review of R06, R05, R07 and R03 and supporting documents | Internal critique of clarity and support; no population-level comprehension claim |
| Revise the reporting | Separate episode and wider-S3 scope; connect initial output to later exclusion; explain terms | Template 1.1.0, preserving reviewed template 1.0.0 |
| Conclude the cycle | Preserve evidence, record accepted/deferred suggestions and remaining limits | Technical work complete; final numerical/text freeze decisions remain separate |

The review's R06/R07 recommendations are distinguished from additional AI editorial
suggestions. The reading key and matching warning for empty records were adopted
as implementation/editorial choices, not additional human validation results.

**Useful visual later:** a short chain from saved measurement to validity check
to qualified text. Label the numerical pipeline “existing method”; label this
week's change “explanation and reporting.” No new illustration is generated here.

## Main material: terms the professor may need again

| Term | Meaning here |
|---|---|
| Reference / query | Reference is the comparison recording; query is the recording compared against it. These experiments test each pair in both directions. |
| P01 / P02 | Two existing recording pairs: P01 = 1334/1355; P02 = 1340/1346, all dated 2023-11-24. These are pair labels, not accuracy grades or independent populations. |
| S3 Segment | A time interval selected by the motion-energy segmentation algorithm; not an expert-labelled named Tai Chi movement. |
| Alignment map \(g_m(t)\) | Estimated query time corresponding to reference time \(t\), for map choice \(m\). |
| Window / center | A 2-second measurement window; its center is the midpoint. Centers are normally spaced 0.2 seconds apart. |
| Episode | A consecutive run of accepted same-direction reporting bins within an S3 Segment, at least 0.6 seconds long. |
| R06 / R07 | Review-case identifiers, not S3 method numbers or universal segment numbers. |
| Source-clear | The required local source/mapping support passes the declared availability and audited-jump checks. It does not establish correct matching or technique. |
| Component-seconds | Sum of episode duration for measured components. Different components can cover the same video time. |

The five saved map alternatives are two explicit-feature variants and three
frozen TCC-seed variants. TCC is Temporal Cycle-Consistency, used here for learned
frame representations; DTW is Dynamic Time Warping, used to build temporal paths.
The saved TCC variants use local DTW. Five-map agreement is a sensitivity check,
not five independent confirmations.

Segmentation organizes the reference intervals and helps define local matching
regions and reporting boundaries. Matching still associates reference times with
query times; query regions may span neighboring query segments. It does not
require “segment 7 must match segment 7” or equal segment counts. The text layer
uses the existing maps and does not repair them.

## Main material: how a number becomes feedback

For measured component \(c\), map \(m\) and reference time \(t\):

\[
d_{m,c}(t)=q_c(g_m(t))-r_c(t).
\]

Here \(r_c\) and \(q_c\) are reference/query measurements. Positive means the
query value is larger; negative means smaller. Elbow angles use degrees. Wrist
coordinates use normalized image-space body units, not percentages or anatomical
directions. The comparisons remain conditional on pose estimates and alignment.

Within an eligible 2-second window centered at \(u\), the signed mean is

\[
\mu_{m,c}(u)=\frac{\sum_i w_i d_{m,c}(t_i)}{\sum_i w_i}.
\]

The \(w_i\) are supported-duration weights, not model confidence scores. The
implementation assigns half of each valid time edge to each endpoint, using
support common to the compared maps. This prevents missing or unsupported time
from being counted as observed time.

**Illustrative arithmetic only, not R06 data:** weights 0.1 s and 0.2 s on
−10° and −20° give \((0.1(-10)+0.2(-20))/0.3=-16.67°\). This illustrates weighting,
not a complete eligible 2-second window or an experiment result.

A reportable local result must satisfy the inherited support, persistence,
map-agreement and source rules. Same-direction accepted centers are grouped into
an episode. Its displayed range is

\[
[L_e,U_e]=[\min_{u\in e,m}\mu_{m,c}(u),\ \max_{u\in e,m}\mu_{m,c}(u)].
\]

This is a **range of constituent window means**. It is not a confidence interval,
a raw-frame maximum error, or one separately computed whole-episode average.
The text adapter copies these saved results; it does not recalculate poses or
alignment to make the sentence look better.

**Useful visual later:** measurement → signed window means → accepted reporting
bins → episode → text. Keep the reference clock, sign convention and uncertainty
visible beside the example.

## Main material: R06 — a retained difference with explicit scope

| Item | Verified value |
|---|---|
| Pair and direction | P02; reference 20231124_1340 → query 20231124_1346 |
| Source record | `P02_20231124_1340_to_20231124_1346|7|right_elbow` |
| S3 parent interval | Reference 101.9–117.4 s; duration 15.5 s |
| Reported episode | Reference 105.3–106.7 s; duration 1.4 s |
| Quantity and direction | Query's projected right-elbow angle is smaller |
| Displayed range | −16.98° to −12.82° |
| Qualification | Exact matching remains unverified; no audited cut crosses checked local support |

**Where the numbers come from:** the saved range endpoints are
−16.976326601989° and −12.819699920581094°, rounded to two decimals. They summarize
constituent signed window means across the tested maps and accepted centers.
The saved emitted centers are 105.4, 105.6, 105.8, 106.0, 106.2, 106.4 and 106.6 s.
Their consecutive midpoint bins cover 105.3–106.7 s:

\[
D_e=106.7-105.3=1.4\text{ s}=7\times0.2\text{ s}.
\]

Each center used a 2-second window. Those overlapping windows are not added as
\(7\times2=14\) seconds of detected difference. The 1.4-second episode represents
the accepted reporting bins, not the full measurement-support envelope.

**Feedback content:** “The query's projected right-elbow angle was smaller during
reference time 105.3–106.7 s (1.4 s).” Keep the signed range and matching warning
alongside it.

**Review improvement:** wider-segment notices now sit under “Additional checks
across the evaluated S3 Segment,” with a statement that they concern parts of the
full segment and not necessarily the episode. Boundary notices explicitly refer
to windows extending outside the S3 Segment. Do not claim all affected times are
disjoint from the episode unless separately evidenced.

**Supported interpretation:** a retained, reference-relative projected-angle
difference under the tested maps. **Unsupported:** “the elbow is bent wrongly,”
“this is the cause,” or “correct it by 16.98°.”

**Useful visual later:** parent interval bar containing the shorter episode bar,
plus two separate text areas for episode observations and wider-segment notices.
The interval bars explain scope; they are not new ground-truth movement labels.

## Main material: R07 — initially reportable, then excluded

| Item | Verified value |
|---|---|
| Pair and direction | P01; reference 20231124_1355 → query 20231124_1334 |
| Source record | `P01_20231124_1355_to_20231124_1334|15|right_wrist_y` |
| S3 parent interval | Reference 165.90–170.65 s; duration 4.75 s |
| Original reporting bins | Reference 169.1–169.7 s, before source qualification |
| Original duration | 0.6 component-seconds |
| Cut-dependent removal | 0.6 component-seconds |
| Unknown-support / short-fragment removal | 0.0 / 0.0 component-seconds |
| Final retained duration | 0.0; no retained episode |

The original emitted centers were 169.2, 169.4 and 169.6 s. Their three midpoint
bins cover 169.1–169.7 s, or \(3\times0.2=0.6\) seconds. Every one is marked
`cut` in the confirmed-source scenario. This is historical, pre-exclusion output;
never label 169.1–169.7 s as a current retained episode or a confirmed movement fault.

Duration accounting for this component:

\[
D_{\mathrm{retained}}=D_{\mathrm{original}}-D_{\mathrm{cut}}
-D_{\mathrm{unknown}}-D_{\mathrm{fragment}}
=0.6-0.6-0-0=0.
\]

The source check follows the samples/dependencies required by the reference and
mapped query windows. It is not limited to whether a jump falls inside the short
reference episode itself. The 0.6-second exclusion does not mean deleting video
frames, and it is not the full 4.75-second S3 Segment.

**Review improvement:** the revised summary says observations initially met the
reporting criteria, were subsequently excluded, and therefore leave no reportable
observation. The reason remains explicit: required support crosses confirmed
recording jumps. Absence of output does not establish equivalent or correct movement.

**Useful visual later:** initial output 0.6 → source check excludes 0.6 → retained 0.
Label this as reporting-state accounting, not removal of source-video time.

**Short contrast, if needed:** R03 had zero originally emitted output. It must not
receive R07's “detected then excluded” story. Both end empty, for different reasons.

## Main material: results and how each count is calculated

| Number | Calculation / source | What it means |
|---|---|---|
| 380 component reports | 95 assessed S3 parents × 4 measurements | Coverage of saved reports, not 380 people or correct detections |
| 95 assessed parents | 22 + 22 + 26 + 25 across four directional comparisons | Native 22 + 23 + 26 + 25 = 96; 1355's 1.75 s opening cannot support the 2 s analysis and is excluded |
| 4 measurements | Left elbow, right elbow, right-wrist x, right-wrist y | Measurements per parent, not four independent quality scores |
| 85 nonempty / 295 empty | Count reports with ≥1 retained episode / with none; 85 + 295 = 380 | Empty is not correct movement; several episodes can belong to one nonempty report |
| 115 retained episodes | Sum `len(episodes)` over all reports | Same retained observations as v1; no added detections this week |
| 164.0 component-seconds | Sum of `(end − start)` over the 115 retained episodes, rounded to 0.1 s | Overlapping component-time may be counted more than once; not unique video duration |
| 3 revised summaries | Count reports with `original_seconds > 0` and no retained episodes | Clarified initial-to-final transition; not three new detections or three proven faults |
| 380 boundary revisions + 380 scope contexts | Compare v1 and 1.1.0 explanations/fields | Reporting changes, not a change to S3 boundaries |
| 5,640 audit assertions, zero mismatches | 5,260 original assertions + one new scope assertion per report: 5,260 + 380 | Software fidelity to inputs, not independent observations or accuracy |
| 45 focused tests passed | Executed revision test cases, including corruption rejection and old-v1 compatibility | Engineering checks; not 45 participant trials |
| 380 source records / 115 episode messages preserved exactly | Compare the old/new objects field-for-field | Numerical meaning and episode wording preserved while surrounding explanation improved |

The native counts come from the inherited method, not a new segmentation run.
The slightly nonexact internal total `163.99999999999991` reflects floating-point
arithmetic and is displayed as 164.0. Avoid turning retained-output coverage into
a percentage of correct technique or calling the empty/nonempty ratio accuracy.

## Main material: what we can conclude

**Supported:** the evaluated text layer faithfully describes the saved,
source-qualified reference-relative measurements and exclusions. Internal review
identified specific clarity issues, and the revised export addresses them while
preserving the numerical evidence.

**Not established:** correct/incorrect Tai Chi; the cause of a difference; exact
frame correspondence; MediaPipe detection accuracy; a validated speed diagnosis,
severity/quality score or corrective instruction; generalization to unseen people;
or improved readability measured in a reader study. Revised wording has not been
reader-tested. The collaborator's critique is useful but not a scored comprehension
experiment.

The detector did not improve this week. Shared wrong correspondence can still
produce consistent false differences, and the earlier controlled recovery screen
still failed. Source qualification checks local support; it does not repair
alignment or qualify every upstream pose-estimation dependency.

**Next decision:** accept the numerical configuration and text template separately
with these limitations, then prepare the paper/final presentation. This material
records a verified closeout candidate, not an automatic freeze approval.

## Backup detail: inherited numerical gates

These settings explain where the displayed numbers come from. They were not
changed or tuned for this week's wording revision.

For a centered window \([u-1,u+1]\), require it to fit inside the evaluated S3
parent. With common supported-duration weights:

\[
C(u)=\frac{\sum_i w_i}{2\text{ s}}\ge0.8,
\qquad
P^+_{m,c}(u)=\frac{\sum_i w_i\mathbf{1}[d_{m,c}(t_i)>\tau_c]}{\sum_i w_i},
\qquad
P^-_{m,c}(u)=\frac{\sum_i w_i\mathbf{1}[d_{m,c}(t_i)<-\tau_c]}{\sum_i w_i}.
\]

The same positive or negative direction must reach 0.8 in every map, and
\(\max_m\mu_{m,c}(u)-\min_m\mu_{m,c}(u)\le\tau_c\).
Threshold \(\tau_c\) is 5° for either elbow and 0.05 normalized body units for wrist
coordinates. These are engineering thresholds, not expert-defined acceptable errors.
Coverage 80% means at least 1.6 seconds of usable support in a 2-second window;
directional persistence 80% is measured over that usable support, a different denominator.

These formulas summarize numerical gates; they are not the entire algorithm.
Invalid correspondence, backwards joins, missing centers/incident edges and
source support can still exclude a result. After source exclusions, same-sign bins
are regrouped and runs shorter than 0.6 seconds are removed. The terminal partial
grid step and clipped midpoint bins mean “number of bins × 0.2” is not universal;
use actual bin boundaries. It is valid for the R06/R07 bins shown above.

The source cut rule is \(\mathrm{low}_{raw}<\mathrm{cut}_{frame}\le\mathrm{high}_{raw}\)
for required native dependencies. It includes interpolation/smoothing support and
mapped-query envelopes. The scope is local; it does not establish that a global
map or the pose estimator's temporal state is unaffected.

Sources: [consolidated numerical method](../2026-11-06_assessment-s3/assessment_method_v1.md),
[window/episode implementation](../../../src/taichi_motion/alignment/local_feedback.py),
[weighted direction and map-agreement rules](../../../src/taichi_motion/alignment/reference_feedback.py),
[duration weights](../../../src/taichi_motion/alignment/segment_motion.py),
[source qualification](../../../scripts/source_validity.py).

## Backup detail: evidence limits and reproducibility

- Prior sustained known-clock target recall was **24/36 = 66.7%**, below the 80%
  recovery screen. Native-duration recovery was **43.2/82 = 52.7%**. These are
  historical controlled results, not new tests or performance on arbitrary people.
- The prior supplied +0.5 s wrong-clock negative test produced **36 false episodes /
  37.6 component-seconds** for the 2-second reporter. This demonstrates a possible
  failure under shared incorrect correspondence; it is not a real-video false-positive rate.
- The original v1 full suite recorded **1,583 passed, one skipped** on November 15.
  The wording-only 1.1.0 revision ran **45 focused tests**. Do not claim a new full-suite
  run or that test counts validate clinical, biomechanical or technique correctness.
- The independent auditor does not invoke the production formatter, but shares
  saved source evidence and is still software verification, not external ground truth.
- All **54 pinned execution inputs** and the original v1 packet remain unchanged.
  Hash equality checks preservation, not whether the data themselves are accurate.
- The optional review webpage is still historical template 1.0.0; use the 1.1.0
  text export for current examples. The assignment was a document review.

### Source map for slide authors

| Material | Primary source |
|---|---|
| Current wording, full source copies and case lookup | [1.1.0 JSON](../../../reports/feedback_text/v1_1/feedback.json) and [plain text](../../../reports/feedback_text/v1_1/feedback.txt) |
| R06/R07 emitted centers, bins and cut/clear status | [Confirmed/source center table](../../../reports/source_validity/20261106/center_validity.csv); filter scenario `confirmed`, window `2.0`, exact case/segment/component |
| Parent intervals and reference/query IDs | [Review context](../../../tools/matching_review/cases.js); context query ranges are estimates, not verified correspondence |
| Numerical method and historical controlled failures | [Method v1](../2026-11-06_assessment-s3/assessment_method_v1.md) |
| Review provenance and human/AI suggestion distinction | [Original collaborator review](collaborator_review_2026-11-15.md) |
| What changed versus v1 | [Comparison record](../../../reports/feedback_text/v1_1/comparison_to_v1.json) |
| Audit denominator and mismatches | [Audit result](../../../reports/feedback_text/v1_1/audit.json), [audit implementation](../../../scripts/verify_feedback_text.py) |
| Test scope and revision provenance | [Verification record](../../../reports/feedback_text/v1_1/verification.json) |
| Final bounded conclusions | [Weekly closeout](closeout.md) |

Numerical checks for this material re-read the saved outputs and center rows.
No pose extraction, fitting, matching or scientific experiment was rerun to
prepare it. Illustrative arithmetic and proposed visuals are explicitly separated
from observed results. No deck or speaking script is included.
