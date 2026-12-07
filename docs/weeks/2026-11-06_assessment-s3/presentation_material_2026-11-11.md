# November 11 presentation material — from measured differences to useful feedback

Updated November 8. Six suggested assessment slides, about 6–8 minutes plus questions. Material only: slides will be created later, followed by a script. No new experiment, method change or Canva edit. Text feedback remains **proposed next work, not an implemented or validated result**.

[Current method](assessment_method_v1.md) · [Reproduction evidence](../../../reports/assessment_freeze/20261107/README.md) · [Assessment calculation table](../../../reports/assessment_freeze/20261107/presentation_numbers.csv).

## Main message

We investigated whether assessment could become more useful. Shorter windows still had important failures. Reviewing real examples exposed source discontinuities, so we added and verified source-aware exclusions. We now have reproducible, better-qualified candidate differences. The next step is to explain those differences in language a person can act on, without inventing a technique diagnosis.

## Slide 1 — Our goal: explain how the movement differs

**On slide:** “Where does it differ? Which body part? In what direction? For how long? Can we trust this comparison?”

Show a simple progression: `measured difference -> qualified local observation -> understandable feedback`.

**What we did this week:** tested shorter reporting windows; audited source continuity; added support-aware withholding; completed a small qualitative matching review and reproduction check. Keep the existing 2-second reporter and S3/maps.

**Conclusion:** this week improved the explicit validity handling and established the limits of the current method. It did not establish correct/incorrect Tai Chi. The feedback wording shown on slide 6 is future work. AI segmentation is not a new contribution in this assessment cycle.

## Slide 2 — Shorter windows do not automatically give better feedback

**On slide:** compare the two widths on the same November 6 controlled target matrix.

| Known-clock controlled targets | 1-second candidate | 2-second primary |
|---|---:|---:|
| Sustained events found | 24/36 = 66.7% | 24/36 = 66.7% |
| Native changed duration recovered | 57.6/82 = 70.2% | 43.2/82 = 52.7% |
| Predeclared recall screen | Fail: below 80% | Fail: below 80% |

**How calculated:** an event matches by the same direction and temporal intersection-over-union >=0.3, with one-to-one maximum-cardinality matching. Recall = matched truth events / truth events. Duration recovery = same-sign overlap of reported and true changed time / native true changed time.

**Meaning:** 1 second recovers more duration, but still fails recall. Both widths missed all twelve 0.8-second target cases; both detected all 2/4-second target cases in this matrix. A 0.6-second minimum emitted duration does not promise detection of every physical difference that lasts 0.6 seconds.

**Conclusion:** retain 2 seconds as the existing primary configuration. It is not proven universally optimal. The 1-second candidate also produced more false output under supplied wrong clocks (backup C).

**Important denominator note:** there were 48 native target events and 24 matches. Sustained semantics exclude twelve 0.4-second events, leaving 36; this changes the denominator, not the number detected. These are generated pose changes on new windows of seen recordings, not expert-labelled technique errors or unseen people. Last week's 68.1% used different cases and an event definition; do not present 68.1% ->66.7% as a performance trend.

Evidence: [sustained summary](../../../reports/sustained_assessment/20261106/summary.csv), [findings](freeze_checkpoint_findings.md).

## Slide 3 — The video itself can make feedback unreliable

**On slide:** “12 confirmed source-content jumps; 3 uncertain candidates across four working videos.”

**Visual:** one short source-jump example, then an illustrative nine-frame neighborhood crossing a jump. Use the [saved source evidence](../../../reports/video_integrity/20261106_working/README.md); do not label a diagram as measured missing duration.

**What we changed:** a feedback window is withheld if its required raw-frame support crosses a confirmed jump, including interpolation, nine-frame smoothing, normalization dependencies and sampling. Insufficient support is withheld separately. Three uncertain transitions remain a sensitivity scenario, not confirmed defects.

**How checked:** replay production preprocessing continuously and split at each of 12 confirmed cuts. Eight nearby smoothed pose frames per cut depend across it: 12×8 =96 frames. Outside the predicted support, normalized values were identical. This is a local dependency check, not a measurement of missing real time.

**Conclusion:** checking only the exact jump timestamp is insufficient. Local exclusions do not repair global alignment or prove independence from MediaPipe tracking state. The screen may miss other source defects.

## Slide 4 — Qualification changes what we should report

| Real data, 2-second reporter | Original output | Source-qualified output |
|---|---:|---:|
| Candidate episodes | 118 | 115 |
| Emitted component-seconds | 167.2 | 164.0 |

**Calculation:** `167.2 - 2.8 cut-dependent - 0.4 insufficient-support - 0.0 fragmented =164.0`.

Component-seconds sum each measurement and comparison direction separately; overlapping windows do not repeatedly count the same time bin within an episode. This is not unique video duration, accuracy or the percentage of mistakes.

**Withheld example — R07:** the original primary 0.6-second candidate is fully removed because its support crosses confirmed source jumps. Display “Cannot assess this interval reliably because required source footage is discontinuous,” rather than zero difference or a good score. This sentence is suggested presentation wording; automated text generation is not implemented.

**Conclusion:** we now distinguish reportable candidates from insufficient evidence. The small aggregate removal does not show that jumps have little overall impact: global map effects remain unmeasured.

Visual: the before/after table or left panel of [summary figure](../../../reports/assessment_freeze/20261107/weekly_summary.png). Evidence: [source qualification summary](../../../reports/source_validity/20261106/summary.csv). Keep the old 88/380 prevalence count historical; it has not been recomputed here as a qualified-output statistic.

## Slide 5 — A retained example is useful, but its cause remains uncertain

**Retained example — R06:** reference time 105.3–106.7 s; right elbow; negative query-minus-reference difference. Duration =106.7−105.3 =1.4 s. Across constituent centers/maps, signed window means range approximately **−16.98 to −12.82 degrees**.

**How the numbers arise:** `d_m(t)=query(g_m(t))-reference(t)`; each window mean is `mu_m=sum(w_i*d_m,i)/sum(w_i)` on common supported time. The episode magnitude range takes the smallest/largest of these means across retained centers and maps. It is not a confidence interval, a single episode average, or the maximum raw pose error.

**What we can say now:** “A smaller projected right-elbow angle was measured under the tested maps during this interval.” Smaller projected interior angle is consistent with a more bent appearance in this camera view; it does not establish incorrect technique or a corrective instruction.

**What the review adds:** the user judged R03/R05/R06 broadly comparable and visible; sampled RGB inspection corroborates broad sequence compatibility. No exact timestamp anchors were recorded. Prior B2 uncertainty remains in the record; this is not a replacement consensus or three validated predictions.

**Why we retain caution:** in the latest supplied +0.5-second wrong-clock test, unchanged negatives produced **36 false episodes /37.6 component-seconds** with the 2-second reporter; known-clock negatives produced zero. Agreement across maps cannot rule out a shared wrong match. This stress test is not a measured real-world error rate.

Visual: a short R06 comparison labelled “broadly comparable; exact matching unverified.” If a familiar alternative is needed, R05 remains 142.1–143.1 s with +0.140 to +0.272 normalized wrist-x window means; do not call that 14–27% error or an anatomical left/right instruction. [Exact examples](../../../reports/assessment_freeze/20261107/worked_examples.json), [dated human review](../../../reports/matching_review/20261107_chat/README.md).

## Slide 6 — Next: turn supported measurements into understandable feedback

**Label prominently:** “PROPOSED NEXT STEP — not implemented or evaluated this week.”

Proposed output: `highlighted interval + plain-language observation + evidence status`, with numbers available underneath.

| Evidence level | Illustrative wording | Status |
|---|---|---|
| Measured difference | “A smaller projected right-elbow angle was measured here.” | Existing measurement can support this wording under its stated maps. |
| Movement interpretation | “Your right elbow appears more bent than the reference in this view.” | Proposed conditional interpretation; evaluate before adoption. |
| Uncertain matching | “A possible elbow difference appears here, but the matched moments are uncertain.” | Proposed uncertainty-aware template. |
| Source/data insufficient | “We cannot assess this part reliably because the recording jumps.” | Proposed explanation of existing withholding reason. |
| Technique correction | “Your elbow is wrong; straighten it.” | Not supported; requires justified technique rules/expert evidence. |

**Plan, not a completed result:** start with deterministic templates tied to component, sign, interval and validity status. Test that sentences preserve sign, units, time range and uncertainty on controlled cases; then check whether readers understand the observation without treating it as a confirmed technique error. An LLM is optional for later phrasing, not needed to decide what is wrong.

**Boundaries:** anatomical left/right, speed/timing diagnosis, corrective advice and an overall score are not justified by the current numbers. If an interpretation requires new features or acceptance rules, evaluate/version it before its own freeze; it is not merely editorial wording. Numerical method freeze and feedback-layer freeze are separate milestones.

**Close:** “This week we established a reproducible, source-qualified basis for local feedback. Next we will explain supported differences clearly without claiming more than the evidence allows.” Method decision target November 16 or earlier; hard freeze November 20; final presentation December 7. The S3 investigation explains existing behavior; adopting different boundaries would still require separate downstream evaluation.

## Backup A — Exact reporting rule and denominators

Four components: both projected elbow angles and normalized right-wrist x/y. Evaluate centered 2-second windows every 0.2 s. Thresholds: 5 degrees /0.05 body units. Require >=80% supported duration and >=80% of usable weighted duration beyond threshold in one direction. Five maps must agree in direction, with signed-mean spread <=threshold. Join consecutive permitted same-sign midpoint bins into episodes >=0.6 s. Preserve boundary, invalid-join and missingness exclusions; then apply source validity and regroup. All thresholds are engineering conventions, not technique tolerances.

S3 bounds reference reporting intervals. A coarse scaffold proposes query regions with margin; constrained local DTW paths are stitched into maps. Query regions can span neighboring segments. Segment 7 need not match query segment 7. TCC variants share the baseline scaffold; the five maps are not independent judgments.

| Recording | Raw S3 | Assessed parents |
|---|---:|---:|
| 1334 |22|22|
| 1355 |23|22|
| 1340 |26|26|
| 1346 |25|25|
| Total |96|95|

P01=1334/1355; P02=1340/1346. 1355's opening 0–1.75 s interval is below the 2-second parent eligibility rule. Hence 95×4 =380 component-intervals. Each direction uses its own reference clock. Export segment indices are zero-based. These are recording pairs, not a participant-generalization test.

## Backup B — Reproduction and source sensitivity

All 380 primary report objects, including 18,080 center decisions and 118 original episodes, recomputed exactly from saved conditioned poses and maps. Nine source/preprocessing files reproduced byte-for-byte; qualified JSON and page projection match. Original assessment closeout suite: 1,449 passed, 1 skipped (before the S3 PR integration). These are software/evidence integrity checks, not scientific accuracy.

The replay did not re-extract MediaPipe, retrain TCC or regenerate alignment. Source-qualified primary:115 episodes/164.0 component-s. Expanded uncertain-cut scenario:112/162.2. Experimental 1-second confirmed scenario:235/263.0. Keep these scenarios labelled; more emitted output is not automatically better.

[Reproduction packet](../../../reports/assessment_freeze/20261107/README.md), [source rules](../../../reports/source_validity/20261106/README.md).

## Backup C — Calculation ledger: do not mix evidence sets

| Evidence | Calculation | What it supports |
|---|---|---|
| Oct 30 reserved target subset |32/47 =68.1%;83.325/131.95 =63.15%|Earlier controlled recovery; recall failed. Different matrix from this week.|
| Oct 30 shared +2s maps |71 false episodes;115/264.8 =43.4% false component-time|Deliberate shared-map stress, not real error rate.|
| Nov 6 sustained targets, 2s |24/36 =66.7%;43.2/82 =52.7%|Known-clock recovery; failed recall.|
| Nov 6 sustained targets, 1s |24/36 =66.7%;57.6/82 =70.2%|More duration recovered, no extra sustained events detected.|
| Nov 6 supplied +0.5s negatives, 2s |36 episodes;37.6/529.6 =7.10% false component-time|Controlled clock sensitivity.|
| Same stress, 1s |171 episodes;165/552 =29.89% false component-time|Wider output is more vulnerable in this stress test; eligible duration differs by width.|
| Real source qualification |118->115 episodes;167.2−2.8−0.4 =164.0 component-s|Output retained after exclusions; no accuracy claim.|
| R06 |106.7−105.3 =1.4s; signed means −16.98 to −12.82 degrees|Projected angle difference under tested maps, not confirmed technique error.|
| Nov 7 review |3 selected cases broadly comparable|Qualitative context, not 3/3 correct predictions.|

Sustained truth joins same-sign native events only across fully known gaps <=0.2 s, requires >=0.6 s active time and >=80% occupancy, and stops at missingness, opposite signs and parent boundaries. Same-sign temporal IoU >=0.3 determines eligible event matches; maximum-cardinality one-to-one matching determines the matched count. Native duration metrics never credit joined gaps as true changed time. The primary target matrix had no joined gaps, so it does not show a gap-bridging detection benefit.

[Declared protocol](freeze_plan.md), [truth grouping](../../../scripts/sustained_assessment.py), [event matching](../../../src/taichi_motion/alignment/local_feedback.py), [sustained results](../../../reports/sustained_assessment/20261106/summary.csv).

## Backup D — Short Q&A

**What improved this week?** Explicit source-validity handling, clearer interpretation limits and reproducibility. We did not establish improved accuracy or correct technique diagnosis.

**Can the output tell us what is wrong?** It can identify a measured reference-relative difference. The proposed next layer explains what that measurement suggests in the camera view and why it may be uncertain. Saying it violates technique requires additional evidence.

**Is text feedback already implemented?** No. The examples are proposed templates. This week's implemented output remains numerical episodes and validity status.

**Why rules instead of an LLM?** Measurement-to-text mapping should be inspectable and faithful. An LLM is not needed to infer correctness and must not invent diagnoses; it could optionally rephrase established facts later.

**How would we test that layer?** Controlled inputs for sign, units, interval and uncertainty fidelity; reader checks for comprehension and avoidance of false certainty. These tests have not run yet.

**Can we say faster/slower?** Not from the current pose-difference episodes. Timing correspondence and speed interpretation need separately supported measurements.

**Why keep 2 seconds?** Both widths fail recall; 1 second recovers more duration but produces more false output under supplied wrong clocks. Keep the existing primary while preserving the comparison, not claiming universal optimality.

**Does removing only 3.2 seconds mean jumps barely matter?** No. It is excluded emitted local time under fixed maps, not total causal damage to alignment or tracking.

**Are reviewed cases now validated?** Broad movement comparability is supported. Exact frame pairs, pose error and technique correctness remain unlabelled. Earlier review uncertainty stays in the record.

**Why not shift the query by 3 seconds?** Reference lead-in and query search boundaries are different navigation conventions. A fixed +3s did not establish consistent phases in sampled checks.

**Does no output mean correct movement?** No. It can mean insufficient evidence, mixed/small differences, exclusions or missed short events. There is no overall quality score.
