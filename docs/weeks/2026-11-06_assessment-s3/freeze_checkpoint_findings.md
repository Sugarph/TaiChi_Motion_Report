# Freeze preparation checkpoint: sustained feedback, 2026-11-06

**The new event definition clarifies scope but does not improve detection.**
Both widths still fail the prospective 80% sustained-recall screen. The 1-second
reporter recovers more true duration, while wrong clocks remain highly damaging.
No method/default is promoted and no second event definition is tried here.

[Freeze plan and declared protocol](freeze_plan.md) | [Work log](assessment_work.md) |
[Evidence](../../../reports/sustained_assessment/20261106/README.md)

## What was tested

72 new pose-control cases on 24-second windows at fraction .58 of the three seen
recordings 1355/1340/1346. Absolute window bounds were checked against both earlier
.40/.75 sets and do not overlap. This is window-level novelty, not new people.
There are 48 target cases and 24 negative/structural/outlier cases, 1,200 metric
rows across four components, parent intervals, two widths and two clock conditions.

Clocks are known correspondence and a separately supplied +.5-second offset.
These are not estimated alignments. No models were trained and no S3 change was
made. Truth remains tied to known source geometry even under the wrong clock.

The sustained endpoint joins known subthreshold gaps <=.2 s only between
same-sign events, and requires >=.6 s actually above threshold and >=80% occupancy.
Missingness, opposite-sign events and parent boundaries stop joining. These are
engineering semantics, not expert-labelled meaningful Tai Chi movements.
Predictions and the old threshold-crossing metrics remain unchanged.

## Results on known clocks

| Endpoint, target components | 1-second reporter | 2-second reporter |
|---|---:|---:|
| Native matched / truth events | 24/48 (50%) | 24/48 (50%) |
| Sustained matched / truth events | 24/36 (66.7%) | 24/36 (66.7%) |
| Native recovered / true duration | 57.6/82 s (70.2%) | 43.2/82 s (52.7%) |
| Native false duration | 0/1,104 eligible component-s | 0/1,059.2 eligible component-s |
| Unmatched predicted sustained events | 0 | 0 |
| Overall predeclared screen | Fail: recall | Fail: recall |

Identity/timing negatives and short-outlier target controls emitted no episodes
under known clocks. Other target recovery/false-output screens passed. These
controls do not establish real-world reliability or solve correspondence.

**The increase from 50% to 66.7% is denominator exclusion, not added detection.**
Twelve .4-second events (4.8 seconds total) are intentionally excluded by the new
endpoint; the matched count stays 24. Do not compare the new percentage to old
recall without reporting this difference. Native duration metrics continue to
include all original active time and never credit joined gaps as true recovery.

The primary target cases contain no joined gaps; gap merging is exercised in 17
unique collateral-component truths (repeated across widths/clocks), plus unit
tests. This run does not show a target-recall benefit from bridging brief gaps.

## Remaining limitation: short but sustained events

Both widths detect all 12 two-second and all 12 four-second target cases, but
neither detects the twelve .8-second cases. The twelve .4-second cases are also
undetected, as intended by the sustained definition.

Post-outcome diagnostic only: each .8-second event yields .4 seconds of accepted
short-candidate time with the 1-second window, below the unchanged .6-second
emission minimum. The 2-second window yields no short-candidate time. Thus a
.6-second output minimum is not a promise to detect every physical deviation
lasting .6 seconds: window persistence and output duration interact.
This motivates a documented short-event limitation, not another retrospective
threshold change. The 2/4-second success is specific to this controlled matrix.

## Matching remains the larger trust limitation

On unchanged identity/timing controls, a supplied +.5-second query-clock offset
creates 171 false episodes / 165 component-seconds with the 1-second reporter,
and 36 / 37.6 with the 2-second reporter. Eligible denominators are 552 and 529.6
component-seconds. These totals pool repeated controls/components; they are not
unique video duration or estimated-alignment error rates.
On changed target cases, sustained recall falls to 18/36 and 9/36 respectively.
The apparent gain in sensitivity must therefore not be labelled reliable feedback.

## What is ready for a human decision

The [eight-case review manifest](../../../reports/sustained_assessment/20261106/review_manifest.csv)
reuses fixed R01-R08 examples and available review videos. It supplies reference
ranges and query search contexts, with the video-clock offsets needed for playback.
No new person has reviewed these cases. The query contexts come from the existing
map union plus five seconds; they are not blinded or independent of model matching.
Reviewers may mark uncertain/not found rather than force a match inside that range.
Do not use these preselected cases to estimate population accuracy.

Recommended freeze posture: retain the original method and the 1-second research
candidate in the evidence, describe output as local reference-relative candidates,
and explicitly state short-event and correspondence limitations. Before selecting
one final method, decide whether a small qualified local matching review is feasible.
If not, freeze the limited claim rather than promise correctness or an overall grade.

Target method decision: November 16; verification November 17-19; hard freeze by
November 20; final project presentation December 7. No scheduled job was created.


## Verification

Full suite: 1,437 passed, one skipped; eight focused tests passed after the review
context helper was repaired. Independent scientific/code review found no important
issues. All48 frozen source/input hashes and72 packet hashes matched. See the
[validation record](../../../reports/sustained_assessment/20261106/validation.json).
Software verification is not human correspondence or technique validation.
