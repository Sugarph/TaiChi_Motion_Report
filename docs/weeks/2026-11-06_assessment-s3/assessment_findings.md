# Assessment overnight probes — findings, 2026-11-06

**Shorter windows improve localization, but do not solve trustworthy feedback.**
The 1-second reporter improves recovery on historical and added controls. It still
fails the new-window recall screen and amplifies false feedback when matching is
wrong. A temporal-perturbation safeguard suppresses false output mainly by also
suppressing useful output. Keep both candidates research-only; do not change the
production default or tune thresholds to these outcomes.

[Plan](assessment_plan.md) · [Declared protocol](assessment_probe_protocol.md) ·
[Work log](assessment_work.md) · [Evidence packet](../../../reports/assessment_probe/20261106/README.md)

## What was done

1. Diagnosed original missed events using saved report traces.
2. Replayed all 115 historical controls (46 development, 69 old reserved) with
   1- and 2-second reporters, known and saved estimated maps, four components.
3. Ran 69 added pose-control cases on three disjoint 24-second source windows,
   with newly estimated five-map alignments and separate known correspondence.
4. Ran 120 supplied-clock cases: 15 pose cases times eight correct/offset/drift
   conditions, each compared with and without a fixed +/-0.2 s safeguard.
5. Compared the same 380 real component-intervals under both widths and prepared
   all eight fixed R01-R08 example plots, including cases with no output.

No model training, S3 change, new video acquisition or human annotation was done.
Previously inspected reserved cases are now regression evidence. Added windows
use already examined recordings; this is not unseen-person validation. The
new control matrix was declared before outcomes, with fixed engineering screens.

## 1. Why the old reporter missed changes

The original known-map target result reproduces 32/47 matched events, with 15
misses. All 15 are shorter than 2 seconds; four are shorter than the minimum
0.6-second episode. Fourteen overlap mixed/small center decisions, one overlaps
a short candidate, and six overlap a same-sign prediction that still does not
match under the one-to-one rule. No target miss overlaps excluded parent-boundary
time. These are overlapping observations, not mutually exclusive causal labels.

Opposing changes have six misses: all under 2 seconds, three under 0.6 seconds.
This justified the simpler 1-second comparison. No hybrid-window rule or relaxed
minimum duration was introduced.

## 2. How much did shorter windows help?

These are target-component endpoints for elbow/wrist effects, pooled by event
counts and time unions. Known and estimated families give the same aggregate
endpoints below, but are exported separately.

| Endpoint | Old reserved, now regression: 2 s | Regression: 1 s | Added windows: 2 s | Added windows: 1 s |
|---|---:|---:|---:|---:|
| Matched / truth events | 32/47 | 41/47 | 21/49 | 33/49 |
| Event recall | 68.1% | 87.2% | 42.9% | 67.3% |
| Recovered / true seconds | 83.325/131.95 | 110.5/131.95 | 53.4/92.3 | 76.95/92.3 |
| Duration recovery | 63.1% | 83.7% | 57.9% | 83.4% |
| False predicted seconds | 1.475 | 0.100 | 0.400 | 0.650 |
| Unmatched predicted events | 0 | 0 | 0 | 0 |
| Matched-only onset / end MAE, seconds | .692/.659 | .249/.238 | .504/.680 | .205/.272 |

Within the historical set, recall improves 19.1 percentage points; within the
extension, 24.5 points. These are paired reporter comparisons, not independent
estimates of a universal improvement. The extension has different durations,
magnitudes and source windows; do not interpret the change between datasets as
a degradation caused by the reporter alone.

The extension uses target durations 1/3/5 s and magnitudes +/-12 degrees or
+/-0.12 body units. The existing control helper makes 1-second interventions
rectangular; 3/5-second interventions have 0.2-second ramps. Other control families
retain their earlier reserved specification. Sources are 1355/1340/1346 at .75
of recording duration, disjoint from the previous .40 source windows.

**The predeclared extension screen fails on recall** (67.3% < 80%) for both known
and estimated maps. Other stated target/negative/outlier/improvement screens pass.
No short target outliers or identity/timing false episodes appeared, but these
negative controls do not resolve wrong matching.

Maps were easy here too: 178/180 target-case estimated maps exactly equal known
correspondence; the other two differ at one evaluation sample by 0.2 seconds
(sample clock MAE about .00165 s). Thus this mainly establishes improved reporting
under easy matching, not solved alignment robustness.

False-duration rates use actual admitted bins: target denominators are 828.0
component-seconds for 1 s and 794.4 for 2 s. Secondary common-time exports compare
both on the 2 s admitted domain. The conclusion is not an artifact of expanding
the denominator. Unknown-truth prediction time is exported explicitly.

## 3. Why added-window recall is still low

Post-outcome diagnosis, not a revised primary endpoint: of the 16 target events
missed by the 1-second known-map reporter, 13 last under 0.6 s. All 16 are elbow
events. Six last only 0.05 s. Realized angle geometry and threshold crossings
fragment some requested interventions into multiple truth events.

For a prediction at least 0.6 s long, a fully contained truth event shorter than
0.18 s cannot reach IoU 0.3 even under ideal placement. This explains a real
metric/task tension: the reporter intentionally rejects very short output,
while the primary truth counts every native threshold-crossing fragment.
This observation does not excuse or remove those misses from the primary result.

Three remaining misses are 1.4, 1.55 and 1.45 s long. Each overlaps a same-sign
prediction spanning multiple fragments. Two have IoU >=0.3 but lose one-to-one
assignment to another truth event; the third has maximum IoU about .251 because
the prediction spans a broader region. Simply claiming 'the movement was found'
would hide this event-boundary mismatch.

The post-hoc duration strata and competing-prediction table preserve this detail.
A future study could explicitly define a sustained feedback event versus a
momentary threshold crossing, but that requires a prospective definition and a
new evaluation. We did not merge truth events or re-score a new primary here.

## 4. More sensitive feedback also increases wrong-map output

| Deliberately +2 s shifted estimated maps | 2 s reporter | 1 s reporter |
|---|---:|---:|
| Historical false episodes | 71 | 107 |
| Historical false component-seconds | 115.0 | 196.0 |
| Added-window false episodes | 72 | 99 |
| Added-window false component-seconds | 119.8 | 188.0 |

On the same admitted time domain, historical false time is still 115.0 versus
188.2 s, and extension false time 119.8 versus 182.4 s. Shorter windows expose
more local apparent differences under bad correspondence; the added output
cannot automatically be considered useful feedback.

The separate 120 clock probes include positive/negative offsets and gradual
clock drift. These supplied clocks are not estimated alignment results. They
retain out-of-domain missingness instead of clipping it. Constant offsets can
remain monotonic with unit local speed, so those diagnostics cannot certify
matching correctness.

## 5. The tested safeguard fails the usefulness test

The proposed safeguard reuses existing reporting rules across the supplied clock
and clocks shifted by +/-0.2 s. It is a fixed sensitivity probe, not independent
validation. Its predeclared screen requires at least 50% false-time reduction
and at least 90% retention of correct-clock recovered duration.

| Endpoint | 1 s window | 2 s window |
|---|---:|---:|
| Wrong-clock unchanged-motion false time, plain | 908.2 s | 417.2 s |
| Wrong-clock false time, guarded | 17.4 s | 7.6 s |
| False-time reduction | 98.1% | 98.2% |
| Correct-clock changed duration recovered, plain | 35.15 s | 28.15 s |
| Correct-clock recovered duration, guarded | 2.4 s | 3.2 s |
| Useful recovery retained | 6.8% | 11.4% |
| Safeguard screen | Fail | Fail |

These totals pool repeated component-time across the declared clock scenarios;
they are not unique video duration or real-world error rates. Changed-motion
wrong-clock cases and per-clock results are also exported; they are not used as
unchanged-motion negatives. The guard rejects too much useful signal to recommend.
No smaller perturbation scale was tried after seeing this failure.

## 6. Real recordings: more candidates, no new accuracy claim

| Same 380 component-intervals | 2 s | 1 s |
|---|---:|---:|
| Candidate episodes | 118 | 244 |
| Intervals with any episode | 88 | 154 |
| Emitted component-time | 167.2 s | 274.2 s |
| Fraction of total 3,598.8 component-seconds | 4.65% | 7.62% |
| Unassessed boundary time | 744.4 s | 358.8 s |
| Alignment-sensitive time | 1,722.0 s | 1,986.6 s |
| Accepted but too short to emit | 19.0 s | 70.2 s |

The baseline's 380 full reports (including whole summaries) replay exactly.
More output coexists with more alignment-sensitive and short-candidate time;
these are reporting dispositions, not validation outcomes.

Among fixed examples, R03 gains one candidate; R05's single candidate expands
from 1.0 to 1.8 seconds; R06 remains one candidate; R07 changes from one to two;
R01/R02/R04/R08 remain without target output. B1/B2 context is unchanged and cannot
validate the new candidates. R06/R07 already had undecidable correspondence
context, so additional output there is especially unsuitable for a correctness claim.

## What path is worth pursuing after this checkpoint?

1. **Retain 1 s as a research candidate for localization.** It improves controlled
   recovery substantially, but should not replace the default on these results.
2. **Resolve the event definition before chasing a higher recall number.** Decide
   whether the intended user feedback concerns sustained deviations, momentary
   threshold crossings or both. Keep primary history intact; any new rule needs
   prospective evaluation and transparent outlier behavior.
3. **Prioritize independent local correspondence evidence.** The tested internal
   perturbation guard is not a useful substitute. A small event-level review is
   more informative than another unrestricted threshold search, but requires a
   separate decision about who reviews and what can be labelled reliably.

The approved bounded probes are complete; these next choices remain open. No
manual review or next parameter search has been started. The collaborator's S3
question and approach remain separate.

## Integrity and reproducibility

Frozen study source and 712 protected historical files remain unchanged. The
2-second regression reproduces 960 component/parent/map rows; real replay checks
380 full reports. New bulk manifests verify 515 files, and real time partitions
sum to 3,598.8 seconds for each width. One Windows partial-CSV write failure was
retained; an output-only adapter replayed 24 saved cases exactly and continued
without changing scoring. The full suite passed 1,430 tests with one skip. Final independent review found
no remaining blocking issues; two documentation details were corrected. See the
work log and validation record. Integrity checks are not scientific validation.
