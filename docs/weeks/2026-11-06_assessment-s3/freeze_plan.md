# Assessment method freeze and final delivery plan

User direction, 2026-11-06: freeze the method by November 20 or earlier; final
project presentation December 7. This refines the approved assessment direction.

## Deliverable and schedule

- November 6-12: one bounded sustained-event study; prepare local matching review
  cases. Preserve old metrics, source data and production defaults.
- November 13-16: choose the supported method and claims. Resolve local review
  availability; if independent review is unavailable, freeze feedback as
  experimental candidates with explicit matching uncertainty. No inferred accuracy.
- November 17-19: reproduction, robustness checks justified by existing failures,
  documentation and final method/configuration review. No open parameter search.
- November 20: hard method freeze (earlier if evidence is sufficient). Record exact
  revision, configurations, datasets, exclusions and unresolved limitations.
- November 21-30: paper methods/results, figures, reproducibility package and deck.
- December 1-6: final presentation checks, rehearsal and factual corrections.
- December 7: final project presentation.

Dates are targets, not scheduled automations. After freeze, a correctness bug may
be repaired only with a documented reason and refreshed affected evidence; a new
model, metric or method requires an explicit decision. A negative result is a valid
freeze outcome. We will not manufacture a passing result to meet the deadline.

## Scope and design

Our work is reference-relative local assessment; S3 investigation stays with the
collaborator. Keep original 2-second reporter and 1-second research candidate.
No technique grade, named-movement recognition, new learned model or causal
MediaPipe-error measurement. An overall score is outside this freeze scope.

Proposed user-facing output: component, reference/query time range, direction,
magnitude in degrees/body units, duration, and matching-evidence qualification.
Agreement under tested maps is not independent proof of correct correspondence.
The rejected +/-0.2-second safeguard is not adopted.

### Sustained-event definition v1 (engineering choice, not expert truth)

Use the existing native midpoint-bin threshold events (5 degrees / .05 body units).
Within each S3 parent, join consecutive same-sign events only across a fully known,
subthreshold gap of at most .2 seconds. Never join across opposite-sign events,
missing native truth, or a parent boundary. A joined group qualifies only if its
actual above-threshold duration is at least .6 seconds and occupies at least 80%
of the full envelope. The .6/.8 values reuse current reporter semantics; .2 is one
5 Hz evaluation step. These are fixed choices, not selected from the new outcomes.
Do not join predicted episodes or change the reporter in this first study.

Event IoU uses the qualified envelope (including an explicitly recorded gap).
Always report native event metrics and native sign-aware duration recovery/false
time alongside sustained event metrics. Joining a gap must not count it as true
above-threshold recovered duration. Record discarded native events and duration.
This is a new endpoint, not a correction of previous failed recall results.

## Bounded experiment protocol

First verify the grouping logic with constructed intervals: exact threshold gaps,
short bursts, opposite signs, unknown gaps, occupancy, minimum active duration and
parent boundaries. No outcome-driven parameter changes.

Fresh pose controls: same three seen recordings 1355/1340/1346, 24-second windows
centered at fraction .58. Before running, verify their absolute source ranges do
not overlap prior .40 and .75 control windows. No participant holdout claim.
Use elbow +/-12 degrees and wrist-y +/-.12 body units for .4/.8/2/4 seconds
(16 targets per source), plus identity, timing-only, opposing elbow, missing-during,
boundary elbow, backward join, and .2/.5-second wrist outliers (8 per source).
Total 72 cases. Original control generator and its ramps/clamps remain unchanged.

Evaluate 1/2-second reporting with known clocks and separately supplied +.5-second
wrong clocks, four components. No estimated alignment or training in this checkpoint:
this isolates event/reporting behavior and known correspondence sensitivity.
Truth always stays on the known reference clock. Missing clock domain is not clipped.

Screens, declared before outcomes: known-clock sustained target recall >=80%,
native target duration recovery >=50%, native false time <=2% of admitted known
component-time, identity/timing false time <=.5%, zero short-outlier target episodes.
Compare both widths with no automatic winner or default change. Wrong-clock results
are a separate stress test, not estimated matching performance. If the definition
still fails, preserve the failure and stop; no second definition in this study.

## Implementation/checkpoints

Implementation uses Python, existing pose controls/reporting and a separate research
module. Execution follows the executing-plans workflow; no old frozen source edits.

- [ ] F1: test and implement `scripts/sustained_assessment.py` event grouping; freeze
  this protocol, runner and imported source/input hashes before comparative runs.
- [ ] F2: run the 72-case matrix; save compact metrics and full local packets; report
  original and sustained endpoints, exclusions, denominators and wrong-clock costs.
- [ ] F3: prepare a small review manifest using the eight existing fixed R01-R08
  cases. It is a review preparation artifact, not completed independent validation.
- [ ] F4: verify hashes/accounting/tests, independent review, update work log and
  findings, commit one coherent checkpoint to main. Pause before human review or a
  changed event definition. No automatic method freeze solely because tests pass.

Review focus: no bridging missing/opposite signs or parent boundaries; active time
versus envelope distinctions; native scores preserved; source-window overlap; no
pretending supplied clocks are estimates; no candidate count as real accuracy.
