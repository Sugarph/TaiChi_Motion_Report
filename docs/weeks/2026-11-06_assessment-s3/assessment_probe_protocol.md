# Overnight probe protocol — declared after diagnosis, before comparisons

Date: 2026-11-06. This specifies the exploratory follow-up to the assessment plan.
No production promotion. Original reserved results remain unchanged.

## Fixed comparisons and roles

- Candidates: existing reporter at 1 s versus original 2 s; minimum episode 0.6 s,
  direction/coverage 80%, 5 degrees / 0.05 body units and IoU 0.3 unchanged.
- Historical regression: all 46 development + 69 reserved cases, all four
  components, known and saved estimated maps. The 2 s replay must reproduce saved
  metrics/episodes. Old reserved is explicitly no longer untouched.
- Synthetic-window extension: 23 controls on each of recordings 1355/1340/1346
  at center fraction .75 (24 s windows), disjoint from their previous .40 windows.
  Target durations change from 2/4/6 to 1/3/5 s; elbow magnitude 12 degrees,
  wrist magnitude 0.12 body units, both signs. Other reserved controls retain
  their original specification. New maps are estimated once per case with the
  unchanged five-map pipeline; known maps are scored separately.
  These are fixed evaluation probes, not a new development search. Recordings
  were seen before; novel controls do not imply unseen-performer validation.
- Real comparison: the same 380 eligible component-intervals and frozen maps;
  no newly admitted short parent intervals. All eight R01-R08 review cases are
  fixed for examples before the candidate comparison; report zero-output cases.

## Correspondence probe and candidate safeguard

On the three extension windows, use five source-preserving controls: identity,
right elbow +/-12 degrees for 4 s, wrist y +/-0.12 for 4 s. For each, supply known
clock or controlled offset -1/-0.5/+0.5/+1/+2 s, or drift ending at -1/+1 s.
This is 15 pose cases times 8 clock conditions, not estimated maps. Out-of-domain
samples are missing, never clipped to an endpoint. Truth stays on the known
reference clock, independent of the supplied wrong clock.

Evaluate the reporter alone and a fixed temporal-perturbation safeguard: require
its existing agreement rules to hold for supplied clock and clock +/-0.2 s
simultaneously. Thresholds remain unchanged. This is sensitivity to a chosen
perturbation scale, not independent correspondence validation. Compare retention
on correct-map effects against false-time reduction on unchanged wrong-map cases.
With changed motion under wrong maps, report recall and false time separately.
Clock monotonicity and median local speed are diagnostics only: an offset can
pass both. No new claim of exact matching follows from those diagnostics.

## Predeclared engineering screens

For the 1 s reporter, require extension target recall >=80%, recovery >=50%,
false duration <=2% of exact eligible component-time, identity/timing false time
<=0.5%, and zero target short-outlier episodes. Also require at least +5 percentage
points recall versus 2 s, no greater than +0.5 percentage points target false-time
rate, and unmatched predicted events <=10% of target truth event count.
Report regression outcomes, opposing events and structural hazards separately.
Passing these screens only makes a candidate worth further research.

For the +/-0.2 s safeguard, require >=50% false-time reduction pooled over
unchanged wrong-clock cases, while retaining >=90% of ungated recovered duration
on correct-clock target effects, separately for each reporting width. Report
per-clock results as well; a pooled result can hide a failure. No threshold or
perturbation-scale tuning after outcomes are known. Regardless of screen outcome,
no real correspondence or technique validation is established.

## Evidence

Use exact admitted center-bin/known-support denominators. Keep common-time
candidate comparison as a secondary view so a wider eligible region cannot hide
false-time increases. Events and durations use existing sign-aware metrics.
Report full counts, endpoint errors matched-only, withheld/boundary time and
unknown-truth prediction time. Preserve native support and frozen source bytes.
Hash all inputs, script revision and generated packets; record failures and repairs.
Store compact results in reports/assessment_probe/20261106, bulk under outputs.
Stop after diagnostic findings and choices for the next decision; do not request
human annotation or change production defaults during this autonomous run.
