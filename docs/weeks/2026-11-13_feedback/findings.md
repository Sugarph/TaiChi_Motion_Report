# Feedback text — findings and weekly closeout

[Work log](work.md) · [Daytime validation handoff](handoff.md) ·
[Evidence packet](../../../reports/feedback_text/v1/README.md) ·
[Local review page](../../../tools/feedback_review/index.html)

## Outcome

The planned deterministic feedback layer is implemented. It describes saved
source-qualified observations with component, direction, reference interval,
signed magnitude detail and uncertainty. It also explains recorded withholding
conditions without treating empty output as good movement.

Updated November 16: PR #5's collaborator review is merged and its supported
wording changes are implemented as template 1.1.0. Read the [weekly closeout](closeout.md)
for decisions, examples and limits, and the [revised packet](../../../reports/feedback_text/v1_1/README.md)
for current output. General/post-revision comprehension and final freeze acceptance
remain unestablished. The technical results below document the original November 15
v1 checkpoint; the revision has 45 focused tests and 5,640 audit checks.

## What was checked

| Check | Result / meaning |
|---|---|
| Saved report coverage | 380/380 component reports represented, including 295 empty reports |
| Retained message coverage | 115/115 saved episodes represented across 85 nonempty reports |
| Original report payload | Exact copied-object equality; source strings, numbers, null score and statuses preserved |
| Emitted time | 164.0 component-seconds retained; no episode boundary or measurement changed |
| Independent audit | 5,260 field/record checks, zero mismatches, including source hashes, explanations and warning text |
| Focused automated tests | 40 passing tests, including deliberate corruption and invalid-input cases |
| Browser checks | Eight cards, four real video contexts, blank answers, reload/storage, download, mobile layout and missing/stale-packet behavior pass |
| Original evidence | All 54 pinned planning/execution inputs unchanged |
| Reader understanding | Not yet evaluated; browser-test answers are not reader evidence |

The audit's 5,260 checks are assertions over correlated records, not independent
observations. They do not mean 100% movement accuracy. Two exports from the same
inputs reproduce the same payload; formatting does not affect the numerical
method. Real-output counts are preservation checks, not increased detection.

## Concrete behavior

- **R06:** smaller projected right-elbow angle over reference 105.3–106.7 s;
  signed window means −16.98° to −12.82°. Exact matching remains unverified.
- **R05:** larger normalized wrist-x coordinate over reference 142.1–143.1 s;
  +0.140 to +0.272 body units. No percentage error or anatomical direction is
  inferred from this coordinate.
- **R07:** no retained episode; the original 0.6 component-seconds were removed
  for source discontinuity. The text does not describe that absence as correctness.
- **R03:** no reportable observation; available reasons describe parts of the
  parent, without inventing a single cause or claiming zero difference.

Partial exclusions and retained episodes can coexist. Episode-specific support
warnings stay distinct from boundary/matching explanations elsewhere in the same
parent. The optional “more bent” interpretation was deferred; v1 uses literal
projected measurements. Numerical detail can be expanded on the page.

## Controls and issues resolved

Controlled fixtures cover both signs of all four components, incorrect ranges,
nonfinite data, unknown statuses, missing evidence, duplicates, partial exclusions,
and faithful empty states. The auditor rejects deliberate changes to identity,
source values, direction, units, interval, range, warning text, reason text,
coverage and provenance. Empty/tampered manifests block publication.

The shared-wrong-clock check is a warning-preservation assertion on supplied
residuals. It is **not a newly executed clock-perturbation experiment**. The old
wrong-clock results remain the evidence that shared matching errors can produce
false movement differences. The text layer cannot detect that cause.

Visual review found an empty-result notice could imply retained episodes existed
elsewhere; a failing regression test demonstrated it and the wording was corrected.
Fresh code review found missing provenance validation in the independent audit;
the auditor now requires exact equality with independently verified input hashes,
with absent/forged-hash negative tests. No other important finding was reported.

## Regression and limits

Full suite: **1,583 passed, 1 skipped, 63 warnings in 442.05 seconds**. An initial attempt had
938 passing tests and 642 setup errors because `C:/Temp` did not exist. No
scientific result was inferred from that failed run. The missing parent was
created and the full suite restarted under the same short test path. The final
serialization-only LF change was additionally checked with all 40 focused tests
and the browser suite after regeneration. No scientific method changed.
[Verification record](../../../reports/feedback_text/v1/verification.json) contains
the exact test-log hash and closeout scope.

Neither the detector nor its recall improved in this cycle. S3, saved maps,
conditioned poses, thresholds and source qualification are unchanged. The
previous failed recovery screen, unverified exact matching, camera projection
limits and possible upstream pose errors remain. No severity score, speed
diagnosis, corrective advice or claim of unseen-person generalization is added.

## Current conclusion and next step

The document review is complete and integrated; see [the original review](collaborator_review_2026-11-15.md)
and [its disposition](closeout.md). Revised text preserves all 380 source records,
115 episode messages and 164.0 component-seconds exactly. It clarifies exclusion
history, wider-segment screening scope and terminology. It does not improve detection.

[Presentation material](presentation_material.md) now covers work, calculations,
R06/R07 and conclusions; deck/script creation remains later work. The revised
text has not been tested with readers; the internal review does not establish
population-level understanding or technique accuracy. Final method and feedback
freeze decisions remain explicit, separate from this completed weekly checkpoint.
