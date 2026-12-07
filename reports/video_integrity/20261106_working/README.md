# Working-video continuity audit — 2026-11-06

**Verified source-content jumps occur in two of the four current recordings.**
The immediate local-output exposure is modest, but recorded timing cannot be
interpreted as continuous performer motion across these jumps. Existing results
are preserved; this is a read-only exposure audit and withholding sensitivity.

[Running work log](../../../docs/weeks/2026-11-06_assessment-s3/assessment_work.md) |
[Audit plan](../../../docs/weeks/2026-11-06_assessment-s3/continuity_audit_plan.md)

## Scope, screening and visual evidence

Full sequential decoding:18,033 frames /901.65 encoded seconds across the four
current P01/P02 inputs. Every source hash matches the original download manifest.
All four decode at20fps with regular .05s PTS and the expected number of frames.
No exact repeated cropped grayscale frames were found. These checks do NOT prove
continuous capture or rule out freezes hidden by compression noise.

A fixed pixel-step screen proposed18 candidate transitions. All18 were reviewed
in native consecutive-frame contact sheets by the assistant; an independent agent
review agreed with the classification. These are machine-assisted visual judgments,
not human expert labels or a validated exhaustive cut detector. Missing-motion
cause and real elapsed duration cannot be recovered from these MP4s.

| Recording | Clear adjacent-frame content jumps | Uncertain candidates | Other candidates |
|---|---:|---:|---:|
| P01 1334 | 7 | 0 | 0 |
| P01 1355 | 0 | 3 | 1 opening appearance change |
| P02 1340 | 5 | 0 | 1 standing appearance change |
| P02 1346 | 0 | 0 | 1 standing appearance change |

Confirmed1334 times:153.65,155.70,158.25,161.80,163.70,166.15,168.20s.
Confirmed1340 times:30.60,83.80,88.60,90.50,91.85s.
Uncertain1355 times:179.35,183.45,205.30s. No confirmed detected jump in1355/1346
is not a certificate that those recordings are continuous throughout.

Contact sheets: [1334 part1](20231124_1334_01.jpg), [part2](20231124_1334_02.jpg),
[1355](20231124_1355_01.jpg), [1355 enlarged](1355_detail.jpg),
[1340](20231124_1340_01.jpg), [1346](20231124_1346_01.jpg).
[All decisions](reviewed_candidates.csv) retain uncertain and appearance-only cases.

## Assessment exposure on the unchanged saved reports

Both directions of P01/P02, five maps (baseline, arm-excluded, three frozen TCC
seeds),95 eligible parent intervals times four components =380 component-intervals
per window width. For each admitted center, test its reference reporting window
against source cuts and its bracketed finite mapped-query envelope against query
cuts. Union all five maps; do not sum overlapping exposure twice.

Time below is summed component/report-bin time, NOT unique video duration.
Parent exposure means at least one admitted center is exposed, not that the entire
parent interval is invalid. The baseline already withholds most exposed time.

| Confirmed12 jumps only | 2 s reporter | 1 s research candidate |
|---|---:|---:|
| Exposed parents / all eligible parents | 13/95 | 13/95 |
| Exposed component-intervals / all | 52/380 | 52/380 |
| Exposed admitted bin time / all component-time | 156.0/3,598.8 s | 121.6/3,598.8 s |
| Emitted episodes touching exposure | 3/118 | 10/244 |
| Directly exposed emitted component-time | 2.4/167.2 s (1.44%) | 5.8/274.2 s (2.12%) |
| Output retained after local withholding | 164.8 s,115 episodes | 267.2 s,239 episodes |
| Additional loss from too-short fragments | 0 s | 1.2 s |

Sensitivity removes only exposed, previously emitted centers, re-forms contiguous
same-sign runs and applies the unchanged .6s minimum. It accepts no new centers.
Episode counts can change through splitting as well as removal. This is not a
production change, corrected alignment, or measured reduction in false feedback.

Including the three uncertain1355 candidates expands exposure to19/95 parents.
Then2s loses4.2 emitted seconds (167.2->163.0);1s loses9.8 directly plus2.0 from
fragmentation (274.2->262.4). This is an alternative candidate-set sensitivity,
not a statistically calibrated upper bound on all source problems.

[Per-component rows](assessment_exposure.csv) | [Totals](assessment_summary.csv).

## Alignment interpretation

The five saved maps were inspected, not re-estimated. At a reference cut the
performer can change pose abruptly within .05 encoded seconds; when the cut is in
the query, a match can cross a missing-motion interval. Neither operation reveals
true elapsed capture time. Monotonicity and ordinary-looking clock steps do not
certify a physically continuous match.

For1340->1346, all five maps still have median absolute query-clock steps of .2s
near confirmed reference cuts, similar to away from them. Near-cut95th percentiles
are .3-.65s versus .2-.3s away, depending on method. This is a descriptive association
on31 near-cut grid edges, not causal alignment-error measurement or a method ranking.
The [mapping step table](mapping_steps.csv) includes every direction/method and
query-cut crossings. It is not an evaluation of the full historical S0-S5 matrix.

Direct local exposure does not propagate every smoothing, interpolation, feature
context, global alignment or learned-model dependency. The finite query envelope
can include invalid gaps and is deliberately conservative within this direct test.
Therefore unexposed output is NOT certified unaffected, and the percentages above
are neither total causal damage nor true false-feedback rates. A clean underlying
recording/counterfactual is unavailable; missing movement cannot be reconstructed.

## Review examples and previous controls

- R01: confirmed reference jumps88.6,90.5,91.85s inside its target, plus83.8s just
  before it. It emitted no target episodes at either width, but continuous-speed
  judgments still need to be withheld around these source discontinuities.
- R07: five confirmed jumps in its suggested query context. Exact saved-map exposure
  touches its single .6s baseline episode, which disappears in the2s sensitivity.
  The1s candidate's2.2s becomes .8s. This is a concrete reason not to call its extra
  output confirmed movement error.
- R04: two uncertain1355 candidates lie in its query context (expanded scenario).
- Other fixed examples have no confirmed candidate in their target/search context
  under this screen; that is not independent matching validation.

[Context exposure](review_case_exposure.csv) | [Exact example report exposure](review_assessment_exposure.csv).

The old reserved1340 source window84-108s contains three confirmed jumps. It supplies
23 of the69 historical reserved control cases. The other old development/reserved
windows and all recent .75/.58 windows contain no confirmed/uncertain candidates
under this screen. [Window audit](synthetic_window_exposure.csv).
The synthetic known interventions remain defined relative to the recorded frames;
identity/known-clock tests are not erased. Their source-continuity limitation must
be disclosed rather than silently removing this source and rebranding the result
as an untouched test. No old scores or training inputs were changed.

## Recommended freeze decision

Treat source continuity as a separate evidence layer from pose tracking and
matching uncertainty. Preserve flags and use reviewed, continuous local spans for
any speed/trajectory claims. Before adopting source-aware withholding, specify its
native conditioning/feature support and test that implementation prospectively.
Do not interpolate across jumps or grade those jumps as performer mistakes.
Keep R01/R07 continuous matching judgments on hold; do not auto-fill review answers.
No new broad parameter search or full alignment rerun was started.

## Files and verification

- scan.json: source identities, decode/PTS counts, screen-source and plan hashes.
- frame_screen.csv: all native per-frame screening values, not a motion score.
- candidates.csv / reviewed_candidates.csv: original screening vs visual decisions.
- impact_verification.json: immutable map/report identities and conservation check.
- scripts/continuity_audit.py and scripts/continuity_impact.py reproduce the screen
  and exposure calculations from local inputs; visual labels remain explicit data.
  Scan refuses an existing scan.json; derived impact tables may be regenerated.
- Independent review reconstructed all760 original episodes with no removals and
  checked all1,520 scenario rows for duration conservation. No important issue found.
  Full suite:1,442 passed,one skipped. [Validation](validation.json) and
  [artifact hashes](artifact_manifest.json) record delivery checks.
