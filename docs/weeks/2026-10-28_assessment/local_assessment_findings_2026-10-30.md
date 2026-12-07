# Local assessment within S3 — bounded findings, 2026-10-30

**Shorter reporting spans reveal localized differences that whole-S3 summaries
miss, but this implementation is not ready for reliable automatic feedback.**
It missed the reserved event-recall screen and produced false descriptions under
deliberately wrong correspondence. Retain production S3/matching defaults and
keep the reporter opt-in for research and visual inspection.

[Execution ledger](../../local_assessment_work.md) ·
[A2–A4 plan](../../local_assessment_plan_2026-10-28.md) ·
[Evidence packet](../../../reports/local_assessment/20261030/README.md)

## What changed

A1 showed that whole-interval withholding was mostly mixed/intermittent
differences, magnitude sensitivity and raw join flags, rather than missing
support. A2 changes the span over which existing signed differences are reported.
It does not change S3 boundaries, train a model, repair correspondence or provide
a Tai Chi correctness/severity score.

The primary reporter uses 2-second windows at the existing nominal 5 Hz grid,
including its native final partial step. It requires >=80% common support and
>=80% persistence above 5 degrees or 0.05 body units, with agreement under all
five declared maps. A numerical tolerance of 1e-9 handles equality of local
fractions; the original whole-interval baseline is unchanged. These thresholds
are engineering reporting choices, not technique tolerances.

Consecutive same-sign eligible center bins form episodes of at least 0.6 seconds.
Bins use neighboring-time midpoints, not unions of overlapping windows. Episodes
cannot cross S3 boundaries, native missing-support edges, raw joins or direction
changes. Boundary time, short candidates and other withheld time remain visible.
An episode's magnitude range describes its constituent window means; it is not
an independently remeasured episode average. Timing remains a separate endpoint
descriptor, not a claim that a two-second span is a complete movement.

## Controlled development and reserved evaluation

We ran 46 development and 69 reserved pose-derived cases. Each combines a
24-second source window with one of 23 controls: signed 2/4/6-second elbow/wrist
effects, opposing changes, unchanged/timing-only motion, short outliers, native
missing observations, a prescribed parent boundary, a synthetic raw join or a
deliberately wrong map. Long effects use 0.2-second ramps. Physical intervention
spans and truth from realized geometry are separate; clamping can fragment a
physical intervention into several above-threshold truth events.

Development uses recording 1334 at fractions .25/.65. Reserved transformations
use 1355/1340/1346 at .40 with different magnitudes. These recordings were already
examined in prior work; this is **not participant-independent generalization**.
Control parents are prescribed fixture intervals; real reporting uses native S3.
Known correspondence is evaluated separately from the estimated five-map family.
Maps are computed once per control and reused across window sizes and local/whole
reporting. Frozen TCC encoders are reused; no training occurred.

| Development window | Known-map target event recall | True-duration recovery | Screen |
|---|---:|---:|---|
| 1 second | 86.7% | 82.7% | Pass |
| 2 seconds | 80.0% | 62.4% | Pass; retained predeclared primary |
| 3 seconds | 53.3% | 50.1% | Fail |

The one-second candidate did better on these development measures. The protocol
said to retain two seconds if it passed, so we did. Two seconds is not claimed
optimal, and one second was not evaluated on reserved data after seeing failures.
The frozen configuration predates reserved scoring.

For the 36 reserved target elbow/wrist cases:

| Endpoint | Local reporter | Whole-parent baseline |
|---|---:|---:|
| Matched truth events, same sign and IoU >=0.3 | 32/47 (68.1%) | 0/47 |
| Recovered true-sign duration | 83.325/131.95 s (63.15%) | 0 s |
| Predicted events | 32, all matched | 0 |
| False predicted duration outside truth spans | 1.475 s | 0 s |
| Matched-only onset / end MAE | 0.692 / 0.659 s | Not available |

The **80% event-recall screen failed on reserved data**. Duration recovery passed
50%, but that does not override missed events. Zero unmatched predicted events
does not mean exact temporal precision: matched episodes still include 1.475 s
outside the truth spans. The corrected false-duration rate is 0.186% of 794.4
eligible component-seconds. Matched-only timing errors exclude the 15 misses.

All estimated maps equal known correspondence in these 36 target-effect cases,
so the known/estimated results coincide. This is useful aggregation validation
under easy matching; it does not demonstrate robustness to realistic alignment
errors. The separate preservation exports use jointly valid **sample MAE**, not
duration-weighted continuous-support MAE.

## Failure and negative-control evidence

- Identity/timing-only reserved controls produced no episodes across four
  components. Estimated-map reporting nevertheless withheld 104.4 component-
  seconds: zero false positives is not proof of universally usable feedback.
- The six 0.2/0.5-second target outliers produced no episodes, as intended.
- Opposing elbow changes matched only 3/9 truth events and recovered 17.9% of
  true duration. The current window can still hide short sign reversals.
- Deliberately shifting every estimated map by two seconds produced **71 false
  episodes and 115 false component-seconds**, or 43.43% of eligible time, on
  unchanged motion. Agreement between maps cannot detect their shared mistake.
- An analytic sinusoid probe shows that a full-period wrong clock can instead
  produce effectively zero residual. This is a mathematical ambiguity probe,
  not an additional empirical matrix case.

These results rule out presenting local eligibility as “genuine movement error.”
They also do not measure MediaPipe detection error.

## Real recordings and B1/B2 integration

All 380 original whole-interval classifications and all 1,900 per-map baseline
summaries replay exactly. The frozen local reporter produces 118 episodes across
88/380 component-intervals. The old 1/380 result concerns persistent descriptions
of entire intervals; the new count means at least one shorter episode. Neither is
accuracy, and the events/components/maps are not independent observations.

| Real component-time disposition | Seconds |
|---|---:|
| Emitted episodes | 167.2 |
| Unassessed boundaries, including off-grid remnants | 744.4 |
| Invalid correspondence | 15.2 |
| Alignment-sensitive | 1,722.0 |
| Mixed/small | 931.0 |
| Eligible but below minimum episode duration | 19.0 |
| Insufficient support / missing center | 0.0 |
| Total repeated component-time | 3,598.8 |

The output covers about 4.65% of this component-time, not 4.65% accuracy or unique
video duration. An independent audit added 9.6 seconds of previously unrepresented
off-grid boundary time to the unassessed category. Original exports are retained;
use the accounted tables for complete denominators.

PR #3 supplied 18 B1 observations covering 16 case/side combinations and eight
frozen broad B2 ranges. Forty post-reveal assistant interpretations are retained
as 20 broad-compatible and 20 undecidable, not 50% alignment accuracy. The review
has local freeze/reveal records, not independently timestamped proof. Pre-target,
secondary-joint and later corrected observations remain distinct.

| B case | Local target episodes | Broad B2 interpretation |
|---|---:|---|
| R01 | 0 | Undecidable |
| R02 | 0 | Compatible |
| R03 | 0 | Compatible |
| R04 | 0 | Compatible |
| R05 | 1 | Compatible |
| R06 | 1 | Undecidable |
| R07 | 1 | Undecidable |
| R08 | 0 | Undecidable |

R05's candidate is right-wrist normalized horizontal difference at reference
142.1–143.1 s. R06 and R07 also produce episodes despite unresolved correspondence
context. Broad compatibility is insufficient to validate any episode's exact
matching or cause. B1 flags remain qualitative annotations, not automatically
applied masks or detector-accuracy labels. The packet includes all eight plots,
including cases with no output.

## Closeout and remaining decisions

A2 implementation/development, A3 reserved/real analysis and B integration, and
A4 findings are complete as a bounded research checkpoint. **Do not promote the
reporter or relax gates.** Keep S3 and production matching unchanged.

Before another experiment, choose whether the priority is independent event-level
correspondence evidence, a new predeclared shorter-window study, or improved
pose/uncertainty handling. This run does not authorize that next cycle or imply
that named Tai Chi movements, expert technique grading, timing diagnosis or a
quality score have been solved.

Verification: full suite 1,422 passed / 1 skipped using a short Windows temporary
path; latest affected checks 77 passed, including the later JSON adapter tests.
Independent review reconciled source/bulk hashes, baseline replay and accounted
denominators. No original v3 or A0/A1 evidence was rewritten.
