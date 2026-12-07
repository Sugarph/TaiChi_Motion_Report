# Why S3 produces different segment counts for the same Tai Chi routine

Final investigation handoff — 7 November 2026

## Question and answer

**Question:** Why do P01 and P02 produce different S3 segment counts even though
the recordings show the same routine?

**Answer:** The recordings produce different motion-change signals. S3 applies
a recording-specific threshold and a strongest-first spacing rule to those
signals, retaining different numbers of boundaries. We reproduced every native
boundary and traced the decisions. Controlled experiments demonstrate sensitivity
to timing, analyzed scope and withholding data near reviewed video discontinuities.
They do not identify how many of the native extra segments are caused separately
by performer timing, video discontinuities or tracking errors.

This is a result about the current S3 detector on these recordings, not a movement
count, Tai Chi quality score, or recommendation to force equal segment counts.

## 1. Establish the actual counts

P01 = 1334/1355; P02 = 1340/1346. All IDs have prefix `20231124_`.

| Recording | Native segments | Segments eligible for assessment |
| --- | ---: | ---: |
| P01 / 1334 | 22 | 22 |
| P01 / 1355 | 23 | 22 |
| P02 / 1340 | 26 | 26 |
| P02 / 1346 | 25 | 25 |

Assessment excludes reference segments shorter than 2 seconds. The first 1355
segment is 1.75 seconds: this explains 96 native versus 95 eligible segments.
The current exports do not support a P02 count of 26/26. The direct 22-versus-26
comparison below is 1334 versus 1340, not a claim that both members of each pair
have that count.

## 2. Explain exactly where 22 versus 26 comes from

The motion-energy signal summarizes articulated landmark speeds. S3 smooths
energy over 1 second, calculates its absolute change rate, and selects local
peaks. Its threshold is the 90th percentile of finite change rates in that
recording: approximately 90% of those values lie at or below it. Thus the same
rule need not produce the same numerical threshold in different recordings.

Among peaks meeting that threshold, stronger peaks take priority. A peak within
4 seconds of an already retained stronger peak is rejected. Recording endpoints
complete the partition; 21 internal boundaries therefore create 22 segments.

| Numerical decision | 1334 | 1340 |
| --- | ---: | ---: |
| Recording-specific threshold | 0.817161 | 0.707370 |
| Peaks meeting the threshold | 97 | 123 |
| Rejected by spacing | 76 | 98 |
| Retained internal boundaries | **21** | **25** |
| Segments | **22** | **26** |

The net difference is exact: 26 additional threshold candidates minus 22
additional spacing rejections leaves 4 additional retained boundaries.
This is numerical accounting, not four independently matched extra movements.

**Evidence figure 1 — original signals and native selection:**

![Four original native energy traces and S3 selections](../../../reports/s3_investigation/20261107_analysis/four_native_energy_traces.png)

Use this figure to show that signals and selection differ. The recordings have
their own clocks: horizontally aligned points across panels are not necessarily
the same movement. See the [numerical traces and definitions](../../../reports/s3_investigation/20261107_analysis/native_energy_findings.md).

## 3. Test explanations rather than infer them from counts

### Threshold and spacing: direct detector interventions

Keep 1340's signal and all other settings unchanged, but use the observed 1334
threshold. Its count changes **26 to 22**, removing boundaries at
**27.35, 161.85, 176.95 and 203.25 seconds**, with no new boundaries.
The reciprocal threshold swap changes 1334 from 22 to 24, not 26. Swapping the
1355/1346 thresholds leaves their counts and boundary positions unchanged.

This establishes a concrete threshold effect on actual data, not a universal
explanation or semantically equivalent equal-count partition. Spacing also
matters: 1334's candidate at 193.20 seconds is blocked by 190.05, and 1340's
55.30 candidate by 51.85. Both are retained in a diagnostic 3-second-spacing
run. Production settings remain unchanged.

### Timing: the same observation order can yield different counts

Scale elapsed timestamps without adding, dropping or reordering samples; scale
speed energy inversely with time. Keep S3's 1-second and 4-second rules fixed.

| Recording | Duration × 0.8 (faster) | Original | Duration × 1.2 (slower) |
| --- | ---: | ---: | ---: |
| 1334 | 18 | 22 | 25 |
| 1355 | 20 | 23 | 24 |
| 1340 | 25 | 26 | 30 |
| 1346 | 23 | 25 | 25 |

Eight power-of-two controls that also scale both time-based rules preserve
exact native boundary frame indices. This supports a timing/rule interaction.
It is not a measurement of actual performer slowing or its share of the native
count difference. See [all timing runs](../../../reports/s3_investigation/20261107_causes/timing_probe.md).

### Video discontinuities: selection depends on potentially affected evidence

Previously reviewed source frames contain seven discontinuities in 1334 and five
in 1340. We conservatively trace potential dependency through one-frame gap
interpolation, nine-frame pose smoothing, derivatives and S3 windows. We withhold
potentially affected evidence, without filling missing motion or compressing time.
The local bound does not cover hidden MediaPipe temporal-state effects.

| Recording | Native | Withhold, original threshold | Withhold, recompute threshold |
| --- | ---: | ---: | ---: |
| 1334 | 22 | 20 | 23 |
| 1340 | 26 | 25 | 26 |

Unmasked-threshold values become 0.708899/0.699111 instead of 0.817161/0.707370.
Thus the threshold gap is sensitive to the withheld neighborhoods. These
neighborhoods also contain real motion: this does not establish a causal fraction
attributable to video jumps. A conditional five-frame bound yields 1334=21/23;
the primary six-frame bound yields 20/23. Both are reported, not selected for
a desired conclusion. No-known-jump controls on 1355/1346 are exact no-ops,
not certification that those videos contain no discontinuities.

**Evidence figure 2 — reviewed jump neighborhoods and threshold sensitivity:**

![Potential jump-dependent support and original versus unmasked thresholds](../../../reports/s3_investigation/20261107_causes/jump_dependency_rates.png)

Shading marks potential local dependency, not proven incorrect samples. The
lines compare original and recomputed thresholds. The figure does not show a
reconstructed clean recording. Selection may change far from a shaded region
through global threshold and strongest-first spacing effects.

### Tracking, scope and alternative explanations

- **Tracking:** R04 images support an apparent arm-assignment artifact outside
  known jump neighborhoods; R03 has a human-reported configuration jump under
  occlusion. Withholding the R03 neighborhood keeps 23 segments but replaces
  86.05 with 83.25 seconds. R04 withholding leaves selection unchanged. Neither
  is a corrected-pose replay or an isolated tracking-cause estimate.
- **Analyzed scope:** Recompute S3 on 1340 energy from 8 seconds onward using
  the previously reported onset. Count becomes 25; the lost boundary is at
  161.85 seconds because the recording-level threshold increases. Thus scope
  can affect distant boundaries, not only the removed prefix. This is an
  energy-scope experiment, not re-extraction from cropped raw video.
- **Uniform amplitude alone:** Multiplying each whole signal by 0.5 or 2 keeps
  exact boundaries in all eight controls under the recording-relative threshold.
  This does not exclude local movement-amplitude changes or viewpoint effects.
- **CSV sampling:** All four clocks are regular 20 Hz; missing energy is confined
  to the first/last five frames. Regular timestamps do not establish continuous
  visual capture, and aggregate validity does not establish correct joint tracks.

## 4. What can and cannot be concluded

**Established:** Native counts and boundaries reproduce; threshold and spacing
decisions explain the numerical count difference exactly. The detector is
sensitive to the tested timing, scope and evidence-withholding interventions.
Real video discontinuities and specific tracking artifacts are documented.

**Not established:** An event-by-event ledger assigning the four extra native
segments to particular physical causes; correct hidden joint positions; clean
motion lost to video discontinuities; or generalization to other performers.
Possible local timing, joint-motion and viewpoint effects remain unresolved.

The human review covers all 46 source-boundary neighborhoods: 44 approximate
counterpart reports and two reviewed discontinuity cases without a recoverable
exact counterpart. These are not exact event-boundary labels or an accuracy score.

**Practical implication:** Keep current defaults. Do not force counts to match
or compare segment numbers as if they were the same movement. Any improved
segmentation or correspondence method needs separate evaluation.

## 5. Reproduction and handoff

- Original four CSVs and their provenance: [upstream handoff](../../../reports/s3_investigation/20261107/README.md), commit `8582f8a`.
- [Reproduction commands](s3_reproduction.md), [executed verification](s3_verification.md), and [declared source-cause protocol](s3_source_causes_protocol.md).
- Relevant suite: **195 tests passed**. These check computation and provenance,
  not physical causation or the truth of human movement labels.
- [Detailed Thai explanation](s3_source_causes_findings_2026-11-07.md).

All frozen results and production S3/matching/assessment settings are preserved.
No new model training or raw video/pose upload is required for these reported
calculations. Deeper tracking correction requires original joint coordinates;
lost motion cannot be recovered from aggregate CSVs alone.
