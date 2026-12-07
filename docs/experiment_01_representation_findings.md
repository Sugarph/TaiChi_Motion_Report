# Experiment 1 — Motion Representation Sensitivity: findings

**Purpose of this file:** presentation-prep data points. Numbers only, drawn from
the published generation. No visual design work has been done yet; figures are a
separate, later step.

**Status:** executed and published. Representation review is **closed** —
a human selected `normalized_image_w9` on 2026-09-09. See section 8.

## Provenance

| Item | Value |
|---|---|
| Run ID | `20260909T034236.570788Z-motion-representation` |
| Generation token | `c7743d3115866678d95b150b762b766f10d2403d7e4095df20dfc6ed97872fd9` |
| Producing commit | `15e186e7032c70128c4053dae1b4f4a1ce137091` |
| Report root | `reports/motion_representation/generations/20260909T034236.570788Z-motion-representation/` |
| Input conditioning generation | `20260812T081953.293023Z-pose-conditioning` |
| Input conditioning token | `e6f5f4a6c4a33b67793fa20a1c6ba921a537117f4ab62bd8c05c3ceeb2719fd8` |
| Frozen design spec | `docs/superpowers/specs/2026-08-12-motion-representation-sensitivity-experiment-design.md` |
| Method / schema version | `representation_sensitivity_v1` / `motion_representation_sensitivity_v1` |
| Runtime | CPython 3.11.9, NumPy 2.4.6, PyArrow 22.0.0, Matplotlib 3.11.1, Windows |

Recordings, in frozen authority order:

| Recording | Label used below | Frames | Rows | Table SHA-256 (prefix) |
|---|---|---:|---:|---|
| `20240321_184704` | A | 4,410 | 1,309,770 | `cece4768…` |
| `20240321_185711` | B | 4,363 | 1,295,811 | `6f75965c…` |

Row dispositions across all seven tables: 183,090 available, 0 unavailable,
0 inconclusive.

Units: `image_normalized` means image-plane coordinates normalized to the frame;
`body_scale` means pelvis-centered and robust-torso-scale normalized. Motion
summaries use the unweighted `articulated_body` subset (landmarks 11–32) unless
stated otherwise.

## Authorization flags carried by the generation

`measurement_only: true` · `representation_review_required: true` ·
`dtw_authorized: false` · `tcc_authorized: false` ·
`temporal_alignment_authorized: false` ·
`form_or_quality_assessment_authorized: false`

## 1. Coverage and endpoint loss

Missing data was already negligible. Each recording had exactly one fully
unavailable frame (33 landmark observations). Interpolation recovered exactly
those and nothing else: **66 cells total across both recordings**, a coverage
gain of **0.023%**.

| Variant | A frames (all 33 available) | B frames | Unavailable obs / recording | Endpoint loss vs interpolated |
|---|---:|---:|---:|---:|
| `masked_image` | 4,409 | 4,362 | 33 | — |
| `interpolated_image` | 4,410 | 4,363 | 0 | 0 |
| `smoothed_image_w5` | 4,406 | 4,359 | 132 | 132 obs (4 frames) |
| `smoothed_image_w9` | 4,402 | 4,355 | 264 | 264 obs (8 frames) |
| `smoothed_image_w15` | 4,394 | 4,347 | 528 | 528 obs (16 frames) |

Endpoint loss is symmetric — the frames lost are at both ends of the recording
(e.g. w5 on A loses frames 0, 1, 4408, 4409).

**Headline:** smoothing removes 4–16× more observations than the original
missing data ever did.

## 2. Smoothing distortion

Positional displacement introduced by smoothing, articulated body,
image-normalized units. Monotone in window size, small at the median, heavy in
the tail.

| Window | Recording | median | rms | p95 | maximum |
|---|---|---:|---:|---:|---:|
| w5 | A | 0.00108 | 0.00549 | 0.00903 | 0.1217 |
| w9 | A | 0.00147 | 0.00770 | 0.01302 | 0.1803 |
| w15 | A | 0.00184 | 0.00936 | 0.01694 | 0.2237 |
| w5 | B | 0.00101 | 0.00482 | 0.00719 | 0.1796 |
| w9 | B | 0.00134 | 0.00602 | 0.01000 | 0.2257 |
| w15 | B | 0.00166 | 0.00743 | 0.01305 | 0.2364 |

## 3. Derivative stability — the central trade-off

Duration-weighted RMS acceleration, articulated body,
`image_normalized_per_s²`. Baseline is `interpolated_image` on matched support.

| Recording | baseline | w5 | w9 | w15 |
|---|---:|---:|---:|---:|
| A | 72.14 | 56.70 (−21%) | 13.72 (−81%) | 5.04 (−93%) |
| B | 13.81 | 5.12 (−63%) | 2.52 (−82%) | 1.43 (−90%) |

But smoothing also removes genuine movement. Median articulated-body speed,
`image_normalized_per_s`:

| Recording | baseline | w5 | w9 | w15 |
|---|---:|---:|---:|---:|
| A | 0.0969 | 0.0707 (−27%) | 0.0590 (−39%) | 0.0538 (−44%) |
| B | 0.0873 | 0.0623 (−29%) | 0.0514 (−41%) | 0.0469 (−46%) |

**Headline for a slide:** w15 buys a 90–93% cut in acceleration roughness at the
cost of ~45% of the median measured speed. There is no free noise reduction.

Acceleration tails compress the same way (recording A): baseline p95 29.55 /
p99 83.28 → w5 13.44 / 35.44 → w9 6.64 / 16.18 → w15 3.89 / 8.46.

### Cross-recording noise asymmetry

Recording A's raw acceleration roughness is **5.2× recording B's** (72.14 vs
13.81) from the same model, same pipeline, same operator. This is a measurement
property of the two recordings. It is **not** established as a movement or
performance difference, and it means per-recording noise levels cannot be
assumed comparable.

## 4. Normalization stability

Stronger than the design hypothesis required.

| Check | Result |
|---|---|
| Pelvis-centering error | **exactly 0.0** on all 35,036 checked rows |
| Torso-scale invariant error | max **6.4e-8** (tolerance 1e-5) |
| Tolerance exceedances | **0**, in all 8 recording × pair combinations |
| Non-finite scale values | 0 |
| Non-positive scale values | 0 |
| Near-degenerate scale values | 0 |
| Robust-low-scale values | 0 |

Robust torso scale is well conditioned:

| Recording | q01 | q25 | median | q75 | q99 | min | max | IQR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 0.0853 | 0.1011 | 0.1117 | 0.1417 | 0.1895 | 0.0401 | 0.2013 | 0.0406 |
| B | 0.0787 | 0.0988 | 0.1082 | 0.1256 | 0.1669 | 0.0309 | 0.1801 | 0.0268 |

Largest single-frame relative torso-scale change, and how smoothing suppresses it:

| Recording | unsmoothed | w5 | w9 | w15 |
|---|---|---|---|---|
| A | +46.1% (frame 3389) | +31.8% (3391) | +24.1% (3396) | +11.9% (3387) |
| B | +59.9% (frame 3464) | +37.0% (3466) | +20.9% (2630) | +19.5% (2630) |

## 5. Cross-recording comparability

Robust standardized median separation between A and B — lower means more
comparable. Whole-recording temporal occupancy, **unaligned**.

Unsmoothed pair, image space vs body scale:

| Feature | image_normalized | body_scale | effect |
|---|---:|---:|---|
| `left_wrist_to_left_shoulder` | 0.144 | **0.001** | large improvement |
| `right_wrist_to_right_shoulder` | 0.137 | **0.003** | large improvement |
| `left_wrist_to_pelvis` | 0.150 | 0.074 | improved |
| `ankle_to_ankle` | 0.126 | 0.088 | improved |
| `right_wrist_to_pelvis` | 0.122 | 0.094 | improved |
| `shoulder_width` | 0.057 | 0.061 | ~unchanged |
| `wrist_to_wrist` | 0.032 | **0.047** | **worse** |

The pattern is stable across all four smoothing pairs: limb-relative features
gain the most from normalization, `shoulder_width` is unaffected, and
`wrist_to_wrist` consistently degrades (w9: 0.016 → 0.039; w15: 0.016 → 0.045).

**Headline:** normalization is not uniformly beneficial. Feature choice and
normalization choice interact.

## 6. High-change windows (selection evidence only)

Deterministic selection, ±1.5 s half-window, 5 s minimum separation.

| Recording | Rank | Center frame | Center time | Score | Supplying variant | Clipping |
|---|---:|---:|---:|---:|---|---|
| A | 1 | 3392 | 113.115 s | 0.1083 | w15 | joint_common_support |
| A | 2 | 3684 | 122.853 s | 0.0467 | w9 | none |
| B | 1 | 3447 | 115.652 s | 0.0774 | w15 | joint_common_support |
| B | 2 | 3723 | 124.856 s | 0.0421 | w15 | none |

### Open observation, not a finding

Both recordings' rank-1 high-change window and their largest adjacent
torso-scale change fall in the same region of elapsed time:

| Recording | Rank-1 high-change center | Largest scale jump |
|---|---|---|
| A | frame 3392, 113.115 s | frame 3389, +46.1% |
| B | frame 3447, 115.652 s | frame 3464, +59.9% |

Two independent recordings peaking within ~3 s of the same elapsed time is a
**hypothesis generator**. It is not a repetition claim, a phase claim, or an
alignment claim, and the generation does not authorize any of those. It is the
obvious first place to look once segmentation is authorized.

## 7. Design hypotheses — all five held

| # | Hypothesis | Outcome |
|---|---|---|
| 1 | Interpolation recovers very limited coverage | Confirmed — 66 cells, +0.023% |
| 2 | Smoothing cuts derivative roughness while raising displacement and endpoint loss | Confirmed on every window |
| 3 | Pelvis/torso normalization is finite and numerically stable | Confirmed — 0 exceedances, max error 6.4e-8 |
| 4 | Normalization need not help every feature | Confirmed — `wrist_to_wrist` degrades |
| 5 | No single representation dominates every axis | Confirmed |

## 8. Representation decision — locked to `normalized_image_w9`

**Decided 2026-09-09 by human review. Recorded in
`reports/motion_representation/decision.json`, decision token
`f850d57cfd4b85116c4b717d28df0a3d998a585b2b3bdcc020e8acfa7cac51bb`.**

The generation itself carries `representation_review_required: true` and cannot
select anything; the selection below is reviewer judgment over the seven
published CSV tables, not an output of the run.

The shortlist the evidence supported, and how it was resolved:

| Representation | Case for it | Cost | Outcome |
|---|---|---|---|
| `interpolated_image` | Full coverage, zero endpoint loss, zero smoothing distortion; the honest baseline | Highest derivative noise; A is 5.2× noisier than B | Rejected — the raw noise gap between recordings is the thing that has to go |
| `normalized_image_w9` | 81–82% roughness cut on both recordings, near-zero cross-recording separation on limb-relative features, only 8 frames lost | Removes ~40% of median measured speed | **Selected** |
| `normalized_image_w15` | Aggressive noise floor (90–93% cut), most stable torso scale | Removes ~45% of median speed, 16 frames lost, `wrist_to_wrist` comparability degrades most | Rejected — buys a little noise for more signal and comparability loss |

Rationale: `w9` is the mildest window that brings both recordings' noise floors
into the same range despite A starting 5.2× noisier raw, while keeping
limb-relative cross-recording separation near zero and costing only 8 frames per
recording. `w15` does not buy enough additional noise reduction to justify
doubling the frame loss and worsening `wrist_to_wrist`. The accepted costs are
explicit: ~40% of median measured speed is removed, and `wrist_to_wrist`
comparability is degraded (0.016 → 0.039) rather than improved.

Every downstream stage must name `normalized_image_w9` explicitly as its input,
because every similarity number depends on it.

**What this decision does not authorize.** DTW, TCC, temporal alignment,
segmentation, and any form or quality assessment all remain unauthorized. The
comparability numbers remain unaligned whole-recording distributions and are
still not similarity scores.

## 9. Known limitations carried by the generation

- `measurement_only` — nothing here is a quality, correctness, or skill claim.
- `representation_review_required` — the generation carries this flag and
  selects nothing. The winner was chosen outside the run, by human review
  (section 8); the immutable generation still reads `true`.
- `whole_recording_temporal_occupancy_unaligned` — comparability numbers compare
  whole-recording distributions, not aligned windows. They are not a similarity
  score.
- Two recordings, one performer, one camera placement. No population, no
  held-out set, no generalization claim.
- Derivative and roughness analysis is image-space only, as the spec fixes.

## 10. Figure status

The nine PNGs in the published generation are **rendered from correct data but
have known presentation defects** — empty bottom panels, duplicated left/right
panels, a time-axis label on categorical panels, and unreadable tick density.
The renderer bugs were fixed in `representation_render.py` after publication;
the published PNGs still show the old rendering because the generation is
immutable. Regenerating corrected figures requires a fresh authorized run.

**None of the numbers in this file come from the figures.** All come from the
seven CSV tables and `experiment.json`, which passed the transaction verifier.
