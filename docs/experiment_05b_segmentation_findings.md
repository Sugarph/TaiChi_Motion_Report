# Experiment 5B — Segmentation Method Comparison

**Purpose of this file:** presentation-prep data points, in the same
numbers-first form as [Experiment 1's findings](experiment_01_representation_findings.md),
[Experiments 2–3's](experiment_02_03_findings.md), and
[Experiments 5–8's](experiment_05_08_findings.md). No visual design work has
been done and no slide has been designed.

**Status.** Executed and published. Six segmentation policies compared over the
two complete reference recordings; a 40-candidate human-review packet produced,
all `pending`.

**Position in the project.** Experiment 5 asked *what boundary policies exist*.
Experiment 5B asks the stronger question: *which of them produce stable,
interpretable candidate units, and which boundaries should a human look at
first?* It is not automatic Tai Chi phase recognition, and it assigns no
semantic label. Experiments 6–8 were not run, read, or used here — a subprocess
test asserts that importing this package pulls in no DTW, TCC, or deviation
module, so E5B is independent evidence about the correspondence work rather
than evidence that shares its assumptions.

**Two limits apply to every number below.** No human boundary review exists, so
**segmentation accuracy is unmeasured throughout** — what is reported is
*inter-method agreement*, which is a different thing. And equal segment counts
across the two recordings are a descriptive structural observation, **not**
evidence that segment *N* of one corresponds to segment *N* of the other.

---

## Provenance

| Item | Value |
|---|---|
| Run ID | `20260910T082644.995117Z-segmentation-comparison` |
| Generation token | `86c24382bd42926641df8c3e1c4ac288799bb823178b1c27e3c7e521103c153f` |
| Producing code commit | `bb57a3b` |
| Input — E2 motion features | `20260909T175432.410359Z-motion-features` (token `93070e86…`) |
| Input — E3 self-similarity | `20260909T180024.206301Z-self-similarity` (token `76ce214b…`) |
| Input — E5 reference scope | `20260909T192008.882287Z-reference-scope` (token `c6d09f24…`) |
| Representation | `normalized_image_w9` (E1 decision `f850d57c…`) |
| Recordings | `20240321_184704` (A, 147.230 s) · `20240321_185711` (B, 146.165 s) |
| Runtime | 17.2 s, CPU |
| Environment | Python 3.11.9, numpy 2.4.6, matplotlib 3.11.1, Windows 11 |

E5B verifies each upstream generation's token and artifact hashes before
reading it. No E1–E8 generation was modified. All angle and motion-energy
values come from E2's published tables; **no pose extraction or conditioning
was rerun**.

---

## Literature-derived method choices

Three papers reviewed, two implemented.

| Paper | Segmentation problem | Input | Labels/training? | Idea adapted | Why suitable / not |
|---|---|---|---|---|---|
| **Killick, Fearnhead & Eckley (2012)**, "Optimal detection of changepoints with a linear computational cost", *JASA* 107(500):1590–1598 | Exact multiple change-point detection under a penalised cost, in near-linear time | Any 1-D or multivariate series | **None** — unsupervised, deterministic | Change-in-mean (L2) cost over the 8 projected joint angles; one frozen penalty; pruning with K = 0 | **Implemented as S4.** Exact, reproducible, no labels. Its limit is that an L2 cost cannot represent a variance-only change (see negative results). |
| **Harchaoui & Cappé (2007)**, "Retrospective multiple change-point estimation with kernels", *IEEE SSP*; applied as **Kernel Temporal Segmentation** in **Potapov, Douze, Harchaoui & Schmid (2014)**, "Category-Specific Video Summarization", *ECCV 2014* | Change points where the *distribution* shifts, not only the mean | Any series, via a kernel | **None** — unsupervised, training-free | RBF Gram matrix at median-heuristic bandwidth; DP over within-segment kernel scatter; model order chosen by the KTS penalty | **Implemented as S5.** Sees distributional change that S4 structurally cannot, on identical input — so a difference between them is attributable to the algorithm. |
| **Zhou, De la Torre & Hodgins (2013)**, "Hierarchical Aligned Cluster Analysis for Temporal Clustering of Human Motion", *IEEE TPAMI* 35(3):582–596 | Temporal clustering of motion into recurring primitives | Skeleton motion | Unsupervised, but needs a cluster count and a DTW kernel | — | **Reviewed, not implemented.** HACA presumes the sequence is built from *recurring* primitives it can cluster. Experiment 3 accepted no repetition in these recordings, so its central assumption is not satisfied here. Revisit if repetition is ever accepted. |

Penalties for both implemented methods were **calibrated on synthetic signals
with known planted boundaries before either recording was segmented**. On an
8-dimensional signal with eleven planted mean steps, PELT recovers all eleven
for every κ ∈ [0.5, 8] and the kernel method for every weight ∈ [0.5, 10], so
both frozen values sit mid-plateau. The kernel weight is 2.0 rather than 1.0
because of a second synthetic case: on a pure variance change, weight 1.0
fragments the noisy half into twelve segments while every weight in [2, 20]
returns the single correct boundary.

---

## Method configuration

Analysis grid **10 Hz**, snapped to real sensor frames — no synthetic uniform
clock, and each recording's one genuine dropout stays visible. Minimum segment
**2.0 s** for every method.

| ID | Method | Signal it sees | Frozen parameters |
|---|---|---|---|
| **S0** | Whole sequence | none | — (mandatory baseline) |
| **S1** | Fixed-duration windows | elapsed time only | window 15.0 s, sliver merge < 0.5× |
| **S2** | Energy minima (E5 C1) | smoothed articulated-body motion energy (scalar) | smoothing 1.0 s, threshold 0.6× recording median, refractory 4.0 s |
| **S3** | Energy change (E5 C2) | rate of change of the same scalar | smoothing 1.0 s, rate quantile 0.90, refractory 4.0 s |
| **S4** | PELT | 8 projected joint angles ÷ 180 | κ = 1.0, β = κ·d·log(n)·σ̂², σ̂² from successive differences |
| **S5** | Kernel segmentation | **the same** 8 angles ÷ 180 | weight = 2.0, RBF at median-heuristic bandwidth |

**S1 does not vote for consensus.** An arbitrary 15 s grid lands near a real
boundary several times per recording by coincidence, and letting a clock vote
would manufacture agreement out of nothing. Only S2–S5 vote.

---

## Segment counts and duration

| Method | Segments A | Segments B | Median duration A | Median duration B | Min A | Min B | Segments at the 2 s floor (A / B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 whole sequence | 1 | 1 | 147.230 s | 146.165 s | — | — | 0 % / 0 % |
| S1 fixed 15 s | 10 | 10 | 15.006 s | 15.007 s | 12.21 s | 11.14 s | 0 % / 0 % |
| S2 energy minima | 13 | 14 | 8.603 s | 7.670 s | 1.50 s | 0.63 s | 15 % / 14 % |
| S3 energy change | 22 | 22 | 5.252 s | 6.269 s | 4.10 s | 4.14 s | 0 % / 0 % |
| **S4 PELT** | **63** | **61** | **2.101 s** | **2.168 s** | 2.00 s | 2.00 s | **52 % / 51 %** |
| **S5 kernel** | **51** | **50** | **2.501 s** | **2.501 s** | 2.00 s | 2.00 s | **33 % / 40 %** |

The two recordings show **strikingly similar structural complexity** under every
method: 22/22 for S3, 63/61 for S4, 51/50 for S5, 13/14 for S2. That is a
descriptive observation about two independent performances of the same intended
form. **It is not correspondence.**

---

## Parameter sensitivity

Median boundary displacement against the frozen primary was **0.000 s for every
sweep of every evidence-driven method**. Boundaries that survive a parameter
change land in exactly the same place; only how many survive changes.

| Method | Parameter | Sweep | Boundary count A | Boundary count B | Matched vs primary (A) |
|---|---|---|---|---|---|
| S1 | window seconds | 10 / **15** / 20 | 14 / **9** / 6 | 14 / **9** / 6 | 0.44 / **1.00** / 0.22 |
| S2 | minimum factor | 0.5 / **0.6** / 0.7 | 8 / **12** / 16 | 10 / **13** / 17 | 0.67 / **1.00** / 1.00 |
| S3 | refractory seconds | 3 / **4** / 5 | 23 / **21** / 17 | 27 / **21** / 18 | 0.86 / **1.00** / 0.71 |
| **S4** | penalty κ | 0.5 / **1.0** / 2.0 | **62 / 62 / 61** | **60 / 60 / 60** | 1.00 / **1.00** / 0.98 |
| S5 | penalty weight | 1.0 / **2.0** / 5.0 | 57 / **50** / 38 | 54 / **49** / 39 | 0.96 / **1.00** / 0.72 |

**S4's count is essentially independent of its penalty** — 62, 62, 61 across a
fourfold change. That is not stability; it is the diagnostic that the boundary
count is being set by the 2 s minimum-segment floor rather than by the
evidence. S5 responds to its penalty as a well-behaved method should
(57 → 50 → 38).

---

## Inter-method agreement

Directional: the value is the fraction of the **row** method's boundaries that
have some **column** method boundary within tolerance. Deliberately asymmetric —
collapsing it to one symmetric number would hide over-segmentation.

Recording A, ±0.50 s:

| row \ col | S1 | S2 | S3 | S4 | S5 |
|---|---:|---:|---:|---:|---:|
| S1 fixed | — | 0.11 | 0.00 | 0.22 | 0.22 |
| S2 minima | 0.08 | — | 0.00 | 0.25 | 0.08 |
| S3 change | 0.00 | 0.00 | — | 0.62 | 0.52 |
| S4 PELT | 0.03 | 0.05 | 0.21 | — | **0.76** |
| S5 kernel | 0.04 | 0.02 | 0.22 | **0.94** | — |

Recording B, ±0.50 s:

| row \ col | S1 | S2 | S3 | S4 | S5 |
|---|---:|---:|---:|---:|---:|
| S1 fixed | — | 0.11 | 0.22 | 0.44 | 0.33 |
| S2 minima | 0.08 | — | 0.08 | 0.08 | 0.08 |
| S3 change | 0.10 | 0.05 | — | 0.33 | 0.33 |
| S4 PELT | 0.07 | 0.02 | 0.12 | — | **0.82** |
| S5 kernel | 0.06 | 0.02 | 0.14 | **1.00** | — |

**The two change-point families essentially agree with each other.** Every one
of S5's 49 boundaries in recording B has an S4 boundary within 0.5 s (1.00);
in A it is 0.94. The reverse direction is 0.82/0.76 — the gap is precisely S4's
surplus boundaries. Two independent algorithm families, one seeing means and
one seeing distributions, locate the same events; PELT then adds extras.

**S2 is nearly orthogonal to everything else.** Its boundaries match the angle
change-point methods at 0.08–0.25, and only 0.02–0.05 of theirs match back.
Quiet-moment cuts and pose-configuration change points are marking **different
events**, not the same events at different resolutions.

---

## Coarse/fine segmentation hypothesis

The hypothesis was that S2 might supply coarse units and S3/S4/S5 finer
subdivisions.

**Partially supported, with an important correction.** The *scale* hierarchy is
real and consistent: 13–14 segments (S2) → 22 (S3) → 50–51 (S5) → 61–63 (S4),
with median durations 8.6 s → 5.3 s → 2.5 s → 2.1 s. But a hierarchy in the
strict sense would require the coarse boundaries to be a **subset** of the fine
ones, and they are not: only 0.25 (A) and 0.08 (B) of S2's boundaries have an
S4 boundary within 0.5 s.

So S2 is not a coarser view of the same structure — it is a **different
structure**. Both may be meaningful, and deciding that is a human-review
question, but they should not be presented as two zoom levels of one thing.

---

## Consensus review candidates

Grouping tolerance 1.0 s, single-linkage; voting methods S2–S5.

| | A | B |
|---|---:|---:|
| Consensus groups | 66 | 65 |
| Supported by ≥2 methods | 54 | 54 |
| Supported by **≥3** methods | **20** | **21** |
| Supported by **all 4** methods | **3** | **3** |
| Published review candidates | 20 | 20 |

Ranking uses supporting-method count then agreement spread — **never** the local
motion evidence, so a boundary is not promoted for looking dramatic.

Top candidates, recording A (all `pending`):

| Rank | Time | Support | Local energy | Median energy | Max angle shift |
|---|---:|---:|---:|---:|---:|
| 1 | 118.367 s | **4/4** | 0.948 | 0.790 | 115.6° |
| 2 | 47.187 s | **4/4** | 0.602 | 0.790 | 97.2° |
| 3 | 83.202 s | **4/4** | 0.755 | 0.790 | 33.5° |
| 4 | 32.513 s | 3/4 | 1.255 | 0.790 | 53.6° |
| 5 | 61.993 s | 3/4 | 0.961 | 0.790 | 123.3° |

Recording B:

| Rank | Time | Support | Max angle shift |
|---|---:|---:|---:|
| 1 | 139.595 s | **4/4** | 89.9° |
| 2 | 30.147 s | **4/4** | 79.4° |
| 3 | 99.294 s | **4/4** | 81.1° |

Each row carries a ±1.5 s context window, local and recording-median motion
energy, and the largest mean joint-angle shift across the boundary, so a
reviewer can tell a moving transition from a quiet-stance artefact without
leaving the table. Candidate 19 in A (6.202 s) sits at local energy 0.393
against a median of 0.790 — half the recording's typical motion. That is the
Experiment 3 quiet-stance confound, visible and flagged rather than hidden.

**Every review row is `pending`.** The vocabulary (`pending`,
`meaningful_boundary`, `not_meaningful`, `uncertain`) is published in the
configuration table, but no code path can write any status other than `pending`.

---

## 30-second visualization example

**Selection rule, frozen before any segmentation output was examined:** *the
first fully supported 30.0 s window of the first recording in authority order.*

Result: **`20240321_184704`, 0.199 – 30.199 s.**

Boundaries falling inside that window:

| Method | Boundaries in window |
|---|---:|
| S1 fixed 15 s | 2 |
| S2 energy minima | 5 |
| S3 energy change | 2 |
| S4 PELT | 12 |
| S5 kernel | 9 |

Note the consequence of an honest rule: this window contains the opening quiet
stance, where S2 fires five times and S3 only twice. That is informative rather
than flattering, and it was not selected for looking good.

---

## Strongest negative results

**1. PELT over-segments this data, and its own sensitivity sweep proves it.**
52 % (A) and 51 % (B) of PELT's segments sit within 0.2 s of the 2 s minimum
length. Its boundary count barely moves across a fourfold penalty change
(62 → 62 → 61). Both facts say the same thing: the count is set by the
constraint, not by the evidence. Continuous Tai Chi movement is not piecewise
constant, so a change-in-mean cost keeps finding "changes" everywhere. **PELT's
raw boundary set should not be presented as a segmentation of this
performance.**

**2. An L2 change-in-mean cost cannot represent a variance-only change — at
any penalty.** Swept across four orders of magnitude on a synthetic signal
whose two halves share a mean and differ only in spread, PELT never passes
through the correct single-boundary answer: it either fragments the noisy half
or reports nothing. The kernel method returns exactly one boundary. This is
the shape of a performance moving between quiet stance and active movement,
so it is a standing caveat on S4's real-data output.

**3. The coarse and fine methods are not measuring the same structure.**
Only 8–25 % of S2's boundaries have an S4 boundary within 0.5 s. The
coarse/fine hierarchy is a scale hierarchy, not a nesting.

**4. No segmentation accuracy exists.** Every agreement number above is
inter-method agreement. Two methods can agree and both be wrong; the review
packet is the only route to knowing.

**5. Nothing here distinguishes a real movement boundary from a measurement
artefact.** The quiet-stance confound Experiment 3 identified is still present,
now surfaced as an energy column rather than resolved.

---

## What this establishes

- A deterministic, parameterised, reproducible comparison of six segmentation
  policies over two complete reference performances, with frozen parameters
  calibrated on synthetic ground truth beforehand.
- That **two independent change-point families, one on means and one on
  distributions, locate substantially the same events** (0.94–1.00 directional
  agreement) — the strongest structural evidence in the experiment.
- That the two recordings have **very similar structural complexity** under
  every method.
- That **boundary positions are highly stable** to parameter change (0.000 s
  median displacement); only counts move.
- A concrete, deduplicated, evidence-annotated **40-candidate review packet**,
  entirely pending, with six four-of-four consensus boundaries.
- A quantified over-segmentation diagnosis for PELT on this data.

## What this does NOT establish

- That any boundary is a Tai Chi phase, action boundary, technique stage, or
  semantic segment. **No boundary has been named, and none can be until a human
  reviews the packet.**
- That any method's segmentation is *correct*. There is no ground truth.
- That segment *N* of recording A corresponds to segment *N* of recording B.
  Equal counts (22/22, 63/61, 51/50) are a descriptive structural resemblance
  and nothing more. Where boundary times are compared after normalising each
  recording to [0, 1], that is **normalized-progress structural comparison**,
  not semantic correspondence.
- Which method should be preferred. That decision needs the human review.
- Anything about Experiments 6–8. No alignment output was read or used.

---

## Short-recording diagnostic

Bounded metadata and lineage analysis only. **No pose or conditioning pipeline
was run on either short recording**, and no segmentation claim is made from
them.

### `20240321_192721` — truncated at the tail only

| Fact | Value |
|---|---|
| Catalog status / role | `incomplete` / `partial`, "truncated final chunk" |
| File size | 3.37 GB |
| Depth frames enumerated in this session | **943** |
| Last readable timestamp | **32.225 s** |
| Failure on continuing | `ReaderError: Got only 102400 of requested 814128 bytes` |
| Catalog-recorded failure | `message_stream_failed`, 818,224 of 2,764,846 bytes |

**The damage is confined to the end of the file.** All 943 depth frames up to
32.225 s enumerate and read without error; the reader then requests the next
chunk and finds 102,400 bytes where 814,128 were declared — a single incomplete
final chunk. This is consistent with a recording process that stopped without
flushing its last chunk.

Note the catalog's byte figures differ from this session's because they come
from a different read path at a different offset; both describe the same
condition, a truncated tail. Nothing suggests damage earlier in the stream.

### `first_30s` — structurally clean, and **not** a crop of any recording here

| Fact | Value |
|---|---|
| Catalog status / role | `complete` / `partial`, "Clean partial sequence" |
| Depth frames | **900** (exactly), span 29.980 s |
| Diagnostics | **none** |
| Full enumeration in this session | succeeded, no error |
| Current location | moved into the recordings folder; the catalog still records a different parent directory |
| File dates | created 2026-08-03 — the five originals are 2024-03-25 |
| Header field order | `index_pos` before `conn_count`/`chunk_count`; **reversed** relative to all five originals |

**Structurally usable: yes.** 900 frames, no diagnostics, clean full read.

**Lineage: it is not a timestamp-preserving crop of A, B, or `20240321_192721`.**
Comparing its 899 inter-frame intervals against the first 899 of each:

| Compared against | Identical intervals | Within 0.1 ms |
|---|---:|---:|
| `20240321_184704` | **0 / 899** | 219 |
| `20240321_185711` | **0 / 899** | 232 |
| `20240321_192721` | **1 / 899** | 241 |

Frame-to-frame jitter is a physical property of a capture. A crop — with or
without re-based timestamps — would reproduce the parent's intervals exactly.
Zero exact matches rules that out. The ~24–27 % falling within 0.1 ms is what
two independent 30 Hz captures with similar jitter would give.

So the evidence supports: **an independent 30 s capture (or an export of a
source not present in this catalog), re-serialised in 2026 by a tool other than
the RealSense SDK** — the reversed header field order shows a different writer,
and the exactly-900-frame length is more consistent with a deliberate export
than a natural capture stop. The parent recording, if one exists, **cannot be
identified from repository evidence.** I did not speculate further.

### Work required to bring either into the analysis chain

Both would need the **full existing pipeline**: pose-feasibility → burst-audit →
extraction-decision (**a human gate**) → extract-pose → condition-pose → E2
features. That is the expensive path, and it includes a human decision that
cannot be automated away.

### Scientific advantage over a 30 s window of an already-processed recording

**None, for the present question.**

- A 30 s window of A or B is already fully extracted, conditioned, reviewed,
  and inside the same hash-bound authority chain. E5B's example window is
  exactly that, and it cost nothing.
- `20240321_192721` is a **partial performance**, only 32 s of an interrupted
  recording, and already flagged incomplete. Its 943 readable frames are usable
  in principle but it is not a complete demonstration.
- `first_30s` is clean but is a 30 s fragment whose relationship to the studied
  performances cannot be established. Processing it would add an unanchored
  recording, not a comparable one.

**Recommendation: process neither now.** Revisit `first_30s` only if the project
later needs an additional independent reference performance and its provenance
can be confirmed with the professor. `20240321_192721`'s intact 32 s prefix
could be extracted if a robustness or partial-query case is ever wanted, but it
is not needed for segmentation.

---

## Slide-ready headlines

Only statements the published tables support.

1. **"Two independent change-point families agree on where the changes are: every kernel boundary in recording B has a PELT boundary within 0.5 s."**
2. **"PELT over-segments: half its segments sit at the 2-second minimum, and its boundary count barely moves across a fourfold penalty change."**
3. **"Boundary positions are stable to parameter change — median displacement 0.000 s — only how many survive changes."**
4. **"Both recordings show near-identical structural complexity: 22 and 22 segments under energy change, 63 and 61 under PELT, 51 and 50 under the kernel method."**
5. **"Similar segment counts across two performances are a structural resemblance, not a correspondence."**
6. **"Quiet-moment cuts and pose-change cuts mark different events: only 8–25 % of energy-minimum boundaries have a change-point boundary within half a second."**
7. **"The coarse-to-fine scale hierarchy is real (8.6 s → 5.3 s → 2.5 s → 2.1 s median segments) but it is not a nesting."**
8. **"Six boundaries — three per recording — are supported by all four independent methods."**
9. **"Forty review candidates are prepared and every one is pending; no boundary has been named."**
10. **"A change-in-mean cost cannot detect a variance-only change at any penalty; the kernel method detects it exactly."**
11. **"The 30-second example window was chosen by a rule frozen in advance, and it contains the opening quiet stance rather than the most flattering interval."**
12. **"Inter-method agreement is reported throughout; segmentation accuracy is not, because no human boundary review exists yet."**
13. **"`20240321_192721` is damaged only at its tail: 943 depth frames to 32.2 s read cleanly, then one incomplete final chunk."**
14. **"`first_30s` is structurally clean but shares zero of 899 inter-frame intervals with any recording in this study, so it is not a crop of them."**

---

## Plot / media inventory

All under
`reports/segmentation_comparison/generations/20260910T082644.995117Z-segmentation-comparison/plots/`,
PNG at 160 dpi.

| # | File | What it shows | Slide usefulness | Caveat |
|---|---|---|---|---|
| 1 | **`01_segmentation_overview.png`** | Motion energy for A and B with all six methods in separate boundary lanes | **The single best overview** — the whole comparison in one image; lane density shows over-segmentation immediately | Lanes are stacked above the signal, not at signal height |
| 2 | **`02_agreement_matrix.png`** | Directional agreement heatmaps, both recordings × three tolerances | **The core quantitative result**; the S4–S5 block and the isolated S2 row are both visible | Rows are *not* symmetric with columns — read the direction |
| 3 | **`03_segment_durations.png`** | Segment counts per method; pooled duration box plots on a log axis with the 2 s floor marked | **The over-segmentation evidence** — PELT's box sitting on the floor line | Log axis; the floor is a constraint, not a finding |
| 4 | `04_parameter_sensitivity.png` | Boundary count and median displacement vs each swept parameter, frozen primary dashed | Pre-empts "did you tune this?"; shows S4 flat and S5 responsive | Sweeps are diagnostics; the primary never moved |
| 5 | **`05_coarse_fine_hierarchy.png`** | S2 segments as shaded regions with S3/S4/S5 boundaries above | **The coarse/fine question directly** — shows the finer cuts do *not* nest inside the coarse ones | Shading is S2's segmentation, not a ground truth |
| 6 | **`06_review_candidates.png`** | Only the reduced review set, with rank and support labels and context windows | **The professor-facing ask** — "these forty, please" | Every candidate is pending; labels are rank·support |
| 7 | **`07_thirty_second_example.png`** | The frozen 0.199–30.199 s window: energy with all method lanes, plus the eight joint angles below | **Easiest single slide** — legible at 30 s where the full recording is not | Window chosen by a rule frozen in advance; includes the quiet opening |
| 8 | `08_normalized_progress.png` | Boundary positions and density in normalized progress, both recordings | Shows structural resemblance without asserting correspondence | Title says it explicitly: **not** semantic correspondence |

No video clips or contact sheets were generated. The only rendered frames in
the repository are the 2026-08-09 preview run, which does not cover the E5B
example window, and rendering new frames would mean decoding a 6.8 GB bag for a
presentation convenience. Deferred and recorded rather than done.

Best five for a professor slide deck: **1, 2, 3, 6, 7**.

---

## Human review still required

1. **The 40 review candidates** (20 per recording), all `pending`. The decision
   for each: `meaningful_boundary`, `not_meaningful`, or `uncertain`. The six
   four-of-four consensus boundaries — A at 118.367 / 47.187 / 83.202 s and B at
   139.595 / 30.147 / 99.294 s — are the place to start.
2. **Whether S2's orthogonal boundaries are meaningful.** Energy minima mark
   something different from pose-change points. Both may matter, or one may be
   an artefact of quiet moments; only a domain judgement can say.
3. **Whether ~50–60 candidate units or ~13–22 is the right granularity** for a
   Tai Chi form. This determines whether PELT's fragmentation is a defect to
   fix or a resolution to coarsen.
4. **Whether `first_30s` should be adopted** as an additional reference. Needs
   the professor's knowledge of its origin, which repository evidence cannot
   supply.

## Note on Experiments 6–8

Existing TCC and alignment work is **preliminary feasibility evidence**, and its
semantic interpretation is held back until segmentation and correspondence
review is stronger. Nothing in E5B was derived from it, and none of its
generations were read, rerun, or modified.
