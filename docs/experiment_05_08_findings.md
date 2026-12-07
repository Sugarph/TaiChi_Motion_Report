# Experiments 5–8 — findings

**Purpose of this file:** presentation-prep data points, in the same form as
[Experiment 1's findings](experiment_01_representation_findings.md) and
[Experiments 2–3's](experiment_02_03_findings.md). Numbers first, drawn from the
published generations. No visual design work has been done, and no slide has
been designed.

**Status.** All four experiments executed and published.

| Experiment | Status | One-line result |
|---|---|---|
| 5 — Reference scope and boundaries | **Done** | Whole-sequence remains the alignment baseline; two deterministic motion-derived methods produce stable, comparably-sized boundary sets; human key-event review is **pending and empty**. |
| 6 — Transparent alignment baselines | **Done** | Constrained DTW is the only transparent method producing a usable correspondence; feature-NN has the lowest cost and the worst structure. |
| 7 — Pose-based TCC feasibility | **Done** | No collapse; TCC-DTW matches pose-DTW globally while producing a far more regular path, and TCC embeddings greatly improve nearest-neighbour matching. Semantic validation still pending. |
| 8 — Aligned deviation | **Done** | Upper body varies ~2.4× more than lower body between the two accepted references; the largest residual is a right-wrist interval at 111–114 s, robust under both alignments. |

**Two limits apply to every number below.** No human correspondence anchors
exist, so **semantic correspondence accuracy is unvalidated throughout**. And
both recordings are accepted reference demonstrations: every residual is
**observed reference-to-reference variation**, never an error, and no quantity
here is aggregated into a quality score.

---

## Provenance

| Item | Value |
|---|---|
| E5 run ID | `20260909T192008.882287Z-reference-scope` |
| E5 generation token | `c6d09f240ef883f6811bf4a4da3e692b9e5d85eef2f1d783832aca7e08744511` |
| E5 producing commit | `2d5e032` |
| E6 run ID | `20260909T192613.778896Z-alignment-baseline` |
| E6 generation token | `56d1f3dfd6693b151588e8f52c6844462d5fcdd6d4b30f54c1ce59cec8c694dc` |
| E6 producing commit | `cc28931` |
| E7 run ID | `20260909T193240.475808Z-tcc-feasibility` |
| E7 generation token | `30d50c72cd70e50857708aed4651a545ac48902c885cfcd91dbd1a8b70cffffa` |
| E7 producing commit | `253a239` |
| E8 run ID | `20260909T204450.341349Z-aligned-deviation` |
| E8 generation token | `b9ac78cb92ae64511281b3d9bcf85521d223c3e11da3b6281ce20c62e57cc2b8` |
| E8 producing commit | `41066ad` |
| Input to E5 | E2 `20260909T175432.410359Z-motion-features` + E3 `20260909T180024.206301Z-self-similarity` |
| Input to E6, E7, E8 | conditioning `20260812T081953.293023Z-pose-conditioning`, variant `normalized_image_w9` |
| Alignments consumed by E8 | E6 `B2_constrained_dtw`; E7 `T1_tcc_dtw` seed 2 |
| Representation decision | `f850d57cfd4b85116c4b717d28df0a3d998a585b2b3bdcc020e8acfa7cac51bb` |

Every generation's token is the SHA-256 of its semantic block alone, so the
same analysis over the same inputs reproduces the same token elsewhere. E5 and
E8 verify their upstream generations' tokens and artifact hashes before reading
them.

**Runtime.** E5 2.1 s, E6 9.6 s, E8 5.8 s. E7 76.0 s total on **CPU**
(`torch 2.14.0+cpu`, 6 threads, no CUDA available); per seed 23.9 / 20.6 /
22.5 s. Nothing here needed a GPU.

**Recordings.** `20240321_184704` (A, 4,410 frames, 147.230 s) and
`20240321_185711` (B, 4,363 frames, 146.165 s). In E6–E8, A is the reference
and B the query unless stated; E6 additionally runs both directions.

**Units.** `normalized_image_w9` is pelvis-centred and torso-scaled, so
trajectory residuals are in `pelvis_scale` units. Projected joint angles are in
degrees and are **projected 2-D angles, not anatomical joint angles**.

---

## Experiment 5 — reference scope and non-learned boundaries

**Research question.** How should the continuous recordings be scoped or
divided into useful temporal units for cross-recording comparison? This is not
"does the recording repeat" — Experiment 3 answered that and accepted no
repetition.

### Method and frozen configuration

Six policies, every parameter a module constant fixed before any boundary set
was inspected:

| Method | Parameters |
|---|---|
| `A_whole_sequence` | none — mandatory baseline |
| `B_fixed_duration` | window 15.0 s, trailing-sliver merge below 0.5× |
| `C1_energy_minima` | smoothing 1.0 s, threshold 0.6× recording median, refractory 4.0 s |
| `C2_energy_change` | smoothing 1.0 s, rate quantile 0.90, refractory 4.0 s |
| `D_self_similarity` | Experiment 3 candidate endpoints |
| `E_reviewed_events` | contract `config/reviewed_key_events.csv` |

Smoothing runs over a real-time window, not a frame count, so the width stays
honest across each recording's one dropout.

### Primary numbers

| Method | Intervals A | Intervals B | Median duration A | Median duration B | Median interval energy A | B |
|---|---:|---:|---:|---:|---:|---:|
| A whole sequence | 1 | 1 | 147.230 s | 146.165 s | 0.978 | 0.853 |
| B fixed 15 s | 10 | 10 | 15.006 s | 15.007 s | 0.997 | 0.866 |
| C1 energy minima | **13** | **14** | 8.603 s | 7.670 s | 0.728 | 0.637 |
| C2 energy change | **22** | **22** | 5.252 s | 6.269 s | 1.012 | 0.842 |
| D self-similarity | 21 | 21 | 1.401 s | 1.801 s | 0.312 | 0.711 |
| E reviewed events | **0 — pending** | **0 — pending** | — | — | — | — |

### Parameter sensitivity

| Method | Parameter | Value | Intervals A | Intervals B |
|---|---|---:|---:|---:|
| B | window seconds | 10 / **15** / 20 | 15 / **10** / 7 | 15 / **10** / 7 |
| C1 | minimum factor | 0.5 / **0.6** / 0.7 | 9 / **13** / 17 | 11 / **14** / 18 |
| C1 | refractory seconds | 3 / **4** / 5 | 15 / **13** / 13 | 15 / **14** / 11 |
| C2 | refractory seconds | 3 / **4** / 5 | 24 / **22** / 18 | 28 / **22** / 19 |

### Interpretation

The two deterministic motion-derived methods produce **near-identical counts
across two independent performances** — C2 gives exactly 22 intervals in both,
C1 gives 13 and 14. That is a consistency observation about the recordings, and
it is worth stating carefully: it says the two performances have a similar
amount of detectable temporal structure. **It is not correspondence.** Nothing
matches interval *N* of A to interval *N* of B, and every published interval row
carries `correspondence_claim = no_correspondence_claim`.

C1's intervals sit at a **lower median energy** (0.728 / 0.637) than the
recording as a whole (0.978 / 0.853), which is the intended behaviour: it cuts
at quiet postural moments.

### Strongest negative finding

**Experiment 3's candidates make poor tiling boundaries.** Method D produces
21 intervals with a median duration of 1.4–1.8 s and a minimum of 0.20 s,
because the candidate endpoints cluster. Its median interval energy in A is
0.312, against a recording median of 0.978 — the E3 endpoints concentrate on
quiet intervals, exactly the confound Experiment 3 itself reported. They are
useful as structure proposals and unsuitable as a segmentation.

### What it establishes / does not establish

Establishes: a deterministic, parameterised, reproducible set of candidate
comparison scopes, with measured sensitivity; a working contract for human key
events; the whole-sequence baseline every later experiment still supports.

Does **not** establish: that any boundary corresponds to a Tai Chi movement
boundary; that any two intervals across recordings correspond; any phase label.
Human semantic boundary review is **pending, and no event was synthesised**.

---

## Experiment 6 — transparent cross-recording alignment baselines

**Research question.** How well can conventional transparent methods establish
temporal correspondence between the two complete reference demonstrations?

### Method and frozen configuration

One feature representation across all three methods — `alignment_feature_v1`,
**24 dimensions**: 8 projected joint angles scaled by 1/180, plus x/y for
landmarks 13, 14, 15, 16, 25, 26, 27, 28 scaled by 1/2. Fixed a-priori scaling
constants, **no data-dependent normalization**, so no per-recording statistic
can absorb a real difference. Alignment grid 10 Hz, snapped to real frames.

Distance is masked Euclidean rescaled to full dimensionality, so a cell
comparing few supported dimensions is not artificially close. Unsupported cells
take a declared penalty above the observed range.

DTW policy, frozen before scoring: Sakoe-Chiba **symmetric P=1** steps
{(1,1), (1,2), (2,1)} bounding local slope to [1/2, 2]; Sakoe-Chiba band of
**10 %** in normalized time; **both endpoints anchored**.

### Primary numbers (A → B; the reverse direction agrees)

| Metric | B0 equal-% | B1 feature-NN | **B2 DTW** |
|---|---:|---:|---:|
| Mean cost along path | 0.993 | **0.280** | 0.368 |
| Median cost | 0.951 | **0.239** | 0.301 |
| Monotonic | yes | **no** | yes |
| Non-monotonic step fraction | 0.0 % | **15.4 %** | 0.0 % |
| Query coverage | 99.6 % | **50.0 %** | **100.0 %** |
| Max query fan-in | 4 | **15** | 2 |
| Mean departure from uniform time | 0.026 s | 7.409 s | 1.926 s |
| Max departure from uniform time | 0.344 s | **146.165 s** | 4.149 s |
| Local slope range | [0.60, 1.33] | **[−154.5, 113.7]** | [0.499, 2.001] |
| Path length | 1,472 | 1,472 | 1,603 |

### Round-trip consistency (align A→B, then B→A, and return)

| Method | Mean return error | Median | Max |
|---|---:|---:|---:|
| B0 equal-% | 0.0019 s | 0.000 s | 0.301 s |
| B1 feature-NN | **5.553 s** | 0.100 s | **147.230 s** |
| **B2 DTW** | **0.0099 s** | 0.000 s | **0.051 s** |

### Method agreement (mean / max absolute difference in mapped query time)

| Pair | Mean | Max |
|---|---:|---:|
| B0 vs B2 | 1.926 s | 4.103 s |
| B0 vs B1 | 7.409 s | 146.165 s |
| B1 vs B2 | 6.120 s | 146.165 s |

### Interpretation

**The lowest cost belongs to the least usable method.** B1's mean cost is 24 %
below B2's, and it achieves that by matching 50 % of the query, reversing
direction on 15 % of its steps, mapping some reference frames to the opposite
end of the query, and failing its round trip by a mean of 5.6 s. This is the
clearest demonstration in the project so far that **alignment cost is not an
alignment quality measure** — and by extension, not a performance measure.

B2 costs 31 % more than B1 and is the only transparent method that produces a
correspondence: monotonic, 100 % query coverage, bounded expansion, and a round
trip that returns within **0.051 s worst-case**. Its total cost is identical to
nine decimal places in both directions (608.047072605), which is the expected
symmetry and a useful implementation check.

B2 departs from equal-percentage time by a mean of 1.93 s and at most 4.15 s.
So the two performances run at close to the same overall tempo, with a few
seconds of accumulated local drift.

### Strongest negative / inconclusive finding

**No semantic anchor accuracy can be reported.** Every structural diagnostic
above is satisfied by B2, and none of them establishes that B2 matches the
*same movement* in both recordings. Matched-time examples at nine frozen
reference fractions are published for review, all marked
`pending_human_correspondence_review`.

### What it establishes / does not establish

Establishes: constrained DTW gives a structurally sound, near-invertible,
reproducible correspondence between the two performances; unconstrained
feature matching does not; cost ranking and structural quality are opposed here.

Does **not** establish: that the correspondence is semantically correct; that
either performance is better; any interval labelling.

---

## Experiment 7 — pose-based TCC feasibility

**Research question.** Does cycle-consistent representation learning add useful
temporal correspondence beyond the transparent baselines?

**Regime: transductive two-sequence feasibility. No generalization is claimed.**
Both recordings are seen during fitting; adjacent frames are not independent
demonstrations.

### Model and frozen configuration

Frame projection (48 → 64; the 24 features **plus 24 explicit availability mask
channels**) → 3 dilated Conv1d blocks (kernel 5, dilations 1/2/4, GroupNorm,
ReLU) → linear to **32 dimensions**. Receptive field 29 frames at 5 Hz =
**5.8 s of context**.

The encoder is **never given** recording identity, absolute timestamp, or
progress fraction. Any of those would let it satisfy cycle-consistency by
reading a clock instead of the pose, and still report a low loss.

Loss: cycle-back regression (Dwibedi et al.) — soft nearest neighbour into the
other sequence, cycle back, penalise squared normalised temporal return error
divided by the returned distribution's variance, plus 0.001·log(variance).
Temperature 0.1, variance floor 1e-6, Adam 3e-4, weight decay 1e-5, gradient
clip 5.0, 1,500 steps, 200 frames sampled per sequence per step, **seeds 0/1/2**.
Both directions trained each step.

T1 reuses B2's **exact** DTW policy, so the only difference between them is the
representation. B0/B1/B2 were **recomputed on the encoder's own 5 Hz grid** for
this comparison — comparing a 5 Hz learned path against E6's 10 Hz classical
path would confound representation with sampling rate.

### Training

| Seed | Final loss | Final cycle error (normalised position) | Seconds |
|---|---:|---:|---:|
| 0 | −0.006481 | 0.002623 | 23.9 |
| 1 | −0.002995 | 0.003443 | 20.6 |
| 2 | −0.006965 | **0.002078** | 22.5 |

Cycle error fell from ≈0.20 to ≈0.002 of normalised sequence position — about
0.3 s on a 146 s performance. Forward match entropy fell from 3.7–6.0 nats to
0.47–0.61, so matches sharpened rather than diffusing.

### Collapse diagnostics — no collapse

| Metric | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| Normalised spread | 0.490 / 0.486 | 0.457 / 0.461 | 0.445 / 0.433 |
| Participation ratio (of 32) | 4.19 / 4.12 | 8.02 / 7.67 | 4.63 / 4.72 |
| Top singular fraction | 0.352 / 0.357 | 0.237 / 0.249 | 0.331 / 0.326 |
| Mean pairwise distance | 2.153 / 2.146 | 1.696 / 1.694 | 2.170 / 2.130 |

(Values are recording A / recording B.) The embedding occupies 4–8 effective
dimensions of 32 and retains ~45 % normalised spread. **Note that participation
ratio alone cannot detect collapse** — a collapsed encoder plus isotropic noise
scores full rank — which is why normalised spread is reported beside it.

### Method comparison, all on the 5 Hz grid

| Metric | B0 | B1 | **B2** | T0 (seed 2) | **T1 (seed 2)** |
|---|---:|---:|---:|---:|---:|
| Monotonic | yes | no | yes | no | yes |
| Non-monotonic step fraction | 0 % | 20.1 % | 0 % | **0.8 %** | 0 % |
| Query coverage | 99.9 % | 59.0 % | 100 % | 90.1 % | **100 %** |
| Max query fan-in | 2 | 8 | 2 | 9 | 2 |
| Mean departure from uniform | 0.048 s | 8.363 s | 1.922 s | 2.009 s | **1.869 s** |
| Max departure from uniform | 0.291 s | 146.165 s | 4.149 s | 6.985 s | **3.959 s** |
| **Local slope IQR** | 0.00072 | 1.401 | **0.2997** | 0.0902 | **0.00157** |
| Local slope range | [0.67, 1.33] | [−173, 114] | [0.399, 1.901] | [−4.40, 6.60] | [0.400, 1.801] |
| Path length | 738 | 738 | 797 | 738 | 771 |

Mean cost is **not** comparable across the B and T rows — B costs are in
feature units, T costs in embedding units.

### Seed sensitivity (mean / max absolute difference in mapped query time)

| Method | Seeds 0–1 | 0–2 | 1–2 |
|---|---:|---:|---:|
| T0 TCC-NN | 0.248 / 5.603 s | 0.188 / 5.403 s | 0.170 / 5.802 s |
| **T1 TCC-DTW** | **0.076 / 0.401 s** | **0.082 / 0.601 s** | **0.078 / 0.601 s** |

### Cross-method agreement (seed 2)

| Pair | Mean | Max |
|---|---:|---:|
| **B2 vs T1** | **0.135 s** | **0.801 s** |
| B2 vs T0 | 0.374 s | 5.803 s |
| B0 vs T1 | 1.866 s | 4.002 s |
| B1 vs T1 | 7.158 s | 146.165 s |

### Interpretation

Two positives and one open question.

**TCC embeddings substantially improve unconstrained matching.** T0 against B1,
same algorithm, different representation: non-monotonic steps fall from 20.1 %
to 0.8 %, query coverage rises from 59 % to 90 %, and worst-case departure from
uniform time falls from 146 s to 7.0 s. The representation is carrying real
temporal information that raw pose distance does not.

**TCC-DTW and pose-DTW agree closely and TCC-DTW is markedly more regular.**
B2 vs T1 agree to a mean of 0.135 s (max 0.801 s) on where each reference
moment maps. Yet T1's local slope IQR is **0.00157 against B2's 0.2997 — a
190× reduction** — while its mean departure from uniform time (1.869 s) is
essentially B2's (1.922 s). T1 therefore captures the same accumulated drift as
pose-DTW but distributes it as a smooth global warp rather than a locally
jittery one. T1 is also far more seed-stable than T0 (0.08 s vs 0.19 s mean).

### Strongest negative / inconclusive finding

**Whether T1's regularity is a gain or a limitation cannot be decided from this
data.** Its slope IQR (0.00157) is only about twice B0 equal-percentage time's
(0.00072), so the path is very nearly locally linear everywhere. Two readings
fit equally well: the encoder is suppressing spurious local jitter that pose
distance invents, or its 5.8 s receptive field simply cannot express rapid local
pace change. Deciding between them requires human correspondence anchors, which
do not exist. **This is the single most important caveat in Experiment 7.**

Also negative: T1 does not beat B2 on any structural diagnostic they do not
already tie on — both are monotonic with 100 % coverage and fan-in 2. **The
claim "TCC improves alignment" is not supported.** What is supported is "TCC
produces a different, smoother alignment that agrees with pose-DTW to within
0.14 s on average."

### What it establishes / does not establish

Establishes: a pose-based TCC adaptation trains stably on this data on CPU in
under 25 s per seed without collapsing; its embeddings materially improve
nearest-neighbour temporal matching; TCC-DTW is a valid, seed-stable alignment.

Does **not** establish: generalization of any kind — two sequences, both seen
in fitting; that TCC alignment is semantically more correct than pose-DTW; that
its smoother path is preferable. **A TCC embedding distance is not, and is
nowhere used as, an action-quality score.**

---

## Experiment 8 — aligned reference-to-reference deviation

**Research question.** Once corresponding motion is established, what measurable
differences remain between the accepted reference demonstrations?

### Method

Reference A, query B, on A's 10 Hz reference grid, under **both** published
alignments (E6 B2, and E7 T1 seed 2 interpolated onto the same reference time
base). Explicit measurements only — the TCC embedding distance is deliberately
not used as a deviation measure.

Query signals are linearly interpolated at the mapped time, except that a
mapped time landing in a sampling gap wider than 3× the median interval is
reported **unsupported** rather than interpolated across. Root evidence is read
from `smoothed_image_w9` (unnormalised image space) because the selected
representation is pelvis-centred and would answer a root-translation question
with zero by construction.

Support: **99.80 %** of points under B2 (1,469 of 1,472), **99.73 %** under T1.

### Primary numbers

| Scope | B2 mean abs | T1 mean abs | B2 median | T1 median |
|---|---:|---:|---:|---:|
| All projected angles | 9.258° | 10.958° | 4.864° | 5.372° |
| **Upper body angles** | **13.071°** | 15.813° | 6.742° | 7.521° |
| **Lower body angles** | **5.446°** | 6.103° | 3.632° | 3.953° |
| Upper body trajectory | 0.201 | 0.234 | 0.137 | 0.160 |
| Lower body trajectory | 0.144 | 0.165 | 0.109 | 0.121 |

Per joint (mean absolute residual, degrees, B2 / T1):

| Joint | B2 | T1 |
|---|---:|---:|
| **left elbow** | **20.530** | 25.349 |
| **right elbow** | **16.496** | 20.587 |
| right shoulder | 7.949 | 8.757 |
| left shoulder | 7.307 | 8.558 |
| right knee | 5.951 | 6.332 |
| left knee | 5.403 | 6.275 |
| left hip | 5.387 | 6.219 |
| right hip | 5.044 | 5.583 |

Per landmark (mean trajectory residual, `pelvis_scale` units, B2 / T1):

| Landmark | B2 | T1 |
|---|---:|---:|
| **left wrist** | **0.258** | 0.308 |
| **right wrist** | **0.235** | 0.274 |
| left ankle | 0.175 | 0.204 |
| right ankle | 0.169 | 0.188 |
| right elbow | 0.156 | 0.172 |
| left elbow | 0.155 | 0.181 |
| right knee | 0.119 | 0.134 |
| left knee | 0.112 | 0.133 |

### Top supported deviation intervals (3 s, ≥80 % support)

| Rank | Reference interval | Leading landmark | B2 mean | B2 max | T1 mean |
|---|---|---|---:|---:|---:|
| **1** | **111.014–113.915 s** | **right wrist** | **0.761** | **3.118** | **0.816** |
| 2 | 103.511–106.412 s | right wrist | 0.361 | 1.535 | 0.479 |
| 3 | 106.513–109.413 s | right wrist | 0.335 | 1.260 | 0.354 |
| 4 | 58.492–61.392 s (B2) | left wrist | 0.287 | 1.972 | — |
| 5 | 79.501–82.402 s | left wrist | 0.262 | 0.779 | 0.286 |

Ranks 1, 2 and 3 are **identical under both alignments**.

### Alignment sensitivity (B2 vs T1)

| Metric | Value |
|---|---:|
| Mean mapped-time difference | 0.138 s |
| Max mapped-time difference | 0.750 s |
| Angle mean absolute residual, B2 → T1 | 9.258° → 10.958° |
| **Angle relative sensitivity** | **15.5 %** |
| Trajectory mean residual, B2 → T1 | 0.172 → 0.199 |
| **Trajectory relative sensitivity** | **13.5 %** |

### Root / trunk (image space — see caveat)

Reference pelvis speed mean 0.0528 image units/s, query 0.0461 — the reference
translates about 15 % more. **Absolute image position is not compared**, because
these are two separate sessions and camera placement confounds it.

### Interpretation

**The clearest finding is the body-part asymmetry.** Between two accepted
reference performances the upper body varies about **2.4× more than the lower
body** in projected angle (13.07° vs 5.45°) and about **1.4× more** in
trajectory. The rank order is identical under both alignments and both
recordings: elbows ≫ shoulders > knees ≈ hips, and wrists > ankles > elbows >
knees. Stance geometry is the consistent part of these demonstrations; the arms
are where two accepted performances legitimately differ.

**One local interval stands out and is robust.** 111.0–113.9 s, led by the
right wrist, at more than double the next-ranked interval under both alignments,
with a peak residual of 3.12 `pelvis_scale` units. It is the first thing worth
putting in front of a human reviewer.

**B2 gives systematically lower residuals than T1, and that is partly
circular.** B2's path is chosen to minimise distance in the very feature space
whose residual is then measured, so its 13–15 % advantage is not evidence that
B2 is the better alignment. T1's residuals are the more independent estimate of
the two.

### Strongest negative / inconclusive finding

**Residual per-limb lag is not resolvable on this data.** Median residual lags
across 20 windows are 0.0–0.75 s, but the standard deviation is **1.4–1.7 s in
every single limb** — the spread dwarfs the estimate. The sign even flips
between alignments for two limbs (right wrist +0.250 s under B2, −0.150 s under
T1; right elbow 0.000 s → +0.600 s). **No coordination conclusion should be
drawn from these numbers.** The measurement is published as an implemented,
tested capability that this data cannot yet support.

Secondary: the 13.5–15.5 % alignment sensitivity means differences of that
magnitude cannot be attributed to movement rather than alignment. The elbow and
wrist findings survive comfortably; anything at that scale does not.

### What it establishes / does not establish

Establishes: under two independently derived alignments, a stable and
consistently ordered pattern of reference-to-reference variation, concentrated
in the upper body and led by the wrists and elbows; one robust local interval;
a quantified sensitivity of those findings to the alignment choice.

Does **not** establish: that any difference is an error, a fault, or worse
technique — both recordings are accepted references; that projected 2-D angles
are anatomical joint angles; any residual limb-lag or coordination finding; any
quality score. **No score is computed. That is Experiment 9.**

---

## Slide-ready headlines

Only statements the published tables support.

1. **"The lowest-cost alignment was the least usable one."** Feature nearest
   neighbour scored 24 % below constrained DTW on cost while matching 50 % of
   the query, reversing direction on 15 % of steps, and failing its round trip
   by a mean of 5.6 s.
2. **"Constrained DTW returns to within 0.051 s after a full round trip; feature
   nearest neighbour misses by up to 147 s."**
3. **"Constrained DTW is the only transparent method with 100 % query coverage,
   full monotonicity, and bounded expansion."**
4. **"The two performances run at near-identical tempo, drifting at most 4.1 s
   from equal-percentage time."**
5. **"TCC embeddings cut non-monotonic matching from 20.1 % to 0.8 % and raised
   query coverage from 59 % to 90 %, using the same nearest-neighbour algorithm."**
6. **"TCC-DTW and pose-DTW agree to within 0.135 s on average, but TCC-DTW's
   local path is 190× more regular."**
7. **"TCC did not improve on pose-DTW's structural diagnostics — both are
   monotonic with full coverage — so no alignment improvement is claimed."**
8. **"Whether TCC's smoother path removes jitter or hides real pace variation
   cannot be decided without human anchors."**
9. **"The encoder did not collapse: 4–8 effective embedding dimensions of 32,
   across three seeds."**
10. **"TCC-DTW varies by 0.08 s between seeds; TCC nearest neighbour by 0.19 s."**
11. **"Between two accepted references, upper-body angles vary 2.4× more than
    lower-body angles (13.07° vs 5.45°)."**
12. **"The largest reference-to-reference residuals occur in wrist trajectory
    and elbow angle, not in knee or hip angle."**
13. **"The single largest local difference — right wrist, 111–114 s — is ranked
    first under both alignments independently."**
14. **"Changing the alignment method moves the measured residual by 13–15 %, so
    differences smaller than that cannot be attributed to movement."**
15. **"Residual per-limb lag is unresolvable here: the window-to-window spread
    (1.4–1.7 s) exceeds every median estimate."**
16. **"Two deterministic boundary methods produced 22 and 22 intervals in two
    independent performances — similar structure, but not correspondence."**
17. **"Semantic correspondence accuracy remains unvalidated across Experiments
    6, 7 and 8; no human anchor exists."**

---

## Plot / graph inventory

All under `reports/<experiment>/generations/<run id>/plots/`, PNG at 160 dpi.

| # | Exp | File | Shows | Slide use | Caveat |
|---|---|---|---|---|---|
| 1 | 5 | `01_timeline_boundaries.png` | Motion energy for A and B with all six methods' boundaries in separate lanes | The scope question in one image; shows the pending human lane as empty | Lanes are stacked above the signal; the E lane is deliberately blank |
| 2 | 5 | `02_boundary_method_comparison.png` | Interval counts per method per recording; pooled duration box plots | Shows C2 landing on 22/22 across both recordings | Equal counts are **not** correspondence |
| 3 | 5 | `03_parameter_sensitivity.png` | Interval count vs each swept parameter, frozen primary dashed | Pre-empts "did you tune this?" | Sweeps are diagnostics; the primary never moved |
| 4 | 5 | `04_experiment_three_overlay.png` | E3 candidate intervals shaded over motion energy | Why E3 endpoints are poor boundaries | Candidates, not accepted repetitions |
| 5 | **6** | **`01_cost_matrix_and_paths.png`** | Full 10 Hz cost matrix, both directions, with B0/B1/B2 overlaid | **Strongest single image in E6** — B1's scatter against B2's clean diagonal is self-explanatory | Colour is feature distance, not quality |
| 6 | 6 | `02_mapped_time.png` | Mapped query time vs reference time, all three methods | Makes the monotonicity failure legible | B1's verticals are the failure, not noise |
| 7 | **6** | **`03_departure_from_uniform.png`** | Each method's deviation from equal-percentage time | **The tempo-drift result** — B2's ±4 s envelope | Positive means query ahead of uniform |
| 8 | 6 | `04_local_path_expansion.png` | Local slope over a 1 s window, and its distribution | Shows the slope bound doing its job | Slope is query s per reference s |
| 9 | 7 | `01_training_curves.png` | Loss, cycle error, match entropy per seed | Shows stable convergence, three seeds | Low loss alone is not success |
| 10 | **7** | **`02_method_comparison.png`** | B0/B1/B2/T0/T1 mapped time and departure, one grid | **The central E7 comparison** | Costs are not comparable across B and T |
| 11 | 7 | `03_seed_sensitivity.png` | T0 and T1 mapped time across all three seeds | Shows T1's stability against T0's | Equal-percentage dashed for reference |
| 12 | **7** | **`04_embedding_diagnostics.png`** | Embedding PCA coloured by time; participation ratio per seed | **The "it did not collapse" evidence** | Participation ratio alone cannot prove that — quote spread too |
| 13 | **8** | **`02_residual_by_body_part.png`** | Mean residual per joint and per landmark, both alignments | **The headline E8 image** — upper vs lower asymmetry | Projected angles, not anatomical |
| 14 | 8 | `01_aligned_residual_timeline.png` | Per-landmark trajectory residual over reference time | Where the differences are | Residuals are variation, not error |
| 15 | **8** | **`04_top_deviation_intervals.png`** | Mean residual with the top intervals shaded and labelled | **Points a reviewer at 111–114 s** | Intervals are for review, not verdicts |
| 16 | 8 | `03_alignment_sensitivity.png` | B2-minus-T1 mapped time; mean residual under each | The honesty slide: how much is the alignment? | Needed whenever quoting an E8 number |

Highest-value eight for a professor slide deck: **5, 7, 10, 12, 13, 15, 16, 2**.

---

## Remaining human-review items

1. **E5 semantic boundary review.** `config/reviewed_key_events.csv` does not
   exist; method E is `pending_human_review` with zero events. Nothing was
   synthesised. The contract columns are published in `review_status.csv`.
2. **E6/E7 correspondence anchors.** Nine matched-time examples per method per
   direction are published at frozen reference fractions, all
   `pending_human_correspondence_review`. Until a human confirms some of them,
   no method can be said to be semantically right, and the open question in E7
   (smoothing vs suppression) cannot be settled.
3. **E8 interpretation.** Whether the 111–114 s right-wrist interval and the
   upper-body asymmetry reflect legitimate style variation, a real execution
   difference, or 2-D projection needs a domain judgement this pipeline cannot
   make.
