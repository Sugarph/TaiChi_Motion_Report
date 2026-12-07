# Methods and calculation supplement

This describes the completed implementation, not a proposed ideal pipeline.
Canonical settings: [frozen configuration](../../../reports/segmentation_alignment/20261021_native_v2/frozen_configuration.json).
See [reproducibility.md](reproducibility.md) for evidence identities and local data requirements.

## Data roles and experimental units

| Role | Recording IDs | Use |
|---|---|---|
| Old fitting pair | 20240321_184704 / 20240321_185711 | Original three-seed model fitting; within-fit comparison |
| P01 development | 20231124_1334 / 20231124_1355 | Real-map diagnostics and two sources for generated controls |
| P02 reserved | 20231124_1340 / 20231124_1346 | Prepared after development validation; frozen recording transfer |

RGB pose data only were used. The professor-supplied recordings do not provide
verified participant identities, semantic boundaries, frame correspondence or
quality scores. P02 was screened at five positions per video for framing and
visibility; this does not establish complete form equivalence. Its native pose
tables contain 4,801/4,625 frames; the 5 Hz grids contain 1,201/1,157 points, of
which 1,199/1,155 are usable. Full domains were retained without trimming.

There are 19 native pair cases: three real pairs, 12 base generated cases
(two sources × six families), and four additional noise cases. Each has 198
local maps: 108 primary (six policies × two directions × nine matcher/seed
configurations), 36 equal-count-window maps, and 54 scaffold-ablation maps.
The nine configurations comprise B0/B1/B2 once each and T0/T1 at three seeds
each. Total: 3,762 local maps, plus eight separate legacy-global comparators per
case (152 total). These are computational cells, not independent data samples.

## Pose representation

The established `normalized_image_w9` conditioning uses pelvis-centred,
torso-scaled image coordinates and a nine-frame smoother. At the 5 Hz sampling
grid, eight projected angles divided by 180 degrees and sixteen coordinate
values divided by 2 form 24 explicit features. Feature validity is retained.
The TCC encoder receives the values and their masks (48 inputs). Sampling uses
native frames nearest to requested grid times and includes the endpoint.
The nine-frame smoother is fixed in frames, so it spans different durations
at 20 Hz and approximately 30 Hz acquisition.

For explicit features x and y with D=24 dimensions and shared-valid set J,
the pairwise distance is

`d(x,y) = sqrt((D / |J|) × sum_{j in J} (x_j − y_j)^2)`.

An empty J produces unsupported distance, subsequently handled by the declared
solver penalty. A finite predicted time does not imply observed support.
Raw explicit-feature and embedding costs do not share a comparable scale.

## Segmentation policies

| ID | Frozen definition |
|---|---|
| S0 | Whole native sequence |
| S1 | 15-second windows; final sliver under half a window merged |
| S2 | Energy minima; 1-second smoothing, threshold 0.6 × median, 4-second refractory interval |
| S3 | Energy changes; 1-second smoothing, 90th-percentile absolute change, 4-second refractory interval |
| S4 | PELT with L2 mean-change cost over eight projected angles; 10 Hz analysis, minimum 2 seconds, kappa=1 |
| S5 | RBF kernel segmentation over the same angles; 10 Hz analysis, minimum 2 seconds, median-distance bandwidth, penalty weight=2 |

S2/S3 are the original comparison definitions, not the separate arm-refinement
candidates. Energy is mean articulated-landmark speed on native conditioned
coordinates. Cuts are computed separately from each recording's signals, without
using truth clocks or transferring source cuts to transformed controls.

S4 uses `beta = kappa × d × log(n) × sigma²`, with variance estimated robustly
from successive differences. S5 selects change count m by minimizing normalized
kernel scatter plus `2 × m/(2n) × (log(n/m)+1)` for m>0; m=0 has zero penalty.
These are repository adaptations. PELT's foundational reference is
[Killick et al. (2012)](https://arxiv.org/abs/1101.1438); the implementation and
its exact handling of support and dense angle samples remain the executable
specification in `src/taichi_motion/segmentation/comparison.py` and `changepoint.py`.

## Query scopes and matchers

For each reference interval, a global explicit-DTW scaffold estimates query
times. Their minimum and maximum, with a two-second margin, define a search
band. Query intervals overlapping the band are gathered, their hull is formed,
and it is clipped back to the band. Under a complete query partition, interior
query cuts cancel in this construction. The intervention therefore combines
reference partitioning, candidate restriction and local resets; it does not
isolate improvements to both videos' boundaries.

| ID | Rule |
|---|---|
| B0 | Relative progress within the declared local scope |
| B1 | Explicit-feature nearest neighbour |
| B2 | Explicit-feature DTW |
| T0 | Frozen TCC-embedding nearest neighbour |
| T1 | Frozen TCC embeddings with the same DTW solver as B2 |

Local DTW uses symmetric P1 steps `(1,1), (1,2), (2,1)`, anchored reference
endpoints, open query endpoints within the scope and no additional band.
S0 uses this same solver over the complete query domain. The separately
reported legacy-global solver anchors both endpoints and uses a 10% band;
it must not replace S0 when estimating a segmentation effect. Raw local paths
and stitched maps are both retained because averaging shared boundary times
can conceal conflicting joins.

The three TCC models use seeds 0/1/2, 1,500 steps, 200 sampled frames per step,
learning rate 0.0003, weight decay 0.00001, hidden width 64, embedding width 32,
kernel size 5 and dilations 1/2/4. Temperature is 0.1, variance weight 0.001,
variance floor 0.000001 and gradient clip 5. The original old-pair embeddings
and save/load inference were reproduced exactly before transfer. Models remain
frozen and encode each complete recording once. GroupNorm uses full-sequence
statistics at inference; the 5.8-second convolutional receptive field does not
describe the entire model's effective context. This pose-input implementation
is adapted from the TCC idea, not an exact original-video-model reproduction.

## Controls and ablations

For source time t and duration D, the generated query clocks are:

| Family | Clock and perturbation |
|---|---|
| Identity | h(t)=t |
| Slower | h(t)=1.2t |
| Nonuniform | h(t)=t+3 sin(2 pi t/D); D>6 pi ensures monotonicity |
| Endpoint holds | h(t)=t+3; add 3 seconds leading and 4 seconds trailing held poses |
| Coordinate noise | h(t)=t; independent Gaussian noise with sigma=0.01 normalized coordinate units |
| Missing observations | h(t)=t; mask the central 0.5 seconds |

Reverse truth uses the inverse clock. The hold control excludes original
first/last five seconds and added holds from timing truth, because held poses
do not establish unique times. Structural metrics retain them. Missing
observations do not remove known times from the all-truth denominator.
Angles, energy, cuts, features and frozen embeddings are recomputed from the
transformed pose coordinates. Noise seeds are 20261016/17/18; only the first
enters the balanced six-family headline matrix.

US3/US5 are equal-duration partitions matched to each recording's S3/S5 count.
The alternative scaffold uses normalized time, evaluated for S0/S3/S5.
No model, parameter or policy is selected using P02 results.

## Metrics, units and worked arithmetic

Let g_s(t) be a policy's estimated query time, h(t) the known clock, V the
truth-valid reference samples and A_s the samples with finite predictions.

`MAE_s = sum_{t in V intersect A_s} |g_s(t) − h(t)| / |V intersect A_s|` seconds.

`Availability_s = |V intersect A_s| / |V|`.

`Success_s(tau) = count(t in V intersect A_s: |g_s(t)−h(t)| <= tau) / |V|`.

Thresholds tau are 0.2/0.5/1.0 seconds with 1e-12-second roundoff allowance.
Conditional success divides by available truth samples instead; it is a separate
measure. Thresholds are numerical diagnostics, not expert technique tolerances.

For policy s versus S0, C is the intersection of truth-valid, finite and
observation-supported samples for the **same method and seed** under both maps:

`Delta_s = mean_{t in C}|g_s(t)−h(t)| − mean_{t in C}|g_0(t)−h(t)|` seconds.

Negative means less error on identical support. An illustrative two-point
example with S0 errors `[0.2,0.4]` and S3 errors `[0.1,0.2]` gives
`Delta = (0.1+0.2)/2 − (0.2+0.4)/2 = −0.15 s`. This is explanatory arithmetic,
not an additional experimental observation. Different policies/methods may have
different C; a formal cross-method interaction needs a new shared support set.

For real recordings, the map-change diagnostic replaces truth with S0:

`Change_s = mean_{t in A_s intersect A_0} |g_s(t)−g_0(t)|` seconds.

This measures disagreement, not accuracy. Backward joins use raw concatenated
local paths; stitched backsteps are separate. Round-trip error measures
consistency, not correctness. Supported query coverage divides the union of
forward mapped spans intersected with adjacent-supported query intervals by
total supported query duration. It does not bridge observation gaps. Conditional
candidate spread/entropy is not calibrated confidence.

## Aggregation and inference boundary

For each source/family/policy/matcher, average learned seeds within direction,
then directions. Average the six families within each source, then the two
sources equally. Deterministic methods run once per direction. Real pairs are
reported separately, averaging seeds then directions within pair. Extra noise
realizations remain separate. Per-cell errors weight available 5 Hz samples;
these are not segment-duration-weighted assessment scores.

The two generated-control source recordings are the relevant top-level units.
Do not report 3,762 as a statistical sample size. No p-values, frame bootstrap
intervals or formal interaction estimates were produced. Averages of per-cell
p95/max fields are not pooled percentiles or global maxima. The primary tables
retain full precision in CSV but display four decimals, without implying that
such small differences are practically resolved.
