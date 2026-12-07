# S0–S5 segmentation and alignment: frozen comparison

Status: **checkpoints 1–6 complete; frozen experiment closed out**. All 19 native
cases were independently audited: **3,762 local maps**, plus **152 legacy-global
DTW comparators**, alongside historical replay and exact encoder reproduction.
All **1,361 tests passed**, with one skipped; a separate saved-output audit
passed **118,404 scalar checks**. See the
[running work log](segmentation_alignment_study_work.md) for checkpoint history
and the [frozen plan](segmentation_alignment_study_plan_2026-10-21.md) for scope.

**Main result:** segmentation helps frozen TCC nearest-neighbour matching on
these generated controls, but adds little to DTW. Count-matched windows perform
similarly to S3, and scaffold quality matters strongly. Real-video results show
map changes and continuity costs; they do not establish correspondence accuracy
or technique correctness. Keep S3 as the operational baseline while treating
these findings as evidence about the matching procedure, not movement labels.

## What this experiment asks

Does changing segmentation help the frame matcher, and does the answer depend
on how frames are matched? This is an alignment study, not a Tai Chi technique
score or a validation of named movement boundaries. We compare the original
S0–S5 definitions, retaining current S3 separately from its earlier arm-refined
candidate. No algorithm is selected or retuned using these outcomes.

| Policy | Meaning |
|---|---|
| S0 | One whole-sequence matching problem |
| S1 | Fixed 15-second windows |
| S2 | Low-motion/energy minima |
| S3 | Strong motion-energy changes |
| S4 | PELT changes in eight projected angles |
| S5 | Kernel changes in those same angles |

| Matcher | Representation and rule |
|---|---|
| B0 | Relative time within each scope |
| B1 | Explicit pose-feature nearest neighbour |
| B2 | Explicit pose-feature DTW |
| T0 | Frozen TCC embedding nearest neighbour |
| T1 | Frozen TCC embedding + the same DTW solver as B2 |

TCC is a learned representation. The NN or DTW stage produces the actual frame
correspondence. The three trained seeds are initialization repeats, not three
new people. Deterministic baselines run once per direction.

## What segmentation does here

We use **segment-based comparison with flexible boundaries**. For a reference
segment, a coarse global explicit-DTW map estimates a query region; a two-second
margin allows timing/boundary differences. Matching operates inside that region,
which can overlap neighboring query segments. We then report differences for
the reference interval. Segment 7 is not automatically matched to ordinal 7.

A measured P01 example: the seventh reference interval is **97.35–102.65 s**.
Its query search region is **103.2–110.8 s**, overlapping query intervals 8 and 9.
It offers 39 query grid points for 27 reference grid points. The matcher chooses
correspondences inside that region; the interval numbers are human numbering
(one above the zero-based ordinals in the CSV). This is a concrete instance of
flexible segment association, not evidence that the seventh movement is correct.

The intervention is reference partitioning, query search scopes and local path
endpoint resets together. In this implementation, clipping the overlapping
query-segment hull back to the search band cancels query-interior cuts when the
query partition is complete. Therefore these results do not establish a benefit
from independently improving both videos' boundaries.

S0 uses the whole native query domain with the same reference-anchored,
query-open local solver as the segmented policies. Legacy both-endpoint-anchored,
10%-band global DTW is a separate control. Its effect cannot be credited solely
to segmentation. The coarse global scaffold is required computation, not truth. Segmented T0/T1
also inherit that explicit-pose DTW scaffold, so they are not purely learned
alignment pipelines with no explicit-feature assistance.

## Data and controls

- Old pair: original fitting recordings, plus exact historical output replay.
- P01: two previously prepared RGB recordings; development and generated clocks.
- P02: reserved recordings, prepared only after development protocol validation.
  This is recording transfer, not verified independent-subject generalization.
- Six generated clock/observation families on each P01 source, both directions:
  identity, 1.2× slower, monotone nonuniform timing, added 3/4-second endpoint
  holds, coordinate noise, and 0.5-second central missing observations.
- Two additional coordinate-noise realizations per source; variability stays
  nested within source. All controls recompute native energy, angles, cuts,
  5 Hz features and whole-sequence frozen embeddings from pose coordinates.
- Count-matched equal windows for S3/S5, normalized-time scaffolds for S0/S3/S5,
  and separate legacy global-DTW comparators test competing explanations.

Holding a pose does not supply a unique time correspondence. The padding control
therefore excludes the original first/last five seconds and added holds from
primary timing truth, while retaining their structural diagnostics. Missing pose
observations do not erase a known clock from the timing denominator.

Original three-seed training and save/load inference both reproduced cached
old-pair embeddings exactly. Encoders remain frozen on P01/P02 and controls.
GroupNorm uses statistics of the current full input sequence during inference;
this is not a new fit, but prevents describing the complete encoder as having
only a strictly local 5.8-second context.

## Reading the numbers

For reference sample t, let g(t) be the estimated query time and h(t) the known
control clock. Timing MAE is `sum(abs(g(t)-h(t))) / available truth-valid samples`,
in **seconds**. A 0.2-second grid does not force MAE to multiples of 0.2: DTW can
average multiple query times, and averaging errors produces smaller increments.
For example, errors 0.0, 0.2 and 0.4 s give MAE `(0+0.2+0.4)/3 = 0.2 s`.

A success fraction at 0.5 s divides successful matches by **all truth-valid
samples**, including unavailable predictions as no success; conditional success
among available predictions is also exported. The numerical comparison allows
1e-12 s at threshold equality. These tolerances are diagnostic thresholds, not
expert-approved Tai Chi tolerances.

Paired S-versus-S0 timing changes use the same method/seed and intersection of
observed, truth-valid samples. Negative change means less clock error on that
same support. Availability and all-truth success remain alongside it so dropping
hard samples cannot create an unqualified improvement.

On real videos, `mean(abs(g_S(t)-g_S0(t)))` measures **map change**, not accuracy.
Backward joins are computed from the raw concatenated local paths. A stitched
map can average away a shared boundary conflict, so both raw and stitched steps
are retained. Round-trip consistency can be good for incorrect correspondences.

A query-coverage fraction measures visited bins or the union of observation-
supported forward intervals. It excludes backward or missing spans. The `query_observed_support_coverage` columns intersect those spans with
query observation support; the older `query_forward_union_*` columns only require
supported endpoints. Boundary/interior timing diagnostics use a fixed one-second
neighborhood around internal reference cuts. Conditional
match entropy/spread shrinks when candidates shrink; it is not calibrated
confidence. Explicit-feature and embedding distances have different scales.

Headline control tables first average learned seeds within direction, then
both directions within source/family, then the six families within each source,
and finally the two sources equally. Additional noise realizations stay separate.
These are descriptive summaries; frames, segments and seeds are not independent
samples. Reported averaged p95/max columns mean averages of per-cell p95/max,
not a pooled distribution quantile or an overall maximum.

## Completed development results

Mean known-clock timing error in **seconds**, balanced across the two sources,
six base families, both directions and learned seeds as described above:

| Policy | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| S0 | 0.6060 | 0.3839 | 0.0156 | 0.2706 | 0.0291 |
| S1 | 0.9740 | 0.0460 | 0.0162 | 0.0540 | 0.0296 |
| S2 | 0.9973 | 0.0305 | 0.0157 | 0.0658 | 0.0311 |
| S3 | 1.0123 | 0.0425 | 0.0157 | 0.0472 | 0.0297 |
| S4 | 0.9678 | 0.0278 | 0.0166 | 0.0338 | 0.0335 |
| S5 | 0.9655 | 0.0338 | 0.0166 | 0.0341 | 0.0328 |

All primary control cells produced maps at every truth-valid sample, and no
primary scope excluded its known clock. This is **prediction availability**;
not every mapped sample had usable pose observations.

The paired changes below compare each policy with S0 on **identical observed
support for that same method/seed**. Negative means less timing error:

| Policy | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| S0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| S1 | 0.3692 | -0.0095 | 0.0005 | -0.2019 | 0.0004 |
| S2 | 0.3923 | -0.0116 | 0.0001 | -0.1921 | 0.0018 |
| S3 | 0.4077 | -0.0114 | 0.0001 | -0.2091 | 0.0005 |
| S4 | 0.3635 | -0.0122 | 0.0008 | -0.2212 | 0.0040 |
| S5 | 0.3610 | -0.0122 | 0.0008 | -0.2210 | 0.0033 |

Three conclusions follow:

1. **TCC nearest neighbour benefits from restricting the search.** S3 reduces
   mean error from 0.2706 to 0.0472 s; the gain remains about 0.2091 s on shared
   observed support. S4/S5 restrict more finely and reduce this particular
   control error further, but that does not validate their movement boundaries.
2. **DTW gains little or nothing from these segment resets.** Explicit DTW is
   already about 0.0156 s at S0 and 0.0157 s at S3. TCC+DTW is about 0.0291 versus
   0.0297 s. The small increases are descriptive; no statistical significance or
   practical benefit is claimed from differences far below one 0.2 s grid step.
3. **Observation support changes the interpretation.** Feature-NN's apparent
   0.3839-to-0.0425 s gain falls to about 0.0114 s on shared observed support.
   For identity controls, its observed-sample error is exactly zero at both S0
   and S3; unsupported samples account for the nonzero all-prediction error.
   Restricting arbitrary penalty-based matches at missing observations is not
   equivalent to improving correspondence where pose evidence exists.

The controls preserve the same underlying pose trajectory, so DTW's low errors
are not evidence of equally accurate matching between different performers.
B0 also becomes worse with segmentation here: expanding scopes by two seconds
and remapping their relative progress introduces timing distortions and resets.
Segmentation is therefore not a universal improvement across matchers.

### Mechanism checks

- **Count-matched windows:** TCC-NN error is 0.0472 s with S3 and 0.0443 s with
  equal windows using the same segment count. S5 gives 0.0341 s versus 0.0345 s
  for its count-matched windows. These controls do not establish an advantage
  of motion-based boundary placement over similar search granularity.
- **Weaker scaffold:** replacing the global-DTW scaffold with normalized time
  raises S3 errors from 0.0157 to 0.0303 s for B2, 0.0472 to 0.0952 s for T0,
  and 0.0297 to 0.0459 s for T1. S5 is more sensitive: 0.0166 to 0.0780 s,
  0.0341 to 0.1146 s, and 0.0328 to 0.1267 s respectively.
- Normalized-time scopes exclude a mean 1.34% of truth-valid times for S3 and
  4.02% for S5 across base control directions; the worst S5 direction excludes
  14.27%. Primary global-DTW scopes exclude none. Tighter search is only useful
  when the correct moment remains inside it.
- All 18 development cases have **exactly identical S0 map rows** under both
  scaffolds, as required: the whole-sequence baseline ignores scaffold choice.

These are descriptive effects on two source recordings. They support a useful
paper result about the interaction between partitioning, candidate restriction
and matching rules, rather than a claim that a segmentation policy is universally
best or corresponds to correct Tai Chi movements.

## Real recordings and reserved validation

S3's mean map change relative to S0, in **seconds**; learned seeds and directions
are averaged within each pair. Larger change is not automatically improvement.

| Pair | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| Old fitting pair | 2.0090 | 6.9208 | 0.0384 | 0.1246 | 0.0119 |
| P01 development | 2.8938 | 6.1051 | 0.0326 | 7.9873 | 0.0781 |
| P02 reserved | 4.7833 | 6.2772 | 0.0865 | 9.5030 | 0.1188 |

The reserved pair preserves the broad structural pattern: nearest-neighbour maps
change much more than DTW maps when scopes are introduced. It cannot establish
that the changed matches are correct. S3 has 26/25 intervals on P02; S5 has
85/82. Independent local DTW solutions can conflict at joins: P02 S3 has 0/1
backward joins for B2 and 0–2 per direction/seed for T1. Smooth-looking averaged
maps do not remove those raw conflicts.

P02 was screened only after development verification. The five within-video
samples show compatible framing/full-body visibility, but do not establish a
complete shared form or performer independence. Both recordings were retained
uncropped. All 4,801/4,625 source frames were tracked; only the two outer endpoints
are unusable on each 5 Hz grid (99.83% usable). Input hashes, timestamp equality
and conditioning lineage passed before method scores were computed. No training,
parameter selection or protocol change used P02 results. S0 is exactly invariant
under scaffold replacement on P02 as on all development cases.

### Additional controls and cost

Legacy anchored/banded global DTW gives mean control errors of 0.0153 s (explicit)
and 0.0293 s (TCC), versus 0.0156/0.0291 s for the query-open S0 cells. These are
separate solver policies; their small differences cannot be labelled a pure
segmentation benefit.

Across the three declared coordinate-noise realizations per source, S3's
noise-only errors remain small: B2 ranges about 0.00028–0.00115 s, T0 about
0.00006–0.00073 s, and T1 is zero in these noise-only cases. These narrow
perturbations do not simulate RGB noise, occlusion, viewpoint changes or different
technique. The complete per-source/seed tables remain available.

The three original-model fits took 62.7 seconds total. The measured development
process took 799.4 seconds (13.3 minutes), and the reserved matrix 59.0 seconds,
including pose-table reads, computation and full trace export. Reserved pose
extraction separately took 139.9/133.7 seconds per clip; conditioning is an
additional preparation cost. Sampled process-lifetime peak working sets were
about 802.5 MiB for development and 618.6 MiB for reserved evaluation. Those peaks
are lower bounds if a final spike occurred after the last sample. These are
shared-device CPU measurements, not hardware-normalized benchmarks.

Per-case runtime tables split feature construction, encoding, segmentation,
scaffold and local matching/export. Reference preparation is reused across
controls, so do not sum those repeated preparation entries as fresh work. Local
matching timings group the methods within each policy, not isolated per-matcher
speed benchmarks. Segmentation still requires the coarse global alignment.

## Tables and figures

- [Table A: segmentation counts/durations](../reports/segmentation_alignment/20261021_native_v2/consolidated/table_A_segments.csv)
- [Table B: 6×5 control timing matrix](../reports/segmentation_alignment/20261021_native_v2/consolidated/table_B_timing_matrix.csv),
  [per-source/family detail](../reports/segmentation_alignment/20261021_native_v2/consolidated/table_B_source_family.csv)
- [Table C: each real pair](../reports/segmentation_alignment/20261021_native_v2/consolidated/table_C_real_pairs.csv)
- [Mechanism ablations](../reports/segmentation_alignment/20261021_native_v2/consolidated/mechanism_ablations.csv),
  [noise realizations](../reports/segmentation_alignment/20261021_native_v2/consolidated/noise_realizations.csv),
  [all 3,762 cells](../reports/segmentation_alignment/20261021_native_v2/consolidated/all_cells.csv)
- [Runtime](../reports/segmentation_alignment/20261021_native_v2/consolidated/runtime.csv),
  [configuration](../reports/segmentation_alignment/20261021_native_v2/frozen_configuration.json),
  [report manifest](../reports/segmentation_alignment/20261021_native_v2/consolidated/manifest.json)

![Known-clock timing errors](../reports/segmentation_alignment/20261021_native_v2/consolidated/timing_mae.png)

Read the raw timing matrix together with the observed-support comparison below:
feature-NN's large raw reduction includes unsupported samples.

![Paired timing change on identical observed support](../reports/segmentation_alignment/20261021_native_v2/consolidated/paired_timing_delta.png)

![Real P01 map changes, not accuracy](../reports/segmentation_alignment/20261021_native_v2/consolidated/P01_map_change.png)

![Full mappings and shared display window; x marks locate raw backward joins](../reports/segmentation_alignment/20261021_native_v2/consolidated/P01_mapping_curves.png)

![Scope size and conditional ambiguity](../reports/segmentation_alignment/20261021_native_v2/consolidated/scope_ambiguity.png)

## Evidence boundaries and follow-up

Known-clock controls validate recovery of constructed frame provenance, not
semantic equivalence of repeated Tai Chi poses. Real-video technique correctness
and exact correspondence remain unlabelled. The fixed nine-frame smoother spans
different durations at 20 versus roughly 30 fps; we did not retune it by dataset.

The earlier W1 fixture was replayed exactly: parsed metric/boundary rows and
compressed traces agree. Its feature-level noise is distinct from this study's
coordinate noise. All 17 earlier W2 preservation rows also reproduce, retaining
their narrow explicit-DTW/16-D synthetic-fixture label. Learned full-pose
assessment preservation remains a follow-up; no TCC preservation number is
invented from an incompatible input schema.

Do not turn a smaller pose residual into a better technique score. Next steps
should use independent correspondence evidence and pose-consistent displacement
controls before stronger technique-quality claims.


## Reproduction and local artifacts

The compact evidence lives under
`reports/segmentation_alignment/20261021_native_v2/`. Each case has full-grid
verification, per-cell numbers, common-support contrasts, scopes/ambiguity,
join statistics and runtime. Source/input/model/artifact hashes identify what
produced the results. Exact executed native-driver source bytes are archived
in `executed_sources.zip`; Git preserves the report packet's hashed bytes.

Large maps/raw local paths remain under ignored
`outputs/segmentation_alignment/native_20261021_v2/`; reusable encoders are in
`outputs/segmentation_alignment/models_20261021/`. Reserved pose tables are in
`outputs/segmentation_alignment/P02/`. A clone does not include recordings,
conditioned poses or model weights. Existing professor-share intake and W1 pose
preparation instructions describe the required local data.

From the repository root, using the existing Windows environment:

```text
.venv/Scripts/python.exe -m scripts.train_segmentation_alignment_models
.venv/Scripts/python.exe -m scripts.run_segmentation_alignment_study --stage development
.venv/Scripts/python.exe -m scripts.supplement_segmentation_alignment_study --stage development
.venv/Scripts/python.exe -m scripts.check_study_coverage --stage development
```

Training is one-time and refuses to replace saved weights. Completed-case resume
checks exact source/model/input/artifact identities; changed code needs a new
output generation. Preserve the old generation rather than rewriting its marks.
After the saved visual screen, prepare each P02 recording with the existing
`w1_mp4_extract` command, then run:

```text
.venv/Scripts/python.exe -m scripts.screen_reserved_study_inputs
.venv/Scripts/python.exe -m scripts.run_segmentation_alignment_study --stage reserved
.venv/Scripts/python.exe -m scripts.supplement_segmentation_alignment_study --stage reserved
.venv/Scripts/python.exe -m scripts.check_study_coverage --stage reserved
.venv/Scripts/python.exe -m scripts.report_segmentation_alignment_study
```

The report command refuses to overwrite its consolidated folder. The running
work log records the interrupted preliminary run and reporting corrections;
only the audited v2 generation supplies final results. Optional process monitors
record lifetime wall/CPU time and sampled peak working set. Runtime includes
shared-machine effects and is not a hardware-normalized benchmark.
