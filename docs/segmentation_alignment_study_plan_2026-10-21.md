# S0–S5 segmentation × alignment study — research plan

Results: [consolidated findings](segmentation_alignment_findings_2026-10-21.md).

Date: 2026-10-21. Status: **checkpoints 1–6 complete; frozen study closed out**.
Checkpoint 2 is an opt-in evaluation layer with historical compatibility replays
and software fixtures. See the work log for current training and run status.
The weekly presentation work is paused. This document plans the professor's
requested comparison for the next discussion and eventual paper. It does not
change S3, the existing reports, or any alignment implementation.

Execution record: [running work log](segmentation_alignment_study_work.md).
Historical results: [audited matrix](../reports/segmentation_alignment/20261021_checkpoint1/matrix.md).

## Research question and scope

**How does each segmentation policy change each alignment method, and when do
those changes improve timing accuracy, continuity, or preservation of movement
differences?**

Separate three claims:

1. **Effect:** segmentation changes the allowed search and/or selected mapping.
2. **Utility:** it improves a declared property, such as timing recovery under
   a known clock, without hiding observation failures or breaking continuity.
3. **Real correspondence accuracy:** it selects the correct movement moment in
   another performance. This requires independent correspondence evidence;
   smoothness, cycle consistency and low residual alone cannot establish it.

This is a controlled comparison of segmentation-assisted matching with frozen
representations. Training a different TCC model for each segmentation would be a
separate study because it changes both the representation and matching scope.
No new segmentation algorithm or exhaustive movement annotation is required.

## Existing evidence: reuse first

[E7B findings](experiment_07b_segmentation_tcc_findings.md) already report six
segmentations × five alignment methods, both directions, seeds 0/1/2, on the
old March 2024 pair. E7B is not a missing experiment. The new contribution is a
complete, auditable comparison plus known-clock validation and recording transfer.

Canonical local E7B generation:
`reports/segmentation_conditioned_tcc/generations/20260920T103502.600325Z-segmentation-conditioned-tcc/`.

Read-only audit on 2026-10-21 confirmed:

- `condition_summary.csv` has all five method families, both directions and
  learned-method seeds 0/1/2, plus separate seed-mean rows.
- `stitched_mappings.csv` exports deterministic baselines and learned seed 0
  only. Seeds 1/2 need complete trace/path exports before downstream reanalysis.
- `outputs/tcc_checkpoints/tcc_embeddings_seed{0,1,2}.npz` exist. The writer in
  `tcc_experiment.py` saves embeddings, not encoder weights. These files cannot
  directly encode a new recording or a newly perturbed pose sequence.
- Existing TCC is a **transductive two-sequence model**: both old recordings
  participated in fitting. Old-pair results are not held-out generalization.
- [W1](w1_work.md) supplies controlled clocks and actual-path join diagnostics.
  [W2](w2_work.md) supplies displacement-preservation and common-support checks.
  Neither replaces the requested complete S0–S5 × method matrix.
- Two P01 recordings have pose/conditioning outputs. P02 is reserved; its raw
  RGB is available but preparation and compatibility checks remain necessary.

Historical claims must be restated cautiously in the new report. For example,
smaller entropy/effective candidate counts are affected by restricting and
renormalizing the candidate set; they are not independent accuracy measures.
Do not carry over wording that implies exact correspondence was already validated.

## Comparison matrix

Use the original published policy definitions, not the friend's modified S2 or
W1's arm-refined S3. Variants can be supplementary, separately named conditions.

| Policy | Definition | Role |
|---|---|---|
| S0 | Whole sequence, no internal cuts | No-segmentation baseline |
| S1 | Fixed 15-second windows | Simple duration-based control |
| S2 | Low-motion / energy-minimum boundaries | Quiet-state heuristic |
| S3 | Strong changes in body-motion activity | Current operational default |
| S4 | PELT change points on eight projected angles | Mean-change alternative |
| S5 | RBF-kernel segmentation on those same angles | Distribution-change alternative |

Freeze E5B parameters: S1 final sliver merge below half a window; S2 1 s
smoothing, 0.6× median threshold and 4 s refractory period; S3 1 s smoothing,
90th-percentile change threshold and 4 s refractory period; S4 kappa 1.0 with
its published penalty; S5 weight 2.0 and median-heuristic kernel bandwidth.
Preserve the original S4/S5 support/grid/minimum-length rules and export their
configuration. Short intervals remain explicit; never silently repair a policy
because it performs poorly.

| Method | Representation | How the query moment is selected |
|---|---|---|
| B0: normalized-time matching | Time only | Equal relative progress within the declared scope |
| B1: feature nearest neighbour | Existing explicit pose features | Closest feature candidate independently at each time |
| B2: pose DTW | Same explicit features as B1 | DTW path within the declared scope |
| T0: TCC nearest neighbour | Frozen learned TCC embeddings | Closest embedding candidate independently at each time |
| T1: TCC + DTW | Same embeddings as T0 | DTW path within the declared scope |

There are **30 displayed configurations** (6 policies × 5 methods), or 60
policy/method/direction entries per pair. With three seeds for T0/T1 only:
`6 × 2 × (3 deterministic methods + 2 learned methods × 3 seeds) = 108`
actual mappings per pair, per training regime and scaffold policy. Seed-mean
rows are summaries, not extra runs. Do not rerun deterministic baselines three
times and count them as replication.

“TCC” describes learned representations/training; T0 is the specific matcher.
TCC + DTW is T1. Report these names explicitly in the paper and presentation.

## Fairness rules and association audit

### Reusable explanation for the professor and presentation

We retain **segment-to-segment comparison** as the high-level description, with
flexible correspondence rather than an assumption of equal ordinal numbers:

> We use segments as the units of comparison. For each reference segment, the
> system estimates the corresponding region in the other performance. Because
> performers may move at different speeds and segmentation boundaries may not
> coincide, that region can include parts of neighboring query segments.
> Alignment then matches the moments within that region, and we summarize their
> differences for the reference segment.

Short spoken version: **segment-based comparison with flexible boundaries**.
Technical version: **segment-guided alignment with flexible query-region
association, followed by segment-level difference reporting**.

Segment numbers identify intervals within each recording; correspondence is
estimated from motion and timing. A reference interval remains the reporting
unit even when matched query moments cross query boundaries. The existing mean
and coverage are genuine segment-level measurement summaries. Interpreting them
as the correctness or quality of a named Tai Chi movement remains unvalidated.
Avoid saying matches necessarily remain mostly inside one query segment: that
is an allowed pattern, not an established property of every result.

This explanation is compatible with the implementation detail below, including
the distinction between associated query segments and the actual candidate band.

### What segmentation actually does to frame matching

Segmentation is a temporal partition and search-control mechanism, not a
correspondence label. S3 interval 7 in one recording is not automatically paired
with interval 7 in another, and an interval does not imply a named movement.
The matcher still chooses query moments for reference moments.

Current E7B procedure:

1. Compute pose features or full-sequence TCC embeddings. Segmentation does not
   retrain the encoder or reset its temporal context.
2. Obtain a coarse whole-sequence explicit-DTW mapping. It estimates where a
   reference interval occurs in the query; it is not independent ground truth.
3. For each reference segment, map its sampled times through that scaffold,
   take the minimum/maximum finite query times, and add the frozen 2 s margin.
4. Associate same-policy query intervals that overlap the resulting band. Their
   hull is clipped back to that band. Association can be one-to-many; segment
   counts do not need to agree. With a complete query partition, this clipping
   can make query-side boundary placement irrelevant to the final search band,
   as noted in the audit below.
5. Run each matcher on reference samples in that segment and query candidates
   in the declared band. Feature-NN/TCC-NN select nearest candidates separately;
   pose-DTW/TCC-DTW solve a local ordered path. B0 maps relative progress within
   the declared scope, without inspecting pose similarity.
6. Concatenate local paths in reference order, preserve the actual joins, and
   derive the exported query-time map used for downstream pose comparison.

Illustrative numbers, not a measured case: a reference segment at 40–46 s
maps through the coarse scaffold to query support 43–50 s. Expanding by 2 s
gives a 41–52 s search band. The local matcher compares the segment's reference
samples with candidates in that band; it does not require equal frame counts
or stretch each video into equally numbered segments.

S0 treats the full reference as one matching problem. S1–S5 change reference
partitions and consequently the local scopes, endpoint resets, and joins.
For nearest-neighbour matching, removing irrelevant candidates can leave every
selected match unchanged. For DTW, splitting a path into local problems can
alter its choices even when the same representation is used.

Potential benefit: remove distant look-alike poses and focus matching on a
plausible part of the query. Potential failure: a wrong scaffold or restrictive
scope excludes the correct moment; independent local paths conflict at joins;
or extra segments introduce endpoint effects without improving correspondence.
Lower ambiguity can occur simply because fewer candidates remain.

This design already requires a coarse global alignment, so segmentation is an
additional matching stage, not a demonstrated way to avoid global alignment
cost. Report total cost including the scaffold. Reference/query poses themselves
are unchanged by these scope choices, but selecting different query times
changes the downstream residuals. That is the causal chain this study tests:

`boundaries → local search scopes/path constraints → selected query times → measured differences`

- Reuse `normalized_image_w9`, explicit feature definitions and actual timestamps.
  Match all five methods on one 5 Hz grid for the main matrix. Retain native RGB
  times. The nine-frame smoother spans different durations at 20 versus 30 fps;
  disclose that acquisition difference rather than silently retuning it.
- Encode the full sequence once per seed. Do not reset temporal context at each
  segment: that would change the learned representation across S0–S5.
- For B2/T1 use identical DTW steps, tie-breaking, invalid-cell treatment and
  endpoint rules. The comparison then changes representation, not the solver.
- For the new controlled matrix, S0 must use the complete declared query domain
  under the same solver rules as segmented conditions. Freeze the E7B local
  policy (reference endpoints anchored, query endpoints open, no extra shrinking
  band). Separately retain legacy anchored/banded whole-sequence DTW as a
  **policy control**, not the S0 cell of that matrix.
- Segmentation introduces local endpoint resets as well as scope restriction.
  The primary claim is therefore about the complete segmentation-assisted
  matching procedure, not a pure causal effect of boundary placement alone.
- Reuse a single frozen explicit-DTW scaffold for the primary association rule:
  project reference interval support, expand by 2 s, and associate overlapping
  query intervals. Never pair equal ordinal segment numbers. Counts may differ.
- The scaffold is an input algorithm, not correspondence truth. All methods
  share it; charge its runtime to segmented methods. Audit how often the scope
  excludes the known true time in controls. Never build the main scopes using
  the known synthetic clock.
- **Important implementation audit:** `associate_scopes` takes the hull of
  overlapping query intervals and clips it back to the scaffold-expanded band.
  With a complete contiguous query partition this can cancel the effect of
  query-side cut placement. Verify that behavior with a targeted invariant test
  and state whether the actual intervention is reference partitioning plus
  scaffold scope. Do not claim both videos' boundaries independently help if
  the association formula does not use them that way.
- Preserve missing scopes, infeasible paths and unmatched portions as outcomes.
  Any existing full-query fallback when the scaffold is unavailable must be
  explicitly tagged and counted, never reported as successful local matching.
- Do not smooth, repair or average away join conflicts. Export raw local paths
  and joins as well as the summarized map used for residual calculations.

Required mechanism controls, reported separately from the six-policy headline:

1. **Duration/count control:** equal-duration partitions with the same reference
   segment count as S3 and S5, all five methods. S1's fixed 15 s alone does not
   match their granularity. Compare achieved query scope sizes too.
2. **Scaffold sensitivity:** repeat S0/S3/S5 across all five methods using a
   normalized-time scaffold. S0 should be invariant. This asks how much the
   result depends on the coarse DTW estimate.
3. **Endpoint control:** retain the legacy global DTW result separately so an
   open-endpoint benefit is not credited to segmentation.

If any unexpected ranking reversal motivates more ablations, label them
exploratory and keep the original frozen matrix intact.

## Data and training regimes

| Data | Use | What it can establish |
|---|---|---|
| Old pair: 20240321_184704 ↔ 20240321_185711 | Reproduce E7B; original fitting/development pair | Historical within-pair behavior; W3/W4 stage context |
| P01: 20231124_1334 ↔ 20231124_1355 | Development transfer and known-clock controls | Behavior on new recordings; not an untouched validation set |
| P02: 20231124_1340 ↔ 20231124_1346 | Reserved recording-level validation after protocol freeze | Limited recording transfer, after compatibility/support screening |
| P03/P04/P05 | Later framing, view and duration stress cases | Robustness diagnostics; not pooled with clean-pair assessment |

Do not turn ten videos into 45 supposedly independent pairs. The existing five
pairs are provisional file-disjoint groups, not verified independent subjects or
matched complete forms. Screen content and visibility without viewing method
scores; record exclusions and unmatched starts/ends before running comparisons.

**Recommended learned-model protocol:**

1. Reproduce old-pair cached-embedding results as the historical stratum.
2. Recreate the original training procedure on the old pair, seeds 0/1/2, once;
   save model weights, architecture, configuration and source hashes. Confirm
   save/load inference identity. Compare against cached embeddings/results; if
   numerical reproduction fails, disclose a new training realization rather
   than calling it the identical historical encoder.
3. Freeze these models across S0–S5 and use them for P01 and P02. No new-pair
   fitting, control fitting, seed selection or test-based checkpoint selection.
   Any fitted preprocessing statistics must also come from the training data;
   retain declared deterministic per-frame normalization separately.
4. Evaluate every controlled pose sequence by recomputing its features and
   passing it through the frozen encoder. Merely warping cached embeddings is
   a matcher unit test, not an end-to-end learned-alignment robustness result.
5. Pair-specific retraining, if later requested, is a separate transductive
   stratum. Never mix its numbers with frozen transfer in one average.

P02 remains reserved until export, masks, solver rules and reporting are stable
on old/P01 development data. Identity of performers is unverified, so do not
claim subject-independent generalization. One reserved pair still provides
limited evidence, not population-level validation.

## Evaluation tracks

### A. Complete real-recording matrix

For each eligible pair, run S0–S5 × all five methods, both directions, with the
seed rule above. Reproduce old-pair outputs first, then P01, then reserved P02.
Full recordings are primary; interval examples supplement rather than replace
the global result. Export every method/seed map and every raw local path.

Real-video primary outputs are map changes, continuity, observation support,
coverage and cost of computation. Without exact-time truth, do not rename these
“alignment accuracy.” Existing W3/W4 broad ranges provide contextual checks only.
Their overlapping ranges are not independent ground-truth samples.

### B. Known-correspondence timing controls

Reuse W1's six declared families on both P01 source clips:
identity; 1.2× time stretch; monotone nonuniform clock; opening/ending holds;
prescribed pose noise; and a central missing-observation interval. Audit the
nonuniform clock's monotonicity before use.

Recompute each segmentation on each transformed sequence with fixed settings.
Copying source cuts through the known clock would provide oracle boundaries.
The known clock is used only by evaluation. Test both directions where a valid
inverse correspondence exists. Holds require a set-valued accepted interval or
an explicit exclusion mask; padded/unmatched regions do not have a unique
inverse. Define truth-valid masks independently of method output.

With 2 source clips × 6 families × 2 directions there are up to 24 ordered
control cases and `24 × 6 × 9 = 1,296` maps before mechanism ablations. This is
many computations on two sources, not 24 independent examples. Missing/inverse
truth is reported explicitly rather than forced to make that count.

Reuse W1's exact noise realization for replication. Before a robustness claim,
freeze several additional noise realizations and report variability nested
within source recording. Pose-noise robustness is not RGB robustness.

### C. Assessment preservation, bounded secondary check

Reuse W2's known +0.3 wrist displacement, timing-only, combined, missing and
unavailable-map checks. Extend to compatible method/policy combinations only
with actual pose/angle features and frozen-encoder inputs of the correct schema;
the current simple 16-D synthetic trajectory fixture cannot be passed directly
to the 48-channel TCC encoder as if it were the same input representation.

Initially this is a secondary integrity check, not a blocker for producing the
main alignment matrix. If a full pose-consistent fixture is not available,
retain the existing explicit-DTW result with its narrow label and report the
learned-method preservation test as pending. Do not invent TCC numbers.

The separate proposed wrist-exclusion experiment remains a follow-up. Do not
change alignment features halfway through this factorial comparison.

## Metrics: definitions and limits

Let g_S,m(t) be the selected query time for policy S and method m. Let h(t) be
known correspondence in a control. Evaluate on the common 5 Hz reference grid.

| Question | Statistic and calculation | Interpretation |
|---|---|---|
| Did segmentation change the answer? | mean/p95/max of abs(g_S,m(t) − g_S0,m(t)); changed-point fraction using a fixed numerical tolerance | Effect size, not accuracy |
| Did it recover known timing? | mean/p95/max of abs(g_S,m(t) − h(t)); distance to the allowed set for nonunique truth | Timing error on truth-valid controls |
| How often is it close? | fraction within 0.2 / 0.5 / 1.0 s, reported together | Diagnostic tolerances, not expert acceptability thresholds |
| Did the scope remove the answer? | fraction of truth-valid times with h(t) outside the declared query scope | Association/search failure before matching |
| Is it globally coherent? | backward joins and per-join rate; raw backward-step fraction; hold durations; slope/join-excess distributions | Continuity diagnostics, not semantic correctness |
| Does a map exist and have observations? | mapped/truth-valid reference count; observation-supported reference duration; valid measurement duration | Separate denominators, not one ambiguous “coverage” |
| How much query is visited? | occupied query bins and union of valid forward mapped intervals, divided by declared query support | Coverage diagnostic; do not bridge backsteps or missing spans |
| Are the two directions consistent? | abs(g_BA(g_AB(t)) − t) where composition is supported | Round-trip consistency can be good even for wrong maps |
| How restricted is the search? | scope seconds, candidate counts, entropy/effective candidates, temporal spread and scope-normalized spread | Conditional ambiguity; not a confidence interval |
| Is the result stable? | per-seed values and pairwise seed map differences; boundary-vs-interior results | Initialization sensitivity and localization |
| What does it cost? | segmentation, scaffold, encoding and matching time; end-to-end wall time and peak memory | Shared-device computational cost; training reported separately |

Freeze numerical equality tolerance after a grid/export-precision audit;
proposal is 1e-6 s, with changes of at least one 0.2 s grid step also counted.
Small mean shifts below one grid step can be real when only a few samples move.

Timing MAE is a mean over the declared grid, not an interval-weighted average
of segment means. Accuracy summaries must show each method's truth-valid
availability and paired common support. Keep the all-truth denominator for
within-tolerance success (unavailable predictions count as no success), plus
conditional accuracy among available predictions. Otherwise missing hard
matches can manufacture an improvement. Reuse duration weighting separately
for downstream residual means; do not confuse sample and duration statistics.

For assessment preservation report known-map distance D_known, estimated-map
D_est, and `(D_known − D_est) / D_known` where D_known is nonzero. Negative values
mean amplification, positive values attenuation. Timing-only controls use
absolute spurious residual, avoiding division by zero. Smaller D_est alone is
not an improvement.

Raw feature distance and embedding distance have different scales; do not rank
B2 against T1 by their optimization costs. Do not use Kendall's tau alone as
accuracy: a monotonic DTW constraint can make order look good despite timing
error. Phase-classification/progression metrics require labels we do not have.

## Aggregation and paper outputs

Primary contrasts, declared before new results:

- Each S1–S5 versus S0, **within the same method**, on timing controls.
- S3 versus S1 and count-matched windows: motion evidence versus granularity.
- S5 versus S3: finer segmentation benefit and continuity cost.
- B2 versus T1 within each policy: representation with the same DTW solver.
- T0 versus T1 within each policy: effect of adding a path constraint.

A policy-by-method interaction can be reported as a difference of paired
changes, e.g. `(error_S3,T1 − error_S0,T1) − (error_S3,B2 − error_S0,B2)`.
This is an effect-size description at our sample size, not automatically a
statistically significant interaction.

Report directions and seeds separately, then paired summaries. Real recording
pairs/source recordings are the sampling units, not frames, segments, seeds or
synthetic variants. Start with per-pair effects and seed mean/range; with only a
few pairs, avoid population p-values and misleading tight frame-bootstrap CIs.
Any later uncertainty analysis must cluster by verified independent recording
units and respect shared performers/sessions where known.

Deliverables:

1. **Table A:** six segmentation policies, parameters, counts, duration and support.
2. **Table B:** 6×5 timing-MAE matrix on controls, plus p95, availability and
   within-tolerance success. Publish per-source/condition/seed details.
3. **Table C:** 6×5 real-video map-change matrix relative to each method's S0,
   alongside backward joins, coverage and runtime. S0 change is zero by definition.
4. **Figure:** paired heatmaps of change and known timing error; do not color
   “more changed” as “better.”
5. **Figure:** mapping curves and raw joins near representative disagreements,
   using the same reference-time window for every method.
6. **Figure/table:** scope size versus conditional ambiguity and count-matched
   controls, exposing search-space reduction.
7. **Short result text:** which methods benefited, which did not, and whether
   findings survived controls and reserved-recording evaluation. Negative or
   method-dependent results are valid paper outcomes.
8. Machine-readable manifest, full maps/raw paths, support/truth masks, per-pair
   summaries, hashes, configuration, environment, model weights and limitations.

No single composite “alignment score” with arbitrary weights. Lead with timing
accuracy where truth exists and show continuity/coverage tradeoffs beside it.
A paper restricted to structural/transductive evidence must say so explicitly.

## Work sequence and required resources

The user authorized continued execution through checkpoints 3–6 on 2026-10-21,
after starting checkpoint 2. Preserve the validation order and record each
checkpoint in the work log; do not treat a failed check as evidence of success.

- [x] **Checkpoint 1 — evidence and compatibility audit.** Validate original
  publications/inputs, exact S0/solver equivalence, query-boundary cancellation,
  all-seed export gap, and expected matrix rows. Produce the existing-results
  matrix first; retain its historical limitations.
- [x] **Checkpoint 2 — evaluation plumbing.** Add/export full maps and local paths
  for every seed; generic S0–S5 policy adapter for new recordings; explicit
  timestamp domains, truth/support masks and one metrics schema. Test known
  shifts, missing/infeasible cases, edge holds and actual backward joins.
- [x] **Checkpoint 3 — learned-model reproducibility.** Persist/load encoder state,
  replay historical fits, verify frozen inference and freeze the transfer regime.
  Never substitute cached-embedding warps for new-input inference.
- [x] **Checkpoint 4 — development runs.** Complete old/P01 matrices and timing
  controls. Run predefined duration/scaffold/endpoint ablations. Check every
  reported count, denominator and source trace before interpreting rankings.
- [x] **Checkpoint 5 — reserved validation.** Prepare P02, screen compatibility
  independently of results, then run the frozen matrix. Preserve failures and
  report any protocol changes as a new exploratory revision.
- [x] **Checkpoint 6 — paper-ready report.** Save one running work log, then one
  consolidated findings document with tables, plots, precise claims and remaining
  correspondence-validation needs. Keep commits grouped by useful checkpoints.

Likely code reuse: `alignment/segmented_tcc.py`, `segmented_tcc_experiment.py`,
`tcc.py`, `tcc_experiment.py`, existing E5B segmentation code,
`scripts/w1_alignment_utility.py`, and W2 measurement utilities.

Inputs already available: old pair outputs and cached embeddings; P01 poses;
all ten original RGB videos; existing segmentation/matching implementations;
W1/W2 controlled fixtures; W3/W4 contextual ranges. Needed: reusable TCC weights,
all-seed exports, new-recording S0–S5 integration, P02 pose preparation, and the
predeclared evaluation/control layer. Exact runtime should be estimated from a
small verified development run; historical E7B's short matching runtime excludes
new extraction, model persistence work and the expanded evaluation.

For next week's discussion, the minimum coherent package is the audited complete
old-pair matrix plus known-clock results and their limits. Reserved-pair transfer
is the next gate for stronger paper claims, not something to imply was completed
if time is insufficient. Expert scoring labels are not required for this study;
independent real-time correspondence evidence is required for stronger real-video
accuracy claims. A small blinded correspondence sample can be a later addition,
without requiring full-video Tai Chi movement naming.

## Research references and project evidence

- Dwibedi et al., *Temporal Cycle-Consistency Learning*, CVPR 2019:
  https://openaccess.thecvf.com/content_CVPR_2019/papers/Dwibedi_Temporal_Cycle-Consistency_Learning_CVPR_2019_paper.pdf
  TCC learns representations used for nearest-neighbour alignment; label-based
  phase evaluations in that work must not be implied available in our data.
- Haresh et al., *Learning by Aligning Videos in Time*, CVPR 2021:
  https://openaccess.thecvf.com/content/CVPR2021/papers/Haresh_Learning_by_Aligning_Videos_in_Time_CVPR_2021_paper.pdf
  Useful evaluation context; ordering/phase metrics have assumptions and do not
  replace known-time error or independent correspondence evidence here.
- [E5B policies](experiment_05b_segmentation_findings.md),
  [E6/E7 methods and fitting regime](experiment_05_08_findings.md),
  [E7B existing factorial evidence](experiment_07b_segmentation_tcc_findings.md),
  [W1](w1_work.md), [W2](w2_work.md),
  [video inventory and proposed pairs](professor_rgb_video_intake_2026-10-16.md).
