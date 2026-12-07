# Figure candidates and copyable captions

All five figures already belong to the audited study report; no new plots or
experiments were generated for this package. Figures 1 and 2 must be presented
together, or Figure 1 moved to the supplement while retaining Table 1. Existing
PNGs are working assets: venue-specific vector export, type size, color/print
accessibility and layout remain final-production tasks.

## Figure 1 — all-prediction control timing matrix

![Control timing matrix](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/timing_mae.png)

**Caption.** Mean absolute known-clock timing error, in seconds, for six
segmentation policies and five matchers. Means first average learned seeds and
directions, then six base control families and two source recordings with equal
source/family weight. Errors use finite predictions at truth-valid samples;
prediction availability is 100% in these primary cells. Some predictions lack
usable pose observations. In particular, the apparent feature-NN improvement
includes restriction of arbitrary matches at unsupported samples. Figure 2
shows the corresponding paired comparison on shared observed support. These
controls recover constructed temporal provenance, not expert-labelled phases.

Source: `table_B_timing_matrix.csv`, field `timing_mae_seconds`. Proposed role:
supplementary context or paired panel with Figure 2; do not use alone to rank
segmentation quality.

## Figure 2 — paired observed-support timing change

![Paired observed timing changes](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/paired_timing_delta.png)

**Caption.** Change in mean absolute timing error relative to S0, in seconds.
Each comparison uses the same method/seed and the intersection of finite,
truth-valid, observation-supported samples under the two policies. Negative
values indicate lower error on that shared support. Aggregation follows
Figure 1. Support may differ across comparisons, so these cells are not a
formal cross-method interaction statistic. TCC-NN retains a substantial
reduction, whereas feature-NN's observed-support reduction is much smaller than
its raw change in Figure 1. The results are descriptive, without significance
tests or population confidence intervals.

Source: `table_B_timing_matrix.csv`, field `paired_delta_timing_mae_seconds`.
Proposed role: main result, accompanied by availability and support explanation.

## Figure 3 — real P01 map change

![P01 map changes](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/P01_map_change.png)

**Caption.** Mean absolute change in estimated query time relative to S0 on the
P01 real recording pair, in seconds, averaged over seeds and directions. The
calculation uses common finite prediction samples. It measures sensitivity of
the mapping to segmentation, not accuracy, because independently labelled frame
correspondence is unavailable. Larger changes in NN maps therefore cannot be
interpreted as larger improvements. Table 4 supplies the corresponding reserved
P02 and fitting-pair results.

Source: `table_C_real_pairs.csv`, `case=P01_real`, field `change_mae_seconds`.
Proposed role: supporting real-recording result.

## Figure 4 — illustrative P01 mapping curves and joins

![P01 curves and joins](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/P01_mapping_curves.png)

**Caption.** Estimated reference-to-query time mappings for the plotted P01
direction, with a full-sequence view and a fixed 40–70-second reference-time
window shared by the methods. Axes are seconds. Learned-method curves use seed
0 as a fixed illustration; aggregate results use all three seeds. Cross markers
identify raw backward joins between local solutions. Displayed stitched curves
can conceal conflicts through boundary averaging. Neither curve nor marker
represents labelled timing truth, and the zoom is illustrative rather than a
separate statistical evaluation.

Source: local `outputs/segmentation_alignment/native_20261021_v2/P01_real/primary/`
maps and joins, rendered by the committed report script. PNG is versioned;
the full traces needed to regenerate it remain local. Proposed role: mechanism
illustration, not a selected accuracy example.

## Figure 5 — scope size and conditional spread

![Scope size and conditional spread](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/scope_ambiguity.png)

**Caption.** P01 frozen-TCC candidate counts, conditional temporal spread in
seconds, and spread divided by scope duration. The report summarizes primary
scopes across directions and seeds after within-group aggregation. Narrower
scopes mechanically reduce candidate sets and may reduce conditional spread.
These quantities describe search ambiguity at the fixed temperature 0.1; they
are not calibrated probabilities of correct alignment. Explicit-feature and
embedding distance scales are not interchangeable.

Source: `scope_ambiguity_real.csv`, filters `case=P01_real`, `scaffold=primary`,
`representation=TCC`. Proposed role: supplementary diagnostic; Table 3 gives
the more direct scaffold and equal-count comparisons.
