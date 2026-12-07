# Draft manuscript blocks

Editorial status: first batch, based only on the frozen study at `fe51f49`.
The title and abstract are working text. Related work, final authorship and
independent assessment validation remain incomplete. Table numbers refer to
[tables.md](tables.md); full protocol details are in [methods.md](methods.md).

## Working title

**How Segmentation Changes Temporal Correspondence in Reference-Based Tai Chi Comparison**

## Abstract draft

Temporal segmentation can support interval-level comparison of Tai Chi
performances, but its effect on correspondence depends on the matching
procedure. We evaluated six segmentation policies with five matchers combining
relative time, explicit pose features and frozen temporal cycle-consistency
embeddings. A fixed protocol used two source recordings to construct six
known-clock control families, with additional noise realizations, count-matched
windows and alternative query-scope scaffolds. Three real recording pairs,
including one reserved pair, provided structural diagnostics without labelled
correspondence. Across the base controls, S3 motion-energy-change segmentation
reduced TCC nearest-neighbour timing error from 0.2706 to 0.0472 seconds; the
paired reduction was 0.2091 seconds on shared observed support. Explicit-feature
DTW showed little change, from 0.0156 to 0.0157 seconds. Equal-count windows
performed similarly to S3, while replacing the coarse DTW scaffold with
normalized time increased errors. Real recordings exhibited much larger
segmentation-induced map changes for nearest-neighbour matching than for DTW,
but these changes cannot establish accuracy. The results support evaluating
segmentation as part of the complete correspondence procedure, with explicit
observation-support and boundary diagnostics. They do not validate movement
labels, technique scores or generalization across performers.

## Motivation and research questions

Our project compares a query performance against a reference recording and
summarizes pose differences over intervals. This requires choosing both which
frames correspond and which intervals organize the comparison. If alignment
matches a frame to a different phase, an apparent pose difference can change
without any change in the recorded performance. A useful segmentation should
therefore be evaluated through its effect on correspondence, rather than only
through the visual plausibility of its boundaries.

TCC provides a learned representation trained through temporal cycle consistency;
nearest-neighbour matching can then use that representation to obtain frame
correspondences. Our study uses a pose-input adaptation, not a reproduction of
the original image-based benchmark. [Dwibedi et al., 2019](https://arxiv.org/abs/1904.07846).
The comparison separates representation from the matching rule: explicit
features and learned embeddings each support NN and DTW matching.

We ask three questions. First, how does changing the segmentation policy affect
known-clock recovery for each matcher? Second, are changes attributable to
motion-based boundary placement, or can similar search granularity and the
coarse alignment scaffold explain them? Third, what structural effects persist
on reserved real recordings where timing truth is unavailable?

The intended contribution is a controlled diagnostic comparison in this
project's data and implementation. Novelty relative to the wider literature
has not yet been established. We do not introduce a validated Tai Chi scoring
system or claim to discover semantic movement boundaries.

## Method overview

We construct native segmentation policies S0–S5 and compare five matchers on a
common 5 Hz grid. S0 uses the complete sequence. Segmented policies partition
the reference and use a coarse global explicit-DTW map, expanded by a two-second
margin, to define query search regions. A region may overlap several query
intervals. This is segment-based comparison with flexible boundaries, not an
ordinal segment-to-segment identity constraint.

The same query-open local DTW solver is used for S0 and segmented policies.
Frozen TCC encoders are applied once to each complete recording before local
matching; they are not retrained or restarted at segment boundaries. Known
control clocks are used only for evaluation. Both matching directions are
evaluated, and seed repeats are averaged before aggregation across directions,
control families and source recordings. [Methods and formulas](methods.md).

## Results draft

### Segmentation effects depend on the matcher

Table 1 reports all available predictions at truth-valid times. TCC-NN error
decreased from 0.2706 seconds for S0 to 0.0472 seconds for S3. The comparison on
shared observed support retained a 0.2091-second reduction (Table 2). In
contrast, explicit DTW errors were 0.0156 and 0.0157 seconds, respectively;
TCC+DTW errors were 0.0291 and 0.0297 seconds. Relative-progress matching became
worse under S3 in these controls. Segmentation therefore did not provide a
uniform improvement across matching rules.

The apparent explicit-feature NN reduction, from 0.3839 to 0.0425 seconds, was
much smaller on paired observed support: 0.0114 seconds. For identity controls,
observed-sample error was exactly zero under both S0 and S3. The raw difference
thus includes restriction of arbitrary penalty-based matches at unsupported
samples. Prediction availability was complete in all primary control cells,
but this is distinct from having usable pose observations at every match.

### Search granularity and the scaffold explain important parts of the effect

For TCC-NN, S3's mean error of 0.0472 seconds was similar to 0.0443 seconds for
equal windows with the same segment count. S5 gave 0.0341 seconds compared with
0.0345 seconds for its equal-count comparator. These results do not establish
an advantage of motion-based cut placement over similar partition granularity.

Replacing the primary DTW scaffold with normalized time increased S3 TCC-NN
error to 0.0952 seconds and S5 TCC-NN error to 0.1146 seconds. Explicit DTW and
TCC+DTW also deteriorated under the alternative scaffold (Table 3). Unlike the
primary scopes, normalized-time scopes sometimes excluded known corresponding
times. S0 was exactly invariant to scaffold replacement in every case, as
required by its whole-sequence definition.

### Real recordings show sensitivity, not known accuracy

On P01, S3 changed TCC-NN maps by a mean 7.9873 seconds relative to S0, compared
with 0.0326 seconds for explicit DTW and 0.0781 seconds for TCC+DTW. On reserved
P02 these values were 9.5030, 0.0865 and 0.1188 seconds (Table 4). The large NN
changes are consistent with sensitivity to query restriction; they do not show
that the changed matches are correct. P02 S3 explicit DTW had zero and one raw
backward joins in the two directions, and TCC+DTW had zero to two per
direction/seed. Local solutions can conflict even when a stitched display
appears smooth.

## Discussion draft

The practical implication is to treat segmentation, scope construction and
matching as a combined procedure. Search restriction helped frozen TCC-NN
recover constructed clocks, while DTW already recovered those clocks closely.
The count-matched comparison weakens a boundary-specific explanation, and the
alternative-scaffold result shows that restrictive scopes depend on a useful
coarse correspondence. Segmented learned matchers in this experiment also
inherit the explicit-DTW scaffold; their results are not attributable solely
to the learned representation.

For assessment, intervals remain useful reporting units, but interval-level pose
differences should be accompanied by observation support, mapping sensitivity
and join diagnostics. A lower aligned pose residual is not sufficient evidence
of better technique: a matcher may absorb part of the movement difference by
changing correspondence. The previous W2 displacement fixture motivates this
concern, but its 16-dimensional synthetic explicit-DTW results must remain
separate from the present learned-method evaluation. Full-pose displacement
preservation remains unfinished.

These results are descriptive. All generated controls derive from only two
source recordings and preserve their underlying motion trajectories. Frames,
segments, directions, transformations and training seeds are not independent
performers. Known clocks establish constructed temporal provenance, not semantic
equivalence of repeated poses. The real pairs lack independent frame truth,
verified performer identities and expert quality labels. P02 provides reserved
recording-level evidence, not subject-independent generalization. The fixed
nine-frame smoother spans different physical durations across recording rates.

No confidence interval, significance test or formal interaction estimate is
reported. Differences much smaller than the 0.2-second grid interval can arise
from averaging and do not establish practical gains. Future paper development
should prioritize independent correspondence anchors and movement-preservation
controls before claiming improved assessment. S3 remains an operational baseline;
this study does not select a universally best segmentation policy.
