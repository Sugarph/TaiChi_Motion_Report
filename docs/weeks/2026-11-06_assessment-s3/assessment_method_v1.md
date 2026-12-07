# Assessment method v1 — scoped freeze candidate

Prepared November 7 for the November 11 weekly presentation. This is the authoritative consolidated description of the current assessment configuration, not a new experiment. Status: verified freeze candidate; full project freeze remains pending the S3 interface and final reporting decision. The original dated protocols remain immutable evidence of what was declared before each run.

## Claim and scope

We detect **local, sustained, reference-relative differences in projected body measurements**, conditional on the recorded poses and estimated temporal correspondence. The output is experimental candidate feedback. It does not establish technique correctness, a biomechanical diagnosis, overall quality score, detector error, exact correspondence, or generalization to unseen performers. A withheld or empty result is not a zero difference or a good score.

The primary reporter uses 2-second windows; the 1-second reporter is a research comparison. Confirmed source-content jumps and unknown local support are excluded. Uncertain jumps are a separate sensitivity scenario. Previously failed recovery and wrong-map tests remain failures; neither source filtering nor a new event denominator repairs them.

## Fixed inputs and denominators

| Pair | Reference recording (tested each direction) | Native S3 intervals | Assessed parents |
|---|---|---:|---:|
| P01 |20231124_1334|22|22|
| P01 |20231124_1355|23|22|
| P02 |20231124_1340|26|26|
| P02 |20231124_1346|25|25|
| Total |Four directional comparisons|96|95|

1355's opening interval0–1.75s is excluded because parent duration is less than2s. Four measurements per parent give95×4=380 component-intervals. The four videos total18,033 native frames,901.65 encoded seconds at20Hz; the difference between encoded duration and last frame time matters at endpoints. These are two recording pairs, not four independent participant populations. Detailed input paths/hashes are pinned in [source protocol](../../../reports/source_validity/20261106/protocol.json) and [readiness verification](../../../reports/assessment_freeze/20261107/verification.json).

## Measurement and matching pipeline

1. Use existing masked image-space MediaPipe poses, one-frame internal-gap interpolation, centered quadratic nine-frame smoothing, then per-frame pelvis/torso normalization (`normalized_image_w9`). No pose re-extraction or tracking-state reset was done in closeout.
2. Native S3 uses mean speed of articulated landmarks11–32,1s energy smoothing, peaks of absolute energy-rate change at the0.90 quantile and4s refractory setting. The saved current segmentation is held fixed. The S3 investigation belongs to the collaborator; this document does not prescribe its approach.
3. Five saved maps: explicit-feature baseline; right-arm-feature-excluded explicit map; frozen TCC seeds0/1/2. Explicit features have24 channels; the arm-excluded variant removes indices1,3,10,11,14,15. TCC maps use embeddings and share the baseline coarse scaffold. These are sensitivity alternatives, not five independent confirmations. No model is trained here.
4. A coarse temporal scaffold proposes a query region plus margin for each reference segment. Constrained local DTW produces paths, stitched into a reference-clock map `g_m(t)`. Query regions can span neighboring query segments. Equal segment numbers or counts are not required; “segment7 to segment7” is not an enforced identity. The assessment reuses those maps rather than updating them to fit measured differences.
5. Compare left/right projected elbow interior angles and right-wrist normalized image x/y. At matched times, `d_m(t)=query(g_m(t))-reference(t)`. Angles are degrees; positions are normalized body units. Image-axis wrist direction is not an anatomical left/right or higher/lower diagnosis. Larger/smaller projected elbow angle is not established correct/incorrect bending.

## Local decision rule

- Evaluate at5Hz (0.2s spacing), retaining the existing final partial step.
- Use a centered2s window entirely within the relevant parent; preserve original boundary, missing-support, reversal and invalid-join exclusions.
- On common supported edges, use duration weights `w_i`. Coverage is `sum(w_i)/window_duration >=0.8`.
- Threshold `tau=5 degrees` for elbow angles and`0.05 body units` for wrist coordinates. These are engineering choices, not expert technique tolerances.
- Signed mean `mu_m=sum(w_i*d_m,i)/sum(w_i)`; require at least80% of usable weighted duration beyond`+tau` or beyond`-tau`, separately, in one common direction across maps.
- Across-map signed-mean spread must be at most`tau`. Agreement is a robustness condition under these maps, not proof that they all match the right event.
- Each accepted center contributes a midpoint time bin (usually0.2s). Join consecutive same-sign bins only with permitted support and within the parent. Keep runs at least0.6s. Overlapping windows never add duplicate elapsed time to the episode duration.
- An episode's displayed magnitude range is the minimum/maximum of constituent signed window means across centers/maps. It is not a confidence interval, a peak raw-joint difference, or a separately recomputed episode mean.

## Source-aware qualification

Primary audit:12 visually confirmed jumps, seven in1334 and five in1340. Three uncertain1355 transitions are sensitivity-only. Candidate screening and assistant inspection are not an exhaustive ground truth for source integrity. Regular PTS and matching download hashes do not prove continuous motion or identify capture/edit causes.

For each required local reference/query support, propagate native dependencies through interpolation,9-frame smoothing, per-frame normalization and sample brackets. Conservatively union all33landmarks. If `low_raw < cut_frame <= high_raw`, the support crosses the audited cut. Check reference and all five mapped query envelopes. Unknown/nonfinite/out-of-domain support is separately withheld. Existing boundary exclusions remain.

Only previously emitted, source-clear centers can survive. Re-form same-sign episodes with the original0.6s minimum; newly short fragments are excluded. Retained measurement values do not change. Removing a source-invalid center does not certify the other centers or repair the global map.

Production replay at all12cuts confirms8 nearby smoothed pose frames per cut depend across the jump;96 total. Outside the predicted support, split/unsplit normalized values are identical. Existing float32 stored coordinates reproduce exactly at stored precision. Local derivative support touches120frames, but global S3 selection and DTW paths can propagate effects farther. Upstream MediaPipe tracking state is not covered. One-frame interpolation expansion is unit-tested but not activated in these four inputs.

## Required output and language

The current qualified export provides recording pair, zero-based segment index, component, reference-time episode bounds, direction, signed window-mean range, retained duration, source qualification and unverified-matching status. Query correspondence remains represented by the saved five maps; there is no single independently verified query interval in the episode export. If a query range is illustrated later, identify the map or envelope used and label it estimated.

Acceptable example: “For R05, right-wrist normalized x is larger in the query under the tested maps over reference142.1–143.1s; constituent signed means range0.140–0.272body units. No audited cut crosses the checked local support. Exact correspondence is unverified.”

Do not say “the wrist is wrong by27%,” “the performer is too fast,” or “95% correct.” Source/data insufficient, alignment-sensitive, mixed/small, boundary and too-short exclusions must not become good scores. Review-page annotations remain qualitative evidence; they never automatically override a gate.

## Evaluation definitions (distinct from reporter settings)

Native controlled truth is recomputed from the actual perturbed pose geometry, not merely the requested perturbation magnitude. Event matching requires the same sign and temporal intersection-over-union>=0.3, one-to-one with maximum-cardinality matching. Recall is matched truth events / truth events. Duration recovery is same-sign predicted/truth intersection divided by native true duration; false time is predicted duration outside same-sign known truth. Unknown truth is excluded explicitly. Eligible component-time denominators depend on the specified support population.

The prospective sustained-truth endpoint joins same-sign truth only across fully known subthreshold gaps<=0.2s, stops at missingness/opposite sign/parent boundaries, and requires>=0.6s actual above-threshold time plus>=80% occupancy of its envelope. It changes the event denominator, not the predictions. Native duration metrics retain the original active truth and never credit joined gaps. The primary target matrix had no joined gaps; it does not demonstrate a gap-bridging detection benefit. Do not compare percentages across the October and November matrices as if they were the same benchmark.

Sources: [prospective sustained protocol](freeze_plan.md), [sustained implementation](../../../scripts/sustained_assessment.py), [event-matching implementation](../../../src/taichi_motion/alignment/local_feedback.py).

## Evidence that must accompany the method

- October30 controlled target subset:32/47events found (68.1%),83.325/131.95s recovered (63.15%); recall missed80% screen. The +2s shared-map stress test gave71false episodes/115component-s; not a real error-rate estimate.
- November6 sustained-event study:72controls on new windows of seen recordings; primary known-clock target sustained recall24/36=66.7%, native recall24/48=50%, duration recovery43.2/82=52.7%. The new denominator excludes12short events; it did not add detections. Both widths miss all twelve0.8s target events and detect all2/4s target cases in this controlled matrix only.
- November6 supplied+0.5s wrong-clock negatives:2s reporter36false episodes/37.6component-s;1s171/165. Wrong-clock controls are not estimated-matching performance.
- Original real output118episodes/167.2component-s; current qualified primary115/164.0. Removal2.8cut-dependent+0.4unknown; no fragmentation loss for the primary. Expanded uncertain scenario112/162.2. Current1s candidate235/263.0; not the chosen method.
- User review November7: R03/R05/R06 broadly comparable and visible. Assistant sampled RGB corroboration is non-blinded and not precise frame truth. Earlier B2 uncertainty remains in the record. No universal+3s query correction is supported.

## Freeze/change control

The assessment configuration is ready for scoped review. Freeze the configuration and limited claim together, not a promise of accuracy. Keep the current source rules and2s baseline. If the collaborator only explains S3 counts, add that explanation; if boundaries change, require a separate version and recompute affected maps/reporting evidence before adoption. Do not compare new-boundary numbers to old numbers without that qualification.

Do not edit frozen `freeze_plan.md`, source-validity protocol or earlier reports. Record final approved revision/configuration in a release note after the S3 interface decision. After full freeze, only documented correctness repairs refresh affected evidence; new methods, thresholds or models require a new decision. The November11 meeting can present this verified checkpoint without claiming the full project has frozen.
