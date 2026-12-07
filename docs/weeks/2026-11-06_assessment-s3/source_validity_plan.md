# Source-aware local validity checkpoint — 2026-11-06

Approved scope: test validity rules including preprocessing and stop before method
freeze/promotion. Implement separate research adapters; do not edit frozen sources.

## Dependency trace and proposed rule

Actual local feedback path: masked_image -> one internal missing-frame interpolation
-> centered quadratic9-frame smoothing -> per-frame pelvis/torso normalization
-> per-frame angles/wrist positions -> native linear sampling -> common grid-edge
support ->1/2s local means -> contiguous >=.6s episodes.
At20Hz smoothing reaches4 native samples each side; an interpolated input may reach
one further raw neighbor. These are dependencies, not guessed missing durations.
Normalization is per frame, not a recording-wide fitted scale. No temporal derivative
is used for the currently reported angles/wrist coordinates.

Propagate raw index support using actual masked/interpolated availability. A finite
interpolated coordinate missing in masked input must have supported immediate raw
neighbors; otherwise fail validation. For finite smoothed coordinates, union their
nine input dependency spans. Conservatively union all33 landmarks at each frame,
covering pelvis/scale and target geometry together (not a minimal per-component mask).
Validate against actual finite smoothed arrays and contiguous native frame clocks.

At each admitted local center: use bracketed grid window samples, then their native
sampling brackets and the intervening native support. The reference or any of five
mapped query ranges has cut dependency when low_raw < cut_frame <= high_raw.
No valid dependency support means source_support_unresolved. Nonfinite mapping
inside the selected bracket is unresolved. Withhold these centers; keep existing
measurement/pose/matching gates. Retain original accepted-center means only where
all local dependencies pass; re-form same-sign runs with unchanged .6s minimum.
Outputs: source_cut_dependency / source_support_unresolved /
no_audited_cut_in_local_support. The last is not correctness or safe alignment.

Confirmed12 cuts are the primary scenario; add3 uncertain candidates only in a
separate sensitivity. Compare with previous point-cut-only results and unchanged
reports. No arbitrary padding sweep, interpolation over cuts, new threshold or model.

## Tests and evidence

1. RED/GREEN tests: exact native support around a cut, extra reach from a one-frame
   gap, no-cut control, sampling brackets/nonmonotonic query envelope, missing
   mappings, and episode-fragment conservation. Unsupported patterns must fail.
2. Actual preprocessing check: for every confirmed cut, rerun the production
   interpolation/smoothing/normalization functions on a bounded raw context and
   separately on each side. Compare availability and values outside predicted
   dependency support; do not overwrite conditioned inputs. This checks locality,
   not actual lost motion or corrected technique.
3. Replay all760 saved local reports, both widths and candidate sets; report native
   contaminated frames, exposed/unknown component-time, original/direct-only/new
   emitted duration and episodes, and minimum-duration losses separately. Verify
   no added acceptance, no-cut identity and exact unchanged retained-center values.
4. Trace S3/matcher dependencies honestly: central-difference speed adds one native
   neighbor; energy smoothing1s, derivative and recording-wide quantile/refractory
   selection can affect segmentation farther away. DTW/coarse paths have sequence-
   wide dependence. Current maps/S3 remain frozen and are not certified clean by
   a local mask. This checkpoint is conditional on existing maps, not a full repair.
5. Full tests, independent final review, compact evidence and running work log.
   Stop with a measured validity-policy candidate and explicit remaining freeze
   decision. No new labels, training, global rematching or production promotion.
