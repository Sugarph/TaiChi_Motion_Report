# Working-video continuity audit, 2026-11-06

Authorized: audit all current working videos and assessment/alignment impact.
Scope:1334/1355 (P01),1340/1346 (P02), both comparison directions, existing five maps,
1/2-second local reports. Other downloaded videos and UMONS are not current real
assessment inputs; this is not a claim to have audited them.

1. Verify source hashes against download manifest, sequential decode and PTS.
   Generate native-frame pixel-step candidates on all four full recordings.
   Fixed candidate screen: central ROI grayscale mean absolute frame difference
   >=2.5 and >=1.8 times surrounding +/-0.5s median (excluding the frame); collapse
   candidates within0.15s to strongest step. Include the two reported R01 jumps.
   Pixel changes are screening proxies, not verified cuts or physical velocities.
2. Visually inspect native before/after sequences for every candidate; retain
   uncertain/ordinary-motion cases separately. Mark machine-assisted visual
   judgments as such, never human expert labels. No claim of complete cut recall.
3. Trace confirmed cut points into current reference windows and mapped query
   support. A local window is exposed when it crosses/touches a cut in reference
   time, or its finite mapped query support spans a cut. Include sample brackets
   around window edges conservatively. Union across five maps; separate reference
   and query exposure and avoid double-counting time.
4. Report affected parents, emitted episodes and exact center-bin component-time.
   Research sensitivity: remove exposed centers and re-form same-sign runs with
   original0.6s minimum; no new accepted centers, no alignment rerun or fabricated
   interpolation. Report total retained output, direct removal and fragments
   lost to minimum duration separately. This is not measured false-feedback rate.
5. Summarize map support crossing exposure and original mapping step magnitudes
   near versus away from reference cuts. Describe associations, not causal map
   error or performer speed. Check original synthetic source windows for exposure.
6. Verify frozen artifacts unchanged, tests/accounting, independent review; append
   evidence and limitations in assessment_work.md. Stop before adopting masking
   policy or re-running the whole experiment matrix. Preserve source files.
