# Claims, evidence and work remaining before a paper

Evidence root: [consolidated report](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/).
CSV field names below are exact. The source identity is recorded in
[asset_manifest.json](asset_manifest.json). The draft makes descriptive claims
about this protocol and these recordings, not population estimates.

| ID | Defensible statement | Exact evidence/filter | Boundary |
|---|---|---|---|
| C1 | S3 lowers TCC-NN clock error on these base controls | `table_B_timing_matrix.csv`; S0/S3, T0; `timing_mae_seconds`, `paired_delta_timing_mae_seconds` | Raw 0.2706→0.0472 s; paired observed reduction 0.2091 s; two source trajectories |
| C2 | S3 adds little to DTW on these controls | Same file; S0/S3, B2/T1; same fields | Small descriptive changes; no significance or practical-equivalence test |
| C3 | Feature-NN's raw apparent gain is support-sensitive | Same file; S3/B1; paired change; `*_identity_20261016/cells.csv`, primary S0/S3, B1; `observed_timing_mae_seconds` | Paired improvement 0.0114 s; identity observed error is zero under both policies |
| C4 | Similar granularity can explain much of the NN result | `mechanism_ablations.csv`; primary S3/US3 and S5/US5, T0; `timing_mae_seconds` | Does not prove equivalence or that boundaries never matter |
| C5 | Scope scaffold quality affects control timing | Same file; primary vs normalized, S3/S5, B2/T0/T1 | Primary pipeline includes explicit-DTW assistance; not an isolated learned pipeline |
| C6 | Real NN maps change more than DTW maps under S3 in the evaluated pairs | `table_C_real_pairs.csv`; S3; `change_mae_seconds`, each real case separately | Map change is not accuracy; old pair was used for fitting |
| C7 | Independent local DTW paths can conflict at joins | `P02_reserved/cells.csv`, `join_excess.csv`; primary S3, B2/T1 | Use raw joins; seed/direction-specific counts, not a population failure rate |
| C8 | P02 followed a frozen recording-transfer protocol | `P02_screening.json`, `P02_inputs.json`, `reserved_verification.json`; work log | No verified subject independence or full semantic equivalence |
| C9 | S0 ignores scaffold choice as specified | `development_S0_invariance.json`, `reserved_S0_invariance.json` | Implementation invariant, not accuracy evidence |
| C10 | Exported study numbers were extensively checked | `final_numeric_audit.json`, `closeout_verification.json` | 118,404 scalar checks/3,762 cells; verification does not increase dataset size |

Per-case paths in C3 and paths for C7–C10 are relative to the parent native-v2 report directory, not its
`consolidated/` child. Full per-cell support details and lineage remain there.

## Claims this batch does not support

- “S3 finds the correct Tai Chi movements” or “segment 7 matches movement 7.”
  We have computational intervals, with flexible cross-interval query scopes.
- “Segmentation improves every alignment method.” B0 became worse and DTW
  showed little benefit in the generated controls.
- “S3 is better than equal windows.” The count-matched evidence does not
  establish this; raw TCC-NN error is slightly lower for US3 here.
- “The system recognizes wrong technique / gives a validated score.” Neither
  expert scores nor full-pose learned-method preservation are available.
- “P02 validates timing accuracy or new-person generalization.” It has no
  independent correspondence truth and unverified participant identities.
- “3,762 independent tests prove significance.” These are repeated computations
  nested within a small recording set, not independent participants.
- “Segmentation makes alignment faster.” A coarse global map is still required;
  current timing reports are not isolated per-matcher speed benchmarks.
- “TCC is uniformly better/worse than DTW.” Representation, matching rule,
  scaffold, observation support and evaluation domain must be specified.

## Existing assessment evidence to carry forward separately

The [weekly findings](../../weekly_findings_2026-10-17.md) and
[W2 work](../../w2_work.md) provide alignment-sensitive difference examples and
the 16-D displacement-preservation fixture. A 0.3-unit injected displacement
was measured as about 0.1760–0.1793 after estimated DTW in that fixture. This
motivates preservation testing; it is not a TCC result, a real-person error
rate, or an established quality score. The current study replayed all 17
existing fixture rows without converting them into full-pose evidence.

## Priority order for a later paper batch — not started here

| Priority | Additional work | Why needed / completion evidence |
|---|---|---|
| 1 | Establish independent correspondence anchors on selected real clips | Sparse agreed time ranges and ambiguity labels, with reviewer agreement; no requirement to name every movement or annotate every frame |
| 2 | Full-pose movement-preservation controls | Pose-consistent perturbations with known clocks, oracle-vs-estimated alignment, support-matched displacement retention for B2/T0/T1 |
| 3 | Confirm dataset identities and permitted publication scope | Participant/recording relationship, form comparability, source and consent/access statements verified with the data owner |
| 4 | Add independent recordings/performers under a frozen protocol | Enough independent units to justify the intended generalization and any uncertainty estimates; quantity must follow the claim, not frame count |
| 5 | Isolate scope and join mechanisms if making boundary-specific claims | Hold granularity/scaffold fixed; evaluate raw continuity and observed support before claiming an S3 boundary improvement |
| 6 | Complete related work and implementation attribution | DTW step/end conditions, original kernel segmentation, pose extraction, self-supervised alignment and action-quality assessment; distinguish adaptations from exact reproductions |
| 7 | Final paper assembly | Agree contribution/venue/authors; reconcile tables and references; export legible figures; archive permitted reproducibility assets with stable release identity |

Statistical analysis, if later justified, must respect participant/recording
dependence. Do not bootstrap individual frames as though they were independent.
Formal differences of segmentation effects across matchers also need shared
support across all compared cells. For now, retain descriptive paired effects.
