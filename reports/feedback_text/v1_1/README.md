# Feedback text 1.1.0 — reviewed wording revision

Prepared November 16, 2026, following [collaborator review PR #5](https://github.com/Sugarph/TaiChi_Motion_Experiment/pull/5).
[Weekly closeout](../../../docs/weeks/2026-11-13_feedback/closeout.md) records the
decisions, examples and limits. This is the current experimental document output.
Final freeze acceptance is separate; revised wording has not been reader-tested.

- [Read the revised feedback](feedback.txt): standalone reading key, unchanged
  episode measurements, explicitly scoped S3 notices and exclusion history.
- [Structured output](feedback.json): template 1.1.0 with exact saved source copies.
- [Comparison with v1](comparison_to_v1.json): 380 exact source records and
  115 exact episode messages preserved; three summaries and 380 boundary sentences
  revised, plus 380 explicit wider-segment contexts.
- [Independent audit](audit.json): 5,640 assertions, zero mismatches. This measures
  fidelity, not movement accuracy or reader comprehension.
- [Verification](verification.json), [inputs](input_inventory.json),
  [implementation hashes](implementation_manifest.json) and
  [artifact hashes](artifact_manifest.json).

[Original v1 packet](../v1/README.md) is unchanged. Its implementation hashes refer
to Git snapshot a1dd08d, not the updated working-tree source files. The numerical
method, thresholds, maps, source qualification, 115 retained episodes and 164.0
component-seconds are unchanged. No scientific experiment or new model was run.

The optional webpage remains the historical template 1.0.0 artifact. It is not the
revised output or a requirement for this document review. Do not load a newly
built 1.1.0 review packet into that old page without separately updating and
checking its version contract. Use this text packet for the current revision.

Regenerate into a new directory with `python -m scripts.export_feedback_text
--output <new-directory>`. The verifier accepts both 1.0.0 and 1.1.0. Never overwrite
a reviewed packet. Artifact paths are relative to this directory; source paths
in the implementation/input manifests are relative to the repository.
