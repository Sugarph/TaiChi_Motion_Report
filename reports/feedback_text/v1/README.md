# Feedback text v1 — technical packet

Prepared November 15, 2026. Experimental descriptions of the saved primary
source-qualified packet. Human validation and method/feedback freeze acceptance
remain pending. No research-model retraining, source-pose re-extraction or saved
alignment regeneration occurred. Regression tests use isolated test fixtures.

- [All 380 reports](feedback.json), with exact source copies and 115 episode messages.
- [Plain-text output](feedback.txt).
- [Independent audit](audit.json): 5,260 checks, zero mismatches; preservation of
  input facts, not technique accuracy.
- [Input inventory](input_inventory.json): verified historical evidence hashes.
- [Closeout verification](verification.json), [execution protocol](execution_protocol.json)
  and [54-input preservation inventory](execution_input_inventory.json).
- [Implementation hashes](implementation_manifest.json) and
  [controlled check inventory](controlled_checks.json).
- [Fixed eight-case review packet](review_packet.js), also deployed to the local
  review page. Four real cases and four explicitly synthetic teaching fixtures.
- [Findings](../../../docs/weeks/2026-11-13_feedback/findings.md) and
  [handoff](../../../docs/weeks/2026-11-13_feedback/handoff.md).

The local page is `tools/feedback_review/index.html`. Packet ID:
`feedback-v1-9225fbed8596b0ce`; template version `1.0.0`.

The artifact manifest's paths are relative to this packet directory. The input
inventory's paths are relative to the repository root. Synthetic fixtures and
machine-generated browser answers are not real detections or human reviews.

Regenerate into a new directory using the exporter and review-packet builder;
never overwrite an already reviewed packet. A change requires a new version or
run directory and a separate record of which answers apply to which packet.
