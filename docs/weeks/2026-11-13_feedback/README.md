# 2026-11-13 cycle — understandable reference-relative feedback

[Documentation home](../../README.md) · [Previous cycle](../2026-11-06_assessment-s3/README.md)

Direction agreed November 13; detailed plan prepared November 14, 2026.
Status: **Weekly closeout complete November 16. PR #5 review integrated; template 1.1.0 verified. Presentation material prepared; final freeze acceptance remains separate.**

## Question and scope

Can we explain the existing source-qualified differences so a reader understands
the body part, direction, reference interval, magnitude and uncertainty?

This follows the proposed next step in the November 11 presentation. The user
reported no additional professor request beyond following what was presented.
The primary numerical method stays at the existing S3, saved five maps,
2-second reporter and confirmed-source qualification. Text fidelity and reader
understanding are evaluated separately from detection or technique accuracy.

## Work and reading order

- [Weekly closeout](closeout.md), [findings](findings.md) and [original collaborator review](collaborator_review_2026-11-15.md).
- [Presentation material](presentation_material.md): work, calculations, R06/R07, conclusions and backup evidence; no deck or script.
- [Current text packet (1.1.0)](../../../reports/feedback_text/v1_1/README.md).
- [Review brief](handoff.md): document-based review; the collaborator chooses the approach.

- [Feedback specification](feedback_spec.md): permitted statements, evidence
  contract, examples and boundaries.
- [Detailed work plan](plan.md): tasks F0–F5, tests, deliverables and stop points.
- [Running work log](work.md): planning decisions, implementation, failed checks and their resolutions.
- [Inherited numerical method](../2026-11-06_assessment-s3/assessment_method_v1.md):
  exact settings and unresolved limitations.

| Task | Deliverable | Lead | Depends on | Status |
|---|---|---|---|---|
| F0 | Pinned inputs, message contract and expected examples | Implementation lead | Agreed scope | Complete |
| F1 | Deterministic text adapter and exporter | Implementation lead | F0 | Complete |
| F2 | Controlled fidelity checks and complete saved-packet replay | Implementation lead | F1 | Complete |
| F3 | Small local feedback review page and fixed validation packet | Implementation lead | F2; implementation lead prepares the questions | Complete |
| F4 | Independent document review and wording recommendations | Review lead | Reviewed completed v1 packet | Complete; PR #5 integrated |
| F5 | Technical closeout first; review integration and slide material later | Implementation lead | Technical closeout needs F2/F3, not F4; reviewed claims need actual F4 evidence | Technical and review integration complete; slides later |

Roles are used instead of personal names. In this planned split,
the user's implementation work takes the implementation lead; the collaborator
takes the review lead. F4 does not require Tai Chi expertise or full-video
boundary annotation. Implementation and review integration are complete. The
returned review concerns v1; revised wording is not independently reader-tested.

## Implementation package — F0–F3 and technical closeout

Own the evidence contract, numerical-to-text adapter, automatic checks, complete
380-report audit and local page. Deliver a versioned review packet with unchanged
measurements and explicit uncertainty. Apply accepted wording revisions and rerun
the relevant checks. Integrate the final findings and prepare the scoped freeze
decision. The user retains the final method/claim decision.

## Review package — assign after our checkpoint, validate during the day

**Problem:** even accurate numbers can be misunderstood as a technique error,
a confident match or proof that no output means good movement. Determine whether
the proposed feedback communicates what the evidence actually supports.

The original assignment below is retained for context; the review has now returned
and been integrated (see closeout). The collaborator was asked to review the [findings, actual text and evidence](handoff.md) independently,
choosing their own examples, review method and report format. The question is
whether the feedback is understandable, useful and supported, and what needs
improvement. No webpage, prepared questionnaire or answer key is required.

Return a normal review document explaining what was checked, findings and
recommendations, with identifiable examples for concrete issues. Markdown, Word
or another readable format is fine; there is no imposed template or sample size.
No Tai Chi expertise, rerun or code change is required. Implementation does not
wait on their working hours; confirmed issues inform final feedback acceptance.

Treat the result as an internal collaborator review. It does not establish
population-level comprehension or technique accuracy. Any separately collected
reader feedback must be described as actually conducted. Slide material follows
review integration later.

## Evidence carried forward

The saved primary packet contains 380 component reports, 115 episodes and
164.0 component-seconds. The numerical method still misses its declared recovery
screen and can emit false differences under shared wrong correspondence.
Plain-language output must preserve these limitations.

[Qualified packet](../../../reports/source_validity/20261106_integration/qualified_report.json)
· [Prior reproduction](../../../reports/assessment_freeze/20261107/README.md)
· [Presentation proposal](../2026-11-06_assessment-s3/presentation_material_2026-11-11.md)

## Checkpoints and dates

November 15: implementation and technical closeout completed. November 16:
collaborator review merged and template 1.1.0 verified. The week is now concluded
at this bounded checkpoint; see [closeout](closeout.md) for evidence and decisions.
November 20 remains the method/feedback freeze target; December 7 is the final
presentation. Dates are targets, not automatic acceptance.

Presentation material is prepared in [the content document](presentation_material.md).
Deck creation and speaking scripts remain later work. General/post-revision reader comprehension is
untested; the completed internal critique is not a substitute for that evidence.
The user retains final numerical-method and feedback-template acceptance. Preserve
earlier packets and dated protocols; create a freeze record only upon acceptance.
