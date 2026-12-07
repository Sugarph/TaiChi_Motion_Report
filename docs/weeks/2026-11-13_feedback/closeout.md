# Weekly closeout — reference-relative feedback, November 16

**Status:** implementation, collaborator-review integration and technical checks
are complete for this cycle. [Presentation material](presentation_material.md) was
prepared November 16; no deck or script has been created. This is a weekly
closeout, not final approval of the numerical method or proof of reader understanding.

[Findings](findings.md) · [Original collaborator review](collaborator_review_2026-11-15.md)
· [Current text and evidence](../../../reports/feedback_text/v1_1/README.md)
· [Work log](work.md)

## What we achieved

The system can now describe a supported difference with the measured component,
direction, reference-time interval, magnitude and uncertainty. It can also explain
why previously emitted observations were excluded, or why no reportable observation
exists. This is deterministic text over saved measurements, not an AI diagnosis.

The first implementation preserved all 380 component reports and 115 episodes.
The collaborator reviewed R06/R05/R07/R03 in template 1.0.0 and identified reporting
clarity issues. We verified the recommendations, merged PR #5 and revised the
text to template **1.1.0** in a separate `v1_1` packet. The original review and
v1 evidence remain available unchanged.

## Review decisions and their implementation

| Review item | Decision and result |
|---|---|
| R07 appears to say no difference was ever found, then mentions removed output | Accepted. Empty records with positive original duration now explain the transition from initially reportable observations to final exclusion. R07's 0.6 component-seconds were excluded; no observation remains. |
| R06 episode and wider-segment notices are easy to confuse | Accepted. A separate heading and scope statement identify checks across the evaluated S3 Segment. We do not claim the affected times are disjoint from the episode. |
| “Boundary regions” and method terms are unclear | Accepted. The boundary sentence names the full analysis window and S3 Segment; a short reading key defines centers, maps, local support and units. |
| Add mapped query times | Deferred, as the review itself allows. There is no independently verified query interval in this saved output; this would need a separate display specification. |
| Additional AI editorial suggestions: standalone key and matching warning on empty records | Adopted as implementation/editorial decisions, not counted as additional human complaints or validation results. |
| Combine the two jump notices | Not adopted. Removal accounting and broader support warnings describe different conditions; both remain with explicit scope. |
| R05 and R03 had no additional criticism | Recorded as such; this is not certification of every sentence or underlying match. R03 still has no invented exclusion history. |

## What the revision changed — and preserved

- **3** summaries changed: records with original output but no retained episode.
- **380** boundary sentences now name the evaluated S3 Segment.
- **380** report wrappers have an explicit wider-segment explanation context.
- **380/380 source records** and **115/115 episode-message objects** are exactly
  equal to v1. All intervals, magnitudes, signs, units and numerical statuses remain.
- Retained duration remains **164.0 component-seconds**. This can count overlapping
  time across different components; it is not 164 unique seconds of video.
- Original v1 packet hashes and all **54** pinned execution inputs are preserved.

The independent revised-packet audit passes **5,640 assertions with zero
mismatches**. This is the original 5,260 plus one scope assertion for each of 380
reports. These are correlated software checks, not 5,640 independent observations
or a movement-accuracy score. **45 focused tests pass**, including deliberate
corruption, old-v1 audit compatibility and plain-text scope/empty-state checks.
The old full-suite result (1,583 passed, one skipped) belongs to the November 15
implementation; it was not rerun for this wording-only revision.

## Concrete examples we can explain

**R06:** the query has a smaller projected right-elbow angle over reference
105.3–106.7 s; constituent signed window means range −16.98° to −12.82°.
The later S3-segment screening notices concern the wider analysis interval and
must not all be read as reasons to reject this episode. Exact matching remains
unverified; the description does not establish incorrect bending.

**R07:** before source-validity checks, observations totaling 0.6 component-seconds
met the reporting criteria. They were subsequently excluded because their required
support crosses confirmed recording jumps. No reportable observations remain.
This removes observations from the report, not 0.6 seconds of source video.

**R03:** no originally emitted observation exists. The output remains “no reportable
difference under the current settings,” not “we found an error and removed it,”
and not proof that the movement is the same or correct.

## Defensible conclusion and remaining limits

We have a traceable layer that describes specified reference-relative measurements
and exclusions, with wording improved in response to an internal collaborator
review. The review does not independently establish matching, pose accuracy,
technique correctness or general readability. The revised wording has not been
reader-tested; no comprehension percentage is reported.

The detector did not improve this week. The earlier failed recovery screen and
false output under shared wrong correspondence remain limitations. Source checks
qualify local support, not global alignment or all upstream MediaPipe behavior.
There is still no overall score, speed diagnosis or corrective coaching advice.

## Closeout and next decision

| Item | State |
|---|---|
| F0–F3 and technical F5 | Complete; optional webpage retained at historical template 1.0.0 |
| F4 document review | Received and integrated from PR #5; original review retained |
| Text revision | Template 1.1.0 verified and ready for use as the current experimental document output |
| Numerical-method freeze | Settings unchanged; final acceptance remains an explicit maintainer decision |
| Feedback-template freeze | 1.1.0 is the closeout candidate; final acceptance is not inferred from tests or the review |
| General/post-revision comprehension | Untested; not required to claim this bounded technical closeout |
| Slide material | Content document prepared November 16; deck and script not started |

Recommendation: use template 1.1.0 and this bounded conclusion for the next
presentation preparation. Avoid expanding the method before freeze; preserve
remaining scientific limitations in the paper and presentation. Any final freeze
record must state accepted scope and limitations separately for the numerical
method and text layer.
