# Sustained-event study: 2026-11-06

[Protocol and freeze plan](../../../docs/weeks/2026-11-06_assessment-s3/freeze_plan.md) |
[Findings](../../../docs/weeks/2026-11-06_assessment-s3/freeze_checkpoint_findings.md)

Read [protocol hashes](protocol.json), [summary](summary.csv), [all metrics](metrics.csv),
[screens](screens.json), [duration breakdown](duration_breakdown.csv) and
[comparison figure](comparison.png). The [short-event diagnostic](short_event_diagnosis.csv)
is post-outcome explanatory analysis, not a new endpoint.

Sustained event IoU uses qualified envelopes; native true/false duration still uses
original above-threshold sign-aware support. `discarded_native_events` counts
native fragments in rejected groups; it does not count fragments joined into a
qualified group. `sustained_gap_seconds` is excluded from active truth duration.
No actual detection improvement is implied by removing short events from the denominator.

[Completion/bulk hashes](complete.json) index 72 local packets under
`outputs/sustained_assessment/20261106`. [Verification](verification.json) checks
frozen source/input hashes and all packets. Bulk data and existing review videos
remain local/previously delivered; compact summaries and provenance are tracked.

Reproduction requires local conditioned pose inputs and the existing source tree.
`python -m scripts.sustained_assessment predeclare` creates a new protocol only
when absent. `python -m scripts.sustained_assessment run` refuses completed runs.
Use a separate destination/protocol for a new run. Derived summaries/review files
can be rebuilt with `python -m scripts.summarize_sustained_assessment`.

## Prepared matching review (not yet performed)

[Case manifest](review_manifest.csv) and [blank response template](review_answers_blank.csv).
Use the existing B1/B2 review package videos named in the manifest. Times are source
seconds; subtract the video's clock origin before seeking. Query search windows
are bounded suggestions from existing maps plus five seconds, not ground truth or
blind selection. Extend context or answer uncertain if a comparable moment is absent.

For each case: identify a comparable movement moment or mark uncertain/not found;
record reference/query anchor times, tracking usability and a short reason. This
asks about comparable moments, not correct technique. Do not fill these blanks
with model predictions or copy an earlier answer as a fresh independent review.
Historical B1/B2 observations remain contextual evidence with their original limits.
No full-video annotation and no new assignment was sent to anyone.

[Validation](validation.json) and [artifact hashes](artifact_manifest.json).
