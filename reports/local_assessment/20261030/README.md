# Local assessment evidence — 2026-10-30

Read the [findings and limitations](../../../docs/weeks/2026-10-28_assessment/local_assessment_findings_2026-10-30.md)
and [execution ledger](../../../docs/local_assessment_work.md).

Status: bounded A2–A4 complete; experimental reporter not recommended for
production. Reserved event recall missed its screen. Real episode counts are
eligibility, not correctness. B1/B2 remains broad, qualified evidence.

## Reading order

1. [Frozen protocol](frozen_protocol.json): development-only selection,
   2-second primary, 0.6-second minimum, hashes and engineering gates.
2. [Control summary](control_summary.csv): corrected exact-bin denominators;
   known versus estimated maps and local versus whole reporting stay separate.
3. [Accounted control rows](control_metrics_accounted.csv) and original
   [development](development_metrics.csv) / [reserved](reserved_metrics.csv)
   exports. Preserve originals; prefer accounted denominators in new writing.
4. [Real time accounting](real_time_accounting.csv),
   [episodes](real_episodes.csv), [center decisions](real_centers.csv),
   [original component rows](real_components.csv).
5. [B integration](b_review_integration.csv), [B1 context](b1_context.csv),
   [reviewer's original evidence](../../local_assessment_review/20261029_Kritsanapon/README.md).
6. [Accounting/provenance supplement](accounting_supplement.json),
   [serialization adapter](real_export_adapter.json),
   [analytic ambiguity probe](periodic_ambiguity_probe.json).

The raw preservation tables report sample MAE, including effect-only sample MAE;
they are not duration-weighted error. Native truth events use strict threshold
crossings and midpoint cells. Event matching is same-sign, one-to-one,
maximum-cardinality at IoU >=0.3; extra fragments remain extra events. Duration
metrics use sign-specific time unions, so matched events can still have false
time. Unknown truth is excluded explicitly, never treated as absence of motion.

## All eight reviewed-case plots

These show 2-second window means, not raw frame differences. Dark green means
emitted center bins; pale green means too short to emit; orange means mapping
sensitivity; red means invalid correspondence; gray means boundary or mixed/small.
B evidence is context, not an acceptance mask or exact truth.

- [R01](case_plots/R01.png), [R02](case_plots/R02.png)
- [R03](case_plots/R03.png), [R04](case_plots/R04.png)
- [R05](case_plots/R05.png), [R06](case_plots/R06.png)
- [R07](case_plots/R07.png), [R08](case_plots/R08.png)

## Reproduction and retained failures

Local conditioned poses, frozen encoders and prior map packets are required;
Git contains compact outputs, code and hashes rather than those bulk inputs.
Use the repository Python environment. Stage order was:

```
python -m scripts.local_assessment_experiment development
python -m scripts.local_assessment_experiment development_replay
python -m scripts.local_assessment_experiment freeze
python -m scripts.local_assessment_experiment reserved
python -m scripts.export_local_assessment_real
python -m scripts.report_local_assessment
```

The development replay reused saved maps after pre-freeze support/numerical
corrections. On a fresh replay with final code, the extra development replay is
unnecessary. The runner refuses existing completed outputs; choose new output
locations for independent reproduction. Do not overwrite these packets.

The first grid-endpoint failure is retained separately as an incomplete attempt.
Pre-correction development summaries and bulk reports remain local under
`outputs/local_assessment/20261030/development_before_support_fix` and per-case
`reports_before_support_fix.json`, with hashes in the bulk manifests. The
post-freeze real adapter only converts NumPy scalar counters to JSON primitives;
it does not alter the frozen calculation. Accounting supplements add missing
boundary remnants and correct denominators without changing predictions or
reselecting parameters. See the ledger for checks and their limitations.
