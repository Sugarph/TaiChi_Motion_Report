# Assessment probe evidence — 2026-11-06

[Findings](../../../docs/weeks/2026-11-06_assessment-s3/assessment_findings.md) ·
[Work log](../../../docs/weeks/2026-11-06_assessment-s3/assessment_work.md) ·
[Declared protocol](../../../docs/weeks/2026-11-06_assessment-s3/assessment_probe_protocol.md)

Research-only checkpoint. Shorter windows improve controlled recovery but fail
the extension recall screen and increase wrong-map feedback. The perturbation
guard fails useful-recovery retention. No production promotion.

## Reading order

1. [Protocol and hashes](protocol.json); declared before comparative results.
2. [Original missed-event diagnosis](diagnosis.csv), [summary](diagnosis_summary.json).
3. [Control summary](control_summary.csv), with explicit stage/window/map/category.
   [Regression rows](regression_metrics.csv) reuse historical data;
   [extension rows](extension_metrics.csv) use disjoint windows of seen recordings.
4. [Clock stress summaries](fault_summary.csv), [all rows](fault_metrics.csv),
   [clock diagnostics](clock_diagnostics.csv), [predeclared screens](screens.json).
5. [Extension map audit](extension_map_audit.csv) and
   [event diagnosis](extension_event_diagnosis.csv).
6. Post-hoc explanatory [duration strata](posthoc_duration_strata.csv),
   [missed-event detail](posthoc_missed_event_detail.csv), [limits](posthoc_diagnosis_note.json).
   These do not replace the all-event recall screen or change predictions.
7. [Real summary](real_summary.csv), [accounting rows](real_metrics.csv),
   [episodes](real_episodes.csv), [eight-case comparison](review_case_comparison.csv).
8. [Verification](verification.json), [test and link validation](validation.json),
   [extension recovery](extension_recovery.json), [artifact hashes](artifact_manifest.json).

## Figures

[Reporter comparison](figures/reporting_comparison.png),
[elbow diagnosis](figures/diagnosis_1.png),
[opposing-elbow diagnosis](figures/diagnosis_2.png). No wrist diagnosis plot is
generated because that family had no missed events in the original diagnosis.

Real-case plots show signed window means and emitted bins. Green is a candidate,
not a confirmed movement error. Each pair of panels shares a vertical scale.
[R01](figures/R01.png) · [R02](figures/R02.png) · [R03](figures/R03.png) ·
[R04](figures/R04.png) · [R05](figures/R05.png) · [R06](figures/R06.png) ·
[R07](figures/R07.png) · [R08](figures/R08.png).

## Definitions

Counts are pooled before calculating recall/precision. Endpoint MAE weights each
matched pair equally and excludes misses. Durations are sign-aware time unions.
Eligible denominators use admitted midpoint bins intersected with known truth
support. Common-time columns restrict both widths to the 2 s admitted domain.
Real truth is unknown: no real false-time or accuracy value is manufactured.
Clock diagnostics use sample means; they are not duration-weighted error metrics.

## Replay and retained failure

Requires local conditioned poses, original maps and frozen encoders. Bulk packets
remain in `outputs/assessment_probe/20261106`; completion manifests identify them.
The runner refuses completed stage outputs. Never overwrite published results.

```
python -m scripts.probe_local_assessment diagnosis
python -m scripts.probe_local_assessment predeclare
python -m scripts.probe_local_assessment regression
python -m scripts.probe_local_assessment extension
python -m scripts.probe_local_assessment faults
python -m scripts.probe_local_assessment real
python -m scripts.report_assessment_probe
```

The actual extension run hit Windows OSError 22 reopening its partial CSV after
24 case packets. `scripts.resume_assessment_probe` verified those reports exactly,
preserved them and the failure snapshot, then completed the remaining cases.
`extension_partial.csv` is the retained interrupted snapshot, not final evidence.
The adapter is only needed for that recorded interruption. No scoring rule changed.
New destinations and a separate protocol are needed for an independent rerun.
