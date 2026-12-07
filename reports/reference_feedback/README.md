# Reference-relative feedback evidence

Canonical closeout packet: [20261028_v3](20261028_v3/).
Read [findings](../../docs/reference_relative_assessment_findings_2026-10-28.md)
and [execution log](../../docs/reference_relative_assessment_work.md) first.

- `summary.csv`: grouped numerical results, with denominators and support population.
- `source_window_summary.csv`: source-window breakdown; no frame-as-subject pooling.
- `paired_explicit.csv`: same-support baseline/exclusion comparisons.
- `negative_controls.csv`: false persistent-direction checks and eligibility.
- `development/measurements.csv`, `reserved/measurements.csv`: all controlled rows.
- `real/measurements.csv`: every scored real component, map and reference interval.
- `case_cards.md`, `real/*.png`: selected explanatory examples, including withholding.
- `audit.json`, `protocol.json`, `bulk_manifest.json`, `artifact_manifest.json`:
  reproducibility and integrity checks.

Local `20261028` and `20261028_v2` are superseded diagnostic packets, not final
results. Their full tables remain on this machine; compact hashes are recorded
in `superseded_runs.json`. No raw video, full pose tables or model weights are
included in Git. Local maps and source snapshots are under `outputs/reference_feedback/`.
