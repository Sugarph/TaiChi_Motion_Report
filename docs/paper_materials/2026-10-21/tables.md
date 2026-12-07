# Paper table exports

Generated from the frozen report by `export_tables.py`; do not hand-edit.
CSV exports preserve the original full-precision numeric strings. Displayed
values are rounded to four decimals. All error/change values are **seconds**.
B0=relative time, B1=feature NN, B2=feature DTW, T0=TCC NN, T1=TCC+DTW.

## Table 1 — known-clock timing error

Mean absolute error across two sources and six base control families. Learned
seeds are averaged within direction, then directions, families and sources.
Additional noise realizations are excluded. All primary predictions are
available, but not all have observed pose support. Read with Table 2.

[Full-precision CSV](table_1_control_timing.csv)

| Condition | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| S0 | 0.6060 | 0.3839 | 0.0156 | 0.2706 | 0.0291 |
| S1 | 0.9740 | 0.0460 | 0.0162 | 0.0540 | 0.0296 |
| S2 | 0.9973 | 0.0305 | 0.0157 | 0.0658 | 0.0311 |
| S3 | 1.0123 | 0.0425 | 0.0157 | 0.0472 | 0.0297 |
| S4 | 0.9678 | 0.0278 | 0.0166 | 0.0338 | 0.0335 |
| S5 | 0.9655 | 0.0338 | 0.0166 | 0.0341 | 0.0328 |

## Table 2 — paired timing change on shared observed support

Policy minus S0 timing MAE, evaluated on identical observed, truth-valid,
finite samples for the same method/seed. Negative is less error. Aggregation
follows Table 1. Support can differ between comparisons; subtracting entries
across methods is not a formal interaction estimate. S0 is zero by construction.

[Full-precision CSV](table_2_paired_observed_change.csv)

| Condition | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| S0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| S1 | 0.3692 | -0.0095 | 0.0005 | -0.2019 | 0.0004 |
| S2 | 0.3923 | -0.0116 | 0.0001 | -0.1921 | 0.0018 |
| S3 | 0.4077 | -0.0114 | 0.0001 | -0.2091 | 0.0005 |
| S4 | 0.3635 | -0.0122 | 0.0008 | -0.2212 | 0.0040 |
| S5 | 0.3610 | -0.0122 | 0.0008 | -0.2210 | 0.0033 |

## Table 3 — equal-count windows and scaffold replacement

All-prediction timing MAE with the same base-control aggregation as Table 1.
US3/US5 use equal-duration windows matched to S3/S5 segment counts. `primary`
uses the explicit global-DTW scaffold; `normalized_scaffold` uses relative time
to construct scopes. These are descriptive mechanisms, not semantic boundary
accuracy. This table uses the all-prediction metric, not Table 2's paired metric.

[Full-precision CSV](table_3_mechanism_checks.csv)

| Condition | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| primary/S3 | 1.0123 | 0.0425 | 0.0157 | 0.0472 | 0.0297 |
| primary/US3 | 1.0099 | 0.0386 | 0.0158 | 0.0443 | 0.0307 |
| normalized_scaffold/S3 | 1.3124 | 0.0756 | 0.0303 | 0.0952 | 0.0459 |
| primary/S5 | 0.9655 | 0.0338 | 0.0166 | 0.0341 | 0.0328 |
| primary/US5 | 1.0566 | 0.0277 | 0.0162 | 0.0345 | 0.0332 |
| normalized_scaffold/S5 | 1.2848 | 0.0875 | 0.0780 | 0.1146 | 0.1267 |

## Table 4 — real-recording S3 map change relative to S0

Mean absolute query-time disagreement on common finite prediction samples;
seeds and directions averaged within each pair. **Not timing accuracy.**
`old_native` is the fitting pair, `P01_real` development, and `P02_reserved`
the reserved pair. Do not pool these rows as independent-person validation.

[Full-precision CSV](table_4_real_S3_map_change.csv)

| Condition | B0 | B1 | B2 | T0 | T1 |
|---|---:|---:|---:|---:|---:|
| old_native | 2.0090 | 6.9208 | 0.0384 | 0.1246 | 0.0119 |
| P01_real | 2.8938 | 6.1051 | 0.0326 | 7.9873 | 0.0781 |
| P02_reserved | 4.7833 | 6.2772 | 0.0865 | 9.5030 | 0.1188 |

## Source fields and interpretation

Tables 1/2 select `timing_mae_seconds`/`paired_delta_timing_mae_seconds` from
`table_B_timing_matrix.csv`; Table 3 selects `timing_mae_seconds` from
`mechanism_ablations.csv`; Table 4 selects S3 `change_mae_seconds` from
`table_C_real_pairs.csv`. No new numerical aggregation is performed here.
Source paths and SHA-256 identities are in [asset_manifest.json](asset_manifest.json).
For aggregation formulas and denominators see [methods.md](methods.md).
The descriptive values carry no p-values or confidence intervals.
