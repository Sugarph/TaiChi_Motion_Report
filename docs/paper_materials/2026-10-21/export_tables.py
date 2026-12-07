"""Export paper tables from frozen reports; --check verifies without writing.

Standard library only. This is an editorial export, not an experiment runner.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / "reports/segmentation_alignment/20261021_native_v2"
SOURCE = REPORT / "consolidated"
METHODS = ("B0", "B1", "B2", "T0", "T1")
POLICIES = tuple(f"S{i}" for i in range(6))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(name):
    with (SOURCE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def markdown(rows, key, field, groups):
    lookup = {(row[key], row["method"]): row[field] for row in rows}
    lines = [
        "| Condition | " + " | ".join(METHODS) + " |",
        "|---|" + "---:|" * len(METHODS),
    ]
    for group in groups:
        values = [f"{float(lookup[group, method]):.4f}" for method in METHODS]
        lines.append("| " + group + " | " + " | ".join(values) + " |")
    return "\n".join(lines)


def expected_files():
    original = json.loads((SOURCE / "manifest.json").read_text())
    assets = {}
    for name, expected in original["artifact_hashes"].items():
        path = SOURCE / name
        actual = digest(path.read_bytes())
        if actual != expected:
            raise ValueError(f"Frozen report hash mismatch: {path}")
        assets[path.relative_to(ROOT).as_posix()] = actual
    for name in (
        "consolidated/manifest.json",
        "frozen_configuration.json",
        "closeout_verification.json",
        "final_numeric_audit.json",
    ):
        path = REPORT / name
        assets[path.relative_to(ROOT).as_posix()] = digest(path.read_bytes())

    matrix = read_rows("table_B_timing_matrix.csv")
    if len(matrix) != 30 or {(r["policy"], r["method"]) for r in matrix} != {
        (p, m) for p in POLICIES for m in METHODS
    }:
        raise ValueError("Incomplete or duplicated primary matrix")
    if any(float(r["truth_prediction_availability"]) != 1 for r in matrix):
        raise ValueError("Primary availability claim no longer holds")
    timing = [
        {
            k: r[k]
            for k in (
                "policy",
                "method",
                "timing_mae_seconds",
                "truth_prediction_availability",
            )
        }
        for r in matrix
    ]
    paired = [
        {k: r[k] for k in ("policy", "method", "paired_delta_timing_mae_seconds")}
        for r in matrix
    ]
    conditions = (
        ("primary", "S3"),
        ("primary", "US3"),
        ("normalized_scaffold", "S3"),
        ("primary", "S5"),
        ("primary", "US5"),
        ("normalized_scaffold", "S5"),
    )
    ablations = [
        dict(
            condition=r["scaffold"] + "/" + r["policy"],
            method=r["method"],
            timing_mae_seconds=r["timing_mae_seconds"],
        )
        for r in read_rows("mechanism_ablations.csv")
        if (r["scaffold"], r["policy"]) in conditions
    ]
    real = [
        {k: r[k] for k in ("case", "policy", "method", "change_mae_seconds")}
        for r in read_rows("table_C_real_pairs.csv")
        if r["policy"] == "S3"
    ]
    if len(ablations) != 30 or len(real) != 15:
        raise ValueError("Unexpected selected table dimensions")
    outputs = {
        "table_1_control_timing.csv": csv_bytes(timing),
        "table_2_paired_observed_change.csv": csv_bytes(paired),
        "table_3_mechanism_checks.csv": csv_bytes(ablations),
        "table_4_real_S3_map_change.csv": csv_bytes(real),
    }
    text = """# Paper table exports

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

""" + markdown(timing, "policy", "timing_mae_seconds", POLICIES)
    text += """

## Table 2 — paired timing change on shared observed support

Policy minus S0 timing MAE, evaluated on identical observed, truth-valid,
finite samples for the same method/seed. Negative is less error. Aggregation
follows Table 1. Support can differ between comparisons; subtracting entries
across methods is not a formal interaction estimate. S0 is zero by construction.

[Full-precision CSV](table_2_paired_observed_change.csv)

""" + markdown(paired, "policy", "paired_delta_timing_mae_seconds", POLICIES)
    text += """

## Table 3 — equal-count windows and scaffold replacement

All-prediction timing MAE with the same base-control aggregation as Table 1.
US3/US5 use equal-duration windows matched to S3/S5 segment counts. `primary`
uses the explicit global-DTW scaffold; `normalized_scaffold` uses relative time
to construct scopes. These are descriptive mechanisms, not semantic boundary
accuracy. This table uses the all-prediction metric, not Table 2's paired metric.

[Full-precision CSV](table_3_mechanism_checks.csv)

""" + markdown(
        ablations,
        "condition",
        "timing_mae_seconds",
        [s + "/" + p for s, p in conditions],
    )
    text += """

## Table 4 — real-recording S3 map change relative to S0

Mean absolute query-time disagreement on common finite prediction samples;
seeds and directions averaged within each pair. **Not timing accuracy.**
`old_native` is the fitting pair, `P01_real` development, and `P02_reserved`
the reserved pair. Do not pool these rows as independent-person validation.

[Full-precision CSV](table_4_real_S3_map_change.csv)

""" + markdown(
        real, "case", "change_mae_seconds", ("old_native", "P01_real", "P02_reserved")
    )
    text += """

## Source fields and interpretation

Tables 1/2 select `timing_mae_seconds`/`paired_delta_timing_mae_seconds` from
`table_B_timing_matrix.csv`; Table 3 selects `timing_mae_seconds` from
`mechanism_ablations.csv`; Table 4 selects S3 `change_mae_seconds` from
`table_C_real_pairs.csv`. No new numerical aggregation is performed here.
Source paths and SHA-256 identities are in [asset_manifest.json](asset_manifest.json).
For aggregation formulas and denominators see [methods.md](methods.md).
The descriptive values carry no p-values or confidence intervals.
"""
    outputs["tables.md"] = text.encode("utf-8")
    manifest = {
        "status": "first_paper_material_batch",
        "study_commit": "fe51f49",
        "study_generation": REPORT.relative_to(ROOT).as_posix(),
        "source_assets_sha256": assets,
        "exporter_sha256": digest(Path(__file__).read_bytes()),
        "generated_assets_sha256": {
            name: digest(data) for name, data in outputs.items()
        },
        "note": "Editorial subsets only; no new experiments or independent samples. Raw data and weights are not distributed.",
    }
    outputs["asset_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = expected_files()
    for name, data in outputs.items():
        path = HERE / name
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                raise ValueError(f"Export differs: {path}")
        else:
            path.write_bytes(data)
    action = "Verified" if args.check else "Exported"
    print(
        f"{action} 4 CSV tables (105 numeric cells), Markdown and manifest; frozen report hashes verified."
    )


if __name__ == "__main__":
    main()
