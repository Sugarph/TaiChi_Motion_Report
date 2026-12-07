"""Balanced descriptive tables and figures from audited frozen-study packets."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.run_segmentation_alignment_study import (
    ROOT,
    REPORT,
    OUT,
    sha,
    write_csv,
    save_json,
)

DEST = REPORT / "consolidated"
METHODS = ["B0", "B1", "B2", "T0", "T1"]
POLICIES = ["S0", "S1", "S2", "S3", "S4", "S5"]
NUMERIC = [
    "timing_mae_seconds",
    "timing_p95_seconds",
    "timing_max_seconds",
    "truth_prediction_availability",
    "within_0.2_all_truth",
    "within_0.5_all_truth",
    "within_1.0_all_truth",
    "change_mae_seconds",
    "change_p95_seconds",
    "change_max_seconds",
    "backward_joins",
    "backward_join_fraction",
    "observed_reference_duration_seconds",
    "reference_duration_seconds",
    "query_forward_union_fraction",
    "query_grid_occupancy",
    "roundtrip_mae_seconds",
    "mean_other_seed_map_difference_seconds",
    "paired_delta_timing_mae_seconds",
    "truth_outside_scope_points",
    "truth_points",
    "raw_backward_step_fraction",
    "stitched_backward_step_fraction",
    "longest_observed_hold_seconds",
    "query_observed_forward_union_seconds",
    "query_observed_support_seconds",
    "query_observed_support_coverage",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def number(value):
    return float(value) if value not in ("", None) else np.nan


def aggregate(rows, keys, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, items in groups.items():
        row = dict(zip(keys, key))
        row["rows"] = len(items)
        for field in fields:
            values = np.array([number(r[field]) for r in items])
            finite = values[np.isfinite(values)]
            row[field] = float(finite.mean()) if len(finite) else np.nan
        out.append(row)
    return out


def save_heatmap(matrix, title, name, unit):
    fig, ax = plt.subplots(figsize=(8, 5))
    img = ax.imshow(matrix, cmap="viridis", aspect="auto")
    for i in range(6):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{matrix[i,j]:.3f}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] < np.nanmean(matrix) else "black",
            )
    ax.set_xticks(range(5), METHODS)
    ax.set_yticks(range(6), POLICIES)
    ax.set_title(title)
    fig.colorbar(img, ax=ax, label=unit)
    fig.tight_layout()
    fig.savefig(DEST / name, dpi=160)
    plt.close(fig)


def main():
    if DEST.exists():
        raise FileExistsError("preserve report generation")
    assert (REPORT / "development_verification.json").exists() and (
        REPORT / "reserved_verification.json"
    ).exists()
    paths = sorted(REPORT.glob("*/cells.csv"))
    rows = []
    segments = []
    runtime = []
    ambiguity = []
    checks = []
    for path in paths:
        folder = path.parent
        if not (folder / "supplement_complete.json").exists():
            continue
        complete = json.loads((folder / "complete.json").read_text())
        supp = json.loads((folder / "supplement_complete.json").read_text())
        for fn, h in complete["artifact_hashes"].items():
            assert sha(folder / fn) == h
        for fn, h in supp["artifact_hashes"].items():
            assert sha(folder / fn) == h
        case_rows = read_csv(path)
        coverage = {
            tuple(
                r[k] for k in ("scaffold", "reference", "policy", "method", "seed")
            ): r
            for r in read_csv(folder / "query_supported_coverage.csv")
        }
        coverage_manifest = json.loads((folder / "coverage_manifest.json").read_text())
        assert (
            sha(folder / "query_supported_coverage.csv")
            == coverage_manifest["artifact_sha256"]
        )
        for r in case_rows:
            support = coverage[
                tuple(
                    r[k] for k in ("scaffold", "reference", "policy", "method", "seed")
                )
            ]
            r.update(
                {k: v for k, v in support.items() if k.startswith("query_observed_")}
            )
        rows.extend(case_rows)
        segments.extend(read_csv(folder / "segments.csv"))
        ambiguity.extend(read_csv(folder / "scope_ambiguity.csv"))
        runtime.append(
            dict(
                case=folder.name,
                matching_export_wall_seconds=complete["wall_seconds"],
                segmentation_seconds=complete["segmentation_seconds"],
                features_seconds=sum(
                    p["feature_seconds"] for p in complete["preparation"]
                ),
                encoding_seconds=sum(
                    p["encoding_seconds"] for p in complete["preparation"]
                ),
                scaffold_seconds=sum(
                    r["seconds"]
                    for r in complete["runtime"]
                    if r["stage"] == "scaffold"
                ),
                local_matching_seconds=sum(
                    r["seconds"]
                    for r in complete["runtime"]
                    if r["stage"] != "scaffold"
                ),
            )
        )
        checks.append(
            dict(
                case=folder.name,
                cells=complete["cells"],
                verified_cells=supp["verified_cells"],
            )
        )
    assert len(checks) == 19 and all(
        x["cells"] == 198 == x["verified_cells"] for x in checks
    )
    for row in rows:
        row["method"] = row["method"][:2]
        row["policy"] = row["policy"].split("_")[0]
        case = row["case"]
        row["track"] = (
            "real" if case in ("old_native", "P01_real", "P02_reserved") else "control"
        )
        if row["track"] == "control":
            parts = case.split("_")
            row["source"] = "_".join(parts[:2])
            row["family"] = parts[2]
            row["noise_realization"] = parts[-1]
        else:
            row["source"] = case
            row["family"] = "real"
            row["noise_realization"] = ""
    write_csv(DEST / "all_cells.csv", rows)
    write_csv(DEST / "table_A_segments.csv", segments)
    write_csv(DEST / "runtime.csv", runtime)
    primary = [
        r for r in rows if r["scaffold"] == "primary" and r["policy"] in POLICIES
    ]
    controlled = [
        r
        for r in primary
        if r["track"] == "control" and r["noise_realization"] == "20261016"
    ]
    # Seed means first, direction means next, then equal family/source weight.
    per_direction = aggregate(
        controlled, ["source", "family", "reference", "policy", "method"], NUMERIC
    )
    per_source_case = aggregate(
        per_direction, ["source", "family", "policy", "method"], NUMERIC
    )
    per_source = aggregate(per_source_case, ["source", "policy", "method"], NUMERIC)
    overall = aggregate(per_source, ["policy", "method"], NUMERIC)
    write_csv(DEST / "table_B_source_family.csv", per_source_case)
    write_csv(DEST / "table_B_source.csv", per_source)
    write_csv(DEST / "table_B_timing_matrix.csv", overall)
    real = [r for r in primary if r["track"] == "real"]
    real_direction = aggregate(real, ["case", "reference", "policy", "method"], NUMERIC)
    real_pair = aggregate(real_direction, ["case", "policy", "method"], NUMERIC)
    write_csv(DEST / "table_C_real_pairs.csv", real_pair)
    # No population inference: all three pairs stay separate; pooled view only descriptive.
    for metric, title, name in [
        (
            "timing_mae_seconds",
            "Known-clock timing error: 2 sources, 6 families",
            "timing_mae.png",
        ),
        (
            "paired_delta_timing_mae_seconds",
            "Paired observed timing change versus S0",
            "paired_timing_delta.png",
        ),
    ]:
        lookup = {(r["policy"], r["method"]): r[metric] for r in overall}
        save_heatmap(
            np.array([[lookup[p, m] for m in METHODS] for p in POLICIES]),
            title,
            name,
            "seconds",
        )
    p01 = [r for r in real_pair if r["case"] == "P01_real"]
    lookup = {(r["policy"], r["method"]): r["change_mae_seconds"] for r in p01}
    save_heatmap(
        np.array([[lookup[p, m] for m in METHODS] for p in POLICIES]),
        "P01 map changes versus S0 (change is not accuracy)",
        "P01_map_change.png",
        "seconds",
    )
    # Declared mechanism ablations; own-error + availability, not falsely paired supports.
    ablation = [
        r
        for r in rows
        if r["track"] == "control" and r["noise_realization"] == "20261016"
    ]
    abl_dir = aggregate(
        ablation,
        ["source", "family", "reference", "scaffold", "policy", "method"],
        NUMERIC,
    )
    abl_case = aggregate(
        abl_dir, ["source", "family", "scaffold", "policy", "method"], NUMERIC
    )
    abl_source = aggregate(
        abl_case, ["source", "scaffold", "policy", "method"], NUMERIC
    )
    write_csv(
        DEST / "mechanism_ablations.csv",
        aggregate(abl_source, ["scaffold", "policy", "method"], NUMERIC),
    )
    noise = [r for r in primary if r["family"] == "noise"]
    noise_dir = aggregate(
        noise, ["source", "noise_realization", "reference", "policy", "method"], NUMERIC
    )
    write_csv(
        DEST / "noise_realizations.csv",
        aggregate(
            noise_dir, ["source", "noise_realization", "policy", "method"], NUMERIC
        ),
    )
    # Scope-level distributions are conditional; shared cut points can occur twice.
    ambfields = [
        "scope_seconds",
        "candidate_count",
        "temporal_ambiguity_seconds_mean",
        "ambiguity_fraction_of_scope_mean",
        "normalized_match_entropy_mean",
        "effective_candidates_mean",
    ]
    amb = [
        r for r in ambiguity if r["case"] in ("old_native", "P01_real", "P02_reserved")
    ]
    amb_summary = aggregate(
        amb,
        ["case", "scaffold", "reference", "policy", "representation", "seed"],
        ambfields,
    )
    write_csv(DEST / "scope_ambiguity_real.csv", amb_summary)
    p01amb = [
        r
        for r in amb_summary
        if r["case"] == "P01_real"
        and r["scaffold"] == "primary"
        and r["representation"] == "TCC"
    ]
    ambplot = aggregate(p01amb, ["policy"], ambfields)
    ambplot.sort(key=lambda r: r["policy"])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, field, title in zip(
        axes,
        [
            "candidate_count",
            "temporal_ambiguity_seconds_mean",
            "ambiguity_fraction_of_scope_mean",
        ],
        [
            "Candidate grid points",
            "Conditional spread (seconds)",
            "Spread / scope duration",
        ],
    ):
        ax.bar(
            [r["policy"].split("_")[0] for r in ambplot], [r[field] for r in ambplot]
        )
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("P01 frozen TCC: scope reduction is not calibrated confidence")
    fig.tight_layout()
    fig.savefig(DEST / "scope_ambiguity.png", dpi=160)
    plt.close(fig)
    # Fixed display window, all methods share reference axis. Seed 0 illustrative only.
    maps = read_csv(OUT / "P01_real/primary/maps.csv")
    joins = read_csv(OUT / "P01_real/primary/joins.csv")
    raw_paths = read_csv(OUT / "P01_real/primary/local_paths.csv")
    first_points = {
        (r["reference_id"], r["policy"], r["method"], r["seed"], r["segment"]): r
        for r in raw_paths
        if r["path_step"] == "0"
    }
    reference = "20231124_1334"
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for j, method in enumerate(["B2", "T0", "T1"]):
        for policy, color in zip(["S0", "S3", "S5"], ["#777777", "#0077b6", "#e76f51"]):
            selected = [
                r
                for r in maps
                if r["reference_id"] == reference
                and r["method"].startswith(method)
                and r["policy"].startswith(policy + "_")
                and r["seed"] in ("", "0")
            ]
            t = np.array([number(r["reference_seconds"]) for r in selected])
            g = np.array([number(r["mapped_query_seconds"]) for r in selected])
            for ax in axes[:, j]:
                ax.plot(t, g, label=policy, color=color, lw=1)
            raw = [
                r
                for r in joins
                if r["reference_id"] == reference
                and r["method"].startswith(method)
                and r["policy"].startswith(policy + "_")
                and r["seed"] in ("", "0")
                and r["backward"] == "True"
            ]
            for join in raw:
                point = first_points[
                    (
                        join["reference_id"],
                        join["policy"],
                        join["method"],
                        join["seed"],
                        join["next_segment"],
                    )
                ]
                for ax in axes[:, j]:
                    ax.scatter(
                        [float(point["reference_seconds"])],
                        [float(point["query_seconds"])],
                        marker="x",
                        s=25,
                        color=color,
                        zorder=4,
                    )
            axes[0, j].text(
                0.02,
                0.96 - 0.07 * ["S0", "S3", "S5"].index(policy),
                f"{policy}: {len(raw)} backward joins",
                color=color,
                transform=axes[0, j].transAxes,
                va="top",
                fontsize=8,
            )
        axes[0, j].set_title(method + (" seed 0" if method.startswith("T") else ""))
        axes[0, j].legend(loc="lower right")
        axes[1, j].set_xlim(40, 70)
        axes[1, j].set_xlabel("Reference seconds")
        axes[0, j].set_ylabel("Query seconds")
        axes[1, j].set_ylabel("Query seconds")
    fig.suptitle("P01 full maps and fixed 40–70 s window; no real timing truth")
    fig.tight_layout()
    fig.savefig(DEST / "P01_mapping_curves.png", dpi=160)
    plt.close(fig)
    save_json(
        DEST / "manifest.json",
        dict(
            cases=checks,
            total_local_maps=sum(c["cells"] for c in checks),
            primary_real_maps=3 * 108,
            primary_base_control_maps=2 * 6 * 108,
            additional_noise_maps=2 * 2 * 108,
            ablations_local_maps=19 * 90,
            legacy_global_maps=19 * 8,
            aggregation="seed mean within direction, direction mean within source/family, six-family mean within source, equal source mean; no frame or seed independence claim",
            input_hashes={str(p.relative_to(ROOT)): sha(p) for p in paths},
            script_sha256=sha(Path(__file__)),
            artifact_hashes={p.name: sha(p) for p in DEST.iterdir()},
        ),
    )
    print("Consolidated report complete", flush=True)


if __name__ == "__main__":
    main()
