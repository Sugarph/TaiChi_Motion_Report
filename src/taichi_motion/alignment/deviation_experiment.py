"""Experiment 8 driver: measure what remains different under each alignment.

Two published alignments are read as immutable evidence -- Experiment 6's
constrained DTW and Experiment 7's TCC-DTW -- and the same explicit
measurements are taken under both.  Running both is the point.  If the two
defensible alignments disagree about a residual by as much as the residual
itself, then "the performances differ here" has not yet been separated from
"the alignments differ here", and the published tables say so.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
import io
import json
import platform
import sys
import time

import numpy as np

from ..analysis.generation import publish_generation
from ..analysis.motion_features import ANGLE_DEFINITIONS, SELECTED_VARIANT
from ..analysis.representation_authority import accept_conditioning_authority
from ..analysis.representation_experiment import verify_reproducible_code_state
from .deviation import (
    GAP_TOLERANCE_MULTIPLE,
    INTERVAL_SECONDS,
    LAG_SEARCH_SECONDS,
    LAG_WINDOW_SECONDS,
    ROOT_VARIANT,
    TRAJECTORY_LANDMARKS,
    AlignedDeviation,
    build_tables,
    compare_under_alignment,
    load_deviation_inputs,
)
from .evidence import latest_generation, read_generation

__all__ = ["deviation_cli", "run_deviation_experiment"]

_SCHEMA_VERSION = "aligned_deviation_v1"
_METHOD_VERSION = "explicit_reference_to_reference_deviation_v1"
_SCOPE_RELATIVE = Path("docs/experiment_roadmap.md")
_FIGURE_DPI = 160


def _runtime_environment() -> dict[str, str]:
    import matplotlib

    return {
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def _figure_bytes(build) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = build(plt)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=_FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


def _mapping_from_rows(
    rows, *, method_id: str, direction_id: str | None = None, seed: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Extract one published (reference seconds, mapped query seconds) series."""

    reference: list[float] = []
    mapped: list[float] = []
    for row in rows:
        if row.get("method_id") != method_id:
            continue
        if direction_id is not None and row.get("direction_id") != direction_id:
            continue
        if seed is not None and str(row.get("seed", "")) != seed:
            continue
        reference.append(float(row["reference_elapsed_seconds"]))
        value = row["mapped_query_elapsed_seconds"]
        mapped.append(float(value) if value else np.nan)
    if not reference:
        raise ValueError(f"no published mapping for {method_id!r}")
    order = np.argsort(np.asarray(reference), kind="stable")
    return np.asarray(reference)[order], np.asarray(mapped)[order]


def _on_grid(
    reference_seconds: np.ndarray,
    source_reference: np.ndarray,
    source_mapped: np.ndarray,
) -> np.ndarray:
    """Put one alignment's mapping onto a common reference time base.

    The two alignments were produced on different grids -- 10 Hz for
    Experiment 6, 5 Hz for the encoder Experiment 7 trained.  A mapping is a
    function of reference *time*, so evaluating it at other reference times is
    a legitimate interpolation, and it is what makes the two comparable at all.
    """

    usable = np.isfinite(source_mapped)
    if usable.sum() < 2:
        return np.full(reference_seconds.size, np.nan)
    return np.interp(
        reference_seconds,
        source_reference[usable],
        source_mapped[usable],
        left=np.nan,
        right=np.nan,
    )


def run_deviation_experiment(
    conditioning_report: Path,
    report_root: Path,
    *,
    baseline_generation: Path,
    tcc_generation: Path | None = None,
    variant: str = SELECTED_VARIANT,
    require_clean_code: bool = True,
) -> tuple[Path, str]:
    """Run Experiment 8 under Experiment 6's B2 and, when usable, E7's T1."""

    started = time.monotonic()
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    report = Path(conditioning_report).resolve()
    project_root = next(
        ancestor.parent for ancestor in (report, *report.parents) if ancestor.name == "reports"
    )

    producing_commit = "unverified"
    if require_clean_code:
        producing_commit = verify_reproducible_code_state(
            project_root, project_root / _SCOPE_RELATIVE
        )

    authority = accept_conditioning_authority(report, project_root)
    inputs = {
        item.recording_id: load_deviation_inputs(
            item.recording_id, item.table_path, variant=variant
        )
        for item in authority.recordings
    }
    if len(inputs) != 2:
        raise ValueError("Experiment 8 compares exactly two complete recordings")

    baseline = read_generation(Path(baseline_generation))
    reference_id, query_id = sorted(inputs)
    direction_id = f"{reference_id}->{query_id}"

    baseline_rows = baseline.table("matched_times.csv")
    grid, b2_mapped = _mapping_from_rows(
        baseline_rows, method_id="B2_constrained_dtw", direction_id=direction_id
    )

    alignments: dict[str, np.ndarray] = {"B2_constrained_dtw": b2_mapped}
    provenance: dict[str, object] = {
        "B2_constrained_dtw": {
            "generation_token": baseline.generation_token,
            "run_id": baseline.run_id,
            "source_experiment": 6,
        }
    }

    tcc = None
    tcc_status = "not_supplied"
    if tcc_generation is not None:
        tcc = read_generation(Path(tcc_generation))
        best_seed = next(
            (
                row["value"]
                for row in tcc.table("configuration.csv")
                if row["setting_id"] == "best_seed_by_final_cycle_error"
            ),
            None,
        )
        if best_seed in (None, "None", ""):
            tcc_status = "no_usable_seed"
        else:
            t1_reference, t1_mapped = _mapping_from_rows(
                tcc.table("matched_times.csv"), method_id="T1_tcc_dtw", seed=str(best_seed)
            )
            alignments["T1_tcc_dtw"] = _on_grid(grid, t1_reference, t1_mapped)
            provenance["T1_tcc_dtw"] = {
                "generation_token": tcc.generation_token,
                "run_id": tcc.run_id,
                "seed": str(best_seed),
                "source_experiment": 7,
                "resampled_onto_reference_grid": True,
            }
            tcc_status = "used"

    deviations: list[AlignedDeviation] = [
        compare_under_alignment(
            alignment_id, inputs[reference_id], inputs[query_id], grid, mapped
        )
        for alignment_id, mapped in alignments.items()
    ]

    tables = build_tables(deviations)
    figures = _render(deviations)

    semantic = {
        "authorization": {
            "aligned_measurement_authorized": True,
            "authorized_by": "project owner session instruction, 2026-09-10",
            "scoring_authorized": False,
            "form_or_quality_assessment_authorized": False,
            "note": (
                "both recordings are accepted reference demonstrations; residuals are "
                "observed reference-to-reference variation, never errors"
            ),
        },
        "configuration": {
            "alignment_ids": sorted(alignments),
            "angle_definitions": [
                {"feature_id": f"projected_angle:{name}", "landmark_indices": [a, b, c]}
                for name, a, b, c in ANGLE_DEFINITIONS
            ],
            "gap_tolerance_multiple": GAP_TOLERANCE_MULTIPLE,
            "interval_seconds": INTERVAL_SECONDS,
            "lag_search_seconds": LAG_SEARCH_SECONDS,
            "lag_window_seconds": LAG_WINDOW_SECONDS,
            "method_version": _METHOD_VERSION,
            "one_global_body_mapping": True,
            "per_limb_independent_warping": False,
            "representation_variant": variant,
            "root_variant": ROOT_VARIANT,
            "schema_version": _SCHEMA_VERSION,
            "trajectory_landmarks": [
                {"feature_id": f"trajectory:{name}", "landmark_index": index}
                for name, index in TRAJECTORY_LANDMARKS
            ],
        },
        "evaluation_status": {
            "interpretation": "observed_reference_to_reference_variation",
            "quality_score_computed": False,
            "semantic_correspondence_validation": "pending_human_anchor_review",
            "tcc_alignment_status": tcc_status,
        },
        "input": {
            "alignment_provenance": provenance,
            "conditioning_generation_token": authority.generation_token,
            "query_recording_id": query_id,
            "reference_recording_id": reference_id,
        },
        "limitations": [
            "projected_two_dimensional_angles_are_not_anatomical_joint_angles",
            "residuals_confound_execution_variation_alignment_error_and_noise",
            "root_evidence_is_image_space_and_confounds_camera_setup",
            "no_ground_truth_correspondence_exists",
            "no_quality_score_is_computed",
        ],
        "producing_commit": producing_commit,
        "runtime_environment": _runtime_environment(),
        "summary": _summary(deviations),
        "tables": {
            table.role: {
                "columns": list(table.columns),
                "filename": table.filename,
                "row_count": len(table.rows),
            }
            for table in tables
        },
    }

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-aligned-deviation"
    return publish_generation(
        report_root=Path(report_root),
        run_id=run_id,
        title="Aligned Reference-to-Reference Deviation Analysis (Experiment 8)",
        scope=(
            "explicit interpretable differences between two accepted reference "
            "demonstrations under one or more published alignments; "
            "no scoring and no quality assessment."
        ),
        semantic=semantic,
        tables=tables,
        figures=figures,
        started_utc=started_utc,
        runtime_duration_seconds=time.monotonic() - started,
    )


def _summary(deviations) -> Mapping[str, object]:
    digest: dict[str, object] = {}
    for deviation in deviations:
        angle = np.abs(deviation.angle_residual)
        trajectory = deviation.trajectory_magnitude
        digest[deviation.alignment_id] = {
            "aligned_points": int(deviation.supported.sum()),
            "supported_fraction": round(float(deviation.supported.mean()), 6),
            "mean_absolute_angle_residual_degrees": round(float(np.nanmean(angle)), 6),
            "median_absolute_angle_residual_degrees": round(float(np.nanmedian(angle)), 6),
            "mean_trajectory_residual": round(float(np.nanmean(trajectory)), 6),
            "median_trajectory_residual": round(float(np.nanmedian(trajectory)), 6),
        }
    return digest


def _render(deviations) -> dict[str, bytes]:
    angle_names = [name for name, *_r in ANGLE_DEFINITIONS]
    landmark_names = [name for name, _i in TRAJECTORY_LANDMARKS]
    colours = {"B2_constrained_dtw": "#1f77b4", "T1_tcc_dtw": "#2ca02c"}

    def timeline(plt):
        figure, axes = plt.subplots(
            len(deviations), 1, figsize=(15, 4.6 * len(deviations)), squeeze=False
        )
        for row, deviation in enumerate(deviations):
            axis = axes[row][0]
            for column, name in enumerate(landmark_names):
                axis.plot(
                    deviation.reference_seconds,
                    deviation.trajectory_magnitude[:, column],
                    linewidth=0.7,
                    label=name,
                )
            axis.set_title(
                f"Aligned trajectory residual — {deviation.alignment_id} "
                f"(observed variation between accepted references)"
            )
            axis.set_xlabel("reference elapsed seconds")
            axis.set_ylabel("pelvis_scale units")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7, ncol=4)
        figure.tight_layout()
        return figure

    def parts(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 5.0), squeeze=False)
        width = 0.8 / max(len(deviations), 1)
        for offset, deviation in enumerate(deviations):
            colour = colours.get(deviation.alignment_id, "#7f7f7f")
            angle_means = [
                float(np.nanmean(np.abs(deviation.angle_residual[:, i])))
                for i in range(len(angle_names))
            ]
            trajectory_means = [
                float(np.nanmean(deviation.trajectory_magnitude[:, i]))
                for i in range(len(landmark_names))
            ]
            axes[0][0].bar(
                np.arange(len(angle_names)) + offset * width,
                angle_means,
                width=width,
                color=colour,
                label=deviation.alignment_id,
            )
            axes[0][1].bar(
                np.arange(len(landmark_names)) + offset * width,
                trajectory_means,
                width=width,
                color=colour,
                label=deviation.alignment_id,
            )
        axes[0][0].set_xticks(np.arange(len(angle_names)))
        axes[0][0].set_xticklabels(angle_names, rotation=30, ha="right", fontsize=8)
        axes[0][0].set_ylabel("mean absolute residual (degrees)")
        axes[0][0].set_title("Projected joint angle residual by joint")
        axes[0][1].set_xticks(np.arange(len(landmark_names)))
        axes[0][1].set_xticklabels(landmark_names, rotation=30, ha="right", fontsize=8)
        axes[0][1].set_ylabel("mean residual (pelvis_scale units)")
        axes[0][1].set_title("Trajectory residual by landmark")
        for axis in (axes[0][0], axes[0][1]):
            axis.grid(True, linewidth=0.35, alpha=0.35, axis="y")
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def sensitivity(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 4.6), squeeze=False)
        if len(deviations) >= 2:
            first, second = deviations[0], deviations[1]
            axes[0][0].plot(
                first.reference_seconds,
                first.mapped_query_seconds - second.mapped_query_seconds,
                linewidth=0.8,
                color="#d62728",
            )
            axes[0][0].axhline(0.0, color="#333333", linewidth=0.8)
            axes[0][0].set_title(
                f"Mapped-time disagreement: {first.alignment_id} minus {second.alignment_id}"
            )
            axes[0][0].set_ylabel("seconds")

            axes[0][1].plot(
                first.reference_seconds,
                np.nanmean(first.trajectory_magnitude, axis=1),
                linewidth=0.8,
                color=colours.get(first.alignment_id, "#1f77b4"),
                label=first.alignment_id,
            )
            axes[0][1].plot(
                second.reference_seconds,
                np.nanmean(second.trajectory_magnitude, axis=1),
                linewidth=0.8,
                color=colours.get(second.alignment_id, "#2ca02c"),
                label=second.alignment_id,
            )
            axes[0][1].set_title("Mean trajectory residual under each alignment")
            axes[0][1].set_ylabel("pelvis_scale units")
            axes[0][1].legend(fontsize=8)
        else:
            axes[0][0].text(0.5, 0.5, "only one alignment available", ha="center")
            axes[0][1].text(0.5, 0.5, "TCC alignment not used", ha="center")
        for axis in (axes[0][0], axes[0][1]):
            axis.set_xlabel("reference elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    def intervals(plt):
        from .deviation import top_intervals

        figure, axes = plt.subplots(
            len(deviations), 1, figsize=(15, 4.0 * len(deviations)), squeeze=False
        )
        for row, deviation in enumerate(deviations):
            axis = axes[row][0]
            mean_residual = np.nanmean(deviation.trajectory_magnitude, axis=1)
            axis.plot(deviation.reference_seconds, mean_residual, linewidth=0.7,
                      color="#4472c4")
            for rank, interval in enumerate(top_intervals(deviation), start=1):
                axis.axvspan(
                    float(interval["start_seconds"]),
                    float(interval["end_seconds"]),
                    color="#d62728",
                    alpha=0.20,
                )
                axis.text(
                    float(interval["start_seconds"]),
                    float(np.nanmax(mean_residual)) * 0.95,
                    f"#{rank} {interval['leading_landmark']}",
                    fontsize=6,
                    rotation=90,
                )
            axis.set_title(
                f"Top supported deviation intervals — {deviation.alignment_id} "
                f"(differences, not errors)"
            )
            axis.set_xlabel("reference elapsed seconds")
            axis.set_ylabel("mean trajectory residual")
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    return {
        "01_aligned_residual_timeline.png": _figure_bytes(timeline),
        "02_residual_by_body_part.png": _figure_bytes(parts),
        "03_alignment_sensitivity.png": _figure_bytes(sensitivity),
        "04_top_deviation_intervals.png": _figure_bytes(intervals),
    }


def deviation_cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-aligned-deviation")
    parser.add_argument("--conditioning-report", type=Path, required=True)
    parser.add_argument("--baseline-generation", type=Path, default=None)
    parser.add_argument("--tcc-generation", type=Path, default=None)
    parser.add_argument("--no-tcc", action="store_true")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--report-root", type=Path, default=Path("reports/aligned_deviation"))
    parser.add_argument("--variant", default=SELECTED_VARIANT)
    parser.add_argument("--allow-dirty-code", action="store_true")
    arguments = parser.parse_args(argv)

    root = arguments.project_root.resolve()
    baseline = arguments.baseline_generation or latest_generation(
        root / "reports" / "alignment_baseline", "-alignment-baseline"
    )
    tcc = None
    if not arguments.no_tcc:
        tcc = arguments.tcc_generation
        if tcc is None:
            try:
                tcc = latest_generation(root / "reports" / "tcc_feasibility", "-tcc-feasibility")
            except ValueError:
                tcc = None

    try:
        path, token = run_deviation_experiment(
            arguments.conditioning_report,
            arguments.report_root,
            baseline_generation=baseline,
            tcc_generation=tcc,
            variant=arguments.variant,
            require_clean_code=not arguments.allow_dirty_code,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "event": "aligned_deviation_failed",
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "event": "aligned_deviation_complete",
                "generation_token": token,
                "report_path": str(path / "experiment.json"),
                "run_id": path.name,
            },
            sort_keys=True,
        )
    )
    return 0
