"""Experiment 6 driver: run B0/B1/B2 both ways, diagnose, publish.

Both recordings are accepted references, so neither is naturally the reference
and neither is naturally the query.  Every method is therefore run in both
directions, and the round trip is measured: aligning A to B and then B back to
A should return roughly to where it started.  A method that fails that test is
not describing a correspondence, whatever its cost says.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import io
import json
import platform
import sys
import time

import numpy as np

from ..analysis.generation import TableSpec, publish_generation
from ..analysis.motion_features import SELECTED_VARIANT
from ..analysis.representation_authority import accept_conditioning_authority
from ..analysis.representation_experiment import verify_reproducible_code_state
from .baselines import (
    BAND_FRACTION,
    DTW_POLICY,
    AlignmentPath,
    constrained_dtw,
    equal_percentage_path,
    method_agreement,
    nearest_neighbour_path,
    path_diagnostics,
)
from .features import (
    ALIGNMENT_HZ,
    ANGLE_SCALE_DEGREES,
    FEATURE_VERSION,
    POSITION_LANDMARKS,
    POSITION_SCALE,
    SequenceFeatures,
    build_sequence_features,
    masked_distance_matrix,
)

__all__ = ["alignment_baseline_cli", "run_alignment_baseline_experiment"]

_SCHEMA_VERSION = "alignment_baseline_v1"
_METHOD_VERSION = "transparent_alignment_baselines_v1"
_SCOPE_RELATIVE = Path("docs/experiment_roadmap.md")
_FIGURE_DPI = 160

#: The published cost matrix is downsampled to this rate.  The full 10 Hz
#: matrix is ~2 million cells per direction, which is evidence nobody can read;
#: 1 Hz keeps the structure visible in a table a human can open.
MATRIX_PUBLISH_HZ = 1.0

#: Reference times at which a matched-frame example is published for later
#: human review.  Fixed fractions of the reference, chosen before any alignment
#: was computed so the examples are not selected to look convincing.
EXAMPLE_FRACTIONS = (0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95)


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


class DirectionResult:
    """Every method's output for one reference/query assignment."""

    __slots__ = ("reference", "query", "distance", "counts", "paths", "diagnostics", "seconds")

    def __init__(
        self,
        reference: SequenceFeatures,
        query: SequenceFeatures,
        distance: np.ndarray,
        counts: np.ndarray,
        paths: list[AlignmentPath],
        seconds: float,
    ) -> None:
        self.reference = reference
        self.query = query
        self.distance = distance
        self.counts = counts
        self.paths = paths
        self.seconds = seconds
        self.diagnostics = {
            path.method_id: path_diagnostics(path, reference, query) for path in paths
        }

    @property
    def direction_id(self) -> str:
        return f"{self.reference.recording_id}->{self.query.recording_id}"


def run_direction(reference: SequenceFeatures, query: SequenceFeatures) -> DirectionResult:
    """Run all three transparent baselines for one direction."""

    started = time.monotonic()
    distance, counts = masked_distance_matrix(reference, query)
    paths = [
        equal_percentage_path(reference, query, distance),
        nearest_neighbour_path(reference, query, distance),
        constrained_dtw(reference, query, distance),
    ]
    return DirectionResult(
        reference, query, distance, counts, paths, time.monotonic() - started
    )


def round_trip_error(
    forward: DirectionResult, backward: DirectionResult, method_id: str
) -> dict[str, float]:
    """Compose R->Q with Q->R and measure the return to the starting time.

    A correspondence should be close to invertible.  This needs no human
    anchor, which is exactly why it is worth reporting while semantic
    validation is still pending.
    """

    forward_path = next(p for p in forward.paths if p.method_id == method_id)
    backward_path = next(p for p in backward.paths if p.method_id == method_id)

    reference_seconds, mapped = forward_path.mapped_query_time(forward.reference, forward.query)
    back_reference, back_mapped = backward_path.mapped_query_time(
        backward.reference, backward.query
    )

    # Interpolate the return mapping at the times the forward pass produced.
    usable = np.isfinite(back_mapped)
    if usable.sum() < 2:
        return {"round_trip_mean_seconds": float("nan"), "round_trip_max_seconds": float("nan")}
    returned = np.interp(
        mapped, back_reference[usable], back_mapped[usable], left=np.nan, right=np.nan
    )
    error = np.abs(returned - reference_seconds)
    finite = error[np.isfinite(error)]
    return {
        "round_trip_mean_seconds": float(finite.mean()) if finite.size else float("nan"),
        "round_trip_median_seconds": float(np.median(finite)) if finite.size else float("nan"),
        "round_trip_max_seconds": float(finite.max()) if finite.size else float("nan"),
        "round_trip_supported_points": float(finite.size),
    }


def _matrix_rows(result: DirectionResult) -> list[tuple[object, ...]]:
    reference_seconds = result.reference.seconds
    query_seconds = result.query.seconds
    step = max(int(round(ALIGNMENT_HZ / MATRIX_PUBLISH_HZ)), 1)
    rows: list[tuple[object, ...]] = []
    for i in range(0, reference_seconds.size, step):
        for j in range(0, query_seconds.size, step):
            value = result.distance[i, j]
            rows.append(
                (
                    result.direction_id,
                    f"{reference_seconds[i]:.3f}",
                    f"{query_seconds[j]:.3f}",
                    f"{value:.9f}" if np.isfinite(value) else "",
                    int(result.counts[i, j]),
                )
            )
    return rows


def build_tables(
    directions: list[DirectionResult],
    round_trips: list[tuple[str, str, dict[str, float]]],
) -> tuple[TableSpec, ...]:
    """Build the seven canonical Experiment 6 tables."""

    configuration_rows = [
        ("feature_version", FEATURE_VERSION),
        ("feature_dimensions", str(len(directions[0].reference.labels))),
        ("feature_labels", "|".join(directions[0].reference.labels)),
        ("angle_scale_degrees", f"{ANGLE_SCALE_DEGREES}"),
        ("position_scale", f"{POSITION_SCALE}"),
        ("position_landmarks", "|".join(str(v) for v in POSITION_LANDMARKS)),
        ("alignment_hz", f"{ALIGNMENT_HZ}"),
        ("representation_variant", SELECTED_VARIANT),
        ("dtw_policy", DTW_POLICY),
        ("band_fraction", f"{BAND_FRACTION}"),
        ("distance_definition", "masked_euclidean_rescaled_to_full_dimensionality"),
        ("semantic_correspondence_accuracy", "pending_human_anchor_review"),
    ]

    path_rows: list[tuple[object, ...]] = []
    mapping_rows: list[tuple[object, ...]] = []
    diagnostic_rows: list[tuple[object, ...]] = []
    agreement_rows: list[tuple[object, ...]] = []
    example_rows: list[tuple[object, ...]] = []
    matrix_rows: list[tuple[object, ...]] = []

    for result in directions:
        reference_seconds = result.reference.seconds
        query_seconds = result.query.seconds
        matrix_rows.extend(_matrix_rows(result))

        for path in result.paths:
            for step, (i, j) in enumerate(
                zip(path.reference_indices.tolist(), path.query_indices.tolist(), strict=True)
            ):
                cost = path.cost_along_path[step]
                path_rows.append(
                    (
                        result.direction_id,
                        path.method_id,
                        step,
                        int(result.reference.source_frames[i]),
                        int(result.reference.timestamps_ns[i]),
                        f"{reference_seconds[i]:.6f}",
                        int(result.query.source_frames[j]),
                        int(result.query.timestamps_ns[j]),
                        f"{query_seconds[j]:.6f}",
                        f"{cost:.9f}" if np.isfinite(cost) else "",
                    )
                )

            times, mapped = path.mapped_query_time(result.reference, result.query)
            for index in range(times.size):
                value = mapped[index]
                mapping_rows.append(
                    (
                        result.direction_id,
                        path.method_id,
                        int(result.reference.source_frames[index]),
                        int(result.reference.timestamps_ns[index]),
                        f"{times[index]:.6f}",
                        f"{value:.6f}" if np.isfinite(value) else "",
                        "available" if np.isfinite(value) else "unavailable",
                    )
                )

            for name, value in sorted(result.diagnostics[path.method_id].items()):
                diagnostic_rows.append(
                    (
                        result.direction_id,
                        path.method_id,
                        name,
                        f"{value:.9f}" if np.isfinite(value) else "",
                    )
                )

            # Matched-time examples at frozen reference fractions, for human
            # review later.  These are evidence to inspect, not a claim.
            span = reference_seconds[-1] if reference_seconds.size else 0.0
            for fraction in EXAMPLE_FRACTIONS:
                target = fraction * span
                index = int(np.abs(reference_seconds - target).argmin())
                value = mapped[index]
                example_rows.append(
                    (
                        result.direction_id,
                        path.method_id,
                        f"{fraction:.2f}",
                        int(result.reference.source_frames[index]),
                        int(result.reference.timestamps_ns[index]),
                        f"{reference_seconds[index]:.6f}",
                        f"{value:.6f}" if np.isfinite(value) else "",
                        _query_frame_at(result, value),
                        "pending_human_correspondence_review",
                    )
                )

        for first, second, mean, maximum in method_agreement(
            result.paths, result.reference, result.query
        ):
            agreement_rows.append(
                (
                    result.direction_id,
                    first,
                    second,
                    f"{mean:.6f}" if np.isfinite(mean) else "",
                    f"{maximum:.6f}" if np.isfinite(maximum) else "",
                )
            )

    round_trip_rows: list[tuple[object, ...]] = []
    for direction_id, method_id, values in round_trips:
        for name, value in sorted(values.items()):
            round_trip_rows.append(
                (
                    direction_id,
                    method_id,
                    name,
                    f"{value:.9f}" if np.isfinite(value) else "",
                )
            )

    return (
        TableSpec(
            "configuration",
            "configuration.csv",
            ("setting_id", "value"),
            configuration_rows,
        ),
        TableSpec(
            "alignment_paths",
            "alignment_paths.csv",
            (
                "direction_id",
                "method_id",
                "step_index",
                "reference_source_frame",
                "reference_bag_timestamp_ns",
                "reference_elapsed_seconds",
                "query_source_frame",
                "query_bag_timestamp_ns",
                "query_elapsed_seconds",
                "step_cost",
            ),
            path_rows,
        ),
        TableSpec(
            "matched_times",
            "matched_times.csv",
            (
                "direction_id",
                "method_id",
                "reference_source_frame",
                "reference_bag_timestamp_ns",
                "reference_elapsed_seconds",
                "mapped_query_elapsed_seconds",
                "status",
            ),
            mapping_rows,
        ),
        TableSpec(
            "path_diagnostics",
            "path_diagnostics.csv",
            ("direction_id", "method_id", "metric_id", "value"),
            diagnostic_rows,
        ),
        TableSpec(
            "method_agreement",
            "method_agreement.csv",
            (
                "direction_id",
                "method_a",
                "method_b",
                "mean_absolute_difference_seconds",
                "max_absolute_difference_seconds",
            ),
            agreement_rows,
        ),
        TableSpec(
            "round_trip_consistency",
            "round_trip_consistency.csv",
            ("direction_id", "method_id", "metric_id", "value"),
            round_trip_rows,
        ),
        TableSpec(
            "matched_examples",
            "matched_examples.csv",
            (
                "direction_id",
                "method_id",
                "reference_fraction",
                "reference_source_frame",
                "reference_bag_timestamp_ns",
                "reference_elapsed_seconds",
                "mapped_query_elapsed_seconds",
                "mapped_query_source_frame",
                "review_status",
            ),
            example_rows,
        ),
        TableSpec(
            "cost_matrix",
            "cost_matrix.csv",
            (
                "direction_id",
                "reference_elapsed_seconds",
                "query_elapsed_seconds",
                "distance",
                "supported_dimensions",
            ),
            matrix_rows,
            unit_note=f"downsampled to {MATRIX_PUBLISH_HZ} Hz for readability",
        ),
    )


def _query_frame_at(result: DirectionResult, mapped_seconds: float) -> object:
    if not np.isfinite(mapped_seconds):
        return ""
    seconds = result.query.seconds
    index = int(np.abs(seconds - mapped_seconds).argmin())
    return int(result.query.source_frames[index])


_METHOD_STYLE = {
    "B0_equal_percentage": ("#7f7f7f", "--"),
    "B1_feature_nearest_neighbour": ("#ff7f0e", ":"),
    "B2_constrained_dtw": ("#1f77b4", "-"),
}


def _render(directions: list[DirectionResult]) -> dict[str, bytes]:
    def matrices(plt):
        figure, axes = plt.subplots(1, len(directions), figsize=(8.0 * len(directions), 7.2),
                                    squeeze=False)
        for column, result in enumerate(directions):
            axis = axes[0][column]
            reference_seconds = result.reference.seconds
            query_seconds = result.query.seconds
            image = axis.imshow(
                result.distance,
                origin="lower",
                aspect="auto",
                cmap="viridis",
                extent=(
                    float(query_seconds[0]),
                    float(query_seconds[-1]),
                    float(reference_seconds[0]),
                    float(reference_seconds[-1]),
                ),
            )
            figure.colorbar(image, ax=axis, label="masked feature distance")
            for path in result.paths:
                colour, style = _METHOD_STYLE[path.method_id]
                axis.plot(
                    query_seconds[path.query_indices],
                    reference_seconds[path.reference_indices],
                    linewidth=1.1,
                    linestyle=style,
                    color=colour,
                    label=path.method_id,
                )
            axis.set_title(f"Cost matrix and paths — {result.direction_id}")
            axis.set_xlabel(f"query time (s) — {result.query.recording_id}")
            axis.set_ylabel(f"reference time (s) — {result.reference.recording_id}")
            axis.legend(fontsize=8, loc="upper left")
        figure.tight_layout()
        return figure

    def mappings(plt):
        figure, axes = plt.subplots(len(directions), 1, figsize=(14, 5.0 * len(directions)),
                                    squeeze=False)
        for row, result in enumerate(directions):
            axis = axes[row][0]
            for path in result.paths:
                colour, style = _METHOD_STYLE[path.method_id]
                times, mapped = path.mapped_query_time(result.reference, result.query)
                axis.plot(times, mapped, linewidth=1.1, linestyle=style, color=colour,
                          label=path.method_id)
            axis.set_title(f"Mapped query time against reference time — {result.direction_id}")
            axis.set_xlabel("reference elapsed seconds")
            axis.set_ylabel("mapped query elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def departures(plt):
        figure, axes = plt.subplots(len(directions), 1, figsize=(14, 4.2 * len(directions)),
                                    squeeze=False)
        for row, result in enumerate(directions):
            axis = axes[row][0]
            query_span = result.query.seconds[-1]
            for path in result.paths:
                colour, style = _METHOD_STYLE[path.method_id]
                times, mapped = path.mapped_query_time(result.reference, result.query)
                uniform = times / times[-1] * query_span
                axis.plot(times, mapped - uniform, linewidth=1.0, linestyle=style,
                          color=colour, label=path.method_id)
            axis.axhline(0.0, color="#333333", linewidth=0.8)
            axis.set_title(
                f"Departure from equal-percentage time — {result.direction_id} "
                f"(positive: query is ahead of uniform)"
            )
            axis.set_xlabel("reference elapsed seconds")
            axis.set_ylabel("seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def expansion(plt):
        figure, axes = plt.subplots(1, 2, figsize=(14, 4.6), squeeze=False)
        for result in directions:
            for path in result.paths:
                if path.method_id == "B0_equal_percentage":
                    continue
                times, mapped = path.mapped_query_time(result.reference, result.query)
                usable = np.isfinite(mapped)
                if usable.sum() < 20:
                    continue
                t = times[usable]
                v = mapped[usable]
                window = 10
                slope = (v[window:] - v[:-window]) / np.maximum(t[window:] - t[:-window], 1e-9)
                axes[0][0].plot(t[window:], slope, linewidth=0.8,
                                label=f"{result.direction_id} {path.method_id}")
                axes[0][1].hist(slope, bins=80, histtype="step", density=True,
                                label=f"{result.direction_id} {path.method_id}")
        axes[0][0].axhline(1.0, color="#333333", linewidth=0.8)
        axes[0][0].set_title("Local path slope over a 1 s reference window")
        axes[0][0].set_xlabel("reference elapsed seconds")
        axes[0][0].set_ylabel("query seconds per reference second")
        axes[0][1].set_title("Local slope distribution")
        axes[0][1].set_xlabel("query seconds per reference second")
        for axis in (axes[0][0], axes[0][1]):
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=6)
        figure.tight_layout()
        return figure

    return {
        "01_cost_matrix_and_paths.png": _figure_bytes(matrices),
        "02_mapped_time.png": _figure_bytes(mappings),
        "03_departure_from_uniform.png": _figure_bytes(departures),
        "04_local_path_expansion.png": _figure_bytes(expansion),
    }


def run_alignment_baseline_experiment(
    conditioning_report: Path,
    report_root: Path,
    *,
    variant: str = SELECTED_VARIANT,
    require_clean_code: bool = True,
) -> tuple[Path, str]:
    """Run Experiment 6 over the accepted conditioned tables."""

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
    sequences = [
        build_sequence_features(item.recording_id, item.table_path, variant=variant)
        for item in authority.recordings
    ]
    if len(sequences) != 2:
        raise ValueError("Experiment 6 compares exactly two complete recordings")
    sequences.sort(key=lambda item: item.recording_id)
    first, second = sequences

    directions = [run_direction(first, second), run_direction(second, first)]
    round_trips = [
        (directions[0].direction_id, method_id, round_trip_error(*directions, method_id))
        for method_id in ("B0_equal_percentage", "B1_feature_nearest_neighbour",
                          "B2_constrained_dtw")
    ]

    tables = build_tables(directions, round_trips)
    figures = _render(directions)

    semantic = {
        "authorization": {
            "temporal_alignment_authorized": True,
            "authorized_by": "project owner session instruction, 2026-09-10",
            "upstream_conditioning_declares_dtw_authorized": False,
            "note": (
                "the conditioning generation is measurement-only evidence and is not "
                "modified here; alignment is authorized at the experiment level"
            ),
            "form_or_quality_assessment_authorized": False,
            "scoring_authorized": False,
        },
        "configuration": {
            "alignment_hz": ALIGNMENT_HZ,
            "band_fraction": BAND_FRACTION,
            "dtw_policy": DTW_POLICY,
            "feature_version": FEATURE_VERSION,
            "feature_labels": list(first.labels),
            "method_ids": [
                "B0_equal_percentage",
                "B1_feature_nearest_neighbour",
                "B2_constrained_dtw",
            ],
            "method_version": _METHOD_VERSION,
            "parameters_frozen_before_scoring": True,
            "representation_variant": variant,
            "schema_version": _SCHEMA_VERSION,
        },
        "evaluation_status": {
            "semantic_correspondence_accuracy": "pending_human_anchor_review",
            "structural_diagnostics": "reported",
        },
        "input": {
            "conditioning_generation_token": authority.generation_token,
            "recording_ids": [item.recording_id for item in sequences],
            "representation_decision_token": (
                "f850d57cfd4b85116c4b717d28df0a3d998a585b2b3bdcc020e8acfa7cac51bb"
            ),
        },
        "limitations": [
            "both_recordings_are_accepted_references",
            "lower_cost_does_not_mean_better_performance",
            "no_human_correspondence_anchors_exist",
            "projected_two_dimensional_geometry",
        ],
        "producing_commit": producing_commit,
        "runtime_environment": _runtime_environment(),
        "summary": {
            result.direction_id: {
                "reference_points": int(len(result.reference)),
                "query_points": int(len(result.query)),
                "seconds": round(result.seconds, 3),
                "methods": {
                    method_id: {
                        name: (round(value, 6) if np.isfinite(value) else None)
                        for name, value in sorted(values.items())
                    }
                    for method_id, values in result.diagnostics.items()
                },
            }
            for result in directions
        },
        "tables": {
            table.role: {
                "columns": list(table.columns),
                "filename": table.filename,
                "row_count": len(table.rows),
            }
            for table in tables
        },
    }

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-alignment-baseline"
    return publish_generation(
        report_root=Path(report_root),
        run_id=run_id,
        title="Transparent Cross-Recording Alignment Baselines (Experiment 6)",
        scope=(
            "temporal correspondence between two accepted reference recordings by "
            "equal-percentage time, feature nearest neighbour, and constrained DTW; "
            "no quality assessment and no scoring."
        ),
        semantic=semantic,
        tables=tables,
        figures=figures,
        started_utc=started_utc,
        runtime_duration_seconds=time.monotonic() - started,
    )


def alignment_baseline_cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-alignment-baseline")
    parser.add_argument("--conditioning-report", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, default=Path("reports/alignment_baseline"))
    parser.add_argument("--variant", default=SELECTED_VARIANT)
    parser.add_argument("--allow-dirty-code", action="store_true")
    arguments = parser.parse_args(argv)

    try:
        path, token = run_alignment_baseline_experiment(
            arguments.conditioning_report,
            arguments.report_root,
            variant=arguments.variant,
            require_clean_code=not arguments.allow_dirty_code,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "event": "alignment_baseline_failed",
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
                "event": "alignment_baseline_complete",
                "generation_token": token,
                "report_path": str(path / "experiment.json"),
                "run_id": path.name,
            },
            sort_keys=True,
        )
    )
    return 0
