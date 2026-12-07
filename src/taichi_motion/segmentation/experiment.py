"""Experiment 5B driver: segment, compare, prepare review, publish."""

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

from ..alignment.evidence import PublishedGeneration, latest_generation, read_generation
from ..alignment.reference_scope import (
    ENERGY_MINIMUM_FACTOR,
    ENERGY_REFRACTORY_SECONDS,
    FIXED_WINDOW_SECONDS,
    RecordingSignals,
    detect_energy_change,
    detect_energy_minima,
    fixed_windows,
    read_experiment_two_signals,
)
from ..analysis.generation import publish_generation
from ..analysis.motion_features import SELECTED_VARIANT
from ..analysis.representation_experiment import verify_reproducible_code_state
from .changepoint import (
    KERNEL_CITATION,
    KERNEL_PENALTY_WEIGHT,
    PELT_CITATION,
    PELT_PENALTY_KAPPA,
)
from .comparison import (
    AGREEMENT_TOLERANCES,
    ANALYSIS_HZ,
    CONSENSUS_METHODS,
    MINIMUM_SEGMENT_SECONDS,
    REVIEW_GROUPING_SECONDS,
    RecordingSegmentation,
    agreement_matrix,
    build_tables,
    consensus_boundaries,
    review_candidates,
    segment_recording,
)

__all__ = ["run_segmentation_experiment", "segmentation_cli"]

_SCHEMA_VERSION = "segmentation_comparison_v1"
_METHOD_VERSION = "segmentation_method_comparison_v1"
_SCOPE_RELATIVE = Path("docs/experiment_roadmap.md")
_FIGURE_DPI = 160

#: Frozen sensitivity neighbourhoods.  Declared before any real recording was
#: segmented; they measure stability, they do not search for a better answer.
FIXED_WINDOW_SWEEP = (10.0, 15.0, 20.0)
ENERGY_FACTOR_SWEEP = (0.5, 0.6, 0.7)
ENERGY_REFRACTORY_SWEEP = (3.0, 4.0, 5.0)
PELT_KAPPA_SWEEP = (0.5, 1.0, 2.0)
KERNEL_WEIGHT_SWEEP = (1.0, 2.0, 5.0)

#: Selection rule for the presentation example, frozen before any segmentation
#: was inspected: the first fully supported 30 s window of the first recording
#: in authority order.  It is not chosen for producing a pleasing result.
EXAMPLE_WINDOW_SECONDS = 30.0
EXAMPLE_RULE = (
    "first fully supported 30.0 s window of the first recording in authority "
    "order; declared before any segmentation output was examined"
)

_METHOD_COLOURS = {
    "S0_whole_sequence": "#7f7f7f",
    "S1_fixed_duration": "#ff7f0e",
    "S2_energy_minima": "#2ca02c",
    "S3_energy_change": "#d62728",
    "S4_pelt_angles": "#1f77b4",
    "S5_kernel_angles": "#9467bd",
}
_METHOD_ORDER = tuple(_METHOD_COLOURS)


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


def read_experiment_two_angles(
    generation: PublishedGeneration,
) -> dict[str, dict[int, list[float]]]:
    """Read published joint angles as ``recording -> frame -> ordered angles``."""

    order: list[str] = []
    collected: dict[str, dict[int, dict[str, float]]] = {}
    for row in generation.table("joint_angles.csv"):
        feature = row["feature_id"]
        if feature not in order:
            order.append(feature)
        value = float(row["angle_degrees"]) if row["status"] == "available" else np.nan
        collected.setdefault(row["recording_id"], {}).setdefault(
            int(row["source_frame"]), {}
        )[feature] = value

    result: dict[str, dict[int, list[float]]] = {}
    for recording, frames in collected.items():
        result[recording] = {
            frame: [values.get(name, np.nan) for name in order]
            for frame, values in frames.items()
        }
    return result


def _sensitivity_rows(
    signals: RecordingSignals,
    angles: Mapping[int, list[float]],
    primary: RecordingSegmentation,
) -> list[tuple[object, ...]]:
    """Boundary count and displacement under each frozen perturbation."""

    rows: list[tuple[object, ...]] = []

    def compare(method_id: str, parameter_id: str, value: float, seconds, role: str) -> None:
        baseline = np.asarray(primary.by_method(method_id).seconds, dtype=np.float64)
        current = np.asarray(sorted(seconds), dtype=np.float64)
        if baseline.size and current.size:
            shift = float(
                np.median(np.abs(current[:, None] - baseline[None, :]).min(axis=1))
            )
            matched = float(
                (np.abs(baseline[:, None] - current[None, :]).min(axis=1) <= 0.5).mean()
            )
        else:
            shift, matched = float("nan"), float("nan")
        rows.append(
            (
                signals.recording_id,
                method_id,
                parameter_id,
                f"{value:.3f}",
                len(current),
                f"{shift:.6f}" if np.isfinite(shift) else "",
                f"{matched:.6f}" if np.isfinite(matched) else "",
                role,
            )
        )

    seconds = signals.seconds
    for width in FIXED_WINDOW_SWEEP:
        result = fixed_windows(signals, window_seconds=width)
        interior = [
            float(seconds[i])
            for i in result.indices.tolist()
            if 0 < int(i) < seconds.size - 1
        ]
        compare(
            "S1_fixed_duration",
            "window_seconds",
            width,
            interior,
            "primary" if width == FIXED_WINDOW_SECONDS else "sweep",
        )

    for factor in ENERGY_FACTOR_SWEEP:
        result = detect_energy_minima(signals, minimum_factor=factor)
        interior = [
            float(seconds[i])
            for i in result.indices.tolist()
            if 0 < int(i) < seconds.size - 1
        ]
        compare(
            "S2_energy_minima",
            "minimum_factor",
            factor,
            interior,
            "primary" if factor == ENERGY_MINIMUM_FACTOR else "sweep",
        )

    for refractory in ENERGY_REFRACTORY_SWEEP:
        result = detect_energy_change(signals, refractory_seconds=refractory)
        interior = [
            float(seconds[i])
            for i in result.indices.tolist()
            if 0 < int(i) < seconds.size - 1
        ]
        compare(
            "S3_energy_change",
            "refractory_seconds",
            refractory,
            interior,
            "primary" if refractory == ENERGY_REFRACTORY_SECONDS else "sweep",
        )

    for kappa in PELT_KAPPA_SWEEP:
        result = segment_recording(signals, angles, pelt_kappa=kappa)
        compare(
            "S4_pelt_angles",
            "penalty_kappa",
            kappa,
            result.by_method("S4_pelt_angles").seconds,
            "primary" if kappa == PELT_PENALTY_KAPPA else "sweep",
        )

    for weight in KERNEL_WEIGHT_SWEEP:
        result = segment_recording(signals, angles, kernel_weight=weight)
        compare(
            "S5_kernel_angles",
            "penalty_weight",
            weight,
            result.by_method("S5_kernel_angles").seconds,
            "primary" if weight == KERNEL_PENALTY_WEIGHT else "sweep",
        )

    return rows


def _example_window(segmentation: RecordingSegmentation) -> tuple[float, float]:
    """First fully supported window of the declared length; see EXAMPLE_RULE."""

    grid = segmentation.grid_seconds
    energy = segmentation.energy
    angles = segmentation.angles
    supported = np.isfinite(energy) & np.isfinite(angles).all(axis=1)
    width = EXAMPLE_WINDOW_SECONDS
    for index in range(grid.size):
        start = float(grid[index])
        if start + width > segmentation.duration_seconds:
            break
        window = (grid >= start) & (grid <= start + width)
        if supported[window].all():
            return start, start + width
    return 0.0, min(width, segmentation.duration_seconds)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _render(
    segmentations: list[RecordingSegmentation],
    sensitivity: list[tuple[object, ...]],
    example: tuple[str, float, float],
) -> dict[str, bytes]:
    def overview(plt):
        figure, axes = plt.subplots(
            len(segmentations), 1, figsize=(16, 6.0 * len(segmentations)), squeeze=False
        )
        for row, item in enumerate(segmentations):
            axis = axes[row][0]
            axis.plot(
                item.grid_seconds,
                item.energy,
                linewidth=0.6,
                color="#4472c4",
                alpha=0.85,
                label="motion energy (E2)",
            )
            finite = item.energy[np.isfinite(item.energy)]
            top = float(finite.max()) if finite.size else 1.0
            for lane, method_id in enumerate(_METHOD_ORDER):
                boundaries = item.by_method(method_id)
                height = top * (1.08 + 0.085 * lane)
                colour = _METHOD_COLOURS[method_id]
                label = f"{method_id} (n={len(boundaries.seconds)})"
                if boundaries.seconds:
                    axis.plot(
                        list(boundaries.seconds),
                        [height] * len(boundaries.seconds),
                        marker="|",
                        markersize=12,
                        linestyle="none",
                        color=colour,
                        label=label,
                    )
                else:
                    axis.plot([], [], marker="|", linestyle="none", color=colour, label=label)
            axis.set_title(f"Candidate boundaries over motion energy — {item.recording_id}")
            axis.set_xlabel("seconds from first bag timestamp")
            axis.set_ylabel("pelvis_scale/s")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7, ncol=4, loc="upper left")
        figure.tight_layout()
        return figure

    def agreement(plt):
        figure, axes = plt.subplots(
            len(segmentations),
            len(AGREEMENT_TOLERANCES),
            figsize=(5.4 * len(AGREEMENT_TOLERANCES), 4.8 * len(segmentations)),
            squeeze=False,
        )
        names = [m for m in _METHOD_ORDER if m != "S0_whole_sequence"]
        for row, item in enumerate(segmentations):
            for column, tolerance in enumerate(AGREEMENT_TOLERANCES):
                matrix = agreement_matrix(item, tolerance, methods=names)
                values = np.array(
                    [[matrix[(a, b)][2] for b in names] for a in names], dtype=np.float64
                )
                axis = axes[row][column]
                image = axis.imshow(values, vmin=0.0, vmax=1.0, cmap="YlGnBu")
                axis.set_xticks(range(len(names)))
                axis.set_yticks(range(len(names)))
                axis.set_xticklabels(names, rotation=45, ha="right", fontsize=6)
                axis.set_yticklabels(names, fontsize=6)
                for i in range(len(names)):
                    for j in range(len(names)):
                        if np.isfinite(values[i, j]):
                            axis.text(
                                j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                                fontsize=6,
                                color="white" if values[i, j] > 0.55 else "black",
                            )
                axis.set_title(
                    f"{item.recording_id} — ±{tolerance:.2f} s", fontsize=8
                )
                axis.set_ylabel("fraction of row's boundaries matched", fontsize=6)
                figure.colorbar(image, ax=axis, fraction=0.046)
        figure.tight_layout()
        return figure

    def durations(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 5.0), squeeze=False)
        width = 0.38
        positions = np.arange(len(_METHOD_ORDER), dtype=np.float64)
        for offset, item in enumerate(segmentations):
            counts = [
                len(item.by_method(m).segments(item.duration_seconds))
                for m in _METHOD_ORDER
            ]
            axes[0][0].bar(
                positions + (offset - 0.5) * width, counts, width=width,
                label=item.recording_id,
            )
        axes[0][0].set_xticks(positions)
        axes[0][0].set_xticklabels(_METHOD_ORDER, rotation=30, ha="right", fontsize=8)
        axes[0][0].set_ylabel("proposed segments")
        axes[0][0].set_title("Segment count by method")
        axes[0][0].legend(fontsize=8)

        labels: list[str] = []
        series: list[np.ndarray] = []
        for method_id in _METHOD_ORDER:
            pooled: list[float] = []
            for item in segmentations:
                pooled.extend(
                    stop - start
                    for start, stop in item.by_method(method_id).segments(
                        item.duration_seconds
                    )
                )
            if pooled:
                labels.append(method_id)
                series.append(np.asarray(pooled))
        if series:
            axes[0][1].boxplot(series, tick_labels=labels)
        axes[0][1].axhline(
            MINIMUM_SEGMENT_SECONDS, color="#d62728", linestyle="--", linewidth=1.0,
            label=f"minimum {MINIMUM_SEGMENT_SECONDS} s",
        )
        axes[0][1].set_yscale("log")
        axes[0][1].set_ylabel("segment duration (s, log)")
        axes[0][1].set_title("Segment durations (both recordings pooled)")
        axes[0][1].tick_params(axis="x", rotation=30, labelsize=8)
        axes[0][1].legend(fontsize=8)
        for axis in (axes[0][0], axes[0][1]):
            axis.grid(True, linewidth=0.35, alpha=0.35, axis="y")
        figure.tight_layout()
        return figure

    def sensitivity_figure(plt):
        families = [
            ("S1_fixed_duration", "window_seconds", FIXED_WINDOW_SECONDS),
            ("S2_energy_minima", "minimum_factor", ENERGY_MINIMUM_FACTOR),
            ("S3_energy_change", "refractory_seconds", ENERGY_REFRACTORY_SECONDS),
            ("S4_pelt_angles", "penalty_kappa", PELT_PENALTY_KAPPA),
            ("S5_kernel_angles", "penalty_weight", KERNEL_PENALTY_WEIGHT),
        ]
        figure, axes = plt.subplots(2, len(families), figsize=(4.0 * len(families), 8.0),
                                    squeeze=False)
        for column, (method_id, parameter_id, primary) in enumerate(families):
            for item in segmentations:
                rows = [
                    r for r in sensitivity
                    if r[0] == item.recording_id and r[1] == method_id
                    and r[2] == parameter_id
                ]
                rows.sort(key=lambda r: float(r[3]))
                values = [float(r[3]) for r in rows]
                axes[0][column].plot(
                    values, [int(r[4]) for r in rows], marker="o", label=item.recording_id
                )
                axes[1][column].plot(
                    values,
                    [float(r[5]) if r[5] else np.nan for r in rows],
                    marker="o",
                    label=item.recording_id,
                )
            for axis, ylabel in (
                (axes[0][column], "boundary count"),
                (axes[1][column], "median shift vs primary (s)"),
            ):
                axis.axvline(primary, color="#333333", linestyle="--", linewidth=0.9)
                axis.set_xlabel(parameter_id)
                axis.set_ylabel(ylabel)
                axis.grid(True, linewidth=0.35, alpha=0.35)
                axis.legend(fontsize=6)
            axes[0][column].set_title(f"{method_id}\n(dashed = frozen primary)", fontsize=8)
        figure.tight_layout()
        return figure

    def hierarchy(plt):
        figure, axes = plt.subplots(
            len(segmentations), 1, figsize=(16, 4.4 * len(segmentations)), squeeze=False
        )
        for row, item in enumerate(segmentations):
            axis = axes[row][0]
            coarse = item.by_method("S2_energy_minima")
            edges = [0.0, *coarse.seconds, item.duration_seconds]
            for index, (start, stop) in enumerate(
                zip(edges[:-1], edges[1:], strict=True)
            ):
                axis.axvspan(
                    start, stop,
                    color="#2ca02c" if index % 2 == 0 else "#a8ddb5",
                    alpha=0.20,
                )
            axis.plot(item.grid_seconds, item.energy, linewidth=0.6, color="#4472c4")
            finite = item.energy[np.isfinite(item.energy)]
            top = float(finite.max()) if finite.size else 1.0
            for lane, method_id in enumerate(
                ("S3_energy_change", "S4_pelt_angles", "S5_kernel_angles")
            ):
                inner = item.by_method(method_id)
                if inner.seconds:
                    axis.plot(
                        list(inner.seconds),
                        [top * (1.06 + 0.08 * lane)] * len(inner.seconds),
                        marker="|", markersize=12, linestyle="none",
                        color=_METHOD_COLOURS[method_id],
                        label=f"{method_id} (n={len(inner.seconds)})",
                    )
            axis.set_title(
                f"Coarse S2 regions with finer subdivisions — {item.recording_id} "
                f"(shading = S2 segments)"
            )
            axis.set_xlabel("seconds from first bag timestamp")
            axis.set_ylabel("pelvis_scale/s")
            axis.legend(fontsize=7, ncol=3, loc="upper left")
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    def review(plt):
        figure, axes = plt.subplots(
            len(segmentations), 1, figsize=(16, 4.2 * len(segmentations)), squeeze=False
        )
        for row, item in enumerate(segmentations):
            axis = axes[row][0]
            axis.plot(item.grid_seconds, item.energy, linewidth=0.6, color="#4472c4",
                      alpha=0.8)
            finite = item.energy[np.isfinite(item.energy)]
            top = float(finite.max()) if finite.size else 1.0
            candidates = review_candidates(item)
            for candidate in candidates:
                seconds = float(candidate["seconds"])
                support = int(candidate["support"])
                axis.axvspan(
                    float(candidate["context_start_seconds"]),
                    float(candidate["context_end_seconds"]),
                    color="#d62728", alpha=0.10,
                )
                axis.axvline(seconds, color="#d62728", linewidth=0.9)
                axis.text(
                    seconds, top * (1.02 + 0.06 * (support - 2)),
                    f"#{candidate['rank']}·{support}",
                    fontsize=6, rotation=90, color="#d62728",
                )
            axis.set_title(
                f"Review candidates (all pending) — {item.recording_id}, "
                f"n={len(candidates)}; label is rank·supporting methods"
            )
            axis.set_xlabel("seconds from first bag timestamp")
            axis.set_ylabel("pelvis_scale/s")
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    def example_figure(plt):
        recording_id, start, stop = example
        item = next(s for s in segmentations if s.recording_id == recording_id)
        figure, axes = plt.subplots(2, 1, figsize=(15, 8.4), squeeze=False,
                                    sharex=True)
        window = (item.grid_seconds >= start) & (item.grid_seconds <= stop)
        axes[0][0].plot(
            item.grid_seconds[window], item.energy[window], linewidth=1.0, color="#4472c4"
        )
        finite = item.energy[window]
        finite = finite[np.isfinite(finite)]
        top = float(finite.max()) if finite.size else 1.0
        for lane, method_id in enumerate(_METHOD_ORDER):
            inside = [s for s in item.by_method(method_id).seconds if start <= s <= stop]
            colour = _METHOD_COLOURS[method_id]
            label = f"{method_id} (n={len(inside)} in window)"
            if inside:
                axes[0][0].plot(
                    inside, [top * (1.08 + 0.085 * lane)] * len(inside),
                    marker="|", markersize=13, linestyle="none", color=colour, label=label,
                )
                for value in inside:
                    axes[1][0].axvline(value, color=colour, linewidth=0.8, alpha=0.7)
            else:
                axes[0][0].plot([], [], marker="|", linestyle="none", color=colour,
                                label=label)
        axes[0][0].set_title(
            f"{EXAMPLE_WINDOW_SECONDS:.0f} s example — {recording_id}, "
            f"{start:.1f}-{stop:.1f} s (window chosen by a rule frozen in advance)"
        )
        axes[0][0].set_ylabel("pelvis_scale/s")
        axes[0][0].legend(fontsize=7, ncol=3, loc="upper left")

        for column in range(item.angles.shape[1]):
            axes[1][0].plot(
                item.grid_seconds[window], item.angles[window, column], linewidth=0.8
            )
        axes[1][0].set_title("Projected joint angles over the same window")
        axes[1][0].set_xlabel("seconds from first bag timestamp")
        axes[1][0].set_ylabel("degrees")
        for axis in (axes[0][0], axes[1][0]):
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    def normalized(plt):
        figure, axes = plt.subplots(2, 1, figsize=(15, 8.0), squeeze=False)
        for item in segmentations:
            for method_id in ("S2_energy_minima", "S3_energy_change",
                              "S4_pelt_angles", "S5_kernel_angles"):
                fractions = [
                    s / item.duration_seconds for s in item.by_method(method_id).seconds
                ]
                if not fractions:
                    continue
                axes[0][0].plot(
                    fractions,
                    [f"{item.recording_id[-6:]}·{method_id[:2]}"] * len(fractions),
                    marker="|", markersize=10, linestyle="none",
                    color=_METHOD_COLOURS[method_id],
                )
        axes[0][0].set_title(
            "Normalized-progress structural comparison — NOT semantic correspondence"
        )
        axes[0][0].set_xlabel("normalized progress through the recording (0-1)")
        axes[0][0].tick_params(axis="y", labelsize=7)

        bins = np.linspace(0.0, 1.0, 21)
        for item in segmentations:
            pooled = []
            for method_id in CONSENSUS_METHODS:
                pooled.extend(
                    s / item.duration_seconds for s in item.by_method(method_id).seconds
                )
            axes[1][0].hist(
                pooled, bins=bins, histtype="step", linewidth=1.4, label=item.recording_id
            )
        axes[1][0].set_title("Boundary density in normalized progress (voting methods)")
        axes[1][0].set_xlabel("normalized progress through the recording (0-1)")
        axes[1][0].set_ylabel("boundary count")
        axes[1][0].legend(fontsize=8)
        for axis in (axes[0][0], axes[1][0]):
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    return {
        "01_segmentation_overview.png": _figure_bytes(overview),
        "02_agreement_matrix.png": _figure_bytes(agreement),
        "03_segment_durations.png": _figure_bytes(durations),
        "04_parameter_sensitivity.png": _figure_bytes(sensitivity_figure),
        "05_coarse_fine_hierarchy.png": _figure_bytes(hierarchy),
        "06_review_candidates.png": _figure_bytes(review),
        "07_thirty_second_example.png": _figure_bytes(example_figure),
        "08_normalized_progress.png": _figure_bytes(normalized),
    }


def run_segmentation_experiment(
    motion_features_generation: Path,
    self_similarity_generation: Path,
    reference_scope_generation: Path,
    report_root: Path,
    *,
    project_root: Path | None = None,
    require_clean_code: bool = True,
) -> tuple[Path, str]:
    """Run Experiment 5B over the published Experiment 2, 3 and 5 generations."""

    started = time.monotonic()
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    features_root = Path(motion_features_generation).resolve()
    root = (
        Path(project_root).resolve()
        if project_root is not None
        else next(
            ancestor.parent
            for ancestor in (features_root, *features_root.parents)
            if ancestor.name == "reports"
        )
    )

    producing_commit = "unverified"
    if require_clean_code:
        producing_commit = verify_reproducible_code_state(root, root / _SCOPE_RELATIVE)

    features = read_generation(features_root)
    similarity = read_generation(Path(self_similarity_generation))
    scope = read_generation(Path(reference_scope_generation))

    signals = read_experiment_two_signals(features)
    angles = read_experiment_two_angles(features)

    ordered_ids = sorted(signals)
    segmentations = [
        segment_recording(signals[recording_id], angles.get(recording_id, {}))
        for recording_id in ordered_ids
    ]

    sensitivity: list[tuple[object, ...]] = []
    for recording_id, segmentation in zip(ordered_ids, segmentations, strict=True):
        sensitivity.extend(
            _sensitivity_rows(
                signals[recording_id], angles.get(recording_id, {}), segmentation
            )
        )

    start, stop = _example_window(segmentations[0])
    example = (segmentations[0].recording_id, start, stop)

    tables = build_tables(segmentations, sensitivity)
    figures = _render(segmentations, sensitivity, example)

    semantic = {
        "authorization": {
            "segmentation_proposal_only": True,
            "semantic_phase_labels_authorized": False,
            "cross_recording_correspondence_authorized": False,
            "form_or_quality_assessment_authorized": False,
            "uses_tcc_or_alignment_output": False,
        },
        "configuration": {
            "agreement_tolerances_seconds": list(AGREEMENT_TOLERANCES),
            "analysis_hz": ANALYSIS_HZ,
            "consensus_methods": list(CONSENSUS_METHODS),
            "example_window_rule": EXAMPLE_RULE,
            "kernel_penalty_weight": KERNEL_PENALTY_WEIGHT,
            "method_ids": list(_METHOD_ORDER),
            "method_version": _METHOD_VERSION,
            "minimum_segment_seconds": MINIMUM_SEGMENT_SECONDS,
            "parameters_frozen_before_inspection": True,
            "pelt_penalty_kappa": PELT_PENALTY_KAPPA,
            "representation_variant": SELECTED_VARIANT,
            "review_grouping_seconds": REVIEW_GROUPING_SECONDS,
            "schema_version": _SCHEMA_VERSION,
        },
        "example_window": {
            "recording_id": example[0],
            "start_seconds": round(example[1], 6),
            "end_seconds": round(example[2], 6),
            "selection_rule": EXAMPLE_RULE,
        },
        "input": {
            "motion_features_generation_token": features.generation_token,
            "motion_features_run_id": features.run_id,
            "recording_ids": ordered_ids,
            "reference_scope_generation_token": scope.generation_token,
            "reference_scope_run_id": scope.run_id,
            "self_similarity_generation_token": similarity.generation_token,
            "self_similarity_run_id": similarity.run_id,
        },
        "limitations": [
            "boundaries_are_candidates_not_semantic_phases",
            "inter_method_agreement_is_not_segmentation_accuracy",
            "equal_counts_across_recordings_are_not_correspondence",
            "pelt_l2_cost_cannot_represent_a_variance_only_change",
            "no_human_boundary_review_exists_yet",
        ],
        "literature": {
            "kernel": KERNEL_CITATION,
            "pelt": PELT_CITATION,
            "reviewed_not_implemented": (
                "Zhou, F., De la Torre, F. and Hodgins, J.K. (2013). Hierarchical "
                "Aligned Cluster Analysis for Temporal Clustering of Human Motion. "
                "IEEE TPAMI 35(3):582-596."
            ),
        },
        "producing_commit": producing_commit,
        "runtime_environment": _runtime_environment(),
        "summary": _summary(segmentations),
        "tables": {
            table.role: {
                "columns": list(table.columns),
                "filename": table.filename,
                "row_count": len(table.rows),
            }
            for table in tables
        },
    }

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-segmentation-comparison"
    return publish_generation(
        report_root=Path(report_root),
        run_id=run_id,
        title="Segmentation Method Comparison and Review Preparation (Experiment 5B)",
        scope=(
            "candidate temporal segmentation of two complete reference recordings by "
            "six methods, with inter-method agreement and a pending human-review "
            "packet; no semantic labels, no correspondence, no quality assessment."
        ),
        semantic=semantic,
        tables=tables,
        figures=figures,
        started_utc=started_utc,
        runtime_duration_seconds=time.monotonic() - started,
    )


def _summary(segmentations) -> Mapping[str, object]:
    digest: dict[str, object] = {}
    for item in segmentations:
        methods = {}
        for method_id in _METHOD_ORDER:
            boundaries = item.by_method(method_id)
            spans = boundaries.segments(item.duration_seconds)
            lengths = np.asarray([b - a for a, b in spans], dtype=np.float64)
            methods[method_id] = {
                "boundary_count": len(boundaries.seconds),
                "segment_count": len(spans),
                "median_duration_seconds": (
                    round(float(np.median(lengths)), 6) if lengths.size else None
                ),
                "minimum_duration_seconds": (
                    round(float(lengths.min()), 6) if lengths.size else None
                ),
                "status": boundaries.status,
            }
        grouped = consensus_boundaries(item)
        digest[item.recording_id] = {
            "duration_seconds": round(item.duration_seconds, 6),
            "grid_points": int(item.grid_seconds.size),
            "methods": methods,
            "consensus_groups": len(grouped),
            "consensus_support_2_or_more": sum(
                1 for g in grouped if int(g["support"]) >= 2
            ),
            "consensus_support_3_or_more": sum(
                1 for g in grouped if int(g["support"]) >= 3
            ),
            "review_candidates": len(review_candidates(item)),
        }
    return digest


def segmentation_cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-segmentation")
    parser.add_argument("--motion-features-generation", type=Path, default=None)
    parser.add_argument("--self-similarity-generation", type=Path, default=None)
    parser.add_argument("--reference-scope-generation", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--report-root", type=Path, default=Path("reports/segmentation_comparison")
    )
    parser.add_argument("--allow-dirty-code", action="store_true")
    arguments = parser.parse_args(argv)

    root = arguments.project_root.resolve()
    features = arguments.motion_features_generation or latest_generation(
        root / "reports" / "motion_features", "-motion-features"
    )
    similarity = arguments.self_similarity_generation or latest_generation(
        root / "reports" / "self_similarity", "-self-similarity"
    )
    scope = arguments.reference_scope_generation or latest_generation(
        root / "reports" / "reference_scope", "-reference-scope"
    )

    try:
        path, token = run_segmentation_experiment(
            features,
            similarity,
            scope,
            arguments.report_root,
            project_root=root,
            require_clean_code=not arguments.allow_dirty_code,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "event": "segmentation_comparison_failed",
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
                "event": "segmentation_comparison_complete",
                "generation_token": token,
                "report_path": str(path / "experiment.json"),
                "run_id": path.name,
            },
            sort_keys=True,
        )
    )
    return 0
