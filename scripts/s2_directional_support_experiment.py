"""Run the 2-D S2 directional-support segmentation experiment.

The method keeps the project's frozen S2 energy-minimum detector as its
anchor, then uses body-centred 2-D elbow and wrist trajectories to refine each
candidate boundary.  It deliberately does not use depth or make a 3-D claim.

For every S2 candidate, the script searches a short time window around the
candidate for the strongest change in the arm velocity vector.  The S2
candidate is moved to that arm event only when the event is above a
recording-relative threshold.  If no sufficiently strong arm event exists,
the original S2 boundary is retained and marked ``s2_only`` in the output.

The inputs are the already-published Experiment 2 motion-energy generation
and the conditioned ``normalized_image_w9`` pose tables.  Derivatives use the
original bag sensor timestamps; no uniform resampling is performed.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from taichi_motion.alignment.evidence import read_generation
from taichi_motion.alignment.reference_scope import (
    BoundarySet,
    RecordingSignals,
    detect_energy_change,
    detect_energy_minima,
    read_experiment_two_signals,
)
from taichi_motion.analysis.motion_features import read_variant_frames


DEFAULT_FEATURES_GENERATION = Path(
    "reports/motion_features/generations/"
    "20260909T175432.410359Z-motion-features"
)
DEFAULT_CONDITIONING_GENERATION = Path(
    "experiments/03_pose_conditioning/runs/"
    "20260910T071054.335982Z-pose-conditioning"
)
DEFAULT_OUTPUT_ROOT = Path("reports/segmentation_s2_directional_support")
DEFAULT_VARIANT = "normalized_image_w9"

S2_DEFAULT_CONFIG = {
    "smoothing_seconds": 1.0,
    "minimum_factor": 0.60,
    "refractory_seconds": 4.0,
}

S2_DIRECTIONAL_CONFIG = {
    "support_window_seconds": 0.75,
    "support_quantile": 0.80,
    "minimum_segment_duration_seconds": 2.0,
    "maximum_derivative_interval_multiples": 5.0,
}

S3_CONFIG = {
    "smoothing_seconds": 1.0,
    "quantile": 0.90,
    "refractory_seconds": 4.0,
}

# MediaPipe pose indices used by the repository's canonical schema.
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

ARM_JOINTS = (LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST)
ARM_JOINT_NAMES = (
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)


@dataclass(frozen=True)
class DirectionalArmSignals:
    """2-D body-centred arm derivatives on one recording's native time grid."""

    source_frames: np.ndarray
    timestamps_ns: np.ndarray
    body_coordinates: np.ndarray  # (frames, 4 arm joints, lateral/vertical)
    lateral_velocity: np.ndarray  # (frames, 4 arm joints)
    vertical_velocity: np.ndarray  # (frames, 4 arm joints)
    arm_change: np.ndarray  # (frames,), velocity-vector change magnitude
    coordinate_space: str
    maximum_derivative_interval_seconds: float


@dataclass(frozen=True)
class BoundaryDecision:
    """Traceability for one retained directional-support boundary."""

    anchor_index: int
    final_index: int
    anchor_seconds: float
    final_seconds: float
    arm_change_score: float
    supported: bool
    operation: str


@dataclass(frozen=True)
class DirectionalBoundaryResult:
    boundaries: BoundarySet
    base_boundaries: BoundarySet
    decisions: tuple[BoundaryDecision, ...]
    support_threshold: float


def _boundary_seconds(signals: RecordingSignals, result: BoundarySet) -> list[float]:
    """Convert native frame indices to elapsed sensor time."""

    seconds = signals.seconds
    return [float(seconds[int(index)]) for index in result.indices.tolist()]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _central_difference(
    values: np.ndarray,
    timestamps_ns: np.ndarray,
    *,
    maximum_interval_seconds: float | None = None,
) -> np.ndarray:
    """Central difference for ``(frames, joints, 2)`` values and native time."""

    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 3 or values.shape[-1] != 2:
        raise ValueError("values must have shape (frames, joints, 2)")

    output = np.full_like(values, np.nan, dtype=np.float64)
    if values.shape[0] < 3:
        return output

    seconds = np.asarray(timestamps_ns, dtype=np.float64) / 1e9
    previous = values[:-2]
    following = values[2:]
    back_dt = seconds[1:-1] - seconds[:-2]
    forward_dt = seconds[2:] - seconds[1:-1]
    span = seconds[2:] - seconds[:-2]
    valid = (
        (back_dt > 0.0)
        & (forward_dt > 0.0)
        & (span > 0.0)
        & np.isfinite(previous).all(axis=(1, 2))
        & np.isfinite(following).all(axis=(1, 2))
    )
    if maximum_interval_seconds is not None:
        valid &= (back_dt <= maximum_interval_seconds) & (
            forward_dt <= maximum_interval_seconds
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        difference = (following - previous) / span[:, None, None]
    output[1:-1] = np.where(valid[:, None, None], difference, np.nan)
    return output


def _nanmean_axis(values: np.ndarray, axis: int) -> np.ndarray:
    """Mean while preserving NaN when an aggregation has no support."""

    finite = np.isfinite(values)
    counts = finite.sum(axis=axis)
    totals = np.where(finite, values, 0.0).sum(axis=axis)
    output = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(totals, counts, out=output, where=counts > 0)
    return output


def _body_centric_arm_coordinates(
    coordinates: np.ndarray,
) -> np.ndarray:
    """Project elbow/wrist positions onto a body-centred 2-D frame.

    The lateral axis points from the canonical left shoulder to the canonical
    right shoulder.  The vertical axis points from the pelvis centre to the
    shoulder centre.  A robust constant scale per recording prevents changes
    in instantaneous shoulder width from becoming artificial velocity.
    """

    coordinates = np.asarray(coordinates, dtype=np.float64)
    if coordinates.ndim != 3 or coordinates.shape[1:] != (33, 2):
        raise ValueError("coordinates must have shape (frames, 33, 2)")

    left_shoulder = coordinates[:, LEFT_SHOULDER]
    right_shoulder = coordinates[:, RIGHT_SHOULDER]
    left_hip = coordinates[:, LEFT_HIP]
    right_hip = coordinates[:, RIGHT_HIP]

    shoulder_centre = (left_shoulder + right_shoulder) / 2.0
    pelvis_centre = (left_hip + right_hip) / 2.0
    lateral_vector = right_shoulder - left_shoulder
    vertical_vector = shoulder_centre - pelvis_centre
    lateral_length = np.hypot(lateral_vector[:, 0], lateral_vector[:, 1])
    vertical_length = np.hypot(vertical_vector[:, 0], vertical_vector[:, 1])

    lateral_axis = np.full_like(lateral_vector, np.nan)
    vertical_axis = np.full_like(vertical_vector, np.nan)
    np.divide(
        lateral_vector,
        lateral_length[:, None],
        out=lateral_axis,
        where=(lateral_length > 1e-9)[:, None],
    )
    np.divide(
        vertical_vector,
        vertical_length[:, None],
        out=vertical_axis,
        where=(vertical_length > 1e-9)[:, None],
    )

    scale_values = np.concatenate(
        (
            lateral_length[np.isfinite(lateral_length)],
            vertical_length[np.isfinite(vertical_length)],
        )
    )
    scale_values = scale_values[scale_values > 1e-9]
    scale = float(np.median(scale_values)) if scale_values.size else 1.0

    body_valid = (
        np.isfinite(lateral_axis).all(axis=1)
        & np.isfinite(vertical_axis).all(axis=1)
        & np.isfinite(pelvis_centre).all(axis=1)
    )
    output = np.full((coordinates.shape[0], len(ARM_JOINTS), 2), np.nan)
    for column, landmark_index in enumerate(ARM_JOINTS):
        relative = coordinates[:, landmark_index] - pelvis_centre
        joint_valid = body_valid & np.isfinite(relative).all(axis=1)
        output[joint_valid, column, 0] = (
            np.einsum("ij,ij->i", relative[joint_valid], lateral_axis[joint_valid])
            / scale
        )
        output[joint_valid, column, 1] = (
            np.einsum("ij,ij->i", relative[joint_valid], vertical_axis[joint_valid])
            / scale
        )
    return output


def compute_directional_arm_signals(
    coordinates: np.ndarray,
    timestamps_ns: np.ndarray,
    *,
    source_frames: np.ndarray,
    coordinate_space: str,
    maximum_derivative_interval_seconds: float,
) -> DirectionalArmSignals:
    """Compute 2-D arm velocity and velocity-vector-change evidence."""

    body_coordinates = _body_centric_arm_coordinates(coordinates)
    velocity = _central_difference(
        body_coordinates,
        timestamps_ns,
        maximum_interval_seconds=maximum_derivative_interval_seconds,
    )
    acceleration = _central_difference(
        velocity,
        timestamps_ns,
        maximum_interval_seconds=maximum_derivative_interval_seconds,
    )
    arm_change_by_joint = np.hypot(acceleration[..., 0], acceleration[..., 1])
    arm_change = _nanmean_axis(arm_change_by_joint, axis=1)
    return DirectionalArmSignals(
        source_frames=np.asarray(source_frames, dtype=np.int64),
        timestamps_ns=np.asarray(timestamps_ns, dtype=np.int64),
        body_coordinates=body_coordinates,
        lateral_velocity=velocity[..., 0],
        vertical_velocity=velocity[..., 1],
        arm_change=arm_change,
        coordinate_space=coordinate_space,
        maximum_derivative_interval_seconds=maximum_derivative_interval_seconds,
    )


def _align_pose_to_signals(
    signals: RecordingSignals,
    pose_frames: np.ndarray,
    pose_timestamps_ns: np.ndarray,
    pose_coordinates: np.ndarray,
) -> np.ndarray:
    """Return pose rows in exactly the motion-energy frame order."""

    if np.array_equal(pose_frames, signals.source_frames):
        if not np.array_equal(pose_timestamps_ns, signals.timestamps_ns):
            raise ValueError(f"timestamp mismatch for {signals.recording_id}")
        return pose_coordinates

    positions = {int(frame): index for index, frame in enumerate(pose_frames.tolist())}
    missing = [int(frame) for frame in signals.source_frames if int(frame) not in positions]
    if missing:
        raise ValueError(
            f"conditioning table is missing {len(missing)} motion-energy frames "
            f"for {signals.recording_id}"
        )
    order = np.asarray([positions[int(frame)] for frame in signals.source_frames], dtype=np.int64)
    if not np.array_equal(pose_timestamps_ns[order], signals.timestamps_ns):
        raise ValueError(f"timestamp mismatch after frame alignment for {signals.recording_id}")
    return pose_coordinates[order]


def _rename_boundary_set(result: BoundarySet, method_id: str) -> BoundarySet:
    return BoundarySet(
        recording_id=result.recording_id,
        method_id=method_id,
        indices=result.indices,
        evidence=result.evidence,
        status=result.status,
        reason=result.reason,
    )


def _enforce_minimum_duration(
    indices: list[int],
    strengths: dict[int, float],
    seconds: np.ndarray,
    minimum_duration_seconds: float,
) -> list[int]:
    """Remove the weaker side of any interval shorter than the floor."""

    kept = list(indices)
    while len(kept) > 2:
        durations = np.diff(seconds[np.asarray(kept, dtype=np.int64)])
        short = np.flatnonzero(durations < minimum_duration_seconds)
        if short.size == 0:
            break

        interval = int(short[0])
        possible: list[int] = []
        if interval > 0:
            possible.append(interval)
        if interval + 1 < len(kept) - 1:
            possible.append(interval + 1)
        if not possible:
            break
        remove_position = min(
            possible,
            key=lambda position: strengths.get(kept[position], float("-inf")),
        )
        kept.pop(remove_position)
    return kept


def refine_s2_with_directional_support(
    signals: RecordingSignals,
    directional: DirectionalArmSignals,
    *,
    support_window_seconds: float,
    support_quantile: float,
    minimum_segment_duration_seconds: float,
) -> DirectionalBoundaryResult:
    """Refine S2 minima with nearby 2-D arm velocity-vector changes."""

    base = detect_energy_minima(
        signals,
        smoothing_seconds=S2_DEFAULT_CONFIG["smoothing_seconds"],
        minimum_factor=S2_DEFAULT_CONFIG["minimum_factor"],
        refractory_seconds=S2_DEFAULT_CONFIG["refractory_seconds"],
    )
    seconds = signals.seconds
    finite_change = directional.arm_change[np.isfinite(directional.arm_change)]
    threshold = (
        float(np.quantile(finite_change, support_quantile))
        if finite_change.size
        else float("nan")
    )

    proposals: list[BoundaryDecision] = []
    for anchor_index in base.indices.tolist()[1:-1]:
        anchor_index = int(anchor_index)
        window = (
            np.abs(seconds - seconds[anchor_index]) <= support_window_seconds
        ) & np.isfinite(directional.arm_change)
        window_indices = np.flatnonzero(window)
        if window_indices.size == 0:
            proposals.append(
                BoundaryDecision(
                    anchor_index,
                    anchor_index,
                    float(seconds[anchor_index]),
                    float(seconds[anchor_index]),
                    float("nan"),
                    False,
                    "s2_only_no_arm_support",
                )
            )
            continue

        best_position = int(
            window_indices[np.argmax(directional.arm_change[window_indices])]
        )
        score = float(directional.arm_change[best_position])
        supported = bool(np.isfinite(threshold) and score >= threshold)
        final_index = best_position if supported else anchor_index
        proposals.append(
            BoundaryDecision(
                anchor_index,
                final_index,
                float(seconds[anchor_index]),
                float(seconds[final_index]),
                score,
                supported,
                "refined_to_arm_change" if supported else "s2_only_below_support_threshold",
            )
        )

    # A refinement can bring two S2 anchors closer together.  Keep the
    # supported/stronger proposal within the same frozen S2 refractory width.
    ordered_positions = sorted(
        range(len(proposals)),
        key=lambda position: (
            not proposals[position].supported,
            -proposals[position].arm_change_score
            if np.isfinite(proposals[position].arm_change_score)
            else float("inf"),
            proposals[position].final_seconds,
        ),
    )
    kept_positions: list[int] = []
    for position in ordered_positions:
        candidate = proposals[position]
        if all(
            abs(candidate.final_seconds - proposals[other].final_seconds)
            >= S2_DEFAULT_CONFIG["refractory_seconds"]
            for other in kept_positions
        ):
            kept_positions.append(position)
    kept_positions.sort(key=lambda position: proposals[position].final_seconds)
    kept_proposals = [proposals[position] for position in kept_positions]

    interior_indices = [decision.final_index for decision in kept_proposals]
    all_indices = [0, *interior_indices, max(len(seconds) - 1, 0)]
    strengths = {
        decision.final_index: (
            decision.arm_change_score
            if np.isfinite(decision.arm_change_score)
            else float("-inf")
        )
        for decision in kept_proposals
    }
    all_indices = _enforce_minimum_duration(
        all_indices,
        strengths,
        seconds,
        minimum_segment_duration_seconds,
    )
    retained_set = set(all_indices)
    retained_decisions = tuple(
        decision for decision in kept_proposals if decision.final_index in retained_set
    )
    evidence = tuple(
        float(directional.arm_change[index])
        if np.isfinite(directional.arm_change[index])
        else 0.0
        for index in all_indices
    )
    boundaries = BoundarySet(
        recording_id=signals.recording_id,
        method_id="S2_directional_support",
        indices=np.asarray(all_indices, dtype=np.int64),
        evidence=evidence,
        status="available" if len(seconds) else "unavailable",
        reason="S2 quiet minima refined by 2-D arm velocity-vector change",
    )
    return DirectionalBoundaryResult(
        boundaries=boundaries,
        base_boundaries=base,
        decisions=retained_decisions,
        support_threshold=threshold,
    )


def _method_summary(signals: RecordingSignals, result: BoundarySet) -> dict[str, object]:
    boundary_times = _boundary_seconds(signals, result)
    durations = np.diff(np.asarray(boundary_times, dtype=np.float64))
    return {
        "boundary_count_including_endpoints": len(boundary_times),
        "segment_count": max(len(boundary_times) - 1, 0),
        "boundary_times_seconds": boundary_times,
        "median_segment_duration_seconds": (
            float(np.median(durations)) if durations.size else None
        ),
        "minimum_segment_duration_seconds": (
            float(np.min(durations)) if durations.size else None
        ),
        "maximum_segment_duration_seconds": (
            float(np.max(durations)) if durations.size else None
        ),
    }


def _write_presentation_plot(
    path: Path,
    signals: RecordingSignals,
    results: dict[str, BoundarySet],
) -> None:
    """Render a slide-friendly boundary-lane plot."""

    seconds = signals.seconds
    finite = signals.motion_energy[np.isfinite(signals.motion_energy)]
    top = float(finite.max()) if finite.size else 1.0
    if not np.isfinite(top) or top <= 0.0:
        top = 1.0

    figure, axis = plt.subplots(figsize=(16, 5.2))
    axis.plot(
        seconds,
        signals.motion_energy,
        linewidth=0.7,
        color="#6f9edb",
        label="motion energy (E2)",
    )

    lanes = (
        ("S2_default", "S2 default", "#7f7f7f", "--", 1.08),
        (
            "S2_directional_support",
            "S2 directional support",
            "#6a3d9a",
            "-",
            1.17,
        ),
        ("S3_existing", "S3 energy change", "#d62728", "-", 1.26),
    )
    for method_id, label, colour, linestyle, height_factor in lanes:
        boundary_times = _boundary_seconds(signals, results[method_id])[1:-1]
        segment_count = len(boundary_times) + 1
        if boundary_times:
            axis.plot(
                boundary_times,
                [top * height_factor] * len(boundary_times),
                marker="|",
                markersize=13,
                linestyle="none",
                color=colour,
                label=f"{label} ({segment_count} segments)",
            )
        else:
            axis.plot(
                [],
                [],
                marker="|",
                linestyle="none",
                color=colour,
                label=f"{label} ({segment_count} segments)",
            )

    axis.set_title(
        f"Comparing segmentation strategies — {signals.recording_id}",
        loc="left",
        fontweight="bold",
    )
    axis.set_xlabel("seconds from first sensor timestamp")
    axis.set_ylabel("pelvis_scale/s")
    axis.set_ylim(
        bottom=min(-0.05, float(np.nanmin(signals.motion_energy)) * 1.05),
        top=top * 1.34,
    )
    axis.grid(True, linewidth=0.35, alpha=0.35)
    axis.legend(fontsize=8, ncol=4, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_directional_diagnostic_plot(
    path: Path,
    signals: RecordingSignals,
    directional: DirectionalArmSignals,
    directional_result: DirectionalBoundaryResult,
    results: dict[str, BoundarySet],
) -> None:
    """Show the E2 trace and the 2-D arm-change evidence separately."""

    seconds = signals.seconds
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(16, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": (2, 1)},
    )
    energy_axis, change_axis = axes
    energy_axis.plot(
        seconds,
        signals.motion_energy,
        color="#6f9edb",
        linewidth=0.7,
        label="motion energy (E2)",
    )
    for method_id, colour, linestyle, label in (
        ("S2_default", "#7f7f7f", "--", "S2 default"),
        (
            "S2_directional_support",
            "#6a3d9a",
            "-",
            "S2 directional support",
        ),
        ("S3_existing", "#d62728", ":", "S3 energy change"),
    ):
        boundary_times = _boundary_seconds(signals, results[method_id])[1:-1]
        for position, boundary_time in enumerate(boundary_times):
            energy_axis.axvline(
                boundary_time,
                color=colour,
                linestyle=linestyle,
                linewidth=0.75,
                alpha=0.65,
                label=label if position == 0 else None,
            )

    change_axis.plot(
        seconds,
        directional.arm_change,
        color="#6a3d9a",
        linewidth=0.7,
        label="2-D arm velocity-vector change",
    )
    if np.isfinite(directional_result.support_threshold):
        change_axis.axhline(
            directional_result.support_threshold,
            color="#6a3d9a",
            linestyle="--",
            linewidth=0.8,
            label=(
                "support threshold "
                f"(q={S2_DIRECTIONAL_CONFIG['support_quantile']:.2f})"
            ),
        )

    supported_times = [
        decision.final_seconds
        for decision in directional_result.decisions
        if decision.supported
    ]
    fallback_times = [
        decision.final_seconds
        for decision in directional_result.decisions
        if not decision.supported
    ]
    if supported_times:
        change_axis.scatter(
            supported_times,
            [directional_result.support_threshold] * len(supported_times),
            color="#2ca02c",
            marker="o",
            s=20,
            label="refined boundary",
            zorder=3,
        )
    if fallback_times:
        change_axis.scatter(
            fallback_times,
            [directional_result.support_threshold] * len(fallback_times),
            facecolors="none",
            edgecolors="#7f7f7f",
            marker="o",
            s=28,
            label="S2-only boundary",
            zorder=3,
        )

    finite_change = directional.arm_change[np.isfinite(directional.arm_change)]
    if finite_change.size:
        display_top = float(np.quantile(finite_change, 0.995))
        if np.isfinite(directional_result.support_threshold):
            display_top = max(
                display_top,
                directional_result.support_threshold * 1.10,
            )
        if np.isfinite(finite_change.max()) and finite_change.max() > display_top:
            change_axis.set_ylim(0.0, display_top * 1.08)
            change_axis.text(
                0.995,
                0.95,
                "display clipped at p99.5; CSV retains all values",
                transform=change_axis.transAxes,
                ha="right",
                va="top",
                fontsize=8,
                color="#555555",
            )

    energy_axis.set_title(
        f"S2 directional-support diagnostics — {signals.recording_id}",
        loc="left",
        fontweight="bold",
    )
    energy_axis.set_ylabel("pelvis_scale/s")
    change_axis.set_xlabel("seconds from first sensor timestamp")
    change_axis.set_ylabel("arm change\n(pelvis_scale/s²)")
    for axis in axes:
        axis.grid(True, linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=8, ncol=3, loc="upper left")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _write_directional_rows(
    rows: list[dict[str, object]],
    recording_id: str,
    signals: RecordingSignals,
    directional: DirectionalArmSignals,
    threshold: float,
) -> None:
    seconds = signals.seconds
    for index in range(seconds.size):
        left_lateral = _nanmean_axis(
            directional.lateral_velocity[index, [0, 2]], axis=0
        )
        right_lateral = _nanmean_axis(
            directional.lateral_velocity[index, [1, 3]], axis=0
        )
        left_vertical = _nanmean_axis(
            directional.vertical_velocity[index, [0, 2]], axis=0
        )
        right_vertical = _nanmean_axis(
            directional.vertical_velocity[index, [1, 3]], axis=0
        )
        rows.append(
            {
                "recording_id": recording_id,
                "source_frame": int(signals.source_frames[index]),
                "bag_timestamp_ns": int(signals.timestamps_ns[index]),
                "elapsed_seconds": float(seconds[index]),
                "left_arm_lateral_velocity": (
                    float(left_lateral) if np.isfinite(left_lateral) else ""
                ),
                "left_arm_vertical_velocity": (
                    float(left_vertical) if np.isfinite(left_vertical) else ""
                ),
                "right_arm_lateral_velocity": (
                    float(right_lateral) if np.isfinite(right_lateral) else ""
                ),
                "right_arm_vertical_velocity": (
                    float(right_vertical) if np.isfinite(right_vertical) else ""
                ),
                "arm_change_score": (
                    float(directional.arm_change[index])
                    if np.isfinite(directional.arm_change[index])
                    else ""
                ),
                "arm_change_threshold": (
                    float(threshold) if np.isfinite(threshold) else ""
                ),
            }
        )


def run(
    features_generation: Path,
    conditioning_generation: Path,
    output_root: Path,
    *,
    variant: str = DEFAULT_VARIANT,
) -> Path:
    generation = read_generation(features_generation)
    signals_by_recording = read_experiment_two_signals(generation)
    if not conditioning_generation.is_dir():
        raise FileNotFoundError(
            f"conditioning generation directory does not exist: {conditioning_generation}"
        )

    run_id = (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        + "-s2-directional-support"
    )
    run_dir = output_root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    boundary_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    directional_rows: list[dict[str, object]] = []
    summary: dict[str, object] = {}

    for recording_id, signals in sorted(signals_by_recording.items()):
        conditioning_path = conditioning_generation / recording_id / "conditioned_pose.parquet"
        if not conditioning_path.is_file():
            raise FileNotFoundError(
                f"missing conditioned pose table for {recording_id}: {conditioning_path}"
            )
        pose_frames, pose_timestamps, pose_coordinates, _available, coordinate_space = (
            read_variant_frames(conditioning_path, variant=variant)
        )
        aligned_coordinates = _align_pose_to_signals(
            signals,
            pose_frames,
            pose_timestamps,
            pose_coordinates,
        )
        frame_intervals = np.diff(signals.timestamps_ns.astype(np.float64)) / 1e9
        finite_intervals = frame_intervals[frame_intervals > 0.0]
        median_frame_interval = (
            float(np.median(finite_intervals)) if finite_intervals.size else 0.0
        )
        maximum_derivative_interval = (
            median_frame_interval
            * S2_DIRECTIONAL_CONFIG["maximum_derivative_interval_multiples"]
        )
        directional = compute_directional_arm_signals(
            aligned_coordinates,
            signals.timestamps_ns,
            source_frames=signals.source_frames,
            coordinate_space=coordinate_space,
            maximum_derivative_interval_seconds=maximum_derivative_interval,
        )
        directional_result = refine_s2_with_directional_support(
            signals,
            directional,
            support_window_seconds=S2_DIRECTIONAL_CONFIG["support_window_seconds"],
            support_quantile=S2_DIRECTIONAL_CONFIG["support_quantile"],
            minimum_segment_duration_seconds=(
                S2_DIRECTIONAL_CONFIG["minimum_segment_duration_seconds"]
            ),
        )

        results = {
            "S2_default": _rename_boundary_set(
                directional_result.base_boundaries,
                "S2_default",
            ),
            "S2_directional_support": directional_result.boundaries,
            "S3_existing": _rename_boundary_set(
                detect_energy_change(
                    signals,
                    smoothing_seconds=S3_CONFIG["smoothing_seconds"],
                    quantile=S3_CONFIG["quantile"],
                    refractory_seconds=S3_CONFIG["refractory_seconds"],
                ),
                "S3_existing",
            ),
        }
        decision_by_index = {
            decision.final_index: decision for decision in directional_result.decisions
        }

        recording_summary: dict[str, object] = {
            "duration_seconds": signals.duration_seconds,
            "median_motion_energy": signals.median_energy,
            "directional_support_threshold": directional_result.support_threshold,
            "median_frame_interval_seconds": median_frame_interval,
            "maximum_derivative_interval_seconds": maximum_derivative_interval,
            "s2_anchor_boundary_count": max(
                len(directional_result.base_boundaries.indices) - 2,
                0,
            ),
            "directional_supported_boundary_count": sum(
                decision.supported for decision in directional_result.decisions
            ),
            "methods": {},
        }

        for method_id, result in results.items():
            boundary_times = _boundary_seconds(signals, result)
            evidence = list(result.evidence)

            for ordinal, index in enumerate(result.indices.tolist()):
                decision = (
                    decision_by_index.get(int(index))
                    if method_id == "S2_directional_support"
                    else None
                )
                boundary_rows.append(
                    {
                        "recording_id": recording_id,
                        "method_id": method_id,
                        "boundary_ordinal": ordinal,
                        "source_frame": int(signals.source_frames[int(index)]),
                        "bag_timestamp_ns": int(signals.timestamps_ns[int(index)]),
                        "elapsed_seconds": boundary_times[ordinal],
                        "evidence_value": (
                            evidence[ordinal] if ordinal < len(evidence) else ""
                        ),
                        "anchor_elapsed_seconds": (
                            decision.anchor_seconds if decision else ""
                        ),
                        "refinement_offset_seconds": (
                            boundary_times[ordinal] - decision.anchor_seconds
                            if decision
                            else ""
                        ),
                        "arm_change_score": (
                            decision.arm_change_score if decision else ""
                        ),
                        "arm_change_threshold": (
                            directional_result.support_threshold
                            if decision
                            and np.isfinite(directional_result.support_threshold)
                            else ""
                        ),
                        "directional_support": (
                            "endpoint"
                            if index in (0, len(signals.source_frames) - 1)
                            and method_id == "S2_directional_support"
                            else (
                                "supported"
                                if decision and decision.supported
                                else ("s2_only" if decision else "")
                            )
                        ),
                        "operation": decision.operation if decision else "",
                    }
                )

            for ordinal, (start, stop) in enumerate(
                zip(boundary_times[:-1], boundary_times[1:], strict=True)
            ):
                segment_rows.append(
                    {
                        "recording_id": recording_id,
                        "method_id": method_id,
                        "segment_ordinal": ordinal,
                        "start_seconds": start,
                        "end_seconds": stop,
                        "duration_seconds": stop - start,
                    }
                )

            recording_summary["methods"][method_id] = _method_summary(signals, result)

        _write_directional_rows(
            directional_rows,
            recording_id,
            signals,
            directional,
            directional_result.support_threshold,
        )
        _write_presentation_plot(
            run_dir / f"{recording_id}_presentation_boundaries.png",
            signals,
            results,
        )
        _write_directional_diagnostic_plot(
            run_dir / f"{recording_id}_directional_diagnostics.png",
            signals,
            directional,
            directional_result,
            results,
        )
        summary[recording_id] = recording_summary

    _write_csv(
        run_dir / "boundaries.csv",
        [
            "recording_id",
            "method_id",
            "boundary_ordinal",
            "source_frame",
            "bag_timestamp_ns",
            "elapsed_seconds",
            "evidence_value",
            "anchor_elapsed_seconds",
            "refinement_offset_seconds",
            "arm_change_score",
            "arm_change_threshold",
            "directional_support",
            "operation",
        ],
        boundary_rows,
    )
    _write_csv(
        run_dir / "segments.csv",
        [
            "recording_id",
            "method_id",
            "segment_ordinal",
            "start_seconds",
            "end_seconds",
            "duration_seconds",
        ],
        segment_rows,
    )
    _write_csv(
        run_dir / "arm_direction.csv",
        [
            "recording_id",
            "source_frame",
            "bag_timestamp_ns",
            "elapsed_seconds",
            "left_arm_lateral_velocity",
            "left_arm_vertical_velocity",
            "right_arm_lateral_velocity",
            "right_arm_vertical_velocity",
            "arm_change_score",
            "arm_change_threshold",
        ],
        directional_rows,
    )

    report = {
        "run_id": run_id,
        "experiment": "S2 directional-support segmentation",
        "representation": variant,
        "input": {
            "motion_features_generation": str(features_generation.resolve()),
            "motion_features_generation_run_id": generation.run_id,
            "conditioning_generation": str(conditioning_generation.resolve()),
            "recording_ids": sorted(signals_by_recording),
        },
        "configuration": {
            "S2_default_anchor": S2_DEFAULT_CONFIG,
            "directional_support": {
                **S2_DIRECTIONAL_CONFIG,
                "landmarks": list(ARM_JOINT_NAMES),
                "coordinate_frame": (
                    "body-centred 2-D: lateral shoulder axis and pelvis-to-shoulder axis"
                ),
                "derivative_method": "central_difference_over_native_bag_timestamps",
                "dropout_guard": (
                    "discard a derivative stencil when either adjacent interval "
                    "exceeds maximum_derivative_interval_multiples times the "
                    "recording median frame interval"
                ),
                "score": "mean elbow/wrist velocity-vector-change magnitude",
            },
            "S3_existing": S3_CONFIG,
            "time_basis": "original bag sensor timestamps",
        },
        "authorization": {
            "candidate_boundaries_only": True,
            "semantic_phase_labels": False,
            "cross_recording_correspondence": False,
            "three_dimensional_claim": False,
        },
        "summary": summary,
        "limitations": [
            "2-D image-plane evidence only; no depth coordinate is used",
            "directional support is exploratory and not a validated Tai Chi phase detector",
            "candidate boundaries require human review against the video",
            "equal segment counts do not imply movement correspondence",
            "normalized coordinates are representation rates, not metric velocity",
        ],
    }
    (run_dir / "experiment.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "event": "s2_directional_support_complete",
                "run_id": run_id,
                "path": str(run_dir),
            },
            ensure_ascii=False,
        )
    )
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--motion-features-generation",
        type=Path,
        default=DEFAULT_FEATURES_GENERATION,
    )
    parser.add_argument(
        "--conditioning-generation",
        type=Path,
        default=DEFAULT_CONDITIONING_GENERATION,
    )
    parser.add_argument(
        "--variant",
        default=DEFAULT_VARIANT,
        choices=("normalized_image_w9",),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    arguments = parser.parse_args()
    run(
        arguments.motion_features_generation,
        arguments.conditioning_generation,
        arguments.output_root,
        variant=arguments.variant,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
