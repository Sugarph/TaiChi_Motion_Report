"""Experiment 2 -- motion features over sensor timestamps.

Measures joint angles, landmark speed and acceleration, and whole-body motion
energy on the selected representation, keyed to the original bag timestamps.

Deliberate boundaries, carried from the roadmap:

* No resampling onto a synthetic uniform clock.  Every derivative divides by the
  real elapsed nanoseconds between the frames it used, so irregular sensor
  spacing stays part of the measurement rather than being smoothed away.
* No cross-recording comparison, no alignment, no interval labelling.
* The selected representation is pelvis-centred and torso-scaled.  Its
  derivatives are therefore rates of change *in that representation*; they are
  not metric anatomical velocity, and the unit strings say so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .generation import TableSpec

__all__ = [
    "ANGLE_DEFINITIONS",
    "ARTICULATED_BODY",
    "RecordingFeatures",
    "SELECTED_VARIANT",
    "build_tables",
    "compute_joint_angles",
    "compute_recording_features",
    "read_variant_frames",
]

SELECTED_VARIANT = "normalized_image_w9"
LANDMARK_COUNT = 33
ARTICULATED_BODY = tuple(range(11, 33))
UPPER_BODY = tuple(range(11, 23))
LOWER_BODY = tuple(range(23, 33))

SUBSETS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("articulated_body", ARTICULATED_BODY),
    ("upper_body", UPPER_BODY),
    ("lower_body", LOWER_BODY),
)

# Angle at the middle landmark, between the two limb segments meeting there.
ANGLE_DEFINITIONS: tuple[tuple[str, int, int, int], ...] = (
    ("left_elbow", 11, 13, 15),
    ("right_elbow", 12, 14, 16),
    ("left_shoulder", 13, 11, 23),
    ("right_shoulder", 14, 12, 24),
    ("left_hip", 11, 23, 25),
    ("right_hip", 12, 24, 26),
    ("left_knee", 23, 25, 27),
    ("right_knee", 24, 26, 28),
)

_QUANTILES = (0.5, 0.95, 0.99)
_QUANTILE_IDS = ("median", "p95", "p99")


@dataclass(frozen=True)
class RecordingFeatures:
    """Per-frame measurements for one recording, in native sensor time."""

    recording_id: str
    coordinate_space: str
    source_frames: np.ndarray
    timestamps_ns: np.ndarray
    angles_deg: np.ndarray  # (frames, angles) with NaN where unsupported
    speed: np.ndarray  # (frames, 33) with NaN where unsupported
    acceleration: np.ndarray  # (frames, 33) with NaN where unsupported
    motion_energy: np.ndarray  # (frames,) mean articulated-body speed
    available: np.ndarray  # (frames, 33) bool


def read_variant_frames(
    table_path: Path,
    *,
    variant: str = SELECTED_VARIANT,
    batch_rows: int = 1 << 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Stream one conditioned table and return the selected variant's frames.

    Returns ``(source_frames, timestamps_ns, coordinates, available, space)``
    where ``coordinates`` has shape ``(frames, 33, 2)``.
    """

    import pyarrow.parquet as pq

    columns = [
        "source_frame_index",
        "bag_timestamp_ns",
        "landmark_index",
        "x",
        "y",
        "available",
        "variant",
        "coordinate_system",
    ]
    parquet = pq.ParquetFile(Path(table_path))

    frame_rows: dict[int, int] = {}
    order: list[int] = []
    times: list[int] = []
    coordinate_space = ""
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for batch in parquet.iter_batches(batch_size=batch_rows, columns=columns):
        variants = np.asarray(batch.column("variant"))
        keep = variants == variant
        if not keep.any():
            continue
        frames = np.asarray(batch.column("source_frame_index"))[keep].astype(np.int64)
        stamps = np.asarray(batch.column("bag_timestamp_ns"))[keep].astype(np.int64)
        landmarks = np.asarray(batch.column("landmark_index"))[keep].astype(np.int64)
        xs = np.asarray(batch.column("x"))[keep].astype(np.float64)
        ys = np.asarray(batch.column("y"))[keep].astype(np.float64)
        flags = np.asarray(batch.column("available"))[keep].astype(bool)
        if not coordinate_space:
            spaces = np.asarray(batch.column("coordinate_system"))[keep]
            if spaces.size:
                coordinate_space = str(spaces[0])
        chunks.append((frames, stamps, landmarks, np.stack([xs, ys], axis=1), flags))
        for frame, stamp in zip(frames.tolist(), stamps.tolist(), strict=True):
            if frame not in frame_rows:
                frame_rows[frame] = len(order)
                order.append(frame)
                times.append(stamp)

    if not order:
        raise ValueError(f"variant {variant!r} is absent from {table_path}")

    ordering = np.argsort(np.asarray(order, dtype=np.int64), kind="stable")
    source_frames = np.asarray(order, dtype=np.int64)[ordering]
    timestamps_ns = np.asarray(times, dtype=np.int64)[ordering]
    position = {int(frame): index for index, frame in enumerate(source_frames.tolist())}

    count = source_frames.size
    coordinates = np.full((count, LANDMARK_COUNT, 2), np.nan, dtype=np.float64)
    available = np.zeros((count, LANDMARK_COUNT), dtype=bool)
    for frames, _stamps, landmarks, values, flags in chunks:
        rows = np.fromiter((position[int(f)] for f in frames), dtype=np.int64, count=frames.size)
        coordinates[rows, landmarks] = values
        available[rows, landmarks] = flags

    coordinates[~available] = np.nan
    return source_frames, timestamps_ns, coordinates, available, coordinate_space or "unknown"


def _angles(coordinates: np.ndarray) -> np.ndarray:
    """Interior angle in degrees at each definition's middle landmark."""

    count = coordinates.shape[0]
    out = np.full((count, len(ANGLE_DEFINITIONS)), np.nan, dtype=np.float64)
    for column, (_name, first, vertex, last) in enumerate(ANGLE_DEFINITIONS):
        u = coordinates[:, first, :] - coordinates[:, vertex, :]
        v = coordinates[:, last, :] - coordinates[:, vertex, :]
        # atan2 of the cross and dot products stays stable for tiny segments,
        # where an acos of a normalised dot product loses precision.
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        dot = u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1]
        magnitude = np.hypot(u[:, 0], u[:, 1]) * np.hypot(v[:, 0], v[:, 1])
        angle = np.degrees(np.arctan2(np.abs(cross), dot))
        out[:, column] = np.where(magnitude > 0.0, angle, np.nan)
    return out


def compute_joint_angles(coordinates: np.ndarray) -> np.ndarray:
    """Public alias for the Experiment 2 angle geometry.

    Experiments 6 to 8 build their alignment features from the same joint
    angles Experiment 2 published.  Sharing this function rather than restating
    the formula keeps the two definitions from drifting apart.
    """

    return _angles(coordinates)


def _derivatives(
    coordinates: np.ndarray, timestamps_ns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference speed and acceleration against real elapsed time."""

    count = coordinates.shape[0]
    speed = np.full((count, LANDMARK_COUNT), np.nan, dtype=np.float64)
    acceleration = np.full((count, LANDMARK_COUNT), np.nan, dtype=np.float64)
    if count < 3:
        return speed, acceleration

    seconds = timestamps_ns.astype(np.float64) / 1e9
    previous = coordinates[:-2]
    middle = coordinates[1:-1]
    following = coordinates[2:]
    back_dt = (seconds[1:-1] - seconds[:-2])[:, None]
    forward_dt = (seconds[2:] - seconds[1:-1])[:, None]
    span = (seconds[2:] - seconds[:-2])[:, None]
    valid = (back_dt > 0.0) & (forward_dt > 0.0) & (span > 0.0)

    velocity = (following - previous) / span[..., None]
    speed[1:-1] = np.where(valid, np.hypot(velocity[..., 0], velocity[..., 1]), np.nan)

    back_rate = (middle - previous) / back_dt[..., None]
    forward_rate = (following - middle) / forward_dt[..., None]
    accel_vector = 2.0 * (forward_rate - back_rate) / span[..., None]
    acceleration[1:-1] = np.where(
        valid, np.hypot(accel_vector[..., 0], accel_vector[..., 1]), np.nan
    )
    return speed, acceleration


def compute_recording_features(
    recording_id: str,
    table_path: Path,
    *,
    variant: str = SELECTED_VARIANT,
) -> RecordingFeatures:
    """Compute every Experiment 2 measurement for one recording."""

    frames, stamps, coordinates, available, space = read_variant_frames(
        table_path, variant=variant
    )
    angles = _angles(coordinates)
    speed, acceleration = _derivatives(coordinates, stamps)
    # The first and last frames have no central difference at all, so their
    # slice is entirely NaN.  Averaging that is a defined outcome here (no
    # supported derivative), not a warning-worthy edge case.
    subset = speed[:, list(ARTICULATED_BODY)]
    supported = np.isfinite(subset)
    counts = supported.sum(axis=1)
    totals = np.where(supported, subset, 0.0).sum(axis=1)
    energy = np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)
    return RecordingFeatures(
        recording_id=recording_id,
        coordinate_space=space,
        source_frames=frames,
        timestamps_ns=stamps,
        angles_deg=angles,
        speed=speed,
        acceleration=acceleration,
        motion_energy=energy,
        available=available,
    )


def _statistics(values: np.ndarray) -> tuple[int, dict[str, float]]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0, {}
    quantiles = np.quantile(finite, _QUANTILES)
    stats = dict(zip(_QUANTILE_IDS, (float(q) for q in quantiles), strict=True))
    stats["maximum"] = float(finite.max())
    stats["mean"] = float(finite.mean())
    return int(finite.size), stats


def build_tables(features: Sequence[RecordingFeatures]) -> tuple[TableSpec, ...]:
    """Build the five canonical Experiment 2 tables."""

    space = features[0].coordinate_space if features else "unknown"
    speed_unit = f"{space}_per_s"
    accel_unit = f"{space}_per_s2"

    definition_rows: list[tuple[object, ...]] = []
    for name, first, vertex, last in ANGLE_DEFINITIONS:
        definition_rows.append(
            (name, "joint_angle", f"{first}|{vertex}|{last}", "degrees", space)
        )
    definition_rows.append(("landmark_speed", "derivative", "0-32", speed_unit, space))
    definition_rows.append(
        ("landmark_acceleration", "derivative", "0-32", accel_unit, space)
    )
    definition_rows.append(
        (
            "motion_energy",
            "aggregate",
            "|".join(str(index) for index in ARTICULATED_BODY),
            speed_unit,
            space,
        )
    )
    definitions = TableSpec(
        "feature_definitions",
        "feature_definitions.csv",
        ("feature_id", "feature_kind", "landmark_indices", "unit", "coordinate_space"),
        definition_rows,
    )

    angle_rows: list[tuple[object, ...]] = []
    energy_rows: list[tuple[object, ...]] = []
    summary_rows: list[tuple[object, ...]] = []
    coverage_rows: list[tuple[object, ...]] = []

    for item in features:
        for column, (name, _a, _b, _c) in enumerate(ANGLE_DEFINITIONS):
            series = item.angles_deg[:, column]
            for index in range(series.size):
                value = series[index]
                supported = bool(np.isfinite(value))
                angle_rows.append(
                    (
                        item.recording_id,
                        int(item.source_frames[index]),
                        int(item.timestamps_ns[index]),
                        name,
                        f"{value:.9f}" if supported else "",
                        "available" if supported else "unavailable",
                        "" if supported else "landmark_unavailable",
                    )
                )

        for index in range(item.motion_energy.size):
            value = item.motion_energy[index]
            supported = bool(np.isfinite(value))
            energy_rows.append(
                (
                    item.recording_id,
                    int(item.source_frames[index]),
                    int(item.timestamps_ns[index]),
                    "articulated_body_mean_speed",
                    f"{value:.9f}" if supported else "",
                    speed_unit,
                    "available" if supported else "unavailable",
                    "" if supported else "no_supported_derivative",
                )
            )

        for kind, matrix, unit in (
            ("speed", item.speed, speed_unit),
            ("acceleration", item.acceleration, accel_unit),
        ):
            for landmark in range(LANDMARK_COUNT):
                count, stats = _statistics(matrix[:, landmark])
                for statistic, value in sorted(stats.items()):
                    summary_rows.append(
                        (
                            item.recording_id,
                            "landmark",
                            str(landmark),
                            landmark,
                            kind,
                            statistic,
                            count,
                            f"{value:.9f}",
                            unit,
                        )
                    )
            for subset_id, indices in SUBSETS:
                count, stats = _statistics(matrix[:, list(indices)])
                for statistic, value in sorted(stats.items()):
                    summary_rows.append(
                        (
                            item.recording_id,
                            "subset",
                            subset_id,
                            -1,
                            kind,
                            statistic,
                            count,
                            f"{value:.9f}",
                            unit,
                        )
                    )

        frames = int(item.source_frames.size)
        elapsed = 0.0
        if frames > 1:
            elapsed = float(item.timestamps_ns[-1] - item.timestamps_ns[0]) / 1e9
        gaps = np.diff(item.timestamps_ns.astype(np.float64)) / 1e9 if frames > 1 else np.array([])
        coverage_rows.extend(
            [
                (item.recording_id, "frames", frames, "frames"),
                (item.recording_id, "elapsed_seconds", f"{elapsed:.6f}", "seconds"),
                (
                    item.recording_id,
                    "frames_all_33_available",
                    int(item.available.all(axis=1).sum()),
                    "frames",
                ),
                (
                    item.recording_id,
                    "angle_supported_observations",
                    int(np.isfinite(item.angles_deg).sum()),
                    "observations",
                ),
                (
                    item.recording_id,
                    "speed_supported_observations",
                    int(np.isfinite(item.speed).sum()),
                    "observations",
                ),
                (
                    item.recording_id,
                    "motion_energy_supported_frames",
                    int(np.isfinite(item.motion_energy).sum()),
                    "frames",
                ),
                (
                    item.recording_id,
                    "median_frame_interval_seconds",
                    f"{float(np.median(gaps)):.9f}" if gaps.size else "",
                    "seconds",
                ),
                (
                    item.recording_id,
                    "maximum_frame_interval_seconds",
                    f"{float(gaps.max()):.9f}" if gaps.size else "",
                    "seconds",
                ),
            ]
        )

    return (
        definitions,
        TableSpec(
            "joint_angles",
            "joint_angles.csv",
            (
                "recording_id",
                "source_frame",
                "bag_timestamp_ns",
                "feature_id",
                "angle_degrees",
                "status",
                "reason_code",
            ),
            angle_rows,
        ),
        TableSpec(
            "motion_energy",
            "motion_energy.csv",
            (
                "recording_id",
                "source_frame",
                "bag_timestamp_ns",
                "metric_id",
                "value",
                "unit",
                "status",
                "reason_code",
            ),
            energy_rows,
        ),
        TableSpec(
            "kinematics_summary",
            "kinematics_summary.csv",
            (
                "recording_id",
                "scope_kind",
                "scope_id",
                "landmark_index",
                "derivative_kind",
                "statistic_id",
                "contributing_observation_count",
                "value",
                "unit",
            ),
            summary_rows,
        ),
        TableSpec(
            "coverage",
            "coverage.csv",
            ("recording_id", "metric_id", "value", "unit"),
            coverage_rows,
        ),
    )


def summarise(features: Sequence[RecordingFeatures]) -> Mapping[str, object]:
    """Small numeric digest recorded in the semantic payload."""

    digest: dict[str, object] = {}
    for item in features:
        finite = item.motion_energy[np.isfinite(item.motion_energy)]
        digest[item.recording_id] = {
            "frames": int(item.source_frames.size),
            "coordinate_space": item.coordinate_space,
            "median_motion_energy": float(np.median(finite)) if finite.size else None,
            "supported_energy_frames": int(finite.size),
        }
    return digest
