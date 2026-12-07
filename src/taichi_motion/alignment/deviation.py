"""Experiment 8 -- aligned reference-to-reference deviation analysis.

Once two performances have been put into temporal correspondence, what
measurable differences remain?

Both recordings are **accepted reference demonstrations**.  Nothing here is an
error, a fault, or a deduction.  A residual between them can come from
legitimate execution variation, from the alignment being imperfect, from
projecting three-dimensional movement onto a plane, or from measurement noise
-- and this module cannot tell those apart.  It measures and attributes; it
does not judge.  No quantity computed here is aggregated into a score, and the
TCC embedding distance is deliberately not used as a deviation measure: the
whole point of the architecture is that alignment says *where* to compare and
explicit features say *what* differs.

Every measurement is one a projected 2-D skeleton can actually support.  A
projected elbow angle is named ``projected`` throughout, because it is not the
anatomical joint angle and treating it as one would overstate the evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..analysis.generation import TableSpec
from ..analysis.motion_features import (
    ANGLE_DEFINITIONS,
    SELECTED_VARIANT,
    compute_joint_angles,
    read_variant_frames,
)

__all__ = [
    "ASSESSMENT_FEATURES",
    "AlignedDeviation",
    "DeviationInputs",
    "ROOT_VARIANT",
    "build_tables",
    "compare_under_alignment",
    "load_deviation_inputs",
    "top_intervals",
]

#: Root and trunk evidence is read from the *unnormalised* image-space variant
#: with the same w9 smoothing.  The selected representation is pelvis-centred
#: and torso-scaled, so it has root translation removed by construction; asking
#: it about root motion would return zero by definition rather than by
#: measurement.  This is a second read of already-published immutable data, not
#: a reopening of the Experiment 1 representation decision.
ROOT_VARIANT = "smoothed_image_w9"

#: Landmarks whose trajectories are compared.  Wrists and ankles carry most of
#: the visible form; elbows and knees give the limb midpoints.
TRAJECTORY_LANDMARKS: tuple[tuple[str, int], ...] = (
    ("left_wrist", 15),
    ("right_wrist", 16),
    ("left_ankle", 27),
    ("right_ankle", 28),
    ("left_elbow", 13),
    ("right_elbow", 14),
    ("left_knee", 25),
    ("right_knee", 26),
)

UPPER_ANGLES = ("left_elbow", "right_elbow", "left_shoulder", "right_shoulder")
LOWER_ANGLES = ("left_hip", "right_hip", "left_knee", "right_knee")

ASSESSMENT_FEATURES = tuple(
    [f"projected_angle:{name}" for name, *_rest in ANGLE_DEFINITIONS]
    + [f"trajectory:{name}" for name, _index in TRAJECTORY_LANDMARKS]
)

#: A mapped query time that lands inside a sampling gap wider than this
#: multiple of the median interval is reported unsupported rather than
#: interpolated.  Both recordings contain one real dropout, and inventing a
#: pose across it would manufacture a deviation that never happened.
GAP_TOLERANCE_MULTIPLE = 3.0

#: Half-width of the window used to estimate residual per-limb lag under the
#: single global mapping.
LAG_WINDOW_SECONDS = 6.0
LAG_SEARCH_SECONDS = 2.0

#: Reported deviation intervals must be at least this long and this well
#: supported, so a single noisy frame cannot become a headline finding.
INTERVAL_SECONDS = 3.0
INTERVAL_MINIMUM_SUPPORT = 0.8
TOP_INTERVAL_COUNT = 8


@dataclass(frozen=True)
class DeviationInputs:
    """Per-recording assessment signals on their own native frame grid."""

    recording_id: str
    timestamps_ns: np.ndarray
    angles_deg: np.ndarray  # (frames, 8)
    trajectories: np.ndarray  # (frames, landmarks, 2) in pelvis_scale
    root_xy: np.ndarray  # (frames, 2) pelvis midpoint in image space
    coordinate_space: str

    @property
    def seconds(self) -> np.ndarray:
        if self.timestamps_ns.size == 0:
            return np.zeros(0, dtype=np.float64)
        return (self.timestamps_ns - self.timestamps_ns[0]).astype(np.float64) / 1e9

    @property
    def median_interval(self) -> float:
        seconds = self.seconds
        return float(np.median(np.diff(seconds))) if seconds.size > 1 else 0.0


@dataclass(frozen=True)
class AlignedDeviation:
    """Residuals for one alignment method, on the reference time base."""

    alignment_id: str
    reference_id: str
    query_id: str
    reference_seconds: np.ndarray
    mapped_query_seconds: np.ndarray
    angle_residual: np.ndarray  # signed, degrees, (points, 8)
    trajectory_residual: np.ndarray  # signed, (points, landmarks, 2)
    trajectory_magnitude: np.ndarray  # (points, landmarks)
    supported: np.ndarray  # (points,) bool
    root_speed_reference: np.ndarray
    root_speed_query: np.ndarray


def load_deviation_inputs(
    recording_id: str,
    table_path: Path,
    *,
    variant: str = SELECTED_VARIANT,
    root_variant: str = ROOT_VARIANT,
) -> DeviationInputs:
    """Read the assessment signals for one recording."""

    _frames, stamps, coordinates, _available, space = read_variant_frames(
        table_path, variant=variant
    )
    angles = compute_joint_angles(coordinates)
    trajectories = coordinates[:, [index for _name, index in TRAJECTORY_LANDMARKS], :]

    _rframes, rstamps, root_coordinates, _ravailable, _rspace = read_variant_frames(
        table_path, variant=root_variant
    )
    # Pelvis midpoint: the mean of the two hip landmarks.
    root = np.nanmean(root_coordinates[:, [23, 24], :], axis=1)
    if rstamps.size != stamps.size:
        root = _resample_to(rstamps, root, stamps)

    return DeviationInputs(
        recording_id=recording_id,
        timestamps_ns=stamps,
        angles_deg=angles,
        trajectories=trajectories,
        root_xy=root,
        coordinate_space=space,
    )


def _resample_to(
    source_stamps: np.ndarray, values: np.ndarray, target_stamps: np.ndarray
) -> np.ndarray:
    source = source_stamps.astype(np.float64)
    target = target_stamps.astype(np.float64)
    out = np.empty((target.size, values.shape[1]), dtype=np.float64)
    for column in range(values.shape[1]):
        out[:, column] = np.interp(target, source, values[:, column])
    return out


def _sample_at(
    inputs: DeviationInputs, wanted_seconds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly interpolate the query signals at the mapped times.

    Interpolation stops at real sampling gaps.  A mapped time landing inside a
    dropout returns unsupported rather than a plausible-looking invention.
    """

    seconds = inputs.seconds
    if seconds.size == 0:
        empty = np.zeros((wanted_seconds.size, 0))
        return empty, empty, np.zeros(wanted_seconds.size, dtype=bool)

    tolerance = inputs.median_interval * GAP_TOLERANCE_MULTIPLE
    upper = np.searchsorted(seconds, wanted_seconds, side="left").clip(1, seconds.size - 1)
    lower = upper - 1
    span = seconds[upper] - seconds[lower]
    inside = (wanted_seconds >= seconds[0]) & (wanted_seconds <= seconds[-1])
    supported = inside & (span <= max(tolerance, 1e-9))

    angles = np.full((wanted_seconds.size, inputs.angles_deg.shape[1]), np.nan)
    for column in range(inputs.angles_deg.shape[1]):
        angles[:, column] = np.interp(wanted_seconds, seconds, inputs.angles_deg[:, column])

    shape = inputs.trajectories.shape
    trajectories = np.full((wanted_seconds.size, shape[1], shape[2]), np.nan)
    for landmark in range(shape[1]):
        for axis in range(shape[2]):
            trajectories[:, landmark, axis] = np.interp(
                wanted_seconds, seconds, inputs.trajectories[:, landmark, axis]
            )

    angles[~supported] = np.nan
    trajectories[~supported] = np.nan
    return angles, trajectories, supported


def _root_speed(inputs: DeviationInputs) -> np.ndarray:
    seconds = inputs.seconds
    speed = np.full(seconds.size, np.nan, dtype=np.float64)
    if seconds.size < 3:
        return speed
    span = seconds[2:] - seconds[:-2]
    delta = inputs.root_xy[2:] - inputs.root_xy[:-2]
    with np.errstate(invalid="ignore", divide="ignore"):
        speed[1:-1] = np.where(
            span > 0, np.hypot(delta[:, 0], delta[:, 1]) / span, np.nan
        )
    return speed


def compare_under_alignment(
    alignment_id: str,
    reference: DeviationInputs,
    query: DeviationInputs,
    reference_seconds: np.ndarray,
    mapped_query_seconds: np.ndarray,
) -> AlignedDeviation:
    """Measure what remains different once the alignment has been applied."""

    reference_angles, reference_trajectories, reference_ok = _sample_at(
        reference, reference_seconds
    )
    query_angles, query_trajectories, query_ok = _sample_at(query, mapped_query_seconds)
    supported = reference_ok & query_ok & np.isfinite(mapped_query_seconds)

    angle_residual = reference_angles - query_angles
    trajectory_residual = reference_trajectories - query_trajectories
    magnitude = np.hypot(trajectory_residual[..., 0], trajectory_residual[..., 1])

    angle_residual[~supported] = np.nan
    trajectory_residual[~supported] = np.nan
    magnitude[~supported] = np.nan

    reference_root = np.interp(
        reference_seconds, reference.seconds, _root_speed(reference), left=np.nan, right=np.nan
    )
    query_root = np.interp(
        mapped_query_seconds, query.seconds, _root_speed(query), left=np.nan, right=np.nan
    )

    return AlignedDeviation(
        alignment_id=alignment_id,
        reference_id=reference.recording_id,
        query_id=query.recording_id,
        reference_seconds=reference_seconds,
        mapped_query_seconds=mapped_query_seconds,
        angle_residual=angle_residual,
        trajectory_residual=trajectory_residual,
        trajectory_magnitude=magnitude,
        supported=supported,
        root_speed_reference=reference_root,
        root_speed_query=query_root,
    )


def residual_limb_lag(
    deviation: AlignedDeviation,
    *,
    window_seconds: float = LAG_WINDOW_SECONDS,
    search_seconds: float = LAG_SEARCH_SECONDS,
) -> list[tuple[str, float, float, int]]:
    """Residual lead or lag of each limb signal under the one global mapping.

    The architecture deliberately uses a single body-level correspondence; if
    each limb were warped to its own best alignment, a real coordination
    difference would be absorbed by the warping and become invisible.  So the
    global mapping is applied first, and what is measured here is whatever
    timing offset each limb still shows *afterwards*.  A non-zero value is a
    coordination observation, not a correction to apply.
    """

    seconds = deviation.reference_seconds
    if seconds.size < 10:
        return []
    step = float(np.median(np.diff(seconds)))
    if step <= 0:
        return []
    half = max(int(round(window_seconds / step)), 5)
    reach = max(int(round(search_seconds / step)), 1)

    results: list[tuple[str, float, float, int]] = []
    for column, (name, _index) in enumerate(TRAJECTORY_LANDMARKS):
        magnitude = deviation.trajectory_magnitude[:, column]
        supported = np.isfinite(magnitude)
        if supported.sum() < 4 * half:
            results.append((name, float("nan"), float("nan"), 0))
            continue
        lags: list[float] = []
        for centre in range(half, seconds.size - half, half):
            window = slice(centre - half, centre + half)
            local = magnitude[window]
            if not np.isfinite(local).all():
                continue
            best_lag, best_value = 0, float("inf")
            for shift in range(-reach, reach + 1):
                rolled = np.roll(local, shift)
                trimmed = rolled[reach:-reach] if reach < local.size // 2 else rolled
                value = float(np.nanmean(np.abs(trimmed)))
                if value < best_value:
                    best_lag, best_value = shift, value
            lags.append(best_lag * step)
        array = np.asarray(lags, dtype=np.float64)
        results.append(
            (
                name,
                float(np.median(array)) if array.size else float("nan"),
                float(array.std()) if array.size else float("nan"),
                int(array.size),
            )
        )
    return results


def top_intervals(
    deviation: AlignedDeviation,
    *,
    interval_seconds: float = INTERVAL_SECONDS,
    minimum_support: float = INTERVAL_MINIMUM_SUPPORT,
    limit: int = TOP_INTERVAL_COUNT,
) -> list[dict[str, object]]:
    """Well-supported intervals with the largest mean trajectory residual."""

    seconds = deviation.reference_seconds
    if seconds.size < 4:
        return []
    step = float(np.median(np.diff(seconds)))
    width = max(int(round(interval_seconds / max(step, 1e-9))), 2)

    found: list[dict[str, object]] = []
    for start in range(0, seconds.size - width, max(width // 2, 1)):
        stop = start + width
        window = deviation.trajectory_magnitude[start:stop]
        support = float(np.isfinite(window).mean())
        if support < minimum_support:
            continue
        finite = window[np.isfinite(window)]
        if finite.size == 0:
            continue
        per_landmark = np.nanmean(window, axis=0)
        leading = int(np.nanargmax(per_landmark))
        found.append(
            {
                "start_seconds": float(seconds[start]),
                "end_seconds": float(seconds[stop - 1]),
                "mean_residual": float(finite.mean()),
                "max_residual": float(finite.max()),
                "support_fraction": support,
                "leading_landmark": TRAJECTORY_LANDMARKS[leading][0],
                "leading_landmark_residual": float(per_landmark[leading]),
                "mapped_query_start_seconds": float(deviation.mapped_query_seconds[start]),
                "mapped_query_end_seconds": float(deviation.mapped_query_seconds[stop - 1]),
            }
        )

    found.sort(key=lambda item: -float(item["mean_residual"]))
    # Keep the reported intervals disjoint so one broad difference is not
    # published as eight overlapping findings.
    kept: list[dict[str, object]] = []
    for item in found:
        if all(
            float(item["end_seconds"]) < float(other["start_seconds"])
            or float(item["start_seconds"]) > float(other["end_seconds"])
            for other in kept
        ):
            kept.append(item)
        if len(kept) >= limit:
            break
    return kept


def _statistics(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {}
    return {
        "count": float(finite.size),
        "mean_signed": float(finite.mean()),
        "mean_absolute": float(np.abs(finite).mean()),
        "median_absolute": float(np.median(np.abs(finite))),
        "p95_absolute": float(np.quantile(np.abs(finite), 0.95)),
        "max_absolute": float(np.abs(finite).max()),
        "std": float(finite.std()),
    }


def build_tables(
    deviations: Sequence[AlignedDeviation],
    interval_scopes: Mapping[str, Sequence[tuple[str, int, float, float]]] = {},
) -> tuple[TableSpec, ...]:
    """Build the six canonical Experiment 8 tables."""

    definition_rows: list[tuple[object, ...]] = []
    for name, first, vertex, last in ANGLE_DEFINITIONS:
        definition_rows.append(
            (
                f"projected_angle:{name}",
                "posture",
                f"{first}|{vertex}|{last}",
                "degrees",
                "pelvis_scale",
                "projected_two_dimensional_not_anatomical",
            )
        )
    for name, index in TRAJECTORY_LANDMARKS:
        definition_rows.append(
            (
                f"trajectory:{name}",
                "trajectory",
                str(index),
                "pelvis_scale_units",
                "pelvis_scale",
                "torso_scaled_projection",
            )
        )
    definition_rows.append(
        (
            "root:pelvis_speed",
            "root_trunk",
            "23|24",
            "image_units_per_s",
            "image",
            "absolute_image_position_confounds_camera_setup_do_not_compare_offsets",
        )
    )

    series_rows: list[tuple[object, ...]] = []
    summary_rows: list[tuple[object, ...]] = []
    lag_rows: list[tuple[object, ...]] = []
    interval_rows: list[tuple[object, ...]] = []
    sensitivity_rows: list[tuple[object, ...]] = []

    for deviation in deviations:
        seconds = deviation.reference_seconds
        for column, (name, *_rest) in enumerate(ANGLE_DEFINITIONS):
            values = deviation.angle_residual[:, column]
            for index in range(values.size):
                value = values[index]
                ok = bool(np.isfinite(value))
                series_rows.append(
                    (
                        deviation.alignment_id,
                        f"projected_angle:{name}",
                        f"{seconds[index]:.6f}",
                        f"{deviation.mapped_query_seconds[index]:.6f}"
                        if np.isfinite(deviation.mapped_query_seconds[index])
                        else "",
                        f"{value:.9f}" if ok else "",
                        f"{abs(value):.9f}" if ok else "",
                        "available" if ok else "unavailable",
                    )
                )
            for statistic, value in sorted(_statistics(values).items()):
                summary_rows.append(
                    (
                        deviation.alignment_id,
                        "projected_angle",
                        name,
                        statistic,
                        f"{value:.9f}",
                        "degrees",
                    )
                )

        for column, (name, _index) in enumerate(TRAJECTORY_LANDMARKS):
            magnitude = deviation.trajectory_magnitude[:, column]
            for index in range(magnitude.size):
                value = magnitude[index]
                ok = bool(np.isfinite(value))
                series_rows.append(
                    (
                        deviation.alignment_id,
                        f"trajectory:{name}",
                        f"{seconds[index]:.6f}",
                        f"{deviation.mapped_query_seconds[index]:.6f}"
                        if np.isfinite(deviation.mapped_query_seconds[index])
                        else "",
                        "",
                        f"{value:.9f}" if ok else "",
                        "available" if ok else "unavailable",
                    )
                )
            for statistic, value in sorted(_statistics(magnitude).items()):
                summary_rows.append(
                    (
                        deviation.alignment_id,
                        "trajectory",
                        name,
                        statistic,
                        f"{value:.9f}",
                        "pelvis_scale_units",
                    )
                )

        # Body-part rollups.
        angle_names = [name for name, *_r in ANGLE_DEFINITIONS]
        for scope, members in (
            ("upper_body_angles", UPPER_ANGLES),
            ("lower_body_angles", LOWER_ANGLES),
            ("all_angles", tuple(angle_names)),
        ):
            columns = [angle_names.index(name) for name in members]
            for statistic, value in sorted(
                _statistics(deviation.angle_residual[:, columns]).items()
            ):
                summary_rows.append(
                    (deviation.alignment_id, "scope", scope, statistic, f"{value:.9f}", "degrees")
                )
        for scope, members in (
            ("upper_body_trajectory", ("left_wrist", "right_wrist", "left_elbow", "right_elbow")),
            ("lower_body_trajectory", ("left_ankle", "right_ankle", "left_knee", "right_knee")),
        ):
            names = [name for name, _i in TRAJECTORY_LANDMARKS]
            columns = [names.index(name) for name in members]
            for statistic, value in sorted(
                _statistics(deviation.trajectory_magnitude[:, columns]).items()
            ):
                summary_rows.append(
                    (
                        deviation.alignment_id,
                        "scope",
                        scope,
                        statistic,
                        f"{value:.9f}",
                        "pelvis_scale_units",
                    )
                )

        for statistic, value in sorted(_statistics(deviation.root_speed_reference).items()):
            summary_rows.append(
                (
                    deviation.alignment_id,
                    "root_trunk",
                    "reference_pelvis_speed",
                    statistic,
                    f"{value:.9f}",
                    "image_units_per_s",
                )
            )
        for statistic, value in sorted(_statistics(deviation.root_speed_query).items()):
            summary_rows.append(
                (
                    deviation.alignment_id,
                    "root_trunk",
                    "query_pelvis_speed",
                    statistic,
                    f"{value:.9f}",
                    "image_units_per_s",
                )
            )

        summary_rows.append(
            (
                deviation.alignment_id,
                "support",
                "aligned_points",
                "count",
                f"{float(deviation.supported.sum()):.9f}",
                "points",
            )
        )
        summary_rows.append(
            (
                deviation.alignment_id,
                "support",
                "supported_fraction",
                "value",
                f"{float(deviation.supported.mean()):.9f}",
                "fraction",
            )
        )

        for name, median, spread, count in residual_limb_lag(deviation):
            lag_rows.append(
                (
                    deviation.alignment_id,
                    name,
                    f"{median:.6f}" if np.isfinite(median) else "",
                    f"{spread:.6f}" if np.isfinite(spread) else "",
                    count,
                    "residual_lag_under_one_global_mapping",
                )
            )

        for rank, interval in enumerate(top_intervals(deviation), start=1):
            interval_rows.append(
                (
                    deviation.alignment_id,
                    rank,
                    f"{float(interval['start_seconds']):.6f}",
                    f"{float(interval['end_seconds']):.6f}",
                    f"{float(interval['mapped_query_start_seconds']):.6f}",
                    f"{float(interval['mapped_query_end_seconds']):.6f}",
                    f"{float(interval['mean_residual']):.9f}",
                    f"{float(interval['max_residual']):.9f}",
                    f"{float(interval['support_fraction']):.6f}",
                    interval["leading_landmark"],
                    f"{float(interval['leading_landmark_residual']):.9f}",
                    "observed_reference_to_reference_variation_not_error",
                )
            )

    # B2 against T1: how much of the apparent difference is the alignment?
    if len(deviations) >= 2:
        for index, first in enumerate(deviations):
            for second in deviations[index + 1 :]:
                sensitivity_rows.extend(_sensitivity(first, second))

    return (
        TableSpec(
            "feature_definitions",
            "feature_definitions.csv",
            (
                "feature_id",
                "feature_kind",
                "landmark_indices",
                "unit",
                "coordinate_space",
                "measurement_caveat",
            ),
            definition_rows,
        ),
        TableSpec(
            "residual_series",
            "residual_series.csv",
            (
                "alignment_id",
                "feature_id",
                "reference_elapsed_seconds",
                "mapped_query_elapsed_seconds",
                "signed_residual",
                "absolute_residual",
                "status",
            ),
            series_rows,
        ),
        TableSpec(
            "residual_summary",
            "residual_summary.csv",
            ("alignment_id", "scope_kind", "scope_id", "statistic_id", "value", "unit"),
            summary_rows,
        ),
        TableSpec(
            "residual_limb_lag",
            "residual_limb_lag.csv",
            (
                "alignment_id",
                "landmark_id",
                "median_residual_lag_seconds",
                "lag_standard_deviation_seconds",
                "window_count",
                "interpretation",
            ),
            lag_rows,
        ),
        TableSpec(
            "top_deviation_intervals",
            "top_deviation_intervals.csv",
            (
                "alignment_id",
                "rank",
                "reference_start_seconds",
                "reference_end_seconds",
                "mapped_query_start_seconds",
                "mapped_query_end_seconds",
                "mean_trajectory_residual",
                "max_trajectory_residual",
                "support_fraction",
                "leading_landmark",
                "leading_landmark_residual",
                "interpretation",
            ),
            interval_rows,
        ),
        TableSpec(
            "alignment_sensitivity",
            "alignment_sensitivity.csv",
            (
                "alignment_a",
                "alignment_b",
                "metric_id",
                "value",
                "unit",
            ),
            sensitivity_rows,
        ),
    )


def _sensitivity(first: AlignedDeviation, second: AlignedDeviation) -> list[tuple[object, ...]]:
    """How much of the measured difference is really the alignment choice?

    If two defensible alignments disagree about the residual by as much as the
    residual itself, then "the performances differ here" is not yet separable
    from "the alignments differ here", and the finding must be reported with
    that caveat rather than as a movement difference.
    """

    rows: list[tuple[object, ...]] = []
    shared = first.supported & second.supported
    if shared.sum() == 0:
        return rows

    timing = np.abs(first.mapped_query_seconds - second.mapped_query_seconds)[shared]
    rows.append(
        (
            first.alignment_id,
            second.alignment_id,
            "mean_mapped_time_difference",
            f"{float(np.nanmean(timing)):.6f}",
            "seconds",
        )
    )
    rows.append(
        (
            first.alignment_id,
            second.alignment_id,
            "max_mapped_time_difference",
            f"{float(np.nanmax(timing)):.6f}",
            "seconds",
        )
    )

    for label, left, right, unit in (
        (
            "angle",
            np.abs(first.angle_residual[shared]),
            np.abs(second.angle_residual[shared]),
            "degrees",
        ),
        (
            "trajectory",
            first.trajectory_magnitude[shared],
            second.trajectory_magnitude[shared],
            "pelvis_scale_units",
        ),
    ):
        left_mean = float(np.nanmean(left))
        right_mean = float(np.nanmean(right))
        rows.append(
            (
                first.alignment_id,
                second.alignment_id,
                f"{label}_mean_absolute_residual_a",
                f"{left_mean:.9f}",
                unit,
            )
        )
        rows.append(
            (
                first.alignment_id,
                second.alignment_id,
                f"{label}_mean_absolute_residual_b",
                f"{right_mean:.9f}",
                unit,
            )
        )
        rows.append(
            (
                first.alignment_id,
                second.alignment_id,
                f"{label}_residual_difference",
                f"{right_mean - left_mean:.9f}",
                unit,
            )
        )
        denominator = max(abs(left_mean), abs(right_mean), 1e-12)
        rows.append(
            (
                first.alignment_id,
                second.alignment_id,
                f"{label}_relative_sensitivity",
                f"{abs(right_mean - left_mean) / denominator:.9f}",
                "fraction",
            )
        )
    return rows
