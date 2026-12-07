from __future__ import annotations

from dataclasses import replace
import math

import pytest

from taichi_motion.motion.cleaning import (
    interpolate_internal_one_frame,
    inventory_gaps,
    mask_frame,
    smooth_candidates,
    summarize_confidence,
    summarize_confidence_by_landmark,
    summarize_smoothing,
)
from taichi_motion.motion.schema import DerivedPoseRow, RawPoseFrame
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES
from taichi_motion.pose.storage import RawPoseRow


SOURCE_SHA = "a" * 64
MODEL_SHA = "b" * 64


def _raw_row(
    index: int,
    *,
    valid: bool = True,
    visibility: float | None = 0.5,
    presence: float | None = 0.25,
    tracking_status: str = "selected",
    diagnostics: tuple[str, ...] = (),
) -> RawPoseRow:
    coordinate = index / 100.0 if valid else None
    return RawPoseRow(
        recording_id="take_a",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        bag_timestamp_ns=1_000_000,
        header_timestamp_ns=None,
        source_frame_index=0,
        mediapipe_timestamp_ms=1_000,
        image_width=640,
        image_height=480,
        landmark_index=index,
        landmark_name=POSE_LANDMARK_NAMES[index],
        track_id=3 if tracking_status == "selected" else None,
        raw_hypothesis_count=1,
        group_count=1,
        tracking_status=tracking_status,
        x=coordinate,
        y=coordinate,
        z=0.0 if valid else None,
        world_x=0.0 if valid else None,
        world_y=0.0 if valid else None,
        world_z=0.0 if valid else None,
        visibility=visibility if valid else None,
        presence=presence if valid else None,
        valid=valid,
        variant="raw",
        diagnostic_codes=diagnostics,
    )


def _raw_frame(
    *,
    valid: bool = True,
    visibility: float | None = 0.5,
    presence: float | None = 0.25,
    tracking_status: str = "selected",
    diagnostics: tuple[str, ...] = (),
) -> RawPoseFrame:
    rows = tuple(
        _raw_row(
            index,
            valid=valid,
            visibility=visibility,
            presence=presence,
            tracking_status=tracking_status,
            diagnostics=diagnostics,
        )
        for index in range(33)
    )
    return RawPoseFrame(
        recording_id="take_a",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        bag_timestamp_ns=1_000_000,
        header_timestamp_ns=None,
        source_frame_index=0,
        mediapipe_timestamp_ms=1_000,
        track_id=3 if tracking_status == "selected" else None,
        tracking_status=tracking_status,
        rows=rows,
    )


def _masked_series(
    *,
    x: tuple[float | None, ...],
    timestamps_ns: tuple[int, ...],
    track_ids: tuple[int | None, ...],
    source_frame_indices: tuple[int, ...] | None = None,
    tracking_statuses: tuple[str, ...] | None = None,
    diagnostics: tuple[tuple[str, ...], ...] | None = None,
) -> tuple[tuple[DerivedPoseRow, ...], ...]:
    if source_frame_indices is None:
        source_frame_indices = tuple(range(len(x)))
    if tracking_statuses is None:
        tracking_statuses = ("selected",) * len(x)
    if diagnostics is None:
        diagnostics = ((),) * len(x)
    frames: list[tuple[DerivedPoseRow, ...]] = []
    for frame_index, (coordinate, timestamp_ns, track_id, source_frame_index, tracking_status, frame_diagnostics) in enumerate(
        zip(
            x,
            timestamps_ns,
            track_ids,
            source_frame_indices,
            tracking_statuses,
            diagnostics,
            strict=True,
        )
    ):
        source = mask_frame(_raw_frame())
        rows = tuple(
            replace(
                row,
                source_frame_index=source_frame_index,
                bag_timestamp_ns=timestamp_ns,
                track_id=track_id,
                raw_tracking_status=(
                    tracking_status if row.landmark_index == 0 else row.raw_tracking_status
                ),
                x=coordinate if row.landmark_index == 0 else row.x,
                y=coordinate if row.landmark_index == 0 else row.y,
                available=(coordinate is not None if row.landmark_index == 0 else row.available),
                visibility=(None if row.landmark_index == 0 and coordinate is None else row.visibility),
                presence=(None if row.landmark_index == 0 and coordinate is None else row.presence),
                reliability=(None if row.landmark_index == 0 and coordinate is None else row.reliability),
                diagnostic_codes=(
                    tuple(sorted(set((*row.diagnostic_codes, *frame_diagnostics, "coordinates_unavailable"))))
                    if row.landmark_index == 0 and coordinate is None
                    else tuple(sorted(set((*row.diagnostic_codes, *frame_diagnostics))))
                ),
            )
            for row in source
        )
        frames.append(rows)
    return tuple(frames)


def _interpolated_series(
    timestamps_ns: tuple[int, ...],
    values: tuple[float | None, ...],
    *,
    source_frame_indices: tuple[int, ...] | None = None,
) -> tuple[tuple[DerivedPoseRow, ...], ...]:
    """Build a canonical interpolated series with landmark zero as the signal."""

    frames = _masked_series(
        x=values,
        timestamps_ns=timestamps_ns,
        track_ids=tuple(7 if value is not None else None for value in values),
        source_frame_indices=source_frame_indices,
    )
    return tuple(
        tuple(
            replace(
                row,
                variant="interpolated_image",
                diagnostic_codes=tuple(
                    code for code in row.diagnostic_codes if code != "coordinates_unavailable"
                ),
            )
            for row in frame
        )
        for frame in frames
    )


def _irregular_times(window: int) -> tuple[int, ...]:
    offsets_s = (0.0, 0.7, 1.9, 3.4, 5.8, 8.7, 12.1, 15.9, 20.2, 25.0, 30.3, 36.1, 42.4, 49.2, 56.5)
    start = 100_000_000_000
    center = window // 2
    selected = offsets_s[:window]
    shift = offsets_s[center]
    return tuple(start + int(round((value - shift) * 1_000_000_000)) for value in selected)


def test_interpolates_only_internal_adjacent_same_track_gap() -> None:
    frames = _masked_series(
        x=(0.0, None, 4.0),
        timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
        track_ids=(7, None, 7),
    )

    output, gaps = interpolate_internal_one_frame(frames)

    assert output[1][0].x == pytest.approx(1.0)
    assert output[1][0].visibility is None
    assert gaps[0].status == "interpolated"
    assert gaps[0].left_source_frame_index == 0
    assert gaps[0].right_source_frame_index == 2


@pytest.mark.parametrize(
    ("case", "expected_reason", "kwargs"),
    (
        (
            "endpoint",
            "endpoint_gap",
            dict(
                x=(None, 4.0),
                timestamps_ns=(1_000_000_000, 4_000_000_000),
                track_ids=(None, 7),
            ),
        ),
        (
            "two_frame",
            "gap_length_not_one",
            dict(
                x=(0.0, None, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 2_000_000_000, 4_000_000_000),
                track_ids=(7, None, None, 7),
            ),
        ),
        (
            "nonadjacent_source_index",
            "nonadjacent_source_index",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 7),
                source_frame_indices=(0, 1, 3),
            ),
        ),
        (
            "duplicate_timestamp",
            "nonincreasing_timestamp",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 0, 4_000_000_000),
                track_ids=(7, None, 7),
            ),
        ),
        (
            "decreasing_timestamp",
            "nonincreasing_timestamp",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 4_000_000_000, 1_000_000_000),
                track_ids=(7, None, 7),
            ),
        ),
        (
            "missing_boundary_track_id",
            "boundary_track_id_unavailable",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(None, None, 7),
            ),
        ),
        (
            "different_boundary_track_id",
            "boundary_track_id_mismatch",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 8),
            ),
        ),
        (
            "ambiguous_boundary",
            "ambiguous_boundary",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 7),
                tracking_statuses=("ambiguous", "selected", "selected"),
            ),
        ),
        (
            "tracker_reset",
            "tracker_reset_boundary",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 7),
                diagnostics=((), (), ("tracker_reset",)),
            ),
        ),
        (
            "decoder_discontinuity",
            "decoder_discontinuity_boundary",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 7),
                diagnostics=((), (), ("decoder_discontinuity",)),
            ),
        ),
        (
            "inference_failure",
            "inference_failed_boundary",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 7),
                diagnostics=((), (), ("inference_failed:RuntimeError",)),
            ),
        ),
        (
            "unavailable_boundary",
            "unavailable_boundary",
            dict(
                x=(0.0, None, 4.0),
                timestamps_ns=(0, 1_000_000_000, 4_000_000_000),
                track_ids=(7, None, 7),
                tracking_statuses=("selected", "selected", "unavailable"),
            ),
        ),
        (
            "nonfinite_result",
            "nonfinite_interpolation_result",
            dict(
                x=(1.0e308, None, -1.0e308),
                timestamps_ns=(0, 1_000_000_000, 2_000_000_000),
                track_ids=(7, None, 7),
            ),
        ),
    ),
)
def test_rejected_gap_remains_unavailable_with_one_reason_code(
    case: str,
    expected_reason: str,
    kwargs: dict[str, object],
) -> None:
    del case
    frames = _masked_series(**kwargs)

    output, gaps = interpolate_internal_one_frame(frames)

    gap = output[1][0] if len(output) > 2 else output[0][0]
    assert gap.available is False
    assert gap.x is None and gap.y is None
    assert len(gaps) == 1
    assert gaps[0].status == "unavailable"
    assert gaps[0].reason_codes == (expected_reason,)
    if expected_reason == "endpoint_gap":
        assert gaps[0].left_source_frame_index is None or gaps[0].right_source_frame_index is None
    assert expected_reason in gap.diagnostic_codes


def test_inventory_groups_maximal_unavailable_runs_per_landmark() -> None:
    frames = _masked_series(
        x=(None, None, 2.0, None, 4.0),
        timestamps_ns=(0, 1_000_000_000, 2_000_000_000, 3_000_000_000, 4_000_000_000),
        track_ids=(None, None, 7, None, 7),
    )

    gaps = inventory_gaps(frames)

    assert len(gaps) == 2
    assert [(gap.source_frame_index, gap.gap_length) for gap in gaps] == [(0, 2), (3, 1)]
    assert gaps[0].reason_codes == ("endpoint_gap",)
    assert gaps[1].reason_codes == ()
    assert frames[3][0].available is False
    assert frames[3][0].x is None and frames[3][0].y is None


def test_interpolation_preserves_frame_lineage_and_does_not_bridge_landmarks() -> None:
    frames = _masked_series(
        x=(0.0, None, 4.0),
        timestamps_ns=(10, 20, 40),
        track_ids=(7, None, 7),
        source_frame_indices=(10, 11, 12),
    )

    output, gaps = interpolate_internal_one_frame(frames)

    assert output[1][0].source_frame_index == 11
    assert output[1][0].bag_timestamp_ns == 20
    assert output[1][0].variant == "interpolated_image"
    assert output[1][0].diagnostic_codes == (
        "coordinates_unavailable",
        "interpolated_internal_one_frame",
    )
    assert output[1][1].available is True
    assert output[1][1].variant == "interpolated_image"
    assert gaps[0].left_source_frame_index == 10
    assert gaps[0].right_source_frame_index == 12


@pytest.mark.parametrize("window", (5, 9, 15))
def test_centered_quadratic_smoother_recovers_quadratic_at_irregular_times(
    window: int,
) -> None:
    times = _irregular_times(window)
    center_time = times[window // 2] / 1_000_000_000
    relative_times = tuple(timestamp / 1_000_000_000 - center_time for timestamp in times)
    values = tuple(2.0 + 3.0 * t + 0.5 * t * t for t in relative_times)

    output = smooth_candidates(_interpolated_series(times, values))[window]

    center = window // 2
    assert output[center][0].x == pytest.approx(values[center], abs=1e-10)
    assert output[center][0].variant == f"smoothed_image_w{window}"


@pytest.mark.parametrize(
    ("formula", "expected"),
    (
        (lambda t: 4.25, 4.25),
        (lambda t: 2.0 + 1.75 * t, 2.0),
    ),
)
def test_centered_smoother_recovers_constant_and_linear_signals(
    formula: object,
    expected: float,
) -> None:
    window = 5
    times = _irregular_times(window)
    center_time = times[window // 2] / 1_000_000_000
    relative_times = tuple(timestamp / 1_000_000_000 - center_time for timestamp in times)
    values = tuple(formula(t) for t in relative_times)  # type: ignore[operator]

    output = smooth_candidates(_interpolated_series(times, values))[window]

    assert output[window // 2][0].x == pytest.approx(expected, abs=1e-10)


def test_smoother_marks_unavailable_endpoints_without_copying_input() -> None:
    times = tuple(index * 1_000_000_000 for index in range(7))
    values = tuple(float(index * index) for index in range(7))
    rows = _interpolated_series(times, values)

    output = smooth_candidates(rows)[5]

    for index in (0, 1, 5, 6):
        assert output[index][0].available is False
        assert output[index][0].x is None and output[index][0].y is None
        assert output[index][0].x != rows[index][0].x
        assert "smoothing_window_unavailable" in output[index][0].diagnostic_codes


def test_smoother_does_not_cross_an_unavailable_interior_landmark() -> None:
    times = tuple(index * 1_000_000_000 for index in range(7))
    values = (0.0, 1.0, None, 9.0, 16.0, 25.0, 36.0)
    rows = _interpolated_series(times, values)

    output = smooth_candidates(rows)[5]

    assert output[3][0].available is False
    assert output[3][0].x is None
    assert "smoothing_unavailable_input" in output[3][0].diagnostic_codes


def test_smoother_does_not_cross_a_source_frame_gap() -> None:
    times = tuple(index * 1_000_000_000 for index in range(7))
    values = tuple(float(index) for index in range(7))
    rows = _interpolated_series(
        times,
        values,
        source_frame_indices=(0, 1, 2, 4, 5, 6, 7),
    )

    output = smooth_candidates(rows)[5]

    assert output[3][0].available is False
    assert "smoothing_source_gap" in output[3][0].diagnostic_codes


def test_smoother_rejects_duplicate_timestamps_without_fallback_copy() -> None:
    times = (0, 1_000_000_000, 2_000_000_000, 2_000_000_000, 4_000_000_000, 5_000_000_000, 6_000_000_000)
    values = tuple(float(index) for index in range(7))
    rows = _interpolated_series(times, values)

    output = smooth_candidates(rows)[5]

    assert output[3][0].available is False
    assert output[3][0].x is None
    assert "smoothing_nonincreasing_timestamp" in output[3][0].diagnostic_codes


def test_smoother_rejects_rank_deficient_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    times = tuple(index * 1_000_000_000 for index in range(5))
    values = tuple(float(index) for index in range(5))
    rows = _interpolated_series(times, values)

    def rank_deficient(*args: object, **kwargs: object) -> tuple[object, ...]:
        del args, kwargs
        return np.zeros(3), np.array(()), 2, np.array((1.0,))

    monkeypatch.setattr(np.linalg, "lstsq", rank_deficient)
    output = smooth_candidates(rows)[5]

    assert output[2][0].available is False
    assert output[2][0].x is None
    assert "smoothing_rank_deficient" in output[2][0].diagnostic_codes


def test_smoother_rejects_nonfinite_fit_result(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    times = tuple(index * 1_000_000_000 for index in range(5))
    values = tuple(float(index) for index in range(5))
    rows = _interpolated_series(times, values)

    def nonfinite(*args: object, **kwargs: object) -> tuple[object, ...]:
        del args, kwargs
        return np.array((float("inf"), 0.0, 0.0)), np.array(()), 3, np.array((1.0,))

    monkeypatch.setattr(np.linalg, "lstsq", nonfinite)
    output = smooth_candidates(rows)[5]

    assert output[2][0].available is False
    assert output[2][0].x is None
    assert "smoothing_nonfinite_result" in output[2][0].diagnostic_codes


def test_smoother_does_not_mutate_interpolated_input() -> None:
    times = tuple(index * 1_000_000_000 for index in range(7))
    values = tuple(float(index * index) for index in range(7))
    rows = _interpolated_series(times, values)
    original = rows

    smooth_candidates(rows)

    assert rows == original


def test_smoothing_summary_is_timestamp_aware_and_reprojects_counts() -> None:
    times = (0, 1_000_000_000, 3_000_000_000, 6_000_000_000, 10_000_000_000)
    values = (0.0, 1.0, 4.0, 10.0, 20.0)
    input_rows = _interpolated_series(times, values)
    input_rows = tuple(
        tuple(
            (
                replace(row, y=0.0)
                if row.landmark_index == 0
                else replace(row, available=False, x=None, y=None)
            )
            for row in frame
        )
        for frame in input_rows
    )
    output_rows = tuple(
        tuple(
            replace(
                row,
                x=(None if row.x is None else row.x + 1.0),
                y=(None if row.y is None else row.y),
                variant="smoothed_image_w5",
                coordinate_system="image",
            )
            for row in frame
        )
        for frame in input_rows
    )

    summary = summarize_smoothing(input_rows, output_rows, 5)

    assert summary.window == 5
    assert summary.common_count == 5
    assert summary.rms_displacement == pytest.approx(1.0)
    assert summary.displacement_quantiles == pytest.approx((1.0, 1.0, 1.0))
    assert summary.input_first_difference_quantiles == pytest.approx((1.75, 2.35, 2.485))
    assert summary.output_first_difference_quantiles == pytest.approx(summary.input_first_difference_quantiles)
    assert summary.coverage_by_landmark[0] == pytest.approx(1.0)
    assert all(value == 0.0 for value in summary.coverage_by_landmark[1:])

    with pytest.raises(ValueError, match="reproject"):
        summarize_smoothing(input_rows, output_rows[:-1], 5)


def test_smoothing_preserves_center_confidence_channels_and_normalized_outputs() -> None:
    rows = _interpolated_series(
        _irregular_times(5),
        (0.0, 1.0, 4.0, 9.0, 16.0),
    )

    smoothed = smooth_candidates(rows)[5]
    center = smoothed[2][0]

    assert center.available is True
    assert center.visibility == pytest.approx(rows[2][0].visibility)
    assert center.presence == pytest.approx(rows[2][0].presence)
    assert center.reliability == pytest.approx(rows[2][0].reliability)

    from taichi_motion.motion.normalization import measure_normalization, normalize_frame

    evidence = measure_normalization(smoothed[2])
    normalized = normalize_frame(smoothed[2], evidence, "normalized_image_w5")
    assert normalized[0].visibility == pytest.approx(center.visibility)
    assert normalized[0].presence == pytest.approx(center.presence)
    assert normalized[0].reliability == pytest.approx(center.reliability)



def test_mask_uses_validity_not_confidence_threshold() -> None:
    frame = _raw_frame(visibility=0.01, presence=0.02)

    rows = mask_frame(frame)

    assert rows[0].available is True
    assert rows[0].reliability == pytest.approx(0.01)


def test_mask_clears_unavailable_coordinates_without_fabrication() -> None:
    rows = mask_frame(_raw_frame(valid=False, tracking_status="unavailable"))

    assert all(not row.available and row.x is None and row.y is None for row in rows)


def test_mask_keeps_ambiguous_tracking_unavailable_and_merges_diagnostics() -> None:
    frame = _raw_frame(
        valid=False,
        tracking_status="ambiguous",
        diagnostics=("ambiguous_person",),
    )

    rows = mask_frame(frame)

    assert all(not row.available for row in rows)
    assert "ambiguous_person" in rows[0].diagnostic_codes
    assert "raw_invalid" in rows[0].diagnostic_codes
    assert "tracking_ambiguous" in rows[0].diagnostic_codes


def test_mask_rejects_inference_failed_diagnostic_without_fabricating_coordinates() -> None:
    rows = mask_frame(
        _raw_frame(valid=True, diagnostics=("pose_inference_failed:RuntimeError",))
    )

    assert all(not row.available and row.x is None and row.y is None for row in rows)


def test_mask_retains_missing_confidence_as_audit_data() -> None:
    rows = mask_frame(_raw_frame(visibility=None, presence=None))

    assert all(row.available for row in rows)
    assert all(row.reliability is None for row in rows)
    summary = summarize_confidence(rows)
    assert summary.raw_count == 33
    assert summary.missing_count == 33
    assert summary.missing_visibility_count == 33
    assert summary.missing_presence_count == 33
    assert summary.missing_reliability_count == 33
    assert summary.visibility_quantiles == (None,) * 7


def test_mask_rejects_nonfinite_confidence_without_mutating_raw_frame() -> None:
    frame = _raw_frame()
    original = frame.rows[0]
    object.__setattr__(original, "visibility", math.nan)
    try:
        with pytest.raises(ValueError, match="visibility must be finite"):
            mask_frame(frame)
    finally:
        object.__setattr__(original, "visibility", 0.5)


def test_confidence_summary_uses_linear_quantiles_and_diagnostic_counts() -> None:
    rows = mask_frame(_raw_frame())
    selected = []
    for index, row in enumerate(rows):
        selected.append(
            replace(
                row,
                visibility=float(index),
                presence=float(index),
                reliability=float(index),
            )
        )

    summary = summarize_confidence(selected)

    assert summary.visibility_quantiles == pytest.approx(
        (0.0, 3.2, 8.0, 16.0, 24.0, 28.8, 32.0)
    )


def test_confidence_summary_reports_counts_and_quantiles() -> None:
    rows = mask_frame(_raw_frame(visibility=0.01, presence=0.02))

    summary = summarize_confidence(rows)

    assert summary.raw_count == 33
    assert summary.eligible_count == 33
    assert summary.visibility_quantiles[0] == pytest.approx(0.01)
    assert summary.presence_quantiles[-1] == pytest.approx(0.02)
    assert summary.reliability_quantiles[3] == pytest.approx(0.01)


def test_mask_does_not_mutate_raw_frame() -> None:
    frame = _raw_frame()
    original_rows = frame.rows

    mask_frame(frame)

    assert frame.rows == original_rows
    assert frame.rows[0].x == pytest.approx(0.0)
    assert frame.rows[0].visibility == pytest.approx(0.5)


def test_confidence_summary_rejects_empty_rows() -> None:
    with pytest.raises(ValueError, match="at least one row"):
        summarize_confidence(())


def test_confidence_summary_accepts_all_landmarks_for_one_recording() -> None:
    summary = summarize_confidence(_raw_frame())

    assert summary.raw_count == 33
    assert summary.eligible_count == 33


def test_confidence_summary_rejects_mixed_recordings() -> None:
    rows = list(mask_frame(_raw_frame()))
    rows[0] = replace(rows[0], recording_id="take_b")

    with pytest.raises(ValueError, match="same recording"):
        summarize_confidence(rows)


def test_confidence_summary_by_landmark_returns_canonical_complete_order() -> None:
    summaries = summarize_confidence_by_landmark(_raw_frame())

    assert len(summaries) == 33
    assert [item.landmark_index for item in summaries] == list(range(33))
    assert [item.landmark_name for item in summaries] == list(POSE_LANDMARK_NAMES)
    assert all(item.confidence.raw_count == 1 for item in summaries)


@pytest.mark.parametrize(
    "rows",
    (
        mask_frame(_raw_frame())[:-1],
        tuple(
            [*mask_frame(_raw_frame())[:-1], mask_frame(_raw_frame())[0]]
        ),
    ),
    ids=("missing_landmark", "duplicate_landmark"),
)
def test_confidence_summary_by_landmark_rejects_incomplete_recording(rows) -> None:
    with pytest.raises(ValueError, match="33 landmarks"):
        summarize_confidence_by_landmark(rows)
