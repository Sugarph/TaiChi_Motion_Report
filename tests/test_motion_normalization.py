from __future__ import annotations

from dataclasses import fields, replace
import math

import pytest

from taichi_motion.motion.normalization import (
    NormalizationSummary,
    measure_normalization,
    normalize_frame,
    summarize_normalization,
)
from taichi_motion.motion.schema import (
    EXPECTED_EXTRACTION_GENERATION_TOKEN,
    DerivedPoseRow,
)
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES


SOURCE_SHA = "a" * 64
MODEL_SHA = "b" * 64


def _row(
    index: int,
    *,
    x: float | None,
    y: float | None,
    available: bool = True,
    variant: str = "interpolated_image",
    diagnostic_codes: tuple[str, ...] = (),
) -> DerivedPoseRow:
    return DerivedPoseRow(
        recording_id="take_a",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
        bag_timestamp_ns=10_000,
        header_timestamp_ns=None,
        source_frame_index=4,
        landmark_index=index,
        landmark_name=POSE_LANDMARK_NAMES[index],
        track_id=7,
        raw_tracking_status="selected",
        visibility=0.9,
        presence=0.8,
        reliability=0.8,
        x=x if available else None,
        y=y if available else None,
        available=available,
        coordinate_system="image" if variant == "interpolated_image" or variant.startswith("smoothed_") else "pelvis_scale",
        variant=variant,
        diagnostic_codes=diagnostic_codes,
    )


def _pose_with_torso(
    *,
    offset: tuple[float, float],
    scale: float,
    variant: str = "interpolated_image",
) -> tuple[DerivedPoseRow, ...]:
    ox, oy = offset
    rows = [
        _row(index, x=ox + scale * (0.07 * index), y=oy + scale * (0.03 * index), variant=variant)
        for index in range(33)
    ]
    # Four torso distances are all finite and strictly positive.
    geometry = {
        11: (0.0, 0.0),
        12: (4.0, 0.0),
        23: (1.0, 3.0),
        24: (1.0, 1.0),
    }
    return _ordered(tuple(
        replace(rows[index], x=ox + scale * point[0], y=oy + scale * point[1])
        for index, point in geometry.items()
    ) + tuple(rows[index] for index in range(33) if index not in geometry))


def _ordered(rows: tuple[DerivedPoseRow, ...]) -> tuple[DerivedPoseRow, ...]:
    return tuple(sorted(rows, key=lambda row: row.landmark_index))


def test_pelvis_torso_normalization_is_translation_and_scale_invariant() -> None:
    base = _pose_with_torso(offset=(0.1, 0.2), scale=0.1)
    moved = _pose_with_torso(offset=(0.5, -0.3), scale=0.4)
    left = normalize_frame(base, measure_normalization(base), "normalized_image_w5")
    right = normalize_frame(moved, measure_normalization(moved), "normalized_image_w5")

    for left_row, right_row in zip(left, right, strict=True):
        assert left_row.x == pytest.approx(right_row.x)
        assert left_row.y == pytest.approx(right_row.y)


def test_measure_uses_exact_median_of_four_torso_distances() -> None:
    rows = _pose_with_torso(offset=(0.0, 0.0), scale=1.0)

    evidence = measure_normalization(rows)

    assert evidence.available is True
    assert evidence.contributing_distances == pytest.approx(
        (4.0, 2.0, math.sqrt(10.0), math.sqrt(10.0))
    )
    assert evidence.scale == pytest.approx(math.sqrt(10.0))
    assert evidence.pelvis_x == pytest.approx(1.0)
    assert evidence.pelvis_y == pytest.approx(2.0)


def test_missing_hip_makes_evidence_unavailable_and_propagates() -> None:
    rows = list(_pose_with_torso(offset=(0.0, 0.0), scale=1.0))
    rows[23] = replace(rows[23], available=False, x=None, y=None, diagnostic_codes=("coordinates_unavailable",))
    rows = _ordered(tuple(rows))

    evidence = measure_normalization(rows)
    normalized = normalize_frame(rows, evidence, "normalized_image_unsmoothed")

    assert evidence.available is False
    assert evidence.scale is None
    assert "pelvis_unavailable" in evidence.reason_codes
    assert all(not row.available and row.x is None and row.y is None for row in normalized)
    assert "normalization_unavailable" in normalized[0].diagnostic_codes
    assert "coordinates_unavailable" in normalized[23].diagnostic_codes


def test_fewer_than_three_positive_distances_makes_scale_unavailable() -> None:
    rows = list(_pose_with_torso(offset=(0.0, 0.0), scale=1.0))
    for index in (12, 24):
        rows[index] = replace(rows[index], available=False, x=None, y=None)
    evidence = measure_normalization(_ordered(tuple(rows)))

    assert evidence.available is False
    assert evidence.scale is None
    assert len(evidence.contributing_distances) < 3
    assert "insufficient_scale_evidence" in evidence.reason_codes


def test_unavailable_landmarks_remain_unavailable_when_scale_is_valid() -> None:
    rows = list(_pose_with_torso(offset=(0.0, 0.0), scale=1.0))
    rows[5] = replace(rows[5], available=False, x=None, y=None, diagnostic_codes=("raw_invalid",))
    rows = _ordered(tuple(rows))

    evidence = measure_normalization(rows)
    normalized = normalize_frame(rows, evidence, "normalized_image_w5")

    assert evidence.available is True
    assert normalized[5].available is False
    assert normalized[5].x is None and normalized[5].y is None
    assert "raw_invalid" in normalized[5].diagnostic_codes
    assert normalized[11].available is True


def test_measure_rejects_nonfinite_coordinate_without_fabricating_scale() -> None:
    rows = list(_pose_with_torso(offset=(0.0, 0.0), scale=1.0))
    object.__setattr__(rows[11], "x", float("nan"))
    try:
        evidence = measure_normalization(_ordered(tuple(rows)))
    finally:
        object.__setattr__(rows[11], "x", 0.0)

    assert evidence.available is False
    assert evidence.scale is None
    assert "insufficient_scale_evidence" in evidence.reason_codes


def test_normalization_preserves_side_labels_and_has_only_two_d_coordinates() -> None:
    rows = _pose_with_torso(offset=(0.0, 0.0), scale=1.0)
    output = normalize_frame(rows, measure_normalization(rows), "normalized_image_w9")

    assert [(row.landmark_index, row.landmark_name) for row in output] == [
        (index, POSE_LANDMARK_NAMES[index]) for index in range(33)
    ]
    assert all(row.coordinate_system == "pelvis_scale" for row in output)
    assert {field.name for field in fields(DerivedPoseRow)} >= {"x", "y"}
    assert not {field.name for field in fields(DerivedPoseRow)} & {
        "z",
        "world_x",
        "world_y",
        "world_z",
        "depth",
        "rotation",
        "mirror",
    }


def test_normalize_rejects_normalized_inputs_and_unknown_output_variant() -> None:
    rows = _pose_with_torso(offset=(0.0, 0.0), scale=1.0)
    with pytest.raises(ValueError, match="input rows"):
        normalize_frame(
            tuple(replace(row, variant="normalized_image_w5", coordinate_system="pelvis_scale") for row in rows),
            measure_normalization(rows),
            "normalized_image_w5",
        )
    with pytest.raises(ValueError, match="output_variant"):
        normalize_frame(rows, measure_normalization(rows), "normalized_image_unknown")


def test_summarize_normalization_reports_scale_coverage_and_diagnostics() -> None:
    available = measure_normalization(_pose_with_torso(offset=(0.0, 0.0), scale=1.0))
    unavailable = NormalizationSummary  # keep the public type exercised by the import
    del unavailable
    summary = summarize_normalization((available,))

    assert isinstance(summary, NormalizationSummary)
    assert summary.total_count == 1
    assert summary.available_count == 1
    expected_scale = math.sqrt(10.0)
    assert summary.scale_quantiles[3] == pytest.approx(expected_scale)
    assert summary.scale_median == pytest.approx(expected_scale)


def test_summarize_normalization_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one"):
        summarize_normalization(())
