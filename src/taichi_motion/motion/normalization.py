"""Pelvis-centred, robust torso-scale normalization for image pose rows.

The functions in this module operate only on one canonical image-coordinate
frame at a time.  They preserve the row provenance, confidence channels, and
availability decisions made by the preceding cleaning stage.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
import math
from typing import Final

import numpy as np

from ..pose.schema import POSE_LANDMARK_NAMES
from .schema import (
    DerivedPoseRow,
    IMAGE_COORDINATE_SYSTEM,
    NORMALIZED_VARIANTS,
    NormalizationEvidence,
    PELVIS_SCALE_COORDINATE_SYSTEM,
)


_LANDMARK_COUNT: Final = len(POSE_LANDMARK_NAMES)
_INPUT_VARIANTS: Final = (
    "interpolated_image",
    "smoothed_image_w5",
    "smoothed_image_w9",
    "smoothed_image_w15",
)
_DISTANCE_PAIRS: Final = ((11, 12), (23, 24), (11, 23), (12, 24))
_QUANTILE_LEVELS: Final = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)

PELVIS_UNAVAILABLE: Final = "pelvis_unavailable"
INSUFFICIENT_SCALE_EVIDENCE: Final = "insufficient_scale_evidence"
NORMALIZATION_UNAVAILABLE: Final = "normalization_unavailable"
NORMALIZATION_NONFINITE_RESULT: Final = "normalization_nonfinite_result"


@dataclass(frozen=True, slots=True)
class NormalizationSummary:
    """Descriptive coverage and scale evidence for a sequence of frames."""

    total_count: int
    available_count: int
    scale_quantiles: tuple[float | None, ...]
    diagnostic_counts: tuple[tuple[str, int], ...] = ()
    contributing_distance_counts: tuple[int, ...] = ()
    pelvis_available_count: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("total_count", "available_count"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        if self.total_count <= 0:
            raise ValueError("total_count must be positive")
        if self.available_count > self.total_count:
            raise ValueError("available_count must not exceed total_count")
        if len(self.scale_quantiles) != len(_QUANTILE_LEVELS):
            raise ValueError("scale_quantiles must contain seven quantiles")
        finite_scales = tuple(value for value in self.scale_quantiles if value is not None)
        if len(finite_scales) not in (0, len(_QUANTILE_LEVELS)):
            raise ValueError("scale_quantiles must be all finite or all unavailable")
        if any(
            value is None or not math.isfinite(value) or value <= 0
            for value in finite_scales
        ):
            raise ValueError("scale_quantiles must contain finite positive values")
        if any(left > right for left, right in zip(finite_scales, finite_scales[1:])):
            raise ValueError("scale_quantiles must be nondecreasing")
        if self.available_count == 0 and finite_scales:
            raise ValueError("scale quantiles require available normalization evidence")
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 0
            for count in self.contributing_distance_counts
        ):
            raise ValueError("contributing distance counts must be non-negative integers")
        if self.contributing_distance_counts and len(self.contributing_distance_counts) != self.total_count:
            raise ValueError("contributing distance counts must reproject total_count")
        if self.pelvis_available_count is not None:
            if (
                isinstance(self.pelvis_available_count, bool)
                or not isinstance(self.pelvis_available_count, int)
                or self.pelvis_available_count < 0
                or self.pelvis_available_count > self.total_count
            ):
                raise ValueError("pelvis_available_count must be within total_count")
        previous: str | None = None
        for code, count in self.diagnostic_counts:
            if not isinstance(code, str) or not code.strip():
                raise ValueError("diagnostic codes must be non-empty strings")
            if previous is not None and code <= previous:
                raise ValueError("diagnostic_counts must be sorted and unique")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("diagnostic counts must be non-negative integers")
            previous = code
        object.__setattr__(self, "scale_quantiles", tuple(self.scale_quantiles))
        object.__setattr__(
            self,
            "contributing_distance_counts",
            tuple(self.contributing_distance_counts),
        )

    @property
    def raw_count(self) -> int:
        """Compatibility spelling for the number of measured frames."""

        return self.total_count

    @property
    def eligible_count(self) -> int:
        """Compatibility spelling for available normalization evidence."""

        return self.available_count

    @property
    def finite_count(self) -> int:
        return self.available_count

    @property
    def unavailable_count(self) -> int:
        return self.total_count - self.available_count

    @property
    def missing_count(self) -> int:
        return self.unavailable_count

    @property
    def scale_minimum(self) -> float | None:
        return self.scale_quantiles[0]

    @property
    def scale_min(self) -> float | None:
        return self.scale_minimum

    @property
    def scale_median(self) -> float | None:
        return self.scale_quantiles[3]

    @property
    def scale_maximum(self) -> float | None:
        return self.scale_quantiles[-1]

    @property
    def scale_max(self) -> float | None:
        return self.scale_maximum


def _coerce_frame(rows: Iterable[DerivedPoseRow]) -> tuple[DerivedPoseRow, ...]:
    """Validate one image-coordinate frame without mutating its rows."""

    try:
        values = tuple(rows)
    except TypeError as exc:
        raise TypeError("normalization input rows must be iterable") from exc
    if len(values) != _LANDMARK_COUNT:
        raise ValueError("normalization input rows must contain exactly 33 landmarks")
    if any(not isinstance(row, DerivedPoseRow) for row in values):
        raise TypeError("normalization input rows must contain DerivedPoseRow values")
    if tuple(row.landmark_index for row in values) != tuple(range(_LANDMARK_COUNT)):
        raise ValueError("normalization input rows must use canonical landmark order")
    if any(row.landmark_name != POSE_LANDMARK_NAMES[row.landmark_index] for row in values):
        raise ValueError("normalization input rows must use canonical landmark names")
    if any(row.variant not in _INPUT_VARIANTS for row in values):
        raise ValueError("normalization input rows must use an interpolated or smoothed image variant")
    if any(row.variant != values[0].variant for row in values[1:]):
        raise ValueError("normalization input rows must use one image variant per frame")
    if any(row.coordinate_system != IMAGE_COORDINATE_SYSTEM for row in values):
        raise ValueError("normalization input rows must use image coordinates")
    first = values[0]
    for row in values[1:]:
        if any(
            getattr(row, field) != getattr(first, field)
            for field in (
                "recording_id",
                "source_sha256",
                "extraction_generation_token",
                "bag_timestamp_ns",
                "header_timestamp_ns",
                "source_frame_index",
            )
        ):
            raise ValueError("normalization input rows must use matching frame provenance")
    return values


def _point(row: DerivedPoseRow) -> tuple[float, float] | None:
    if not row.available or row.x is None or row.y is None:
        return None
    x = float(row.x)
    y = float(row.y)
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y


def _distance(rows: tuple[DerivedPoseRow, ...], left_index: int, right_index: int) -> float | None:
    left = _point(rows[left_index])
    right = _point(rows[right_index])
    if left is None or right is None:
        return None
    distance = math.hypot(left[0] - right[0], left[1] - right[1])
    if not math.isfinite(distance) or distance <= 0:
        return None
    return float(distance)


def measure_normalization(rows: Iterable[DerivedPoseRow]) -> NormalizationEvidence:
    """Measure pelvis midpoint and robust torso scale for one frame."""

    values = _coerce_frame(rows)
    hip_left = _point(values[23])
    hip_right = _point(values[24])
    pelvis_x: float | None = None
    pelvis_y: float | None = None
    reason_codes: set[str] = set()
    if hip_left is None or hip_right is None:
        reason_codes.add(PELVIS_UNAVAILABLE)
    else:
        pelvis_x = (hip_left[0] + hip_right[0]) / 2.0
        pelvis_y = (hip_left[1] + hip_right[1]) / 2.0
        if not math.isfinite(pelvis_x) or not math.isfinite(pelvis_y):
            pelvis_x = None
            pelvis_y = None
            reason_codes.add(PELVIS_UNAVAILABLE)

    distances = tuple(
        distance
        for left_index, right_index in _DISTANCE_PAIRS
        if (distance := _distance(values, left_index, right_index)) is not None
    )
    if len(distances) < 3:
        reason_codes.add(INSUFFICIENT_SCALE_EVIDENCE)
    scale = float(np.median(distances)) if len(distances) >= 3 else None
    available = (
        pelvis_x is not None
        and pelvis_y is not None
        and scale is not None
        and math.isfinite(scale)
        and scale > 0
    )
    if not available and scale is not None and (not math.isfinite(scale) or scale <= 0):
        scale = None
        reason_codes.add(INSUFFICIENT_SCALE_EVIDENCE)
    return NormalizationEvidence(
        source_frame_index=values[0].source_frame_index,
        available=available,
        pelvis_x=pelvis_x,
        pelvis_y=pelvis_y,
        scale=scale,
        contributing_distances=distances,
        reason_codes=tuple(sorted(reason_codes)),
    )


def normalize_frame(
    rows: Iterable[DerivedPoseRow],
    evidence: NormalizationEvidence,
    output_variant: str,
) -> tuple[DerivedPoseRow, ...]:
    """Apply pelvis translation and scalar division to one image frame."""

    values = _coerce_frame(rows)
    if not isinstance(evidence, NormalizationEvidence):
        raise TypeError("evidence must be a NormalizationEvidence")
    if output_variant not in NORMALIZED_VARIANTS:
        raise ValueError("output_variant must be a canonical normalized image variant")
    if evidence.source_frame_index != values[0].source_frame_index:
        raise ValueError("normalization evidence must match the input source frame")
    if evidence.available and (
        evidence.pelvis_x is None
        or evidence.pelvis_y is None
        or evidence.scale is None
        or not math.isfinite(evidence.pelvis_x)
        or not math.isfinite(evidence.pelvis_y)
        or not math.isfinite(evidence.scale)
        or evidence.scale <= 0
    ):
        raise ValueError("available normalization evidence must have finite pelvis and positive scale")
    evidence_reasons = set(evidence.reason_codes)
    output: list[DerivedPoseRow] = []
    for row in values:
        codes = set(row.diagnostic_codes)
        x: float | None = None
        y: float | None = None
        available = False
        point = _point(row)
        if evidence.available and point is not None:
            assert evidence.pelvis_x is not None
            assert evidence.pelvis_y is not None
            assert evidence.scale is not None
            x = (point[0] - evidence.pelvis_x) / evidence.scale
            y = (point[1] - evidence.pelvis_y) / evidence.scale
            if math.isfinite(x) and math.isfinite(y):
                available = True
            else:
                x = None
                y = None
                codes.add(NORMALIZATION_NONFINITE_RESULT)
        if not available and (not evidence.available or point is None):
            if not evidence.available:
                codes.add(NORMALIZATION_UNAVAILABLE)
                codes.update(evidence_reasons)
        output.append(
            replace(
                row,
                x=x,
                y=y,
                available=available,
                coordinate_system=PELVIS_SCALE_COORDINATE_SYSTEM,
                variant=output_variant,
                diagnostic_codes=tuple(sorted(codes)),
            )
        )
    return tuple(output)


def _coerce_evidence_frames(frames: Iterable[object]) -> tuple[NormalizationEvidence, ...]:
    try:
        values = tuple(frames)
    except TypeError as exc:
        raise TypeError("normalization frames must be iterable") from exc
    if not values:
        raise ValueError("normalization frames must contain at least one frame")
    if all(isinstance(value, NormalizationEvidence) for value in values):
        return values  # type: ignore[return-value]
    if all(isinstance(value, DerivedPoseRow) for value in values):
        return (measure_normalization(values),)  # type: ignore[arg-type]
    evidence: list[NormalizationEvidence] = []
    for frame in values:
        if isinstance(frame, NormalizationEvidence):
            evidence.append(frame)
        else:
            evidence.append(measure_normalization(frame))  # type: ignore[arg-type]
    return tuple(evidence)


def summarize_normalization(frames: Iterable[object]) -> NormalizationSummary:
    """Summarize normalization evidence without selecting a representation."""

    evidence = _coerce_evidence_frames(frames)
    scales = tuple(item.scale for item in evidence if item.available and item.scale is not None)
    if scales:
        quantiles = tuple(float(value) for value in np.quantile(scales, _QUANTILE_LEVELS, method="linear"))
    else:
        quantiles = (None,) * len(_QUANTILE_LEVELS)
    diagnostic_counts = tuple(sorted(Counter(code for item in evidence for code in item.reason_codes).items()))
    return NormalizationSummary(
        total_count=len(evidence),
        available_count=sum(item.available for item in evidence),
        scale_quantiles=quantiles,
        diagnostic_counts=diagnostic_counts,
        contributing_distance_counts=tuple(len(item.contributing_distances) for item in evidence),
        pelvis_available_count=sum(
            item.pelvis_x is not None and item.pelvis_y is not None for item in evidence
        ),
    )


__all__ = [
    "INSUFFICIENT_SCALE_EVIDENCE",
    "NORMALIZATION_NONFINITE_RESULT",
    "NORMALIZATION_UNAVAILABLE",
    "PELVIS_UNAVAILABLE",
    "NormalizationEvidence",
    "NormalizationSummary",
    "measure_normalization",
    "normalize_frame",
    "summarize_normalization",
]
