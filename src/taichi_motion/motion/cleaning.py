"""Hard masking and descriptive confidence evidence for raw pose frames."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
import math
from numbers import Real
import struct
from typing import Any

from .schema import (
    ConfidenceSummary,
    EXPECTED_EXTRACTION_GENERATION_TOKEN,
    DerivedPoseRow,
    GapDisposition,
    LandmarkConfidenceSummary,
    RawPoseFrame,
)
from ..pose.schema import POSE_LANDMARK_NAMES
from ..pose.storage import RawPoseRow


_QUANTILE_LEVELS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
_MASK_VARIANT = "masked_image"
_IMAGE_COORDINATE_SYSTEM = "image"
_RAW_INVALID_DIAGNOSTIC = "raw_invalid"
_TRACKING_DIAGNOSTIC_PREFIX = "tracking_"
_COORDINATES_UNAVAILABLE_DIAGNOSTIC = "coordinates_unavailable"
_INTERPOLATED_DIAGNOSTIC = "interpolated_internal_one_frame"
_INTERPOLATED_VARIANT = "interpolated_image"

_GAP_ENDPOINT = "endpoint_gap"
_GAP_LENGTH = "gap_length_not_one"
_GAP_SOURCE_INDEX = "nonadjacent_source_index"
_GAP_TIMESTAMP = "nonincreasing_timestamp"
_GAP_TRACK_MISSING = "boundary_track_id_unavailable"
_GAP_TRACK_MISMATCH = "boundary_track_id_mismatch"
_GAP_AMBIGUOUS = "ambiguous_boundary"
_GAP_TRACKER_RESET = "tracker_reset_boundary"
_GAP_DECODER = "decoder_discontinuity_boundary"
_GAP_INFERENCE = "inference_failed_boundary"
_GAP_UNAVAILABLE = "unavailable_boundary"
_GAP_NONFINITE = "nonfinite_interpolation_result"


def _canonical_conditioned_coordinate(value: float) -> float:
    """Project one finite coordinate through the persisted Arrow float32 contract."""

    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("conditioned coordinate must be finite")
    try:
        projected = struct.unpack("<f", struct.pack("<f", numeric))[0]
    except OverflowError as exc:
        raise ValueError("conditioned coordinate must be representable as float32") from exc
    if not math.isfinite(projected):
        raise ValueError("conditioned coordinate must be finite after float32 projection")
    return projected

_SMOOTHING_WINDOWS = (5, 9, 15)
_SMOOTHED_DIAGNOSTIC = "smoothed_centered_quadratic"
_SMOOTHING_WINDOW_UNAVAILABLE = "smoothing_window_unavailable"
_SMOOTHING_UNAVAILABLE_INPUT = "smoothing_unavailable_input"
_SMOOTHING_SOURCE_GAP = "smoothing_source_gap"
_SMOOTHING_NONINCREASING_TIMESTAMP = "smoothing_nonincreasing_timestamp"
_SMOOTHING_RANK_DEFICIENT = "smoothing_rank_deficient"
_SMOOTHING_NONFINITE_RESULT = "smoothing_nonfinite_result"


@dataclass(frozen=True, slots=True)
class SmoothingSummary:
    """Deterministic sensitivity measurements for one smoothing candidate."""

    window: int
    input_count: int
    output_count: int
    common_count: int
    rms_displacement: float | None
    displacement_quantiles: tuple[float | None, float | None, float | None]
    input_first_difference_quantiles: tuple[
        float | None,
        float | None,
        float | None,
    ]
    output_first_difference_quantiles: tuple[
        float | None,
        float | None,
        float | None,
    ]
    coverage_by_landmark: tuple[float, ...]
    input_available_count: int
    output_available_count: int
    input_available_by_landmark: tuple[int, ...]
    output_available_by_landmark: tuple[int, ...]
    common_available_by_landmark: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.window not in _SMOOTHING_WINDOWS:
            raise ValueError("smoothing window must be one of 5, 9, or 15")
        for field_name in (
            "input_count",
            "output_count",
            "common_count",
            "input_available_count",
            "output_available_count",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        if self.common_count > self.input_count or self.common_count > self.output_count:
            raise ValueError("common_count must not exceed input/output counts")
        if self.input_available_count > self.input_count:
            raise ValueError("input_available_count must not exceed input_count")
        if self.output_available_count > self.output_count:
            raise ValueError("output_available_count must not exceed output_count")
        if len(self.coverage_by_landmark) != len(POSE_LANDMARK_NAMES):
            raise ValueError("coverage_by_landmark must contain all canonical landmarks")
        for name in (
            "input_available_by_landmark",
            "output_available_by_landmark",
            "common_available_by_landmark",
        ):
            values = getattr(self, name)
            if len(values) != len(POSE_LANDMARK_NAMES):
                raise ValueError(f"{name} must contain all canonical landmarks")
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in values
            ):
                raise ValueError(f"{name} must contain non-negative integer counts")
        if sum(self.input_available_by_landmark) != self.input_available_count:
            raise ValueError("input availability counts do not reproject")
        if sum(self.output_available_by_landmark) != self.output_available_count:
            raise ValueError("output availability counts do not reproject")
        if any(
            common > input_count or common > output_count
            for common, input_count, output_count in zip(
                self.common_available_by_landmark,
                self.input_available_by_landmark,
                self.output_available_by_landmark,
                strict=True,
            )
        ):
            raise ValueError("common landmark availability counts do not reproject")
        if sum(self.common_available_by_landmark) != self.common_count:
            raise ValueError("common availability counts do not reproject")
        for name in (
            "displacement_quantiles",
            "input_first_difference_quantiles",
            "output_first_difference_quantiles",
        ):
            values = getattr(self, name)
            if len(values) != 3:
                raise ValueError(f"{name} must contain fixed 50th/90th/99th percentiles")
            finite_values = [value for value in values if value is not None]
            if any(not math.isfinite(value) or value < 0 for value in finite_values):
                raise ValueError(f"{name} must contain finite non-negative values")
            if len(finite_values) not in (0, 3):
                raise ValueError(f"{name} must be all unavailable or all finite")
        if self.rms_displacement is not None and (
            not math.isfinite(self.rms_displacement) or self.rms_displacement < 0
        ):
            raise ValueError("rms_displacement must be finite and non-negative")
        if self.common_count == 0 and (
            self.rms_displacement is not None
            or any(value is not None for value in self.displacement_quantiles)
        ):
            raise ValueError("displacement measurements must be unavailable without common points")
        if any(not math.isfinite(value) or value < 0 or value > 1 for value in self.coverage_by_landmark):
            raise ValueError("coverage_by_landmark must be finite rates in [0, 1]")
        object.__setattr__(self, "coverage_by_landmark", tuple(self.coverage_by_landmark))
        object.__setattr__(self, "input_available_by_landmark", tuple(self.input_available_by_landmark))
        object.__setattr__(self, "output_available_by_landmark", tuple(self.output_available_by_landmark))
        object.__setattr__(self, "common_available_by_landmark", tuple(self.common_available_by_landmark))

    @property
    def displacement_p50(self) -> float | None:
        return self.displacement_quantiles[0]

    @property
    def displacement_p90(self) -> float | None:
        return self.displacement_quantiles[1]

    @property
    def displacement_p99(self) -> float | None:
        return self.displacement_quantiles[2]

    @property
    def first_difference_input(self) -> tuple[float | None, float | None, float | None]:
        return self.input_first_difference_quantiles

    @property
    def first_difference_output(self) -> tuple[float | None, float | None, float | None]:
        return self.output_first_difference_quantiles

    @property
    def total_count(self) -> int:
        return self.input_count

    @property
    def available_count(self) -> int:
        return self.output_available_count


def _marks_unavailable(code: str) -> bool:
    normalized = code.casefold().replace("-", "_")
    return "unavailable" in normalized or "inference_failed" in normalized


def _finite_confidence(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite real number or None")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _diagnostics(row: RawPoseRow, *, x: float | None, y: float | None) -> tuple[str, ...]:
    """Merge source diagnostics with explicit hard-mask evidence codes."""

    codes = set(row.diagnostic_codes)
    if not row.valid:
        codes.add(_RAW_INVALID_DIAGNOSTIC)
    if row.tracking_status != "selected":
        codes.add(f"{_TRACKING_DIAGNOSTIC_PREFIX}{row.tracking_status}")
    if x is None or y is None:
        codes.add(_COORDINATES_UNAVAILABLE_DIAGNOSTIC)
    return tuple(sorted(codes))


def mask_frame(
    frame: RawPoseFrame, *,
    extraction_generation_token: str | None = None,
) -> tuple[DerivedPoseRow, ...]:
    """Create the hard-masked image-coordinate rows for one raw frame.

    Validity, selected tracking, finite image coordinates, and explicit
    unavailable/inference-failed diagnostics are the only eligibility gates.
    Confidence values are carried as audit measurements and never threshold
    eligibility.
    """

    if not isinstance(frame, RawPoseFrame):
        raise TypeError("frame must be a RawPoseFrame")
    output: list[DerivedPoseRow] = []
    for row in frame.rows:
        if (
            not isinstance(row.landmark_index, int)
            or row.landmark_index < 0
            or row.landmark_index >= len(POSE_LANDMARK_NAMES)
            or row.landmark_name != POSE_LANDMARK_NAMES[row.landmark_index]
        ):
            raise ValueError("raw row landmark name and index are nonmatching")
        visibility = _finite_confidence(row.visibility, "visibility")
        presence = _finite_confidence(row.presence, "presence")
        reliability = None if visibility is None or presence is None else min(visibility, presence)
        x = _finite_confidence(row.x, "x")
        y = _finite_confidence(row.y, "y")
        marked_unavailable = any(
            _marks_unavailable(code) for code in row.diagnostic_codes
        )
        available = bool(
            row.valid
            and row.tracking_status == "selected"
            and x is not None
            and y is not None
            and not marked_unavailable
        )
        derived_x = x if available else None
        derived_y = y if available else None
        output.append(
            DerivedPoseRow(
                recording_id=frame.recording_id,
                source_sha256=frame.source_sha256,
                model_sha256=frame.model_sha256,
                extraction_generation_token=(EXPECTED_EXTRACTION_GENERATION_TOKEN
                    if extraction_generation_token is None else extraction_generation_token),
                bag_timestamp_ns=frame.bag_timestamp_ns,
                header_timestamp_ns=frame.header_timestamp_ns,
                source_frame_index=frame.source_frame_index,
                landmark_index=row.landmark_index,
                landmark_name=row.landmark_name,
                track_id=row.track_id,
                raw_tracking_status=row.tracking_status,
                visibility=visibility,
                presence=presence,
                reliability=reliability,
                x=derived_x,
                y=derived_y,
                available=available,
                coordinate_system=_IMAGE_COORDINATE_SYSTEM,
                variant=_MASK_VARIANT,
                diagnostic_codes=_diagnostics(row, x=derived_x, y=derived_y),
            )
        )
    return tuple(output)


def _coerce_masked_frames(
    frames: Iterable[Any] | RawPoseFrame,
) -> tuple[tuple[DerivedPoseRow, ...], ...]:
    """Validate source-ordered canonical masked frame groups.

    A single :class:`RawPoseFrame` and a single flat 33-row group are accepted
    as convenience inputs.  The gap algorithms themselves remain strictly
    frame-oriented and never flatten rows across source frames.
    """

    if isinstance(frames, RawPoseFrame):
        groups: tuple[Any, ...] = (mask_frame(frames),)
    else:
        try:
            values = tuple(frames)
        except TypeError as exc:
            raise TypeError("frames must be an iterable of masked frame rows") from exc
        if not values:
            return ()
        if isinstance(values[0], DerivedPoseRow):
            groups = (values,)
        else:
            groups = values

    normalized: list[tuple[DerivedPoseRow, ...]] = []
    recording_id: str | None = None
    source_sha256: str | None = None
    generation_token: str | None = None
    for group in groups:
        if isinstance(group, RawPoseFrame):
            rows = mask_frame(group)
        else:
            try:
                rows = tuple(group)
            except TypeError as exc:
                raise TypeError("frames must contain canonical frame row groups") from exc
        if len(rows) != len(POSE_LANDMARK_NAMES):
            raise ValueError("masked frame rows must contain exactly 33 landmarks")
        if any(not isinstance(row, DerivedPoseRow) for row in rows):
            raise TypeError("masked frame rows must contain DerivedPoseRow values")
        if tuple(row.landmark_index for row in rows) != tuple(range(len(POSE_LANDMARK_NAMES))):
            raise ValueError("masked frame rows must contain canonical landmark order")
        if any(row.landmark_name != POSE_LANDMARK_NAMES[row.landmark_index] for row in rows):
            raise ValueError("masked frame rows must use canonical landmark names")
        if any(row.variant != _MASK_VARIANT for row in rows):
            raise ValueError("gap input rows must use the masked_image variant")
        first = rows[0]
        if recording_id is None:
            recording_id = first.recording_id
            source_sha256 = first.source_sha256
            generation_token = first.extraction_generation_token
        elif (
            first.recording_id != recording_id
            or first.source_sha256 != source_sha256
            or first.extraction_generation_token != generation_token
        ):
            raise ValueError("gap input rows must use matching recording provenance")
        normalized.append(rows)
    return tuple(normalized)


def _gap_spans(
    frames: tuple[tuple[DerivedPoseRow, ...], ...],
) -> Iterator[tuple[int, int, int, DerivedPoseRow | None, DerivedPoseRow | None]]:
    """Yield maximal unavailable runs independently for each landmark."""

    frame_count = len(frames)
    for landmark_index in range(len(POSE_LANDMARK_NAMES)):
        frame_position = 0
        while frame_position < frame_count:
            if frames[frame_position][landmark_index].available:
                frame_position += 1
                continue
            start = frame_position
            while (
                frame_position < frame_count
                and not frames[frame_position][landmark_index].available
            ):
                frame_position += 1
            end = frame_position
            left = frames[start - 1][landmark_index] if start > 0 else None
            right = frames[end][landmark_index] if end < frame_count else None
            yield landmark_index, start, end, left, right


def _diagnostic_matches(row: DerivedPoseRow, *needles: str) -> bool:
    diagnostics = tuple(code.casefold().replace("-", "_") for code in row.diagnostic_codes)
    return any(needle in code for code in diagnostics for needle in needles)


def _boundary_reason(row: DerivedPoseRow) -> str | None:
    """Return one stable reason for an ineligible interpolation boundary."""

    if row.raw_tracking_status == "ambiguous" or _diagnostic_matches(row, "ambiguous"):
        return _GAP_AMBIGUOUS
    if _diagnostic_matches(row, "tracker_reset", "tracking_reset"):
        return _GAP_TRACKER_RESET
    if _diagnostic_matches(row, "decoder", "discontinuity", "timestamp_adjusted"):
        return _GAP_DECODER
    if _diagnostic_matches(row, "inference_failed", "inference_failure"):
        return _GAP_INFERENCE
    if row.raw_tracking_status == "unavailable" or not row.available:
        return _GAP_UNAVAILABLE
    if _diagnostic_matches(
        row,
        "unavailable",
        "raw_invalid",
        "coordinates_unavailable",
    ):
        return _GAP_UNAVAILABLE
    if row.x is None or row.y is None or not math.isfinite(row.x) or not math.isfinite(row.y):
        return _GAP_UNAVAILABLE
    return None


def _gap_reason(
    gap: DerivedPoseRow,
    *,
    gap_length: int,
    left: DerivedPoseRow | None,
    right: DerivedPoseRow | None,
) -> str | None:
    """Return the first applicable reason preventing one-frame interpolation."""

    if left is None or right is None:
        return _GAP_ENDPOINT
    if gap_length != 1:
        return _GAP_LENGTH
    if not (
        left.source_frame_index + 1 == gap.source_frame_index
        and gap.source_frame_index + 1 == right.source_frame_index
    ):
        return _GAP_SOURCE_INDEX
    if not (
        left.bag_timestamp_ns < gap.bag_timestamp_ns < right.bag_timestamp_ns
    ):
        return _GAP_TIMESTAMP
    left_boundary_reason = _boundary_reason(left)
    if left_boundary_reason is not None:
        return left_boundary_reason
    right_boundary_reason = _boundary_reason(right)
    if right_boundary_reason is not None:
        return right_boundary_reason
    if left.track_id is None or right.track_id is None:
        return _GAP_TRACK_MISSING
    if left.track_id != right.track_id:
        return _GAP_TRACK_MISMATCH
    return None


def _gap_disposition(
    *,
    landmark_index: int,
    gap: DerivedPoseRow,
    gap_length: int,
    left: DerivedPoseRow | None,
    right: DerivedPoseRow | None,
    reason: str | None,
) -> GapDisposition:
    return GapDisposition(
        source_frame_index=gap.source_frame_index,
        landmark_index=landmark_index,
        disposition="unavailable",
        reason_codes=() if reason is None else (reason,),
        left_boundary_source_frame_index=(
            None if left is None else left.source_frame_index
        ),
        right_boundary_source_frame_index=(
            None if right is None else right.source_frame_index
        ),
        gap_length=gap_length,
    )


def inventory_gaps(
    frames: Iterable[Any] | RawPoseFrame,
) -> tuple[GapDisposition, ...]:
    """Inventory maximal unavailable runs without filling any coordinates."""

    values = _coerce_masked_frames(frames)
    dispositions: list[GapDisposition] = []
    for landmark_index, start, end, left, right in _gap_spans(values):
        gap = values[start][landmark_index]
        reason = _gap_reason(
            gap,
            gap_length=end - start,
            left=left,
            right=right,
        )
        dispositions.append(
            _gap_disposition(
                landmark_index=landmark_index,
                gap=gap,
                gap_length=end - start,
                left=left,
                right=right,
                reason=reason,
            )
        )
    return tuple(dispositions)


def _interpolated_row(
    row: DerivedPoseRow,
    *,
    x: float | None = None,
    y: float | None = None,
    available: bool | None = None,
    diagnostic: str | None = None,
) -> DerivedPoseRow:
    diagnostics = row.diagnostic_codes
    if diagnostic is not None:
        diagnostics = tuple(sorted(set((*diagnostics, diagnostic))))
    target_available = row.available if available is None else available
    target_x = row.x if available is None else x
    target_y = row.y if available is None else y
    return replace(
        row,
        visibility=(None if available else row.visibility),
        presence=(None if available else row.presence),
        reliability=(None if available else row.reliability),
        x=target_x,
        y=target_y,
        available=target_available,
        variant=_INTERPOLATED_VARIANT,
        diagnostic_codes=diagnostics,
    )


def interpolate_internal_one_frame(
    frames: Iterable[Any] | RawPoseFrame,
) -> tuple[tuple[tuple[DerivedPoseRow, ...], ...], tuple[GapDisposition, ...]]:
    """Fill only eligible internal one-frame gaps using bag-time interpolation."""

    values = _coerce_masked_frames(frames)
    output = [
        [
            _interpolated_row(row)
            for row in frame
        ]
        for frame in values
    ]
    dispositions: list[GapDisposition] = []
    for landmark_index, start, end, left, right in _gap_spans(values):
        gap = values[start][landmark_index]
        gap_length = end - start
        reason = _gap_reason(
            gap,
            gap_length=gap_length,
            left=left,
            right=right,
        )
        disposition = _gap_disposition(
            landmark_index=landmark_index,
            gap=gap,
            gap_length=gap_length,
            left=left,
            right=right,
            reason=reason,
        )
        if reason is None:
            assert left is not None and right is not None
            denominator = right.bag_timestamp_ns - left.bag_timestamp_ns
            weight = (gap.bag_timestamp_ns - left.bag_timestamp_ns) / denominator
            interpolated_x = left.x + (right.x - left.x) * weight  # type: ignore[operator]
            interpolated_y = left.y + (right.y - left.y) * weight  # type: ignore[operator]
            if not (
                math.isfinite(interpolated_x)
                and math.isfinite(interpolated_y)
            ):
                reason = _GAP_NONFINITE
                disposition = replace(disposition, reason_codes=(reason,))
            else:
                output[start][landmark_index] = _interpolated_row(
                    gap,
                    x=_canonical_conditioned_coordinate(interpolated_x),
                    y=_canonical_conditioned_coordinate(interpolated_y),
                    available=True,
                    diagnostic=_INTERPOLATED_DIAGNOSTIC,
                )
                disposition = replace(
                    disposition,
                    disposition="interpolated",
                    reason_codes=(),
                )
        if reason is not None:
            for gap_position in range(start, end):
                output[gap_position][landmark_index] = _interpolated_row(
                    values[gap_position][landmark_index],
                    diagnostic=reason,
                )
        dispositions.append(disposition)
    return tuple(tuple(frame) for frame in output), tuple(dispositions)


def _coerce_variant_frames(
    frames: Iterable[Any],
    *,
    variant: str,
    field: str,
) -> tuple[tuple[DerivedPoseRow, ...], ...]:
    """Validate canonical frame groups for one immutable image variant."""

    try:
        values = tuple(frames)
    except TypeError as exc:
        raise TypeError(f"{field} must be an iterable of canonical frame rows") from exc
    if not values:
        return ()
    if isinstance(values[0], DerivedPoseRow):
        groups: tuple[Any, ...] = (values,)
    else:
        groups = values
    normalized: list[tuple[DerivedPoseRow, ...]] = []
    recording_id: str | None = None
    source_sha256: str | None = None
    generation_token: str | None = None
    for group in groups:
        try:
            rows = tuple(group)
        except TypeError as exc:
            raise TypeError(f"{field} must contain canonical frame row groups") from exc
        if len(rows) != len(POSE_LANDMARK_NAMES):
            raise ValueError(f"{field} must contain exactly 33 landmarks per frame")
        if any(not isinstance(row, DerivedPoseRow) for row in rows):
            raise TypeError(f"{field} must contain DerivedPoseRow values")
        if tuple(row.landmark_index for row in rows) != tuple(range(len(POSE_LANDMARK_NAMES))):
            raise ValueError(f"{field} must contain canonical landmark order")
        if any(row.landmark_name != POSE_LANDMARK_NAMES[row.landmark_index] for row in rows):
            raise ValueError(f"{field} must use canonical landmark names")
        if any(row.variant != variant for row in rows):
            raise ValueError(f"{field} must use the {variant} variant")
        frame_index = rows[0].source_frame_index
        timestamp_ns = rows[0].bag_timestamp_ns
        if any(
            row.source_frame_index != frame_index or row.bag_timestamp_ns != timestamp_ns
            for row in rows
        ):
            raise ValueError(f"{field} rows must share frame lineage")
        first = rows[0]
        if recording_id is None:
            recording_id = first.recording_id
            source_sha256 = first.source_sha256
            generation_token = first.extraction_generation_token
        elif (
            first.recording_id != recording_id
            or first.source_sha256 != source_sha256
            or first.extraction_generation_token != generation_token
        ):
            raise ValueError(f"{field} rows must use matching recording provenance")
        normalized.append(rows)
    return tuple(normalized)


def _smoothing_row(
    row: DerivedPoseRow,
    *,
    window: int,
    available: bool,
    x: float | None = None,
    y: float | None = None,
    diagnostic: str,
) -> DerivedPoseRow:
    diagnostics = tuple(sorted(set((*row.diagnostic_codes, diagnostic))))
    return replace(
        row,
        visibility=row.visibility if available else None,
        presence=row.presence if available else None,
        reliability=row.reliability if available else None,
        x=x if available else None,
        y=y if available else None,
        available=available,
        coordinate_system=_IMAGE_COORDINATE_SYSTEM,
        variant=f"smoothed_image_w{window}",
        diagnostic_codes=diagnostics,
    )


def _smoothing_window_reason(
    frames: tuple[tuple[DerivedPoseRow, ...], ...],
    *,
    start: int,
    end: int,
) -> str | None:
    if start < 0 or end >= len(frames):
        return _SMOOTHING_WINDOW_UNAVAILABLE
    window = frames[start : end + 1]
    source_indices = tuple(frame[0].source_frame_index for frame in window)
    if source_indices != tuple(range(source_indices[0], source_indices[0] + len(window))):
        return _SMOOTHING_SOURCE_GAP
    timestamps = tuple(frame[0].bag_timestamp_ns for frame in window)
    if any(left >= right for left, right in zip(timestamps, timestamps[1:])):
        return _SMOOTHING_NONINCREASING_TIMESTAMP
    return None


def _smoothing_matrix(window: tuple[tuple[DerivedPoseRow, ...], ...], center: int):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "numpy is not installed; install the project [analysis] optional group"
        ) from exc
    center_timestamp_ns = window[center][0].bag_timestamp_ns
    relative_seconds = np.asarray(
        [
            (frame[0].bag_timestamp_ns - center_timestamp_ns) / 1_000_000_000.0
            for frame in window
        ],
        dtype=float,
    )
    return np.column_stack(
        (
            np.ones(len(window), dtype=float),
            relative_seconds,
            relative_seconds * relative_seconds,
        )
    )


def _fit_smoothing_point(
    rows: tuple[DerivedPoseRow, ...],
    *,
    matrix: Any,
    center: int,
) -> tuple[float, float] | str:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "numpy is not installed; install the project [analysis] optional group"
        ) from exc
    if any(
        not row.available
        or row.x is None
        or row.y is None
        or not math.isfinite(row.x)
        or not math.isfinite(row.y)
        for row in rows
    ):
        return _SMOOTHING_UNAVAILABLE_INPUT
    x_values = np.asarray([float(row.x) for row in rows], dtype=float)
    y_values = np.asarray([float(row.y) for row in rows], dtype=float)
    try:
        x_coefficients, _, x_rank, _ = np.linalg.lstsq(matrix, x_values, rcond=None)
        y_coefficients, _, y_rank, _ = np.linalg.lstsq(matrix, y_values, rcond=None)
    except np.linalg.LinAlgError:
        return _SMOOTHING_RANK_DEFICIENT
    if x_rank < 3 or y_rank < 3:
        return _SMOOTHING_RANK_DEFICIENT
    x_value = float(x_coefficients[0])
    y_value = float(y_coefficients[0])
    if not (math.isfinite(x_value) and math.isfinite(y_value)):
        return _SMOOTHING_NONFINITE_RESULT
    del center
    return x_value, y_value


def smooth_candidates(
    frames: Iterable[Any],
) -> dict[int, tuple[tuple[DerivedPoseRow, ...], ...]]:
    """Generate all fixed centered quadratic smoothing candidates.

    Every candidate retains the source frame count and canonical landmark order.
    Values without a complete, valid centered window remain unavailable rather
    than being copied or estimated asymmetrically.
    """

    values = _coerce_variant_frames(
        frames,
        variant=_INTERPOLATED_VARIANT,
        field="smoothing input",
    )
    candidates: dict[int, tuple[tuple[DerivedPoseRow, ...], ...]] = {}
    for window_size in _SMOOTHING_WINDOWS:
        half_window = window_size // 2
        output: list[list[DerivedPoseRow]] = [
            [
                _smoothing_row(
                    row,
                    window=window_size,
                    available=False,
                    diagnostic=_SMOOTHING_WINDOW_UNAVAILABLE,
                )
                for row in frame
            ]
            for frame in values
        ]
        for center in range(len(values)):
            start = center - half_window
            end = center + half_window
            reason = _smoothing_window_reason(values, start=start, end=end)
            if reason is None:
                window = values[start : end + 1]
                try:
                    matrix = _smoothing_matrix(window, half_window)
                except (OverflowError, ValueError, FloatingPointError):
                    reason = _SMOOTHING_NONFINITE_RESULT
                if reason is None:
                    for landmark_index in range(len(POSE_LANDMARK_NAMES)):
                        fit = _fit_smoothing_point(
                            tuple(frame[landmark_index] for frame in window),
                            matrix=matrix,
                            center=half_window,
                        )
                        center_row = values[center][landmark_index]
                        if isinstance(fit, str):
                            output[center][landmark_index] = _smoothing_row(
                                center_row,
                                window=window_size,
                                available=False,
                                diagnostic=fit,
                            )
                        else:
                            output[center][landmark_index] = _smoothing_row(
                                center_row,
                                window=window_size,
                                available=True,
                                x=fit[0],
                                y=fit[1],
                                diagnostic=_SMOOTHED_DIAGNOSTIC,
                            )
                    continue
            for landmark_index in range(len(POSE_LANDMARK_NAMES)):
                output[center][landmark_index] = _smoothing_row(
                    values[center][landmark_index],
                    window=window_size,
                    available=False,
                    diagnostic=reason,
                )
        candidates[window_size] = tuple(tuple(frame) for frame in output)
    return candidates


def _fixed_summary_quantiles(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return (None, None, None)
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "numpy is not installed; install the project [analysis] optional group"
        ) from exc
    quantiles = np.quantile(values, (0.5, 0.9, 0.99), method="linear")
    return tuple(float(value) for value in quantiles)


def _first_difference_values(
    rows: tuple[tuple[DerivedPoseRow, ...], ...],
    common: tuple[tuple[bool, ...], ...],
) -> list[float]:
    values: list[float] = []
    for frame_index in range(len(rows) - 1):
        left_frame = rows[frame_index]
        right_frame = rows[frame_index + 1]
        for landmark_index in range(len(POSE_LANDMARK_NAMES)):
            if not (common[frame_index][landmark_index] and common[frame_index + 1][landmark_index]):
                continue
            left = left_frame[landmark_index]
            right = right_frame[landmark_index]
            if left.source_frame_index + 1 != right.source_frame_index:
                continue
            delta_ns = right.bag_timestamp_ns - left.bag_timestamp_ns
            if delta_ns <= 0:
                continue
            assert left.x is not None and left.y is not None
            assert right.x is not None and right.y is not None
            distance = math.hypot(right.x - left.x, right.y - left.y)
            values.append(distance / (delta_ns / 1_000_000_000.0))
    return values


def summarize_smoothing(
    input_rows: Iterable[Any],
    output_rows: Iterable[Any],
    window: int,
) -> SmoothingSummary:
    """Summarize deterministic displacement and timestamp-aware sensitivity."""

    if window not in _SMOOTHING_WINDOWS:
        raise ValueError("smoothing window must be one of 5, 9, or 15")
    input_frames = _coerce_variant_frames(
        input_rows,
        variant=_INTERPOLATED_VARIANT,
        field="smoothing input",
    )
    output_frames = _coerce_variant_frames(
        output_rows,
        variant=f"smoothed_image_w{window}",
        field="smoothing output",
    )
    if not input_frames or not output_frames:
        raise ValueError("smoothing summary requires non-empty rows")
    if len(input_frames) != len(output_frames):
        raise ValueError("smoothing row counts do not reproject")
    for input_frame, output_frame in zip(input_frames, output_frames, strict=True):
        for input_row, output_row in zip(input_frame, output_frame, strict=True):
            if (
                input_row.recording_id != output_row.recording_id
                or input_row.source_sha256 != output_row.source_sha256
                or input_row.extraction_generation_token != output_row.extraction_generation_token
                or input_row.source_frame_index != output_row.source_frame_index
                or input_row.bag_timestamp_ns != output_row.bag_timestamp_ns
                or input_row.landmark_index != output_row.landmark_index
            ):
                raise ValueError("smoothing row lineage does not reproject")
    total_count = len(input_frames) * len(POSE_LANDMARK_NAMES)
    common_flags: list[list[bool]] = []
    displacement_values: list[float] = []
    input_available_by_landmark = [0] * len(POSE_LANDMARK_NAMES)
    output_available_by_landmark = [0] * len(POSE_LANDMARK_NAMES)
    common_available_by_landmark = [0] * len(POSE_LANDMARK_NAMES)
    for input_frame, output_frame in zip(input_frames, output_frames, strict=True):
        frame_common: list[bool] = []
        for input_row, output_row in zip(input_frame, output_frame, strict=True):
            input_available_by_landmark[input_row.landmark_index] += int(input_row.available)
            output_available_by_landmark[output_row.landmark_index] += int(output_row.available)
            common_available = bool(input_row.available and output_row.available)
            frame_common.append(common_available)
            if common_available:
                assert input_row.x is not None and input_row.y is not None
                assert output_row.x is not None and output_row.y is not None
                displacement_values.append(math.hypot(output_row.x - input_row.x, output_row.y - input_row.y))
                common_available_by_landmark[input_row.landmark_index] += 1
        common_flags.append(frame_common)
    input_available_count = sum(input_available_by_landmark)
    output_available_count = sum(output_available_by_landmark)
    common_count = sum(common_available_by_landmark)
    if common_count:
        rms_displacement = math.sqrt(
            sum(value * value for value in displacement_values) / common_count
        )
        displacement_quantiles = _fixed_summary_quantiles(displacement_values)
    else:
        rms_displacement = None
        displacement_quantiles = (None, None, None)
    input_difference_values = _first_difference_values(input_frames, tuple(tuple(row) for row in common_flags))
    output_difference_values = _first_difference_values(output_frames, tuple(tuple(row) for row in common_flags))
    coverage_by_landmark = tuple(
        common / len(input_frames) for common in common_available_by_landmark
    )
    return SmoothingSummary(
        window=window,
        input_count=total_count,
        output_count=len(output_frames) * len(POSE_LANDMARK_NAMES),
        common_count=common_count,
        rms_displacement=rms_displacement,
        displacement_quantiles=displacement_quantiles,
        input_first_difference_quantiles=_fixed_summary_quantiles(input_difference_values),
        output_first_difference_quantiles=_fixed_summary_quantiles(output_difference_values),
        coverage_by_landmark=coverage_by_landmark,
        input_available_count=input_available_count,
        output_available_count=output_available_count,
        input_available_by_landmark=tuple(input_available_by_landmark),
        output_available_by_landmark=tuple(output_available_by_landmark),
        common_available_by_landmark=tuple(common_available_by_landmark),
    )


def _flatten_rows(rows: Iterable[Any] | RawPoseFrame) -> Iterator[DerivedPoseRow]:
    if isinstance(rows, RawPoseFrame):
        yield from mask_frame(rows)
        return
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise TypeError("rows must be an iterable of DerivedPoseRow or RawPoseFrame values") from exc
    for item in iterator:
        if isinstance(item, RawPoseFrame):
            yield from mask_frame(item)
        elif isinstance(item, DerivedPoseRow):
            yield item
        elif isinstance(item, (tuple, list)):
            yield from _flatten_rows(item)
        else:
            raise TypeError("rows must contain DerivedPoseRow or RawPoseFrame values")


def _channel_quantiles(values: list[float]) -> tuple[float | None, ...]:
    if not values:
        return (None,) * len(_QUANTILE_LEVELS)
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "numpy is not installed; install the project [analysis] optional group"
        ) from exc
    quantiles = np.quantile(values, _QUANTILE_LEVELS, method="linear")
    return tuple(float(value) for value in quantiles)


def _coerce_complete_recording_rows(
    rows: Iterable[Any] | RawPoseFrame,
) -> tuple[DerivedPoseRow, ...]:
    values = tuple(_flatten_rows(rows))
    if not values:
        raise ValueError("confidence summary requires at least one row")
    recording_id = values[0].recording_id
    if any(row.recording_id != recording_id for row in values[1:]):
        raise ValueError("confidence rows must use the same recording")
    by_frame: dict[int, list[DerivedPoseRow]] = {}
    for row in values:
        by_frame.setdefault(row.source_frame_index, []).append(row)
    canonical_indices = tuple(range(len(POSE_LANDMARK_NAMES)))
    for frame_rows in by_frame.values():
        if len(frame_rows) != len(POSE_LANDMARK_NAMES):
            raise ValueError("confidence rows must contain exactly 33 landmarks per frame")
        if tuple(row.landmark_index for row in frame_rows) != canonical_indices:
            raise ValueError("confidence rows must contain 33 landmarks in canonical order")
    return values


def _summarize_values(values: tuple[DerivedPoseRow, ...]) -> ConfidenceSummary:
    visibility_values: list[float] = []
    presence_values: list[float] = []
    reliability_values: list[float] = []
    missing_visibility = 0
    missing_presence = 0
    missing_reliability = 0
    missing_count = 0
    eligible_count = 0
    tracking_counts: Counter[str] = Counter()
    diagnostic_counts: Counter[str] = Counter()
    for row in values:
        visibility = _finite_confidence(row.visibility, "visibility")
        presence = _finite_confidence(row.presence, "presence")
        reliability = _finite_confidence(row.reliability, "reliability")
        if visibility is None:
            missing_visibility += 1
        else:
            visibility_values.append(visibility)
        if presence is None:
            missing_presence += 1
        else:
            presence_values.append(presence)
        if reliability is None:
            missing_reliability += 1
        else:
            reliability_values.append(reliability)
        if visibility is None or presence is None:
            missing_count += 1
        eligible_count += int(row.available)
        tracking_counts[row.raw_tracking_status] += 1
        diagnostic_counts.update(row.diagnostic_codes)
    return ConfidenceSummary(
        raw_count=len(values),
        eligible_count=eligible_count,
        missing_count=missing_count,
        missing_visibility_count=missing_visibility,
        missing_presence_count=missing_presence,
        missing_reliability_count=missing_reliability,
        visibility_quantiles=_channel_quantiles(visibility_values),
        presence_quantiles=_channel_quantiles(presence_values),
        reliability_quantiles=_channel_quantiles(reliability_values),
        tracking_status_counts=tuple(
            (status, tracking_counts[status])
            for status in ("selected", "ambiguous", "unavailable")
            if tracking_counts[status]
        ),
        diagnostic_counts=tuple(sorted(diagnostic_counts.items())),
    )


def summarize_confidence(
    rows: Iterable[Any] | RawPoseFrame,
) -> ConfidenceSummary:
    """Summarize all 33 landmarks for exactly one recording.

    ``rows`` may be a :class:`RawPoseFrame`, a sequence of masked rows, or a
    sequence of raw frames.  Every source frame must contain one complete
    canonical landmark group, and all rows must share one recording ID. The
    returned ``raw_count`` therefore reprojects to ``frame_count * 33``.
    ``missing_count`` is the union count of rows missing visibility or
    presence; reliability is derived from those two channels.
    """

    values = _coerce_complete_recording_rows(rows)
    return _summarize_values(values)


def summarize_confidence_by_landmark(
    rows: Iterable[Any] | RawPoseFrame,
) -> tuple[LandmarkConfidenceSummary, ...]:
    """Return one confidence summary per canonical landmark for one recording."""

    values = _coerce_complete_recording_rows(rows)
    frame_count = len({row.source_frame_index for row in values})
    by_landmark: dict[int, list[DerivedPoseRow]] = {
        index: [] for index in range(len(POSE_LANDMARK_NAMES))
    }
    for row in values:
        by_landmark[row.landmark_index].append(row)
    summaries: list[LandmarkConfidenceSummary] = []
    for index, name in enumerate(POSE_LANDMARK_NAMES):
        landmark_rows = tuple(by_landmark[index])
        if len(landmark_rows) != frame_count:
            raise ValueError("confidence rows must contain 33 landmarks per frame")
        summary = _summarize_values(landmark_rows)
        if summary.raw_count != frame_count:
            raise ValueError("landmark confidence raw_count must match frame_count")
        summaries.append(
            LandmarkConfidenceSummary(
                landmark_index=index,
                landmark_name=name,
                confidence=summary,
            )
        )
    return tuple(summaries)


__all__ = [
    "inventory_gaps",
    "interpolate_internal_one_frame",
    "mask_frame",
    "smooth_candidates",
    "summarize_confidence",
    "summarize_confidence_by_landmark",
    "SmoothingSummary",
    "summarize_smoothing",
]
