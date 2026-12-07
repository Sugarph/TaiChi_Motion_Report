"""Immutable evidence contracts for the raw-pose conditioning stage.

The module is intentionally dependency-light.  It contains no table reader,
estimator, or optional SDK imports; all values are immutable dataclasses so a
conditioning run cannot silently rewrite its raw authority or scope flags.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Final

from ..pose.schema import POSE_LANDMARK_NAMES
from ..pose.storage import RawPoseRow


LANDMARK_COUNT: Final = len(POSE_LANDMARK_NAMES)
EXPECTED_VARIANTS: Final = (
    "masked_image",
    "interpolated_image",
    "smoothed_image_w5",
    "smoothed_image_w9",
    "smoothed_image_w15",
    "normalized_image_unsmoothed",
    "normalized_image_w5",
    "normalized_image_w9",
    "normalized_image_w15",
)
IMAGE_VARIANTS: Final = EXPECTED_VARIANTS[:5]
NORMALIZED_VARIANTS: Final = EXPECTED_VARIANTS[5:]
IMAGE_COORDINATE_SYSTEM: Final = "image"
PELVIS_SCALE_COORDINATE_SYSTEM: Final = "pelvis_scale"
ALLOWED_COORDINATE_SYSTEMS: Final = (
    IMAGE_COORDINATE_SYSTEM,
    PELVIS_SCALE_COORDINATE_SYSTEM,
)
TRACKING_STATUSES: Final = ("selected", "ambiguous", "unavailable")
SMOOTHING_WINDOWS: Final = (5, 9, 15)

# These values name the canonical published chain.  They are copied from the
# approved extraction authority so conditioning imports never load the
# extraction controller.
#
# Run-specific values -- the extraction run ID, its generation token, and the
# raw table hashes -- are reference points, not gates.  Verification reads
# those identities from the extraction report actually being processed and
# then proves them: the generation token must be the true hash of that
# report's own content, every recording row and table must agree with it, and
# each raw table hash is recomputed from the parquet bytes on disk.  That
# lets an independently produced chain -- a clone that ran extraction from
# the source recordings -- verify exactly without having to be this chain.
#
# The model hash, the raw schema hash, and the recording IDs stay enforced:
# they describe fixed published inputs and the experiment's declared scope,
# not the output of any particular run.
EXPECTED_EXTRACTION_RUN_ID: Final = "20260810T191046.503273Z-pose-extraction"
EXPECTED_EXTRACTION_GENERATION_TOKEN: Final = (
    "6ad11f455c7ca40f2f6b0c637584635de47bcf3733aa3b6c8c286b82b29e03ef"
)
EXPECTED_RECORDING_IDS: Final = ("20240321_184704", "20240321_185711")
EXPECTED_RAW_TABLE_SHA256: Final = (
    "55fe3a061151dd76e10d3b1a4f7debbe98f26893e7bab07c25d0f62ceeff32c7",
    "ff295f39ae7e5dc6f73a5718da9ce06b41c8da62666beb006ada110e46eac282",
)
EXPECTED_RAW_SCHEMA_SHA256: Final = (
    "2558c0d08f8487e764af8a1d956c4b69200f0fcba5d147696f3347a21a4bba8e"
)
EXPECTED_MODEL_SHA256: Final = (
    "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"
)

# Compatibility spellings used by callers that describe the same authority.
CANONICAL_EXTRACTION_RUN_ID: Final = EXPECTED_EXTRACTION_RUN_ID
CANONICAL_EXTRACTION_GENERATION_TOKEN: Final = EXPECTED_EXTRACTION_GENERATION_TOKEN
CANONICAL_RAW_TABLE_SHA256: Final = EXPECTED_RAW_TABLE_SHA256
EXPECTED_TABLE_SHA256: Final = EXPECTED_RAW_TABLE_SHA256
EXPECTED_SCHEMA_SHA256: Final = EXPECTED_RAW_SCHEMA_SHA256
EXPECTED_RAW_TABLE_SHA256_BY_RECORDING: Final = MappingProxyType(
    dict(zip(EXPECTED_RECORDING_IDS, EXPECTED_RAW_TABLE_SHA256, strict=True))
)
EXPECTED_RAW_TABLE_HASHES: Final = EXPECTED_RAW_TABLE_SHA256_BY_RECORDING
EXPECTED_EXTRACTION_TOKEN: Final = EXPECTED_EXTRACTION_GENERATION_TOKEN
EXTRACTION_GENERATION_TOKEN: Final = EXPECTED_EXTRACTION_GENERATION_TOKEN

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _safe_identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or _SAFE_ID.fullmatch(value) is None:
        raise ValueError(f"{field} must be a safe identifier")
    return value


def _sha256(value: object, field: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _integer(value: object, field: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if nonnegative and value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _positive_integer(value: object, field: str) -> int:
    result = _integer(value, field)
    if result <= 0:
        raise ValueError(f"{field} must be positive")
    return result


def _optional_integer(value: object, field: str, *, nonnegative: bool = False) -> int | None:
    if value is None:
        return None
    return _integer(value, field, nonnegative=nonnegative)


def _finite(value: object, field: str, *, allow_none: bool = True) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{field} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{field} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _optional_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a boolean")
    return value


def _diagnostics(value: object, field: str = "diagnostic_codes") -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{field} must be a tuple of sorted unique strings")
    if any(not isinstance(code, str) or not code.strip() for code in value):
        raise ValueError(f"{field} must contain non-empty strings")
    if value != tuple(sorted(set(value))):
        raise ValueError(f"{field} must be sorted and unique")
    return value


def _canonical_index(index: object, name: object) -> tuple[int, str]:
    result = _integer(index, "landmark_index", nonnegative=True)
    if result >= LANDMARK_COUNT:
        raise ValueError("landmark_index must be between 0 and 32")
    if not isinstance(name, str) or name != POSE_LANDMARK_NAMES[result]:
        raise ValueError("landmark name must match canonical landmark index")
    return result, name


def _same_frame_field(rows: Sequence[RawPoseRow], field: str, expected: object) -> None:
    if any(getattr(row, field) != expected for row in rows):
        raise ValueError("frame row provenance is nonmatching")


def _quantiles(value: object, field: str) -> tuple[float | None, ...]:
    if not isinstance(value, tuple) or len(value) != 7:
        raise TypeError(f"{field} must contain seven quantiles")
    values = tuple(_finite(item, f"{field}[{index}]") for index, item in enumerate(value))
    present = tuple(item for item in values if item is not None)
    if len(present) not in (0, 7):
        raise ValueError(f"{field} must be all finite or all unavailable")
    if present and any(left > right for left, right in zip(present, present[1:])):
        raise ValueError(f"{field} must be nondecreasing")
    return values


def _count_pairs(value: object, field: str, *, allowed: Iterable[str] | None = None) -> tuple[tuple[str, int], ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{field} must be a tuple of sorted unique count pairs")
    result: list[tuple[str, int]] = []
    previous: str | None = None
    allowed_set = None if allowed is None else set(allowed)
    allowed_order = None if allowed is None else {name: index for index, name in enumerate(allowed)}
    for item in value:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError(f"{field} must contain (name, count) pairs")
        name, count = item
        if not isinstance(name, str) or not name:
            raise ValueError(f"{field} names must be non-empty")
        if allowed_set is not None and name not in allowed_set:
            raise ValueError(f"{field} contains an unknown name")
        count = _integer(count, f"{field} count", nonnegative=True)
        if previous is not None:
            if allowed_order is None and name <= previous:
                raise ValueError(f"{field} must be sorted and unique")
            if allowed_order is not None and allowed_order[name] <= allowed_order[previous]:
                raise ValueError(f"{field} must be sorted and unique")
        previous = name
        result.append((name, count))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class RawPoseFrame:
    """One immutable canonical 33-row source frame."""

    recording_id: str
    source_sha256: str
    model_sha256: str
    bag_timestamp_ns: int
    header_timestamp_ns: int | None
    source_frame_index: int
    mediapipe_timestamp_ms: int
    track_id: int | None
    tracking_status: str
    rows: tuple[RawPoseRow, ...]

    def __post_init__(self) -> None:
        recording_id = _safe_identifier(self.recording_id, "recording_id")
        source_sha256 = _sha256(self.source_sha256, "source_sha256")
        model_sha256 = _sha256(self.model_sha256, "model_sha256")
        bag_timestamp_ns = _integer(self.bag_timestamp_ns, "bag_timestamp_ns", nonnegative=True)
        header_timestamp_ns = _optional_integer(
            self.header_timestamp_ns, "header_timestamp_ns", nonnegative=True
        )
        source_frame_index = _integer(self.source_frame_index, "source_frame_index", nonnegative=True)
        mediapipe_timestamp_ms = _integer(
            self.mediapipe_timestamp_ms, "mediapipe_timestamp_ms", nonnegative=True
        )
        track_id = _optional_integer(self.track_id, "track_id", nonnegative=True)
        if self.tracking_status not in TRACKING_STATUSES:
            raise ValueError("tracking_status is invalid")
        if not isinstance(self.rows, tuple) or len(self.rows) != LANDMARK_COUNT:
            raise ValueError("rows must contain exactly 33 ordered canonical landmarks")
        if any(not isinstance(row, RawPoseRow) for row in self.rows):
            raise TypeError("rows must contain RawPoseRow values")
        if tuple(row.landmark_index for row in self.rows) != tuple(range(LANDMARK_COUNT)):
            raise ValueError("rows must contain exactly 33 ordered canonical landmarks")
        for field, expected in (
            ("recording_id", recording_id),
            ("source_sha256", source_sha256),
            ("model_sha256", model_sha256),
            ("bag_timestamp_ns", bag_timestamp_ns),
            ("header_timestamp_ns", header_timestamp_ns),
            ("source_frame_index", source_frame_index),
            ("mediapipe_timestamp_ms", mediapipe_timestamp_ms),
            ("track_id", track_id),
            ("tracking_status", self.tracking_status),
        ):
            _same_frame_field(self.rows, field, expected)
        object.__setattr__(self, "recording_id", recording_id)
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "model_sha256", model_sha256)
        object.__setattr__(self, "bag_timestamp_ns", bag_timestamp_ns)
        object.__setattr__(self, "header_timestamp_ns", header_timestamp_ns)
        object.__setattr__(self, "source_frame_index", source_frame_index)
        object.__setattr__(self, "mediapipe_timestamp_ms", mediapipe_timestamp_ms)
        object.__setattr__(self, "track_id", track_id)


@dataclass(frozen=True, slots=True)
class DerivedPoseRow:
    """One immutable two-dimensional conditioned landmark row."""

    recording_id: str
    source_sha256: str
    model_sha256: str
    extraction_generation_token: str
    bag_timestamp_ns: int
    header_timestamp_ns: int | None
    source_frame_index: int
    landmark_index: int
    landmark_name: str
    track_id: int | None
    raw_tracking_status: str
    visibility: float | None
    presence: float | None
    reliability: float | None
    x: float | None
    y: float | None
    available: bool
    coordinate_system: str
    variant: str
    diagnostic_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        recording_id = _safe_identifier(self.recording_id, "recording_id")
        source_sha256 = _sha256(self.source_sha256, "source_sha256")
        model_sha256 = _sha256(self.model_sha256, "model_sha256")
        extraction_generation_token = _sha256(
            self.extraction_generation_token, "extraction_generation_token"
        )
        bag_timestamp_ns = _integer(self.bag_timestamp_ns, "bag_timestamp_ns", nonnegative=True)
        header_timestamp_ns = _optional_integer(
            self.header_timestamp_ns, "header_timestamp_ns", nonnegative=True
        )
        source_frame_index = _integer(self.source_frame_index, "source_frame_index", nonnegative=True)
        landmark_index, landmark_name = _canonical_index(self.landmark_index, self.landmark_name)
        track_id = _optional_integer(self.track_id, "track_id", nonnegative=True)
        if self.raw_tracking_status not in TRACKING_STATUSES:
            raise ValueError("raw_tracking_status is invalid")
        visibility = _finite(self.visibility, "visibility")
        presence = _finite(self.presence, "presence")
        reliability = _finite(self.reliability, "reliability")
        if visibility is not None and presence is not None:
            expected_reliability = min(visibility, presence)
            if reliability is None or not math.isclose(
                reliability, expected_reliability, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("reliability must equal the minimum finite confidence")
        elif reliability is not None:
            raise ValueError("reliability is unavailable when a confidence channel is missing")
        available = _optional_bool(self.available, "available")
        x = _finite(self.x, "x")
        y = _finite(self.y, "y")
        if available:
            if x is None or y is None:
                raise ValueError("available derived row requires finite x and y")
        elif x is not None or y is not None:
            raise ValueError("unavailable derived row must clear x and y")
        if self.variant not in EXPECTED_VARIANTS:
            raise ValueError("variant is not canonical")
        expected_coordinate_system = (
            IMAGE_COORDINATE_SYSTEM
            if self.variant in IMAGE_VARIANTS
            else PELVIS_SCALE_COORDINATE_SYSTEM
        )
        if self.coordinate_system != expected_coordinate_system:
            raise ValueError("coordinate system does not match variant")
        diagnostics = _diagnostics(self.diagnostic_codes)
        object.__setattr__(self, "recording_id", recording_id)
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "model_sha256", model_sha256)
        object.__setattr__(self, "extraction_generation_token", extraction_generation_token)
        object.__setattr__(self, "bag_timestamp_ns", bag_timestamp_ns)
        object.__setattr__(self, "header_timestamp_ns", header_timestamp_ns)
        object.__setattr__(self, "source_frame_index", source_frame_index)
        object.__setattr__(self, "landmark_index", landmark_index)
        object.__setattr__(self, "landmark_name", landmark_name)
        object.__setattr__(self, "track_id", track_id)
        object.__setattr__(self, "visibility", visibility)
        object.__setattr__(self, "presence", presence)
        object.__setattr__(self, "reliability", reliability)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "diagnostic_codes", diagnostics)


@dataclass(frozen=True, slots=True)
class ConfidenceSummary:
    """Descriptive confidence counts and deterministic channel quantiles."""

    raw_count: int
    eligible_count: int
    missing_count: int = 0
    missing_visibility_count: int = 0
    missing_presence_count: int = 0
    missing_reliability_count: int = 0
    visibility_quantiles: tuple[float | None, ...] = (None,) * 7
    presence_quantiles: tuple[float | None, ...] = (None,) * 7
    reliability_quantiles: tuple[float | None, ...] = (None,) * 7
    tracking_status_counts: tuple[tuple[str, int], ...] = ()
    diagnostic_counts: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        raw_count = _integer(self.raw_count, "raw_count", nonnegative=True)
        if raw_count <= 0:
            raise ValueError("raw_count must be positive")
        eligible_count = _integer(self.eligible_count, "eligible_count", nonnegative=True)
        if eligible_count > raw_count:
            raise ValueError("eligible_count must not exceed raw_count")
        missing_count = _integer(self.missing_count, "missing_count", nonnegative=True)
        if missing_count > raw_count:
            raise ValueError("missing_count must not exceed raw_count")
        missing_visibility_count = _integer(
            self.missing_visibility_count, "missing_visibility_count", nonnegative=True
        )
        missing_presence_count = _integer(
            self.missing_presence_count, "missing_presence_count", nonnegative=True
        )
        missing_reliability_count = _integer(
            self.missing_reliability_count, "missing_reliability_count", nonnegative=True
        )
        for name, count in (
            ("missing_visibility_count", missing_visibility_count),
            ("missing_presence_count", missing_presence_count),
            ("missing_reliability_count", missing_reliability_count),
        ):
            if count > raw_count:
                raise ValueError(f"{name} must not exceed raw_count")
        object.__setattr__(self, "raw_count", raw_count)
        object.__setattr__(self, "eligible_count", eligible_count)
        object.__setattr__(self, "missing_count", missing_count)
        object.__setattr__(self, "missing_visibility_count", missing_visibility_count)
        object.__setattr__(self, "missing_presence_count", missing_presence_count)
        object.__setattr__(self, "missing_reliability_count", missing_reliability_count)
        object.__setattr__(self, "visibility_quantiles", _quantiles(self.visibility_quantiles, "visibility_quantiles"))
        object.__setattr__(self, "presence_quantiles", _quantiles(self.presence_quantiles, "presence_quantiles"))
        object.__setattr__(self, "reliability_quantiles", _quantiles(self.reliability_quantiles, "reliability_quantiles"))
        object.__setattr__(
            self,
            "tracking_status_counts",
            _count_pairs(self.tracking_status_counts, "tracking_status_counts", allowed=TRACKING_STATUSES),
        )
        object.__setattr__(self, "diagnostic_counts", _count_pairs(self.diagnostic_counts, "diagnostic_counts"))

    @property
    def finite_count(self) -> int:
        return self.eligible_count

    @property
    def total_count(self) -> int:
        return self.raw_count

    @property
    def visibility_minimum(self) -> float | None:
        return self.visibility_quantiles[0]

    @property
    def presence_minimum(self) -> float | None:
        return self.presence_quantiles[0]

    @property
    def reliability_minimum(self) -> float | None:
        return self.reliability_quantiles[0]

    @property
    def visibility_min(self) -> float | None:
        return self.visibility_quantiles[0]

    @property
    def presence_min(self) -> float | None:
        return self.presence_quantiles[0]

    @property
    def reliability_min(self) -> float | None:
        return self.reliability_quantiles[0]

    @property
    def visibility_max(self) -> float | None:
        return self.visibility_quantiles[-1]

    @property
    def presence_max(self) -> float | None:
        return self.presence_quantiles[-1]

    @property
    def reliability_max(self) -> float | None:
        return self.reliability_quantiles[-1]

    @property
    def visibility_missing_count(self) -> int:
        return self.missing_visibility_count

    @property
    def presence_missing_count(self) -> int:
        return self.missing_presence_count

    @property
    def reliability_missing_count(self) -> int:
        return self.missing_reliability_count


@dataclass(frozen=True, slots=True)
class LandmarkConfidenceSummary:
    """Confidence evidence for one canonical landmark across a recording."""

    landmark_index: int
    landmark_name: str
    confidence: ConfidenceSummary

    def __post_init__(self) -> None:
        landmark_index, landmark_name = _canonical_index(
            self.landmark_index,
            self.landmark_name,
        )
        if not isinstance(self.confidence, ConfidenceSummary):
            raise TypeError("confidence must be a ConfidenceSummary")
        object.__setattr__(self, "landmark_index", landmark_index)
        object.__setattr__(self, "landmark_name", landmark_name)

    @property
    def summary(self) -> ConfidenceSummary:
        """Compatibility spelling for the contained confidence evidence."""

        return self.confidence


@dataclass(frozen=True, slots=True)
class GapDisposition:
    """One explicit gap disposition for a landmark/frame run."""

    source_frame_index: int
    landmark_index: int = 0
    disposition: str = "unavailable"
    reason_codes: tuple[str, ...] = ()
    left_boundary_source_frame_index: int | None = None
    right_boundary_source_frame_index: int | None = None
    gap_length: int = 1

    def __post_init__(self) -> None:
        source_frame_index = _integer(self.source_frame_index, "source_frame_index", nonnegative=True)
        landmark_index = _integer(self.landmark_index, "landmark_index", nonnegative=True)
        if landmark_index >= LANDMARK_COUNT:
            raise ValueError("landmark_index must be between 0 and 32")
        if not isinstance(self.disposition, str) or not self.disposition.strip():
            raise ValueError("gap disposition must be non-empty")
        diagnostics = _diagnostics(self.reason_codes, "reason_codes")
        left = _optional_integer(
            self.left_boundary_source_frame_index,
            "left_boundary_source_frame_index",
            nonnegative=True,
        )
        right = _optional_integer(
            self.right_boundary_source_frame_index,
            "right_boundary_source_frame_index",
            nonnegative=True,
        )
        gap_length = _positive_integer(self.gap_length, "gap_length")
        if left is not None and right is not None and left >= right:
            raise ValueError("gap boundary indices must be ordered")
        object.__setattr__(self, "source_frame_index", source_frame_index)
        object.__setattr__(self, "landmark_index", landmark_index)
        object.__setattr__(self, "reason_codes", diagnostics)
        object.__setattr__(self, "left_boundary_source_frame_index", left)
        object.__setattr__(self, "right_boundary_source_frame_index", right)
        object.__setattr__(self, "gap_length", gap_length)

    @property
    def start_source_frame_index(self) -> int:
        return self.source_frame_index

    @property
    def end_source_frame_index(self) -> int:
        return self.source_frame_index + self.gap_length - 1

    @property
    def status(self) -> str:
        """Compatibility spelling for the serialized disposition value."""

        return self.disposition

    @property
    def left_source_frame_index(self) -> int | None:
        """Compatibility spelling for the left boundary lineage."""

        return self.left_boundary_source_frame_index

    @property
    def right_source_frame_index(self) -> int | None:
        """Compatibility spelling for the right boundary lineage."""

        return self.right_boundary_source_frame_index


@dataclass(frozen=True, slots=True)
class SmoothingDisposition:
    """Coverage disposition for one fixed centered smoothing window."""

    window: int
    available_count: int
    total_count: int
    source_frame_index: int | None = None
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        window = _integer(self.window, "window")
        if window not in SMOOTHING_WINDOWS:
            raise ValueError("smoothing window must be one of 5, 9, or 15")
        available_count = _integer(self.available_count, "available_count", nonnegative=True)
        total_count = _positive_integer(self.total_count, "total_count")
        if available_count > total_count:
            raise ValueError("available_count must not exceed total_count")
        source_frame_index = _optional_integer(
            self.source_frame_index, "source_frame_index", nonnegative=True
        )
        object.__setattr__(self, "window", window)
        object.__setattr__(self, "available_count", available_count)
        object.__setattr__(self, "total_count", total_count)
        object.__setattr__(self, "source_frame_index", source_frame_index)
        object.__setattr__(self, "reason_codes", _diagnostics(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class NormalizationEvidence:
    """Pelvis/scale evidence for one frame; never an assessment result."""

    source_frame_index: int
    available: bool
    pelvis_x: float | None = None
    pelvis_y: float | None = None
    scale: float | None = None
    contributing_distances: tuple[float, ...] = ()
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        source_frame_index = _integer(self.source_frame_index, "source_frame_index", nonnegative=True)
        available = _optional_bool(self.available, "available")
        pelvis_x = _finite(self.pelvis_x, "pelvis_x")
        pelvis_y = _finite(self.pelvis_y, "pelvis_y")
        scale = _finite(self.scale, "scale")
        if available:
            if pelvis_x is None or pelvis_y is None or scale is None or scale <= 0:
                raise ValueError("available normalization evidence requires positive finite scale")
        elif scale is not None and scale <= 0:
            raise ValueError("normalization scale must be positive when present")
        if not isinstance(self.contributing_distances, tuple):
            raise TypeError("contributing_distances must be a tuple")
        distances = tuple(_finite(value, "contributing_distance", allow_none=False) for value in self.contributing_distances)
        if any(value is None or value <= 0 for value in distances):
            raise ValueError("contributing distances must be positive and finite")
        if available and len(distances) < 3:
            raise ValueError("available normalization evidence requires at least three contributing distances")
        object.__setattr__(self, "source_frame_index", source_frame_index)
        object.__setattr__(self, "available", available)
        object.__setattr__(self, "pelvis_x", pelvis_x)
        object.__setattr__(self, "pelvis_y", pelvis_y)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "contributing_distances", distances)
        object.__setattr__(self, "reason_codes", _diagnostics(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class ConditioningTableSummary:
    """Independent summary of one complete nine-variant derived table."""

    path: Path
    byte_size: int
    sha256: str
    schema_sha256: str
    recording_id: str
    source_sha256: str
    extraction_generation_token: str
    frame_count: int
    row_count: int
    row_group_count: int
    variant_ids: tuple[str, ...] = EXPECTED_VARIANTS

    def __post_init__(self) -> None:
        path = Path(self.path)
        if not path.name:
            raise ValueError("table path must be non-empty")
        byte_size = _positive_integer(self.byte_size, "byte_size")
        sha256 = _sha256(self.sha256, "sha256")
        schema_sha256 = _sha256(self.schema_sha256, "schema_sha256")
        recording_id = _safe_identifier(self.recording_id, "recording_id")
        source_sha256 = _sha256(self.source_sha256, "source_sha256")
        extraction_generation_token = _sha256(
            self.extraction_generation_token, "extraction_generation_token"
        )
        frame_count = _positive_integer(self.frame_count, "frame_count")
        row_count = _positive_integer(self.row_count, "row_count")
        row_group_count = _positive_integer(self.row_group_count, "row_group_count")
        if row_count != frame_count * LANDMARK_COUNT * len(EXPECTED_VARIANTS):
            raise ValueError("table row_count must equal frame_count * 33 * 9")
        if self.variant_ids != EXPECTED_VARIANTS:
            raise ValueError("table variants must use the exact canonical order")
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "byte_size", byte_size)
        object.__setattr__(self, "sha256", sha256)
        object.__setattr__(self, "schema_sha256", schema_sha256)
        object.__setattr__(self, "recording_id", recording_id)
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "extraction_generation_token", extraction_generation_token)
        object.__setattr__(self, "frame_count", frame_count)
        object.__setattr__(self, "row_count", row_count)
        object.__setattr__(self, "row_group_count", row_group_count)

    @property
    def variant_count(self) -> int:
        return len(self.variant_ids)

    @property
    def raw_row_count(self) -> int:
        return self.frame_count * LANDMARK_COUNT


@dataclass(frozen=True, slots=True)
class RecordingConditioningManifest:
    """One recording's completed, measurement-only conditioning evidence."""

    recording_id: str
    source_sha256: str
    extraction_generation_token: str
    frame_count: int
    row_count: int
    table: ConditioningTableSummary
    confidence: ConfidenceSummary
    landmark_confidence: tuple[LandmarkConfidenceSummary, ...]
    raw_before_sha256: str
    raw_after_sha256: str
    raw_row_count: int
    gaps: tuple[GapDisposition, ...] = ()
    smoothing: tuple[SmoothingDisposition, ...] = ()
    normalization: tuple[NormalizationEvidence, ...] = ()
    variant_ids: tuple[str, ...] = EXPECTED_VARIANTS
    local_raw_sha256: str | None = None

    def __post_init__(self) -> None:
        recording_id = _safe_identifier(self.recording_id, "recording_id")
        source_sha256 = _sha256(self.source_sha256, "source_sha256")
        extraction_generation_token = _sha256(
            self.extraction_generation_token, "extraction_generation_token"
        )
        frame_count = _positive_integer(self.frame_count, "frame_count")
        row_count = _positive_integer(self.row_count, "row_count")
        if row_count != frame_count * LANDMARK_COUNT * len(EXPECTED_VARIANTS):
            raise ValueError("row_count must equal frame_count * 33 * 9")
        if not isinstance(self.table, ConditioningTableSummary):
            raise TypeError("table must be a ConditioningTableSummary")
        if (
            self.table.recording_id != recording_id
            or self.table.source_sha256 != source_sha256
            or self.table.extraction_generation_token != extraction_generation_token
            or self.table.frame_count != frame_count
            or self.table.row_count != row_count
        ):
            raise ValueError("recording manifest and table provenance is nonmatching")
        if not isinstance(self.confidence, ConfidenceSummary):
            raise TypeError("confidence must be a ConfidenceSummary")
        if (
            not isinstance(self.landmark_confidence, tuple)
            or len(self.landmark_confidence) != LANDMARK_COUNT
        ):
            raise ValueError("landmark confidence must contain exactly 33 summaries")
        if any(not isinstance(item, LandmarkConfidenceSummary) for item in self.landmark_confidence):
            raise TypeError("landmark confidence must contain LandmarkConfidenceSummary values")
        expected_landmarks = tuple(
            (index, POSE_LANDMARK_NAMES[index]) for index in range(LANDMARK_COUNT)
        )
        actual_landmarks = tuple(
            (item.landmark_index, item.landmark_name) for item in self.landmark_confidence
        )
        if actual_landmarks != expected_landmarks:
            raise ValueError("landmark confidence must use canonical 33-landmark order")
        if any(
            item.confidence.raw_count != frame_count for item in self.landmark_confidence
        ):
            raise ValueError("landmark confidence raw_count must match frame_count")
        expected_raw_table_sha256 = EXPECTED_RAW_TABLE_SHA256_BY_RECORDING.get(recording_id)
        if self.local_raw_sha256 is not None:
            if expected_raw_table_sha256 is not None:
                raise ValueError("local mode cannot override an authoritative recording")
            expected_raw_table_sha256 = _sha256(self.local_raw_sha256, "local_raw_sha256")
        if expected_raw_table_sha256 is None:
            raise ValueError("recording ID is not in the authoritative raw table mapping")
        try:
            raw_before_sha256 = _sha256(self.raw_before_sha256, "raw_before_sha256")
            raw_after_sha256 = _sha256(self.raw_after_sha256, "raw_after_sha256")
        except (TypeError, ValueError) as exc:
            raise ValueError("raw table hashes must be lowercase SHA-256 values") from exc
        if raw_before_sha256 != raw_after_sha256:
            raise ValueError("raw table hashes must be byte-identical")
        if raw_before_sha256 != expected_raw_table_sha256:
            raise ValueError("raw table hash does not match authoritative recording table")
        raw_row_count = _positive_integer(self.raw_row_count, "raw_row_count")
        if raw_row_count != frame_count * LANDMARK_COUNT:
            raise ValueError("raw_row_count must equal frame_count * 33")
        if self.confidence.raw_count != raw_row_count:
            raise ValueError("recording confidence raw_count must match raw_row_count")
        for field, expected_type in (
            ("gaps", GapDisposition),
            ("smoothing", SmoothingDisposition),
            ("normalization", NormalizationEvidence),
        ):
            values = getattr(self, field)
            if not isinstance(values, tuple) or any(not isinstance(item, expected_type) for item in values):
                raise TypeError(f"{field} must be a tuple of {expected_type.__name__} values")
        if self.variant_ids != EXPECTED_VARIANTS:
            raise ValueError("recording variants must use the exact canonical order")
        object.__setattr__(self, "recording_id", recording_id)
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "extraction_generation_token", extraction_generation_token)
        object.__setattr__(self, "frame_count", frame_count)
        object.__setattr__(self, "row_count", row_count)
        object.__setattr__(self, "landmark_confidence", tuple(self.landmark_confidence))
        object.__setattr__(self, "raw_before_sha256", raw_before_sha256)
        object.__setattr__(self, "raw_after_sha256", raw_after_sha256)
        object.__setattr__(self, "raw_row_count", raw_row_count)

    @property
    def gap_dispositions(self) -> tuple[GapDisposition, ...]:
        return self.gaps

    @property
    def smoothing_dispositions(self) -> tuple[SmoothingDisposition, ...]:
        return self.smoothing

    @property
    def normalization_evidence(self) -> tuple[NormalizationEvidence, ...]:
        return self.normalization

    @property
    def confidence_by_landmark(self) -> tuple[LandmarkConfidenceSummary, ...]:
        return self.landmark_confidence


@dataclass(frozen=True, slots=True)
class PoseConditioningCollection:
    """The exact two-recording, downstream-unauthorized conditioning pair."""

    extraction_run_id: str
    extraction_generation_token: str
    model_sha256: str
    recordings: tuple[RecordingConditioningManifest, ...]
    run_id: str | None = None
    measurement_only: bool = True
    valid_for_comparability_review: bool = False
    dtw_authorized: bool = False
    tcc_authorized: bool = False
    form_or_quality_assessment_authorized: bool = False
    generation_token: str = ""

    def __post_init__(self) -> None:
        if self.extraction_run_id != EXPECTED_EXTRACTION_RUN_ID:
            raise ValueError("extraction run ID is nonmatching")
        if self.extraction_generation_token != EXPECTED_EXTRACTION_GENERATION_TOKEN:
            raise ValueError("extraction generation token is nonmatching")
        model_sha256 = _sha256(self.model_sha256, "model_sha256")
        if model_sha256 != EXPECTED_MODEL_SHA256:
            raise ValueError("model SHA-256 is nonmatching")
        if not isinstance(self.recordings, tuple) or len(self.recordings) != 2:
            raise ValueError("conditioning collection requires two recording manifests")
        if any(not isinstance(item, RecordingConditioningManifest) for item in self.recordings):
            raise TypeError("recordings must contain RecordingConditioningManifest values")
        if tuple(item.recording_id for item in self.recordings) != EXPECTED_RECORDING_IDS:
            raise ValueError("conditioning recordings must use the exact authorized order")
        if any(item.extraction_generation_token != self.extraction_generation_token for item in self.recordings):
            raise ValueError("recording extraction tokens are nonmatching")
        if any(item.table.variant_ids != EXPECTED_VARIANTS for item in self.recordings):
            raise ValueError("recording variant counts are incomplete")
        for recording_id, manifest in zip(EXPECTED_RECORDING_IDS, self.recordings, strict=True):
            expected_raw_table_sha256 = EXPECTED_RAW_TABLE_SHA256_BY_RECORDING[recording_id]
            if (
                manifest.raw_before_sha256 != expected_raw_table_sha256
                or manifest.raw_after_sha256 != expected_raw_table_sha256
            ):
                raise ValueError("collection raw table hash is nonmatching")
        if self.run_id is not None:
            _safe_identifier(self.run_id, "run_id")
        for field, expected in (
            ("measurement_only", True),
            ("valid_for_comparability_review", False),
            ("dtw_authorized", False),
            ("tcc_authorized", False),
            ("form_or_quality_assessment_authorized", False),
        ):
            if getattr(self, field) is not expected:
                raise ValueError(f"{field} must remain fixed at {expected}")
        object.__setattr__(self, "model_sha256", model_sha256)
        if self.generation_token:
            _sha256(self.generation_token, "generation_token")

    @property
    def recording_ids(self) -> tuple[str, ...]:
        return tuple(item.recording_id for item in self.recordings)


__all__ = [
    "ALLOWED_COORDINATE_SYSTEMS",
    "EXPECTED_EXTRACTION_GENERATION_TOKEN",
    "EXPECTED_EXTRACTION_TOKEN",
    "EXPECTED_EXTRACTION_RUN_ID",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_RAW_SCHEMA_SHA256",
    "EXPECTED_RAW_TABLE_SHA256",
    "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING",
    "EXPECTED_RAW_TABLE_HASHES",
    "EXPECTED_RECORDING_IDS",
    "EXPECTED_SCHEMA_SHA256",
    "EXPECTED_TABLE_SHA256",
    "EXPECTED_VARIANTS",
    "EXTRACTION_GENERATION_TOKEN",
    "IMAGE_COORDINATE_SYSTEM",
    "IMAGE_VARIANTS",
    "LANDMARK_COUNT",
    "NORMALIZED_VARIANTS",
    "PELVIS_SCALE_COORDINATE_SYSTEM",
    "POSE_LANDMARK_NAMES",
    "RawPoseFrame",
    "DerivedPoseRow",
    "ConfidenceSummary",
    "LandmarkConfidenceSummary",
    "GapDisposition",
    "SmoothingDisposition",
    "NormalizationEvidence",
    "ConditioningTableSummary",
    "RecordingConditioningManifest",
    "PoseConditioningCollection",
]
