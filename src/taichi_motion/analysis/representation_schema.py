"""Dependency-light contracts for Experiment 1 representation analysis.

The module contains only immutable configuration, result containers, and the
canonical table/figure schemas.  It deliberately does not import optional
analysis readers or renderers; in particular, importing it is safe when
PyArrow and Matplotlib are not installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Mapping, TypeAlias

from ..pose.schema import POSE_LANDMARK_NAMES

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import numpy as np


EvidenceScalar: TypeAlias = str | int | float | None
EvidenceRow: TypeAlias = dict[str, EvidenceScalar]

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


@dataclass(frozen=True, slots=True)
class LandmarkSubset:
    """A named, ordered subset of canonical MediaPipe landmark indices."""

    subset_id: str
    landmark_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.subset_id, str) or not self.subset_id.strip():
            raise ValueError("subset_id must be a non-empty string")
        if not isinstance(self.landmark_indices, tuple):
            raise TypeError("landmark_indices must be a tuple")
        if any(isinstance(index, bool) or not isinstance(index, int) for index in self.landmark_indices):
            raise TypeError("landmark_indices must contain integers")
        if any(index < 0 or index >= LANDMARK_COUNT for index in self.landmark_indices):
            raise ValueError("landmark_indices must be in the canonical 0-32 range")
        if tuple(sorted(set(self.landmark_indices))) != self.landmark_indices:
            raise ValueError("landmark_indices must be sorted and unique")


@dataclass(frozen=True, slots=True)
class NormalizationPair:
    """One image-space input and corresponding body-scale representation."""

    pair_id: str
    input_variant_id: str
    normalized_variant_id: str

    def __post_init__(self) -> None:
        for field_name in ("pair_id", "input_variant_id", "normalized_variant_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.input_variant_id not in EXPECTED_VARIANTS:
            raise ValueError("input_variant_id is not a canonical variant")
        if self.normalized_variant_id not in EXPECTED_VARIANTS:
            raise ValueError("normalized_variant_id is not a canonical variant")


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Frozen semantic configuration recorded by an Experiment 1 run."""

    schema_version: str
    method_version: str
    conditioning_generation_token: str
    variant_ids: tuple[str, ...]
    subsets: tuple[LandmarkSubset, ...]
    quantile_levels: tuple[float, ...]
    normalization_tolerance: float
    high_change_separation_ns: int
    high_change_half_window_ns: int

    def __post_init__(self) -> None:
        for field_name in ("schema_version", "method_version", "conditioning_generation_token"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(self.variant_ids, tuple) or any(
            not isinstance(variant, str) or not variant for variant in self.variant_ids
        ):
            raise TypeError("variant_ids must be a tuple of non-empty strings")
        if self.variant_ids != EXPECTED_VARIANTS:
            raise ValueError("variant_ids must use the exact canonical variant order")
        if not isinstance(self.subsets, tuple) or any(
            not isinstance(subset, LandmarkSubset) for subset in self.subsets
        ):
            raise TypeError("subsets must be a tuple of LandmarkSubset values")
        if not isinstance(self.quantile_levels, tuple) or any(
            isinstance(level, bool) or not isinstance(level, (int, float))
            or not math.isfinite(float(level))
            for level in self.quantile_levels
        ):
            raise TypeError("quantile_levels must be a tuple of finite numbers")
        levels = tuple(float(level) for level in self.quantile_levels)
        if any(level < 0 or level > 1 for level in levels):
            raise ValueError("quantile_levels must be between zero and one")
        if tuple(sorted(set(levels))) != levels:
            raise ValueError("quantile_levels must be sorted and unique")
        if isinstance(self.normalization_tolerance, bool):
            raise TypeError("normalization_tolerance must be a finite number")
        tolerance = float(self.normalization_tolerance)
        if not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("normalization_tolerance must be positive and finite")
        for field_name in ("high_change_separation_ns", "high_change_half_window_ns"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")
        object.__setattr__(self, "quantile_levels", levels)
        object.__setattr__(self, "normalization_tolerance", tolerance)


@dataclass(frozen=True, slots=True)
class ConditioningRecordingAuthority:
    """Published conditioning-table identity and provenance for one recording."""

    recording_id: str
    table_path: Path
    table_sha256: str
    table_byte_size: int
    schema_sha256: str
    frame_count: int
    row_count: int
    row_group_count: int
    source_sha256: str
    model_sha256: str
    extraction_generation_token: str

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id.strip():
            raise ValueError("recording_id must be a non-empty string")
        object.__setattr__(self, "table_path", Path(self.table_path))
        for field_name in (
            "table_sha256",
            "schema_sha256",
            "source_sha256",
            "model_sha256",
            "extraction_generation_token",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        for field_name in ("table_byte_size", "frame_count", "row_count", "row_group_count"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")
            if value < 0:
                raise ValueError(f"{field_name} must be non-negative")


@dataclass(frozen=True, slots=True)
class ConditioningAuthority:
    """The exact conditioning report/run root and recording authority order."""

    report_path: Path
    run_root: Path
    generation_token: str
    recording_ids: tuple[str, ...]
    recordings: tuple[ConditioningRecordingAuthority, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "report_path", Path(self.report_path))
        object.__setattr__(self, "run_root", Path(self.run_root))
        if not isinstance(self.generation_token, str) or not self.generation_token.strip():
            raise ValueError("generation_token must be a non-empty string")
        if not isinstance(self.recording_ids, tuple) or any(
            not isinstance(recording_id, str) or not recording_id.strip()
            for recording_id in self.recording_ids
        ):
            raise TypeError("recording_ids must be a tuple of non-empty strings")
        if not isinstance(self.recordings, tuple) or any(
            not isinstance(recording, ConditioningRecordingAuthority)
            for recording in self.recordings
        ):
            raise TypeError("recordings must be a tuple of ConditioningRecordingAuthority values")
        if tuple(recording.recording_id for recording in self.recordings) != self.recording_ids:
            raise ValueError("recording_ids must match recording authority order")
        extraction_tokens = tuple(recording.extraction_generation_token for recording in self.recordings)
        if extraction_tokens and len(set(extraction_tokens)) != 1:
            raise ValueError("recording extraction tokens must match")


@dataclass(frozen=True, slots=True)
class AnalysisTables:
    """All seven deterministic evidence tables produced by the analysis."""

    coverage: tuple[EvidenceRow, ...]
    interpolation_changes: tuple[EvidenceRow, ...]
    smoothing_summary: tuple[EvidenceRow, ...]
    derivative_summary: tuple[EvidenceRow, ...]
    normalization_summary: tuple[EvidenceRow, ...]
    comparability_summary: tuple[EvidenceRow, ...]
    high_change_windows: tuple[EvidenceRow, ...]

    def __post_init__(self) -> None:
        for role in TABLE_ROLES:
            rows = getattr(self, role)
            if not isinstance(rows, tuple):
                raise TypeError(f"{role} must be a tuple of evidence rows")


@dataclass(frozen=True, slots=True)
class SeriesMatrix:
    """Compact per-frame/per-landmark numerical series used by metrics/rendering."""

    timestamp_ns: "np.ndarray"
    source_frame: "np.ndarray"
    values: "np.ndarray"
    available: "np.ndarray"


@dataclass(frozen=True, slots=True)
class SmoothingSeries:
    displacement: Mapping[tuple[str, str], SeriesMatrix]


@dataclass(frozen=True, slots=True)
class DerivativeSeries:
    matched: Mapping[tuple[str, str, str, str], SeriesMatrix]


@dataclass(frozen=True, slots=True)
class NormalizationSeries:
    input_scale: Mapping[tuple[str, str], SeriesMatrix]
    pelvis: Mapping[tuple[str, str, str], SeriesMatrix]


@dataclass(frozen=True, slots=True)
class AnalysisSeries:
    smoothing: SmoothingSeries
    derivatives: DerivativeSeries
    normalization: NormalizationSeries


@dataclass(frozen=True, slots=True)
class FigureSpec:
    role: str
    filename: str
    channels: tuple[tuple[str, int, str], ...] = ()
    landmarks: tuple[int, ...] = ()
    variants: tuple[str, ...] = ()
    series: Mapping[str, SeriesMatrix] = field(default_factory=dict)
    table_rows: tuple[EvidenceRow, ...] = ()
    recording_origins: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        origins = dict(self.recording_origins)
        if any(
            not isinstance(recording_id, str)
            or not recording_id.strip()
            or isinstance(origin, bool)
            or not isinstance(origin, int)
            for recording_id, origin in origins.items()
        ):
            raise TypeError("recording_origins must map non-empty IDs to integer timestamps")
        object.__setattr__(self, "recording_origins", MappingProxyType(origins))


@dataclass(frozen=True, slots=True)
class ArtifactRecord:
    relative_path: str
    role: str
    byte_count: int
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.relative_path, str) or not self.relative_path.strip():
            raise ValueError("relative_path must be a non-empty string")
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("role must be a non-empty string")
        if isinstance(self.byte_count, bool) or not isinstance(self.byte_count, int):
            raise TypeError("byte_count must be an integer")
        if self.byte_count < 0:
            raise ValueError("byte_count must be non-negative")
        if not isinstance(self.sha256, str) or not self.sha256.strip():
            raise ValueError("sha256 must be a non-empty string")


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    name: str
    category: str
    unavailable_capable: bool
    meaning_or_unit: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.category not in {"string", "int64", "float64", "bool"}:
            raise ValueError("column category is invalid")
        if not isinstance(self.unavailable_capable, bool):
            raise TypeError("unavailable_capable must be a boolean")
        if not isinstance(self.meaning_or_unit, str) or not self.meaning_or_unit.strip():
            raise ValueError("meaning_or_unit must be a non-empty string")


@dataclass(frozen=True, slots=True)
class TableSpec:
    role_id: str
    filename: str
    columns: tuple[ColumnSpec, ...]
    sort_key: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.role_id, str) or not self.role_id.strip():
            raise ValueError("role_id must be a non-empty string")
        if not isinstance(self.filename, str) or not self.filename.strip():
            raise ValueError("filename must be a non-empty string")
        if not isinstance(self.columns, tuple) or any(
            not isinstance(column, ColumnSpec) for column in self.columns
        ):
            raise TypeError("columns must be a tuple of ColumnSpec values")
        if len({column.name for column in self.columns}) != len(self.columns):
            raise ValueError("columns must have unique names")
        if not isinstance(self.sort_key, tuple) or any(
            not isinstance(key, str) or not key for key in self.sort_key
        ):
            raise TypeError("sort_key must be a tuple of non-empty strings")
        if len(set(self.sort_key)) != len(self.sort_key):
            raise ValueError("sort_key must not contain duplicate keys")


@dataclass(frozen=True, slots=True)
class FigureRoleSpec:
    role_id: str
    filename: str

    def __post_init__(self) -> None:
        if not isinstance(self.role_id, str) or not self.role_id.strip():
            raise ValueError("role_id must be a non-empty string")
        if not isinstance(self.filename, str) or not self.filename.strip():
            raise ValueError("filename must be a non-empty string")


BODY_SUBSETS: Final = (
    LandmarkSubset("all_33", tuple(range(33))),
    LandmarkSubset("articulated_body", tuple(range(11, 33))),
    LandmarkSubset("upper_body", tuple(range(11, 23))),
    LandmarkSubset("lower_body", tuple(range(23, 33))),
)

NORMALIZATION_PAIRS: Final = (
    NormalizationPair("unsmoothed", "interpolated_image", "normalized_image_unsmoothed"),
    NormalizationPair("w5", "smoothed_image_w5", "normalized_image_w5"),
    NormalizationPair("w9", "smoothed_image_w9", "normalized_image_w9"),
    NormalizationPair("w15", "smoothed_image_w15", "normalized_image_w15"),
)

DEFAULT_CONFIG: Final = ExperimentConfig(
    schema_version="motion_representation_sensitivity_v1",
    method_version="representation_sensitivity_v1",
    conditioning_generation_token="e6f5f4a6c4a33b67793fa20a1c6ba921a537117f4ab62bd8c05c3ceeb2719fd8",
    variant_ids=EXPECTED_VARIANTS,
    subsets=BODY_SUBSETS,
    quantile_levels=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99),
    normalization_tolerance=1e-5,
    high_change_separation_ns=5_000_000_000,
    high_change_half_window_ns=1_500_000_000,
)


TABLE_ROLES: Final = (
    "coverage",
    "interpolation_changes",
    "smoothing_summary",
    "derivative_summary",
    "normalization_summary",
    "comparability_summary",
    "high_change_windows",
)

_TABLE_COLUMNS = {
    "coverage": (
        "recording_id", "evidence_kind", "variant_id", "landmark_index",
        "landmark_name", "source_frame", "metric_id", "value", "unit",
        "coordinate_space", "status", "reason_code",
    ),
    "interpolation_changes": (
        "recording_id", "source_frame", "bag_timestamp_ns", "landmark_index",
        "landmark_name", "change_kind", "interpolated_x", "interpolated_y",
        "coordinate_space", "status", "reason_code",
    ),
    "smoothing_summary": (
        "recording_id", "window_variant_id", "metric_family", "representation_id",
        "scope_kind", "scope_id", "landmark_index", "statistic_id",
        "contributing_observation_count", "contributing_landmark_count", "value",
        "unit", "coordinate_space", "status", "reason_code",
    ),
    "derivative_summary": (
        "recording_id", "window_variant_id", "derivative_kind", "representation_id",
        "scope_kind", "scope_id", "landmark_index", "statistic_id",
        "contributing_observation_count", "value", "baseline_threshold", "unit",
        "coordinate_space", "status", "reason_code",
    ),
    "normalization_summary": (
        "recording_id", "normalization_pair_id", "input_variant_id",
        "normalized_variant_id", "diagnostic_kind", "metric_id", "rank",
        "source_frame", "bag_timestamp_ns", "value", "unit", "status", "reason_code",
    ),
    "comparability_summary": (
        "normalization_pair_id", "coordinate_space", "representation_id", "feature_id",
        "recording_a_id", "recording_b_id", "count_a", "count_b", "q01_a", "q05_a",
        "q25_a", "q50_a", "q75_a", "q95_a", "q99_a", "q01_b", "q05_b", "q25_b",
        "q50_b", "q75_b", "q95_b", "q99_b", "iqr_a", "iqr_b",
        "median_separation_numerator", "pooled_iqr_denominator",
        "robust_standardized_median_separation", "unit", "limitation_id", "status",
        "reason_code",
    ),
    "high_change_windows": (
        "recording_id", "selection_rank", "center_source_frame", "center_timestamp_ns",
        "selection_score", "supplying_window_variant_id", "requested_start_ns",
        "requested_end_ns", "actual_start_ns", "actual_end_ns", "clipping_reason",
        "coordinate_space", "status", "reason_code",
    ),
}

_TABLE_SORT_KEYS = {
    "coverage": (
        "recording_rank", "evidence_kind_rank", "variant_rank", "landmark_index",
        "source_frame", "metric_rank",
    ),
    "interpolation_changes": ("recording_rank", "source_frame", "landmark_index"),
    "smoothing_summary": (
        "recording_rank", "window_rank", "metric_family_rank", "representation_rank",
        "scope_kind_rank", "scope_rank", "landmark_index", "statistic_rank",
    ),
    "derivative_summary": (
        "recording_rank", "window_rank", "derivative_kind_rank", "representation_rank",
        "scope_kind_rank", "scope_rank", "landmark_index", "statistic_rank",
    ),
    "normalization_summary": (
        "recording_rank", "normalization_pair_rank", "diagnostic_kind_rank", "metric_rank",
        "rank", "source_frame",
    ),
    "comparability_summary": (
        "normalization_pair_rank", "coordinate_space_rank", "feature_rank",
    ),
    "high_change_windows": ("recording_rank", "selection_rank"),
}

TABLE_COLUMNS: Final = MappingProxyType(_TABLE_COLUMNS)
TABLE_SORT_KEYS: Final = MappingProxyType(_TABLE_SORT_KEYS)

TABLE_FILENAMES: Final = MappingProxyType(
    {
        "coverage": "coverage.csv",
        "interpolation_changes": "interpolation_changes.csv",
        "smoothing_summary": "smoothing_summary.csv",
        "derivative_summary": "derivative_summary.csv",
        "normalization_summary": "normalization_summary.csv",
        "comparability_summary": "comparability_summary.csv",
        "high_change_windows": "high_change_windows.csv",
    }
)


def _columns(*specs: tuple[str, str, bool, str]) -> tuple[ColumnSpec, ...]:
    return tuple(ColumnSpec(*spec) for spec in specs)


_COLUMN_METADATA: Final = {
    "coverage": _columns(
        ("recording_id", "string", False, "authority recording ID"),
        ("evidence_kind", "string", False, "ordered: frame_coverage, observation_coverage, landmark_gap, smoothing_support, lost_frame"),
        ("variant_id", "string", False, "canonical variant ID; masked_vs_interpolated for pair accounting"),
        ("landmark_index", "int64", False, "0\u201332, or -1 for an aggregate/lost-frame row"),
        ("landmark_name", "string", False, "canonical name, or all with index -1"),
        ("source_frame", "int64", False, "exact lost frame; -1 otherwise"),
        ("metric_id", "string", False, "ordered: frames_any_available, frames_all_33_available, available_observations, unavailable_observations, gap_count, maximum_gap_length_frames, input_support_observations, output_support_observations, common_support_observations, lost_support_observations, lost_frame_identity"),
        ("value", "int64", True, "count in the declared unit; lost-frame rows use 1"),
        ("unit", "string", False, "ordered: frames, observations, gaps"),
        ("coordinate_space", "string", False, "image_normalized"),
        ("status", "string", False, "row disposition"),
        ("reason_code", "string", False, "empty, or reason for unavailable value"),
    ),
    "interpolation_changes": _columns(
        ("recording_id", "string", False, "authority recording ID"),
        ("source_frame", "int64", False, "changed cell frame"),
        ("bag_timestamp_ns", "int64", False, "authoritative nanoseconds"),
        ("landmark_index", "int64", False, "0\u201332"),
        ("landmark_name", "string", False, "canonical name"),
        ("change_kind", "string", False, "exactly unavailable_to_available"),
        ("interpolated_x", "float64", False, "float32-authority value promoted to float64, image-normalized x"),
        ("interpolated_y", "float64", False, "float32-authority value promoted to float64, image-normalized y"),
        ("coordinate_space", "string", False, "image_normalized"),
        ("status", "string", False, "exactly available"),
        ("reason_code", "string", False, "exactly empty"),
    ),
    "smoothing_summary": _columns(
        ("recording_id", "string", False, "authority recording ID"),
        ("window_variant_id", "string", False, "ordered w5, w9, w15"),
        ("metric_family", "string", False, "ordered displacement, acceleration_roughness"),
        ("representation_id", "string", False, "interpolated_image or the declared window variant"),
        ("scope_kind", "string", False, "ordered landmark, subset"),
        ("scope_id", "string", False, "landmark name or fixed subset ID"),
        ("landmark_index", "int64", False, "0\u201332 for landmark, -1 for subset"),
        ("statistic_id", "string", False, "ordered mean, median, rms, p95, p99, maximum, duration_weighted_rms_acceleration"),
        ("contributing_observation_count", "int64", False, "matched observations; 0 for subset roughness"),
        ("contributing_landmark_count", "int64", False, "1 for landmark roughness, subset valid-landmark count, otherwise 0"),
        ("value", "float64", True, "displacement in image-normalized units or roughness in image-normalized units/s\u00b2"),
        ("unit", "string", False, "image_normalized or image_normalized_per_s2"),
        ("coordinate_space", "string", False, "image_normalized"),
        ("status", "string", False, "row disposition"),
        ("reason_code", "string", False, "empty or unavailable/inconclusive reason"),
    ),
    "derivative_summary": _columns(
        ("recording_id", "string", False, "authority recording ID"),
        ("window_variant_id", "string", False, "matched-support window w5/w9/w15"),
        ("derivative_kind", "string", False, "ordered speed, acceleration"),
        ("representation_id", "string", False, "ordered interpolated_image, then matching window variant"),
        ("scope_kind", "string", False, "ordered landmark, subset"),
        ("scope_id", "string", False, "landmark name or fixed subset ID"),
        ("landmark_index", "int64", False, "0\u201332 or -1 for subset"),
        ("statistic_id", "string", False, "ordered median, p95, p99, maximum, exceedance_count_above_baseline_p95, exceedance_count_above_baseline_p99"),
        ("contributing_observation_count", "int64", False, "common derivative support size"),
        ("value", "float64", True, "derivative value; exceedance rows are exact integer-valued float64 counts"),
        ("baseline_threshold", "float64", True, "matched baseline p95/p99 for exceedance rows; otherwise NA with not_applicable_threshold"),
        ("unit", "string", False, "image_normalized_per_s, image_normalized_per_s2, or observations"),
        ("coordinate_space", "string", False, "image_normalized"),
        ("status", "string", False, "row disposition"),
        ("reason_code", "string", False, "empty; not_applicable_threshold is permitted on an otherwise available non-exceedance row solely to encode structural NA; other codes imply unavailable/inconclusive status"),
    ),
    "normalization_summary": _columns(
        ("recording_id", "string", False, "authority recording ID"),
        ("normalization_pair_id", "string", False, "frozen pair ID"),
        ("input_variant_id", "string", False, "pair image-space input"),
        ("normalized_variant_id", "string", False, "pair body-scale output"),
        ("diagnostic_kind", "string", False, "ordered input_scale_distribution, input_scale_issue, top_adjacent_scale_change, pelvis_invariant, torso_scale_invariant"),
        ("metric_id", "string", False, "ordered q01, q05, q25, q50, q75, iqr, q95, q99, minimum, maximum, nonfinite_count, nonpositive_count, near_degenerate_count, robust_low_scale_count, absolute_change, median_relative_change, pelvis_x, pelvis_y, robust_torso_scale, absolute_error, exceedance_count"),
        ("rank", "int64", False, "1\u201310 for adjacent-change rows; 0 otherwise"),
        ("source_frame", "int64", False, "later frame in adjacent change/invariant sample; -1 for distribution rows"),
        ("bag_timestamp_ns", "int64", False, "corresponding timestamp; -1 for distribution rows"),
        ("value", "float64", True, "scale, residual, change, error, or exact integer-valued count"),
        ("unit", "string", False, "ordered image_normalized, body_scale, ratio, observations"),
        ("status", "string", False, "row disposition"),
        ("reason_code", "string", False, "empty or unavailable/inconclusive reason"),
    ),
    "comparability_summary": _columns(
        ("normalization_pair_id", "string", False, "frozen pair ID"),
        ("coordinate_space", "string", False, "ordered image_normalized, body_scale"),
        ("representation_id", "string", False, "exact member of that pair"),
        ("feature_id", "string", False, "ordered left_wrist_to_pelvis, right_wrist_to_pelvis, wrist_to_wrist, ankle_to_ankle, shoulder_width, left_wrist_to_left_shoulder, right_wrist_to_right_shoulder"),
        ("recording_a_id", "string", False, "first authority recording"),
        ("recording_b_id", "string", False, "second authority recording"),
        ("count_a", "int64", False, "valid A observations"),
        ("count_b", "int64", False, "valid B observations"),
        ("q01_a", "float64", True, "A q01"),
        ("q05_a", "float64", True, "A q05"),
        ("q25_a", "float64", True, "A q25"),
        ("q50_a", "float64", True, "A median"),
        ("q75_a", "float64", True, "A q75"),
        ("q95_a", "float64", True, "A q95"),
        ("q99_a", "float64", True, "A q99"),
        ("q01_b", "float64", True, "B q01"),
        ("q05_b", "float64", True, "B q05"),
        ("q25_b", "float64", True, "B q25"),
        ("q50_b", "float64", True, "B median"),
        ("q75_b", "float64", True, "B q75"),
        ("q95_b", "float64", True, "B q95"),
        ("q99_b", "float64", True, "B q99"),
        ("iqr_a", "float64", True, "q75\u2212q25 for A"),
        ("iqr_b", "float64", True, "q75\u2212q25 for B"),
        ("median_separation_numerator", "float64", True, "absolute median difference"),
        ("pooled_iqr_denominator", "float64", True, "(IQR_A+IQR_B)/2"),
        ("robust_standardized_median_separation", "float64", True, "numerator/denominator, or NA when degenerate"),
        ("unit", "string", False, "image_normalized or body_scale; standardized value is dimensionless but underlying row stays in declared coordinate unit"),
        ("limitation_id", "string", False, "exactly whole_recording_temporal_occupancy_unaligned"),
        ("status", "string", False, "row disposition"),
        ("reason_code", "string", False, "empty or degenerate_pooled_iqr/insufficient-support reason"),
    ),
    "high_change_windows": _columns(
        ("recording_id", "string", False, "authority recording ID"),
        ("selection_rank", "int64", False, "1 or 2"),
        ("center_source_frame", "int64", False, "selected center"),
        ("center_timestamp_ns", "int64", False, "authoritative center time"),
        ("selection_score", "float64", False, "max articulated-body mean displacement, image-normalized"),
        ("supplying_window_variant_id", "string", False, "w5/w9/w15, earliest window rank on an exact tie"),
        ("requested_start_ns", "int64", False, "center −1.5 s"),
        ("requested_end_ns", "int64", False, "center +1.5 s"),
        ("actual_start_ns", "int64", False, "clipped start"),
        ("actual_end_ns", "int64", False, "clipped end"),
        ("clipping_reason", "string", False, "ordered none, joint_common_support, recording_start, recording_end, joint_support_and_recording_bound"),
        ("coordinate_space", "string", False, "image_normalized"),
        ("status", "string", False, "exactly available for emitted rows"),
        ("reason_code", "string", False, "exactly empty"),
    ),
}

TABLE_SPECS: Final = MappingProxyType(
    {
        role: TableSpec(role, TABLE_FILENAMES[role], _COLUMN_METADATA[role], TABLE_SORT_KEYS[role])
        for role in TABLE_ROLES
    }
)

FIGURE_ROLES: Final = (
    FigureRoleSpec("coverage_endpoint_support", "01_coverage_endpoint_support.png"),
    FigureRoleSpec("smoothing_displacement", "02_smoothing_displacement.png"),
    FigureRoleSpec("trajectory_roughness", "03_trajectory_roughness.png"),
    FigureRoleSpec("wrist_derivative_stability", "04_wrist_derivative_stability.png"),
    FigureRoleSpec("representative_trajectories", "05_representative_trajectories.png"),
    FigureRoleSpec("high_change_windows", "06_high_change_windows.png"),
    FigureRoleSpec("pelvis_scale_stability", "07_pelvis_scale_stability.png"),
    FigureRoleSpec("before_after_normalization", "08_before_after_normalization.png"),
    FigureRoleSpec("cross_recording_comparability", "09_cross_recording_comparability.png"),
)

AUTHORIZATION_FLAGS: Final = MappingProxyType(
    {
        "measurement_only": True,
        "representation_review_required": True,
        "temporal_alignment_authorized": False,
        "dtw_authorized": False,
        "tcc_authorized": False,
        "form_or_quality_assessment_authorized": False,
    }
)


__all__ = [
    "AnalysisSeries",
    "AnalysisTables",
    "ArtifactRecord",
    "AUTHORIZATION_FLAGS",
    "BODY_SUBSETS",
    "ColumnSpec",
    "ConditioningAuthority",
    "ConditioningRecordingAuthority",
    "DEFAULT_CONFIG",
    "DerivativeSeries",
    "EXPECTED_VARIANTS",
    "ExperimentConfig",
    "EvidenceRow",
    "EvidenceScalar",
    "FIGURE_ROLES",
    "FigureRoleSpec",
    "FigureSpec",
    "LandmarkSubset",
    "LANDMARK_COUNT",
    "NORMALIZATION_PAIRS",
    "NormalizationPair",
    "NormalizationSeries",
    "SeriesMatrix",
    "SmoothingSeries",
    "TABLE_COLUMNS",
    "TABLE_FILENAMES",
    "TABLE_ROLES",
    "TABLE_SORT_KEYS",
    "TABLE_SPECS",
    "TableSpec",
]
