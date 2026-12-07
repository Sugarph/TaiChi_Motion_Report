"""Pure, audit-only evidence contracts for bounded temporal pose bursts.

The measurements in this module do not group candidates, select a person, or
authorize downstream work.  They preserve the existing grouping and tracking
outputs while adding fixed regional and adjacent-frame diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import PurePosixPath
from statistics import median
from types import MappingProxyType
from typing import Final, Literal, TypeAlias, cast

from .grouping import CandidateDiagnostic, GroupingResult, LandmarkSupportDiagnostic
from .tracking import TrackDecision, TrackingLineage


EvidenceAvailability: TypeAlias = Literal["available", "unavailable"]
AdjacentDisposition: TypeAlias = Literal["measured", "unavailable", "inference_failed"]
BurstTemporalOutcome: TypeAlias = Literal[
    "temporally_supported_candidate",
    "persistent_competition",
    "unresolved",
]
InferenceStatus: TypeAlias = Literal["succeeded", "failed"]
ArtifactStatus: TypeAlias = Literal["written", "failed", "not_requested", "suppressed"]


REGION_LANDMARK_INDICES: Final = MappingProxyType(
    {
        "head": tuple(range(0, 11)),
        "torso": (11, 12, 23, 24),
        "left_arm": (11, 13, 15, 17, 19, 21),
        "right_arm": (12, 14, 16, 18, 20, 22),
        "left_leg": (23, 25, 27, 29, 31),
        "right_leg": (24, 26, 28, 30, 32),
    }
)
REGION_IDS: Final = tuple(REGION_LANDMARK_INDICES)
TORSO_INDICES: Final = REGION_LANDMARK_INDICES["torso"]


def _integer(value: object, name: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _finite(value: object, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    if nonnegative and converted < 0:
        raise ValueError(f"{name} must be non-negative")
    return converted


def _optional_finite(value: object, name: str, *, positive: bool = False) -> float | None:
    if value is None:
        return None
    converted = _finite(value, name)
    if positive and converted <= 0:
        raise ValueError(f"{name} must be positive")
    return converted


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple) or any(
        not isinstance(item, str) or not item for item in value
    ):
        raise TypeError(f"{name} must be a tuple of non-empty strings")
    return value


def _indices(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    converted = tuple(_integer(item, name, nonnegative=True) for item in value)
    if tuple(sorted(converted)) != converted or len(set(converted)) != len(converted):
        raise ValueError(f"{name} must be sorted and unique")
    return converted


def _point(value: object, name: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be a two-value tuple or None")
    return (_finite(value[0], f"{name}[0]"), _finite(value[1], f"{name}[1]"))


def _digest(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 hexadecimal digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be a SHA-256 hexadecimal digest") from exc
    return value


@dataclass(frozen=True, slots=True)
class BurstAnchor:
    anchor_id: str
    recording_id: str
    verified_sample_index: int
    source_frame_index: int
    bag_timestamp_ns: int
    topic: str
    observed_reasons: tuple[str, ...]
    candidate_digests: tuple[str, ...]
    pairwise_evidence_digest: str
    input_run_id: str
    input_generation_token: str

    def __post_init__(self) -> None:
        for field_name in ("anchor_id", "recording_id", "topic", "input_run_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise TypeError(f"{field_name} must be a non-empty string")
        for field_name in (
            "verified_sample_index",
            "source_frame_index",
            "bag_timestamp_ns",
        ):
            object.__setattr__(
                self,
                field_name,
                _integer(getattr(self, field_name), field_name, nonnegative=True),
            )
        object.__setattr__(self, "observed_reasons", _strings(self.observed_reasons, "observed_reasons"))
        if not isinstance(self.candidate_digests, tuple) or not self.candidate_digests:
            raise ValueError("candidate_digests must be a non-empty tuple")
        object.__setattr__(
            self,
            "candidate_digests",
            tuple(_digest(item, "candidate digest") for item in self.candidate_digests),
        )
        object.__setattr__(
            self,
            "pairwise_evidence_digest",
            _digest(self.pairwise_evidence_digest, "pairwise_evidence_digest"),
        )
        object.__setattr__(
            self,
            "input_generation_token",
            _digest(self.input_generation_token, "input_generation_token"),
        )


@dataclass(frozen=True, slots=True)
class RegionEvidence:
    region_id: str
    landmark_indices: tuple[int, ...]
    contributing_landmark_indices: tuple[int, ...]
    valid_count: int
    finite_count: int
    availability: EvidenceAvailability
    reason_codes: tuple[str, ...]
    center: tuple[float, float] | None
    extent: tuple[float, float] | None
    support_diagnostics: tuple[LandmarkSupportDiagnostic, ...]

    def __post_init__(self) -> None:
        if self.region_id not in REGION_LANDMARK_INDICES:
            raise ValueError("region_id is not a fixed burst region")
        landmark_indices = _indices(self.landmark_indices, "landmark_indices")
        if landmark_indices != REGION_LANDMARK_INDICES[self.region_id]:
            raise ValueError("landmark_indices must match the fixed region definition")
        contributing = _indices(
            self.contributing_landmark_indices,
            "contributing_landmark_indices",
        )
        if any(index not in landmark_indices for index in contributing):
            raise ValueError("contributing landmarks must belong to the region")
        valid_count = _integer(self.valid_count, "valid_count", nonnegative=True)
        finite_count = _integer(self.finite_count, "finite_count", nonnegative=True)
        if valid_count > len(landmark_indices) or finite_count > len(landmark_indices):
            raise ValueError("region counts cannot exceed the fixed landmark count")
        if self.availability not in ("available", "unavailable"):
            raise ValueError("availability must be available or unavailable")
        center = _point(self.center, "center")
        extent = _point(self.extent, "extent")
        if extent is not None and any(item < 0 for item in extent):
            raise ValueError("extent values must be non-negative")
        reasons = _strings(self.reason_codes, "reason_codes")
        if not isinstance(self.support_diagnostics, tuple) or any(
            not isinstance(item, LandmarkSupportDiagnostic) for item in self.support_diagnostics
        ):
            raise TypeError(
                "support_diagnostics must be a tuple of LandmarkSupportDiagnostic values"
            )
        support = tuple(self.support_diagnostics)
        if support and tuple(item.index for item in support) != landmark_indices:
            raise ValueError("support_diagnostics must cover the ordered fixed region")
        if self.availability == "available":
            if center is None or extent is None:
                raise ValueError("available regional evidence requires center and extent")
            if contributing != landmark_indices or finite_count != len(landmark_indices):
                raise ValueError("available regional evidence requires every fixed landmark")
        elif center is not None or extent is not None:
            raise ValueError("unavailable regional evidence cannot carry geometry")
        object.__setattr__(self, "landmark_indices", landmark_indices)
        object.__setattr__(self, "contributing_landmark_indices", contributing)
        object.__setattr__(self, "valid_count", valid_count)
        object.__setattr__(self, "finite_count", finite_count)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "extent", extent)
        object.__setattr__(self, "support_diagnostics", support)


@dataclass(frozen=True, slots=True)
class RobustTorsoEvidence:
    contributing_landmark_indices: tuple[int, ...]
    availability: EvidenceAvailability
    reason_codes: tuple[str, ...]
    center: tuple[float, float] | None
    scale: float | None
    shoulder_width: float | None
    hip_width: float | None
    vertical_span: float | None
    normalized_points: tuple[tuple[int, float, float], ...]

    def __post_init__(self) -> None:
        contributing = _indices(
            self.contributing_landmark_indices,
            "contributing_landmark_indices",
        )
        if any(index not in TORSO_INDICES for index in contributing):
            raise ValueError("robust torso contributors must be torso landmarks")
        if self.availability not in ("available", "unavailable"):
            raise ValueError("availability must be available or unavailable")
        reasons = _strings(self.reason_codes, "reason_codes")
        center = _point(self.center, "center")
        scale = _optional_finite(self.scale, "scale", positive=True)
        shoulder_width = _optional_finite(self.shoulder_width, "shoulder_width")
        hip_width = _optional_finite(self.hip_width, "hip_width")
        vertical_span = _optional_finite(self.vertical_span, "vertical_span")
        for field_name, value in (
            ("shoulder_width", shoulder_width),
            ("hip_width", hip_width),
            ("vertical_span", vertical_span),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{field_name} must be non-negative")
        if not isinstance(self.normalized_points, tuple):
            raise TypeError("normalized_points must be a tuple")
        normalized = tuple(
            (
                _integer(item[0], "normalized point index", nonnegative=True),
                _finite(item[1], "normalized point x"),
                _finite(item[2], "normalized point y"),
            )
            for item in self.normalized_points
            if isinstance(item, tuple) and len(item) == 3
        )
        if len(normalized) != len(self.normalized_points):
            raise TypeError("normalized_points must contain (index, x, y) tuples")
        if self.availability == "available":
            if contributing != TORSO_INDICES:
                raise ValueError("available torso evidence requires all torso landmarks")
            if any(
                value is None
                for value in (center, scale, shoulder_width, hip_width, vertical_span)
            ):
                raise ValueError("available torso evidence requires complete finite geometry")
            if tuple(item[0] for item in normalized) != TORSO_INDICES:
                raise ValueError("available torso evidence requires four normalized points")
        elif any(
            value is not None for value in (center, scale, shoulder_width, hip_width, vertical_span)
        ) or normalized:
            raise ValueError("unavailable torso evidence cannot carry geometry")
        object.__setattr__(self, "contributing_landmark_indices", contributing)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "shoulder_width", shoulder_width)
        object.__setattr__(self, "hip_width", hip_width)
        object.__setattr__(self, "vertical_span", vertical_span)
        object.__setattr__(self, "normalized_points", normalized)


@dataclass(frozen=True, slots=True)
class RegionalCandidateEvidence:
    raw_detection_index: int
    canonical_digest: str
    regions: tuple[RegionEvidence, ...]
    robust_torso: RobustTorsoEvidence

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_detection_index",
            _integer(self.raw_detection_index, "raw_detection_index", nonnegative=True),
        )
        object.__setattr__(
            self,
            "canonical_digest",
            _digest(self.canonical_digest, "canonical_digest"),
        )
        if not isinstance(self.regions, tuple) or any(
            not isinstance(item, RegionEvidence) for item in self.regions
        ):
            raise TypeError("regions must be a tuple of RegionEvidence values")
        if tuple(item.region_id for item in self.regions) != REGION_IDS:
            raise ValueError("regions must contain the six fixed regions in canonical order")
        if not isinstance(self.robust_torso, RobustTorsoEvidence):
            raise TypeError("robust_torso must be RobustTorsoEvidence")

    def region(self, region_id: str) -> RegionEvidence:
        try:
            return next(item for item in self.regions if item.region_id == region_id)
        except StopIteration as exc:
            raise KeyError(region_id) from exc


@dataclass(frozen=True, slots=True)
class RegionalPairEvidence:
    region_id: str
    availability: EvidenceAvailability
    common_landmark_indices: tuple[int, ...]
    center_displacement: float | None
    extent_displacement: float | None
    normalized_shape_residual: float | None
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.region_id not in REGION_LANDMARK_INDICES:
            raise ValueError("region_id is not a fixed burst region")
        if self.availability not in ("available", "unavailable"):
            raise ValueError("availability must be available or unavailable")
        common = _indices(self.common_landmark_indices, "common_landmark_indices")
        values = tuple(
            _optional_finite(getattr(self, field_name), field_name)
            for field_name in (
                "center_displacement",
                "extent_displacement",
                "normalized_shape_residual",
            )
        )
        if any(value is not None and value < 0 for value in values):
            raise ValueError("regional pair displacements must be non-negative")
        if self.availability == "available" and any(value is None for value in values):
            raise ValueError("available regional pair evidence requires every metric")
        if self.availability == "unavailable" and any(value is not None for value in values):
            raise ValueError("unavailable regional pair evidence cannot carry metrics")
        object.__setattr__(self, "common_landmark_indices", common)
        object.__setattr__(self, "center_displacement", values[0])
        object.__setattr__(self, "extent_displacement", values[1])
        object.__setattr__(self, "normalized_shape_residual", values[2])
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class AdjacentCandidateEvidence:
    left_offset: int
    right_offset: int
    left_raw_detection_index: int
    right_raw_detection_index: int
    left_canonical_digest: str
    right_canonical_digest: str
    left_group_id: str | None
    right_group_id: str | None
    regions: tuple[RegionalPairEvidence, ...]
    robust_torso_residual: float | None
    disposition: AdjacentDisposition
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        left_offset = _integer(self.left_offset, "left_offset")
        right_offset = _integer(self.right_offset, "right_offset")
        if right_offset != left_offset + 1:
            raise ValueError("adjacent candidate evidence requires adjacent offsets")
        object.__setattr__(self, "left_offset", left_offset)
        object.__setattr__(self, "right_offset", right_offset)
        for field_name in ("left_raw_detection_index", "right_raw_detection_index"):
            object.__setattr__(
                self,
                field_name,
                _integer(getattr(self, field_name), field_name, nonnegative=True),
            )
        for field_name in ("left_canonical_digest", "right_canonical_digest"):
            object.__setattr__(self, field_name, _digest(getattr(self, field_name), field_name))
        for field_name in ("left_group_id", "right_group_id"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value):
                raise TypeError(f"{field_name} must be a non-empty string or None")
        if not isinstance(self.regions, tuple) or any(
            not isinstance(item, RegionalPairEvidence) for item in self.regions
        ):
            raise TypeError("regions must be a tuple of RegionalPairEvidence values")
        if tuple(item.region_id for item in self.regions) != REGION_IDS:
            raise ValueError("regions must contain the six fixed regions in canonical order")
        residual = _optional_finite(
            self.robust_torso_residual,
            "robust_torso_residual",
        )
        if residual is not None and residual < 0:
            raise ValueError("robust_torso_residual must be non-negative")
        if self.disposition not in ("measured", "unavailable", "inference_failed"):
            raise ValueError("disposition is not a supported adjacent evidence value")
        if self.disposition == "measured" and residual is None:
            raise ValueError("measured adjacent evidence requires a torso residual")
        if self.disposition != "measured" and residual is not None:
            raise ValueError("unavailable adjacent evidence cannot carry a torso residual")
        object.__setattr__(self, "robust_torso_residual", residual)
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))

    def region(self, region_id: str) -> RegionalPairEvidence:
        try:
            return next(item for item in self.regions if item.region_id == region_id)
        except StopIteration as exc:
            raise KeyError(region_id) from exc


@dataclass(frozen=True, slots=True)
class BurstFrameEvidence:
    anchor_id: str
    offset: int
    lineage: TrackingLineage
    inference_status: InferenceStatus
    inference_duration_ms: float | None
    raw_hypothesis_count: int
    grouping: GroupingResult | None
    decision: TrackDecision | None
    regional_candidates: tuple[RegionalCandidateEvidence, ...]
    diagnostic_codes: tuple[str, ...]
    post_anchor: bool

    def __post_init__(self) -> None:
        if not isinstance(self.anchor_id, str) or not self.anchor_id:
            raise TypeError("anchor_id must be a non-empty string")
        offset = _integer(self.offset, "offset")
        if not -5 <= offset <= 5:
            raise ValueError("offset must be between -5 and 5")
        if not isinstance(self.lineage, TrackingLineage):
            raise TypeError("lineage must be TrackingLineage")
        if self.inference_status not in ("succeeded", "failed"):
            raise ValueError("inference_status must be succeeded or failed")
        duration = _optional_finite(self.inference_duration_ms, "inference_duration_ms")
        if duration is not None and duration < 0:
            raise ValueError("inference_duration_ms must be non-negative")
        raw_count = _integer(
            self.raw_hypothesis_count,
            "raw_hypothesis_count",
            nonnegative=True,
        )
        if self.grouping is not None and not isinstance(self.grouping, GroupingResult):
            raise TypeError("grouping must be GroupingResult or None")
        if self.decision is not None and not isinstance(self.decision, TrackDecision):
            raise TypeError("decision must be TrackDecision or None")
        if not isinstance(self.regional_candidates, tuple) or any(
            not isinstance(item, RegionalCandidateEvidence) for item in self.regional_candidates
        ):
            raise TypeError("regional_candidates must contain RegionalCandidateEvidence values")
        if self.inference_status == "succeeded":
            if self.grouping is None or self.decision is None:
                raise ValueError("successful inference requires grouping and decision evidence")
            if raw_count != len(self.grouping.candidates):
                raise ValueError("raw_hypothesis_count must match grouping candidates")
            if tuple(item.canonical_digest for item in self.regional_candidates) != tuple(
                item.canonical_digest for item in self.grouping.candidates
            ):
                raise ValueError("regional candidates must match grouping candidate order")
        elif self.grouping is not None or self.decision is not None or self.regional_candidates:
            raise ValueError("failed inference cannot carry grouping, decision, or regional evidence")
        if not isinstance(self.post_anchor, bool) or self.post_anchor != (offset > 0):
            raise ValueError("post_anchor must match the signed offset")
        object.__setattr__(self, "offset", offset)
        object.__setattr__(self, "inference_duration_ms", duration)
        object.__setattr__(self, "raw_hypothesis_count", raw_count)
        object.__setattr__(self, "diagnostic_codes", _strings(self.diagnostic_codes, "diagnostic_codes"))


@dataclass(frozen=True, slots=True)
class BurstTemporalTrace:
    frames: tuple[BurstFrameEvidence, ...]
    anchor_decision: TrackDecision | None
    outcome: BurstTemporalOutcome
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.frames, tuple) or any(
            not isinstance(item, BurstFrameEvidence) for item in self.frames
        ):
            raise TypeError("frames must contain BurstFrameEvidence values")
        if tuple(item.offset for item in self.frames) != tuple(range(-5, 1)):
            raise ValueError("temporal trace must contain offsets -5 through 0")
        if self.anchor_decision is not None and not isinstance(self.anchor_decision, TrackDecision):
            raise TypeError("anchor_decision must be TrackDecision or None")
        if self.outcome not in (
            "temporally_supported_candidate",
            "persistent_competition",
            "unresolved",
        ):
            raise ValueError("outcome is not supported")
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class ArtifactDisposition:
    status: ArtifactStatus
    path: str | None = None
    sha256: str | None = None
    error_code: str | None = None
    exception_type: str | None = None
    sanitized_message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("written", "failed", "not_requested", "suppressed"):
            raise ValueError("status is not a supported artifact disposition")
        if self.status == "written":
            if not isinstance(self.path, str) or not self.path:
                raise ValueError("written artifact requires a portable path")
            path = PurePosixPath(self.path)
            if path.is_absolute() or ".." in path.parts or "\\" in self.path:
                raise ValueError("artifact path must be portable and relative")
            object.__setattr__(self, "sha256", _digest(self.sha256, "sha256"))
            if any(
                value is not None
                for value in (self.error_code, self.exception_type, self.sanitized_message)
            ):
                raise ValueError("written artifact cannot carry failure evidence")
        elif self.status == "failed":
            if self.path is not None or self.sha256 is not None:
                raise ValueError("failed artifact cannot carry a path or hash")
            for field_name in ("error_code", "exception_type", "sanitized_message"):
                value = getattr(self, field_name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("failed artifact requires complete failure evidence")
        elif any(
            value is not None
            for value in (
                self.path,
                self.sha256,
                self.error_code,
                self.exception_type,
                self.sanitized_message,
            )
        ):
            raise ValueError("unrequested artifact dispositions cannot carry evidence")


def _median(values: tuple[float, ...]) -> float:
    return float(median(values))


def _available_points(
    diagnostics: tuple[LandmarkSupportDiagnostic, ...],
) -> tuple[tuple[int, float, float], ...]:
    points: list[tuple[int, float, float]] = []
    for item in diagnostics:
        if item.accepted and item.x is not None and item.y is not None:
            points.append((item.index, item.x, item.y))
    return tuple(points)


def _region_evidence(
    candidate: CandidateDiagnostic,
    region_id: str,
) -> RegionEvidence:
    indices = REGION_LANDMARK_INDICES[region_id]
    support = tuple(candidate.landmark_support_diagnostics[index] for index in indices)
    points = _available_points(support)
    available = len(points) == len(indices)
    if available:
        xs = tuple(point[1] for point in points)
        ys = tuple(point[2] for point in points)
        center = (_median(xs), _median(ys))
        extent = (max(xs) - min(xs), max(ys) - min(ys))
        reasons = ("region_measured",)
        availability: EvidenceAvailability = "available"
    else:
        center = None
        extent = None
        reasons = ("region_landmark_unavailable",)
        availability = "unavailable"
    return RegionEvidence(
        region_id=region_id,
        landmark_indices=indices,
        contributing_landmark_indices=tuple(point[0] for point in points),
        valid_count=sum(item.valid for item in support),
        finite_count=len(points),
        availability=availability,
        reason_codes=reasons,
        center=center,
        extent=extent,
        support_diagnostics=support,
    )


def _robust_torso(candidate: CandidateDiagnostic) -> RobustTorsoEvidence:
    support = tuple(candidate.landmark_support_diagnostics[index] for index in TORSO_INDICES)
    points = _available_points(support)
    if len(points) != len(TORSO_INDICES):
        return RobustTorsoEvidence(
            contributing_landmark_indices=tuple(point[0] for point in points),
            availability="unavailable",
            reason_codes=("torso_landmark_unavailable",),
            center=None,
            scale=None,
            shoulder_width=None,
            hip_width=None,
            vertical_span=None,
            normalized_points=(),
        )
    coordinates = {index: (x, y) for index, x, y in points}
    center = (
        _median(tuple(point[0] for point in coordinates.values())),
        _median(tuple(point[1] for point in coordinates.values())),
    )
    pairwise = tuple(
        math.dist(coordinates[left], coordinates[right])
        for position, left in enumerate(TORSO_INDICES)
        for right in TORSO_INDICES[position + 1 :]
    )
    scale = _median(pairwise)
    if not math.isfinite(scale) or scale <= 0:
        return RobustTorsoEvidence(
            contributing_landmark_indices=TORSO_INDICES,
            availability="unavailable",
            reason_codes=("torso_scale_unavailable",),
            center=None,
            scale=None,
            shoulder_width=None,
            hip_width=None,
            vertical_span=None,
            normalized_points=(),
        )
    return RobustTorsoEvidence(
        contributing_landmark_indices=TORSO_INDICES,
        availability="available",
        reason_codes=("torso_measured",),
        center=center,
        scale=scale,
        shoulder_width=abs(coordinates[11][0] - coordinates[12][0]),
        hip_width=abs(coordinates[23][0] - coordinates[24][0]),
        vertical_span=_median(
            (
                abs(coordinates[11][1] - coordinates[23][1]),
                abs(coordinates[12][1] - coordinates[24][1]),
            )
        ),
        normalized_points=tuple(
            (index, (coordinates[index][0] - center[0]) / scale, (coordinates[index][1] - center[1]) / scale)
            for index in TORSO_INDICES
        ),
    )


def measure_candidate_regions(candidate: CandidateDiagnostic) -> RegionalCandidateEvidence:
    """Measure the six fixed regions without repairing missing landmarks."""

    if not isinstance(candidate, CandidateDiagnostic):
        raise TypeError("candidate must be CandidateDiagnostic")
    return RegionalCandidateEvidence(
        raw_detection_index=candidate.raw_detection_index,
        canonical_digest=candidate.canonical_digest,
        regions=tuple(_region_evidence(candidate, region_id) for region_id in REGION_IDS),
        robust_torso=_robust_torso(candidate),
    )


def _normalized_region_points(region: RegionEvidence) -> dict[int, tuple[float, float]] | None:
    if region.availability != "available" or region.center is None or region.extent is None:
        return None
    scale = math.hypot(*region.extent)
    if not math.isfinite(scale) or scale <= 0:
        return None
    return {
        item.index: ((cast(float, item.x) - region.center[0]) / scale, (cast(float, item.y) - region.center[1]) / scale)
        for item in region.support_diagnostics
        if item.accepted and item.x is not None and item.y is not None
    }


def _compare_region(left: RegionEvidence, right: RegionEvidence) -> RegionalPairEvidence:
    if left.region_id != right.region_id:
        raise ValueError("regional pair IDs must match")
    left_points = _normalized_region_points(left)
    right_points = _normalized_region_points(right)
    if left_points is None or right_points is None:
        return RegionalPairEvidence(
            region_id=left.region_id,
            availability="unavailable",
            common_landmark_indices=(),
            center_displacement=None,
            extent_displacement=None,
            normalized_shape_residual=None,
            reason_codes=("regional_evidence_unavailable",),
        )
    common = tuple(sorted(left_points.keys() & right_points.keys()))
    if not common:
        return RegionalPairEvidence(
            region_id=left.region_id,
            availability="unavailable",
            common_landmark_indices=(),
            center_displacement=None,
            extent_displacement=None,
            normalized_shape_residual=None,
            reason_codes=("regional_common_support_unavailable",),
        )
    assert left.center is not None and right.center is not None
    assert left.extent is not None and right.extent is not None
    residual = math.sqrt(
        math.fsum(
            math.dist(left_points[index], right_points[index]) ** 2 for index in common
        )
        / len(common)
    )
    return RegionalPairEvidence(
        region_id=left.region_id,
        availability="available",
        common_landmark_indices=common,
        center_displacement=math.dist(left.center, right.center),
        extent_displacement=math.dist(left.extent, right.extent),
        normalized_shape_residual=residual,
        reason_codes=("regional_pair_measured",),
    )


def _torso_residual(
    left: RobustTorsoEvidence,
    right: RobustTorsoEvidence,
) -> float | None:
    if left.availability != "available" or right.availability != "available":
        return None
    left_points = {index: (x, y) for index, x, y in left.normalized_points}
    right_points = {index: (x, y) for index, x, y in right.normalized_points}
    if tuple(left_points) != TORSO_INDICES or tuple(right_points) != TORSO_INDICES:
        return None
    return math.sqrt(
        math.fsum(
            math.dist(left_points[index], right_points[index]) ** 2
            for index in TORSO_INDICES
        )
        / len(TORSO_INDICES)
    )


def compare_adjacent_candidates(
    left: RegionalCandidateEvidence,
    right: RegionalCandidateEvidence,
    *,
    left_offset: int,
    right_offset: int,
) -> AdjacentCandidateEvidence:
    """Return explanatory regional metrics for one adjacent candidate pair."""

    if not isinstance(left, RegionalCandidateEvidence) or not isinstance(
        right, RegionalCandidateEvidence
    ):
        raise TypeError("left and right must be RegionalCandidateEvidence")
    if right_offset != left_offset + 1:
        raise ValueError("adjacent candidate comparison requires adjacent offsets")
    regions = tuple(
        _compare_region(left.region(region_id), right.region(region_id))
        for region_id in REGION_IDS
    )
    torso_residual = _torso_residual(left.robust_torso, right.robust_torso)
    measured = all(item.availability == "available" for item in regions) and torso_residual is not None
    return AdjacentCandidateEvidence(
        left_offset=left_offset,
        right_offset=right_offset,
        left_raw_detection_index=left.raw_detection_index,
        right_raw_detection_index=right.raw_detection_index,
        left_canonical_digest=left.canonical_digest,
        right_canonical_digest=right.canonical_digest,
        left_group_id=None,
        right_group_id=None,
        regions=regions,
        robust_torso_residual=torso_residual if measured else None,
        disposition="measured" if measured else "unavailable",
        reason_codes=("adjacent_pair_measured",)
        if measured
        else ("regional_evidence_unavailable",),
    )


def _preanchor_context_reason(frames: tuple[BurstFrameEvidence, ...]) -> str | None:
    previous: TrackingLineage | None = None
    for frame in frames:
        if frame.inference_status != "succeeded" or frame.grouping is None or frame.decision is None:
            return "preanchor_context_incomplete"
        if not frame.regional_candidates or any(
            region.availability != "available"
            for candidate in frame.regional_candidates
            for region in candidate.regions
        ) or any(
            candidate.robust_torso.availability != "available"
            for candidate in frame.regional_candidates
        ):
            return "required_regional_evidence_unavailable"
        lineage = frame.lineage
        if lineage.source_frame_index is None or lineage.bag_timestamp_ns is None:
            return "source_lineage_unavailable"
        if previous is not None:
            if lineage.recording_id != previous.recording_id:
                return "source_recording_changed"
            assert previous.source_frame_index is not None
            assert previous.bag_timestamp_ns is not None
            if lineage.source_frame_index != previous.source_frame_index + 1:
                return "source_frame_not_adjacent"
            if lineage.bag_timestamp_ns <= previous.bag_timestamp_ns:
                return "source_timestamp_not_increasing"
        previous = lineage
    return None


def classify_burst_outcome(
    frames: tuple[BurstFrameEvidence, ...],
    *,
    anchor_offset: int = 0,
) -> BurstTemporalTrace:
    """Classify one burst from unchanged tracker evidence through the anchor."""

    if anchor_offset != 0:
        raise ValueError("anchor_offset must be zero")
    if not isinstance(frames, tuple) or any(
        not isinstance(item, BurstFrameEvidence) for item in frames
    ):
        raise TypeError("frames must be a tuple of BurstFrameEvidence values")
    if tuple(item.offset for item in frames) != tuple(range(-5, 6)):
        raise ValueError("burst frames must contain exact offsets -5 through 5")
    if len({item.anchor_id for item in frames}) != 1:
        raise ValueError("all burst frames must share one anchor ID")
    preanchor = frames[:6]
    context_reason = _preanchor_context_reason(preanchor)
    anchor = preanchor[-1]
    decision = anchor.decision
    reasons: tuple[str, ...]
    outcome: BurstTemporalOutcome
    if context_reason is not None:
        outcome = "unresolved"
        reasons = (context_reason,)
    elif decision is None:
        outcome = "unresolved"
        reasons = ("anchor_decision_unavailable",)
    elif not decision.temporal_evidence.applied:
        outcome = "unresolved"
        reasons = ("anchor_temporal_evidence_not_applied",)
    elif decision.status == "selected":
        outcome = "temporally_supported_candidate"
        reasons = ("anchor_selected_with_complete_temporal_context",)
    elif (
        decision.status == "ambiguous"
        and anchor.grouping is not None
        and len(anchor.grouping.groups) >= 2
    ):
        outcome = "persistent_competition"
        reasons = ("anchor_competition_with_complete_temporal_context",)
    else:
        outcome = "unresolved"
        reasons = ("anchor_outcome_conditions_not_met",)
    return BurstTemporalTrace(
        frames=preanchor,
        anchor_decision=decision,
        outcome=outcome,
        reason_codes=reasons,
    )


__all__ = [
    "REGION_LANDMARK_INDICES",
    "AdjacentCandidateEvidence",
    "ArtifactDisposition",
    "BurstAnchor",
    "BurstFrameEvidence",
    "BurstTemporalOutcome",
    "BurstTemporalTrace",
    "RegionEvidence",
    "RegionalCandidateEvidence",
    "RegionalPairEvidence",
    "RobustTorsoEvidence",
    "classify_burst_outcome",
    "compare_adjacent_candidates",
    "measure_candidate_regions",
]
