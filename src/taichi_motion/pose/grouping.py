"""Immutable contracts for audit-first pose-hypothesis grouping.

This module deliberately starts with the data and serialization boundary.  It
does not make a duplicate decision from geometric proximity: later grouping
work consumes the policy-free metric records defined here.  A candidate's raw
detection index is retained as provenance, while its canonical content is
derived only from the normalized diagnostic payload.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import math
from statistics import median
from typing import Final, Literal, Protocol, cast

from .schema import LANDMARK_COUNT, PersonPose


MetricAvailability = Literal["available", "unavailable"]
DuplicateVerdict = Literal["duplicate", "distinct_or_uncertain"]
SHAPE_DESCRIPTOR_VERSION: Final[str] = "normalized_pose_shape_v1"
SUPPORT_REASON_CODES: Final[tuple[str, ...]] = (
    "accepted",
    "invalid_landmark",
    "missing_channel",
    "nonfinite_coordinate",
    "nonfinite_channel",
)


def _finite_number(value: object, name: str, *, allow_none: bool = True) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _integer(value: object, name: str, *, nonnegative: bool = False) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if converted != value:
        raise TypeError(f"{name} must be an integer")
    if nonnegative and converted < 0:
        raise ValueError(f"{name} must be non-negative")
    return converted


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    if any(not isinstance(item, str) or not item for item in value):
        raise TypeError(f"{name} must contain non-empty strings")
    return value


def _indices(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple")
    converted = tuple(_integer(item, f"{name} item", nonnegative=True) for item in value)
    if converted != tuple(sorted(set(converted))):
        raise ValueError(f"{name} must be sorted and unique")
    return converted


def _availability(value: object) -> MetricAvailability:
    if value not in ("available", "unavailable"):
        raise ValueError("availability must be 'available' or 'unavailable'")
    return cast(MetricAvailability, value)


def _optional_finite(value: object, name: str) -> float | None:
    return _finite_number(value, name, allow_none=True)


def _canonical_digest(payload: Mapping[str, object]) -> str:
    """Return the stable SHA-256 ID for a canonical JSON payload."""

    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value is not permitted: {value}")


@dataclass(frozen=True, slots=True)
class ConfidenceSummary:
    """Compact finite/missing/non-finite summary for one confidence channel."""

    finite_count: int
    missing_count: int
    nonfinite_count: int
    finite_sum: float | None
    finite_mean: float | None
    finite_min: float | None
    finite_max: float | None

    def __post_init__(self) -> None:
        for field_name in ("finite_count", "missing_count", "nonfinite_count"):
            object.__setattr__(
                self,
                field_name,
                _integer(getattr(self, field_name), field_name, nonnegative=True),
            )
        for field_name in ("finite_sum", "finite_mean", "finite_min", "finite_max"):
            object.__setattr__(self, field_name, _optional_finite(getattr(self, field_name), field_name))
        if self.finite_count == 0:
            if any(
                getattr(self, field_name) is not None
                for field_name in ("finite_sum", "finite_mean", "finite_min", "finite_max")
            ):
                raise ValueError("empty confidence summaries must not carry finite statistics")
        elif any(
            getattr(self, field_name) is None
            for field_name in ("finite_sum", "finite_mean", "finite_min", "finite_max")
        ):
            raise ValueError("non-empty confidence summaries require finite statistics")
        if self.finite_sum is not None and self.finite_min is not None and self.finite_max is not None:
            if self.finite_min > self.finite_max:
                raise ValueError("confidence summary minimum must not exceed maximum")
        if self.finite_count and self.finite_sum is not None and self.finite_mean is not None:
            if not math.isclose(
                self.finite_mean,
                self.finite_sum / self.finite_count,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError("confidence summary mean must match its finite sum")

    @property
    def available_count(self) -> int:
        """Compatibility spelling for the number of finite observations."""

        return self.finite_count

    @property
    def total_count(self) -> int:
        return self.finite_count + self.missing_count + self.nonfinite_count


@dataclass(frozen=True, slots=True)
class LandmarkSupportDiagnostic:
    """Immutable audit record for one landmark's support eligibility."""

    index: int
    x: float | None
    y: float | None
    visibility: float | None
    presence: float | None
    valid: bool
    accepted: bool
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "index", _integer(self.index, "index", nonnegative=True))
        for field_name in ("x", "y", "visibility", "presence"):
            object.__setattr__(self, field_name, _optional_finite(getattr(self, field_name), field_name))
        if not isinstance(self.valid, bool):
            raise TypeError("valid must be a bool")
        if not isinstance(self.accepted, bool):
            raise TypeError("accepted must be a bool")
        reason_codes = _strings(self.reason_codes, "reason_codes")
        if any(reason not in SUPPORT_REASON_CODES for reason in reason_codes):
            raise ValueError("reason_codes contains an unsupported support reason")
        if self.accepted:
            if reason_codes != ("accepted",):
                raise ValueError("accepted landmarks must carry only the accepted reason")
            if not self.valid or any(
                getattr(self, field_name) is None
                for field_name in ("x", "y", "visibility", "presence")
            ):
                raise ValueError("accepted landmarks require valid finite support channels")
        elif not reason_codes or "accepted" in reason_codes:
            raise ValueError("rejected landmarks require stable rejection reasons")
        object.__setattr__(self, "reason_codes", reason_codes)


LandmarkConfidenceSummary = ConfidenceSummary
SupportLandmarkDiagnostic = LandmarkSupportDiagnostic


@dataclass(frozen=True, slots=True)
class NormalizedBox:
    """A finite, normalized body rectangle and its support provenance."""

    left: float
    top: float
    right: float
    bottom: float
    center_x: float
    center_y: float
    area: float
    contributing_landmark_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        values = (
            _finite_number(self.left, "left", allow_none=False),
            _finite_number(self.top, "top", allow_none=False),
            _finite_number(self.right, "right", allow_none=False),
            _finite_number(self.bottom, "bottom", allow_none=False),
            _finite_number(self.center_x, "center_x", allow_none=False),
            _finite_number(self.center_y, "center_y", allow_none=False),
            _finite_number(self.area, "area", allow_none=False),
        )
        left, top, right, bottom, center_x, center_y, area = cast(tuple[float, ...], values)
        if right < left or bottom < top:
            raise ValueError("normalized box coordinates must be ordered")
        if area < 0:
            raise ValueError("normalized box area must be non-negative")
        expected_area = (right - left) * (bottom - top)
        if not math.isclose(area, expected_area, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError("normalized box area must match its bounds")
        if not left <= center_x <= right or not top <= center_y <= bottom:
            raise ValueError("normalized box center must lie within its bounds")
        object.__setattr__(self, "left", left)
        object.__setattr__(self, "top", top)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "bottom", bottom)
        object.__setattr__(self, "center_x", center_x)
        object.__setattr__(self, "center_y", center_y)
        object.__setattr__(self, "area", area)
        object.__setattr__(
            self,
            "contributing_landmark_indices",
            _indices(self.contributing_landmark_indices, "contributing_landmark_indices"),
        )


@dataclass(frozen=True, slots=True)
class CandidateDiagnostic:
    """One raw pose hypothesis projected into immutable audit diagnostics."""

    raw_detection_index: int
    canonical_json: str
    canonical_digest: str
    normalized_box: NormalizedBox | None
    reliable_landmark_indices: tuple[int, ...]
    aggregate_reliability: float
    shape_descriptor_version: str
    normalized_shape: tuple[tuple[int, float, float], ...]
    landmark_support_diagnostics: tuple[LandmarkSupportDiagnostic, ...] = ()
    visibility_summary: ConfidenceSummary | None = None
    presence_summary: ConfidenceSummary | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_detection_index",
            _integer(self.raw_detection_index, "raw_detection_index", nonnegative=True),
        )
        if not isinstance(self.canonical_json, str) or not self.canonical_json:
            raise TypeError("canonical_json must be a non-empty string")
        try:
            parsed = json.loads(self.canonical_json, parse_constant=_reject_json_constant)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("canonical_json must contain finite valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("canonical_json must encode a JSON object")
        # Ensure serialized values are finite and the text is exactly the
        # canonical form generated by this module.  Re-encoding also catches
        # values such as a Decimal that might otherwise project ambiguously.
        canonical_text = json.dumps(
            parsed,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        if canonical_text != self.canonical_json:
            raise ValueError("canonical_json must use canonical JSON formatting")
        if not isinstance(self.canonical_digest, str) or len(self.canonical_digest) != 64:
            raise ValueError("canonical_digest must be a SHA-256 hexadecimal digest")
        try:
            int(self.canonical_digest, 16)
        except ValueError as exc:
            raise ValueError("canonical_digest must be a SHA-256 hexadecimal digest") from exc
        expected_digest = hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()
        if self.canonical_digest != expected_digest:
            raise ValueError("canonical_digest does not match canonical_json")
        if self.normalized_box is not None and not isinstance(self.normalized_box, NormalizedBox):
            raise TypeError("normalized_box must be a NormalizedBox or None")
        object.__setattr__(
            self,
            "reliable_landmark_indices",
            _indices(self.reliable_landmark_indices, "reliable_landmark_indices"),
        )
        aggregate = _finite_number(
            self.aggregate_reliability,
            "aggregate_reliability",
            allow_none=False,
        )
        assert aggregate is not None
        if aggregate < 0:
            raise ValueError("aggregate_reliability must be non-negative")
        object.__setattr__(self, "aggregate_reliability", aggregate)
        if not isinstance(self.shape_descriptor_version, str) or not self.shape_descriptor_version:
            raise TypeError("shape_descriptor_version must be a non-empty string")
        if not isinstance(self.normalized_shape, tuple):
            raise TypeError("normalized_shape must be a tuple")
        normalized_shape: list[tuple[int, float, float]] = []
        for item in self.normalized_shape:
            if not isinstance(item, tuple) or len(item) != 3:
                raise TypeError("normalized_shape must contain (index, x, y) tuples")
            index = _integer(item[0], "normalized_shape index", nonnegative=True)
            x = _finite_number(item[1], "normalized_shape x", allow_none=False)
            y = _finite_number(item[2], "normalized_shape y", allow_none=False)
            assert x is not None and y is not None
            normalized_shape.append((index, x, y))
        normalized_shape_tuple = tuple(normalized_shape)
        if tuple(item[0] for item in normalized_shape_tuple) != tuple(
            sorted(item[0] for item in normalized_shape_tuple)
        ):
            raise ValueError("normalized_shape indices must be sorted")
        if len({item[0] for item in normalized_shape_tuple}) != len(normalized_shape_tuple):
            raise ValueError("normalized_shape indices must be unique")
        object.__setattr__(self, "normalized_shape", normalized_shape_tuple)

        if not isinstance(self.landmark_support_diagnostics, tuple):
            raise TypeError("landmark_support_diagnostics must be a tuple")
        if any(
            not isinstance(item, LandmarkSupportDiagnostic)
            for item in self.landmark_support_diagnostics
        ):
            raise TypeError("landmark_support_diagnostics must contain LandmarkSupportDiagnostic values")
        support_diagnostics = tuple(self.landmark_support_diagnostics)
        support_indices = tuple(item.index for item in support_diagnostics)
        if support_indices != tuple(range(LANDMARK_COUNT)):
            raise ValueError(
                "canonical landmark_support_diagnostics must contain all ordered landmarks"
            )
        if not isinstance(self.visibility_summary, ConfidenceSummary):
            raise TypeError("visibility_summary must be a ConfidenceSummary")
        if not isinstance(self.presence_summary, ConfidenceSummary):
            raise TypeError("presence_summary must be a ConfidenceSummary")
        derived_reliable_indices = tuple(item.index for item in support_diagnostics if item.accepted)
        if derived_reliable_indices != self.reliable_landmark_indices:
            raise ValueError("canonical reliable_landmark_indices do not match support diagnostics")
        derived_aggregate = sum(
            (item.visibility + item.presence) / 2.0
            for item in support_diagnostics
            if item.accepted and item.visibility is not None and item.presence is not None
        )
        if not math.isclose(
            derived_aggregate,
            aggregate,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("canonical aggregate_reliability does not match support diagnostics")
        for field_name, channel_name in (
            ("visibility_summary", "visibility"),
            ("presence_summary", "presence"),
        ):
            summary = getattr(self, field_name)
            values = [getattr(item, channel_name) for item in support_diagnostics]
            finite_values = [value for value in values if value is not None]
            if summary.finite_count != len(finite_values):
                raise ValueError(f"canonical {field_name} finite count does not match support diagnostics")
            if summary.finite_count:
                assert summary.finite_sum is not None
                assert summary.finite_mean is not None
                assert summary.finite_min is not None
                assert summary.finite_max is not None
                if not math.isclose(summary.finite_sum, math.fsum(finite_values), rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"canonical {field_name} sum does not match support diagnostics")
                if not math.isclose(summary.finite_mean, summary.finite_sum / summary.finite_count, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"canonical {field_name} mean does not match support diagnostics")
                if summary.finite_min != min(finite_values) or summary.finite_max != max(finite_values):
                    raise ValueError(f"canonical {field_name} extrema do not match support diagnostics")
            if summary.missing_count + summary.nonfinite_count != LANDMARK_COUNT - summary.finite_count:
                raise ValueError(f"canonical {field_name} unavailable count does not match support diagnostics")
        object.__setattr__(self, "landmark_support_diagnostics", support_diagnostics)

        expected_payload = _canonical_payload(
            normalized_box=self.normalized_box,
            reliable_landmark_indices=self.reliable_landmark_indices,
            aggregate_reliability=aggregate,
            shape_descriptor_version=self.shape_descriptor_version,
            normalized_shape=normalized_shape_tuple,
            landmark_support_diagnostics=support_diagnostics,
            visibility_summary=self.visibility_summary,
            presence_summary=self.presence_summary,
        )
        if parsed != expected_payload:
            raise ValueError("canonical_json does not match the diagnostic projection")

    @property
    def support_diagnostics(self) -> tuple[LandmarkSupportDiagnostic, ...]:
        """Short alias for the per-landmark support diagnostics."""

        return self.landmark_support_diagnostics

    @property
    def landmark_diagnostics(self) -> tuple[LandmarkSupportDiagnostic, ...]:
        return self.landmark_support_diagnostics


@dataclass(frozen=True, slots=True)
class BoxPairMetrics:
    availability: MetricAvailability
    intersection_area: float | None
    union_area: float | None
    intersection_over_union: float | None
    left_contained_by_right: float | None
    right_contained_by_left: float | None
    center_separation: float | None
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        availability = _availability(self.availability)
        object.__setattr__(self, "availability", availability)
        for field_name in (
            "intersection_area",
            "union_area",
            "intersection_over_union",
            "left_contained_by_right",
            "right_contained_by_left",
            "center_separation",
        ):
            object.__setattr__(self, field_name, _optional_finite(getattr(self, field_name), field_name))
        if availability == "unavailable":
            if any(
                getattr(self, field_name) is not None
                for field_name in (
                    "intersection_area",
                    "union_area",
                    "intersection_over_union",
                    "left_contained_by_right",
                    "right_contained_by_left",
                    "center_separation",
                )
            ):
                raise ValueError("unavailable box metrics must be None")
        else:
            for field_name in ("intersection_area", "union_area", "center_separation"):
                value = getattr(self, field_name)
                if value is not None and value < 0:
                    raise ValueError(f"{field_name} must be non-negative")
            if (
                self.intersection_area is not None
                and self.union_area is not None
                and self.intersection_area > self.union_area
            ):
                raise ValueError("intersection_area cannot exceed union_area")
            for field_name in (
                "intersection_over_union",
                "left_contained_by_right",
                "right_contained_by_left",
            ):
                value = getattr(self, field_name)
                if value is not None and not 0.0 <= value <= 1.0:
                    raise ValueError(f"{field_name} must be between 0 and 1")
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class ShapePairMetrics:
    availability: MetricAvailability
    descriptor_version: str
    common_landmark_indices: tuple[int, ...]
    common_landmark_count: int
    normalized_residual: float | None
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "availability", _availability(self.availability))
        if not isinstance(self.descriptor_version, str) or not self.descriptor_version:
            raise TypeError("descriptor_version must be a non-empty string")
        indices = _indices(self.common_landmark_indices, "common_landmark_indices")
        object.__setattr__(self, "common_landmark_indices", indices)
        count = _integer(self.common_landmark_count, "common_landmark_count", nonnegative=True)
        if count != len(indices):
            raise ValueError("common_landmark_count must equal common_landmark_indices length")
        object.__setattr__(self, "common_landmark_count", count)
        residual = _optional_finite(self.normalized_residual, "normalized_residual")
        if residual is not None and residual < 0:
            raise ValueError("normalized_residual must be non-negative")
        object.__setattr__(self, "normalized_residual", residual)
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class SupportPairMetrics:
    availability: MetricAvailability
    common_landmark_indices: tuple[int, ...]
    common_landmark_count: int
    left_only_landmark_indices: tuple[int, ...]
    right_only_landmark_indices: tuple[int, ...]
    reason_codes: tuple[str, ...]
    common_landmark_reason_codes: tuple[tuple[int, tuple[str, ...]], ...] = ()
    left_only_landmark_reason_codes: tuple[tuple[int, tuple[str, ...]], ...] = ()
    right_only_landmark_reason_codes: tuple[tuple[int, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "availability", _availability(self.availability))
        common = _indices(self.common_landmark_indices, "common_landmark_indices")
        left_only = _indices(self.left_only_landmark_indices, "left_only_landmark_indices")
        right_only = _indices(self.right_only_landmark_indices, "right_only_landmark_indices")
        object.__setattr__(self, "common_landmark_indices", common)
        object.__setattr__(self, "left_only_landmark_indices", left_only)
        object.__setattr__(self, "right_only_landmark_indices", right_only)
        count = _integer(self.common_landmark_count, "common_landmark_count", nonnegative=True)
        if count != len(common):
            raise ValueError("common_landmark_count must equal common_landmark_indices length")
        if set(common).intersection(left_only) or set(common).intersection(right_only):
            raise ValueError("support index sets must be disjoint")
        if set(left_only).intersection(right_only):
            raise ValueError("support index sets must be disjoint")
        object.__setattr__(self, "common_landmark_count", count)
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))
        references = (
            ("common_landmark_reason_codes", common),
            ("left_only_landmark_reason_codes", left_only),
            ("right_only_landmark_reason_codes", right_only),
        )
        for field_name, expected_indices in references:
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                raise TypeError(f"{field_name} must be a tuple")
            parsed_references: list[tuple[int, tuple[str, ...]]] = []
            for item in value:
                if not isinstance(item, tuple) or len(item) != 2:
                    raise TypeError(f"{field_name} must contain (index, reason_codes) tuples")
                index = _integer(item[0], f"{field_name} index", nonnegative=True)
                reason_codes = _strings(item[1], f"{field_name} reason_codes")
                if any(reason not in SUPPORT_REASON_CODES for reason in reason_codes):
                    raise ValueError(f"{field_name} contains an unsupported support reason")
                parsed_references.append((index, reason_codes))
            parsed_tuple = tuple(parsed_references)
            if tuple(index for index, _ in parsed_tuple) != tuple(sorted(set(index for index, _ in parsed_tuple))):
                raise ValueError(f"{field_name} indices must be sorted and unique")
            if parsed_tuple and tuple(index for index, _ in parsed_tuple) != expected_indices:
                raise ValueError(f"{field_name} indices must match its support partition")
            object.__setattr__(self, field_name, parsed_tuple)

    @property
    def common_support_reason_codes(self) -> tuple[tuple[int, tuple[str, ...]], ...]:
        return self.common_landmark_reason_codes

    @property
    def left_only_support_reason_codes(self) -> tuple[tuple[int, tuple[str, ...]], ...]:
        return self.left_only_landmark_reason_codes

    @property
    def right_only_support_reason_codes(self) -> tuple[tuple[int, tuple[str, ...]], ...]:
        return self.right_only_landmark_reason_codes


@dataclass(frozen=True, slots=True)
class PairwiseCandidateMetrics:
    left_digest: str
    right_digest: str
    box: BoxPairMetrics
    shape: ShapePairMetrics
    support: SupportPairMetrics
    availability_codes: tuple[str, ...]
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        for field_name in ("left_digest", "right_digest"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise TypeError(f"{field_name} must be a non-empty string")
        for field_name, expected_type in (
            ("box", BoxPairMetrics),
            ("shape", ShapePairMetrics),
            ("support", SupportPairMetrics),
        ):
            if not isinstance(getattr(self, field_name), expected_type):
                raise TypeError(f"{field_name} must be a {expected_type.__name__}")
        object.__setattr__(self, "availability_codes", _strings(self.availability_codes, "availability_codes"))
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))


@dataclass(frozen=True, slots=True)
class PairwiseCandidateEvidence:
    policy_id: str
    metrics: PairwiseCandidateMetrics
    duplicate_verdict: DuplicateVerdict
    policy_reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id:
            raise TypeError("policy_id must be a non-empty string")
        if not isinstance(self.metrics, PairwiseCandidateMetrics):
            raise TypeError("metrics must be a PairwiseCandidateMetrics")
        if self.duplicate_verdict not in ("duplicate", "distinct_or_uncertain"):
            raise ValueError("duplicate_verdict is not a supported value")
        object.__setattr__(self, "duplicate_verdict", cast(DuplicateVerdict, self.duplicate_verdict))
        object.__setattr__(
            self,
            "policy_reason_codes",
            _strings(self.policy_reason_codes, "policy_reason_codes"),
        )


@dataclass(frozen=True, slots=True)
class CandidateGroup:
    group_id: str
    member_raw_detection_indices: tuple[int, ...]
    member_digests: tuple[str, ...]
    representative_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id:
            raise TypeError("group_id must be a non-empty string")
        object.__setattr__(
            self,
            "member_raw_detection_indices",
            _indices(self.member_raw_detection_indices, "member_raw_detection_indices"),
        )
        if not isinstance(self.member_digests, tuple):
            raise TypeError("member_digests must be a tuple")
        if any(not isinstance(item, str) or not item for item in self.member_digests):
            raise TypeError("member_digests must contain non-empty strings")
        if len(self.member_digests) != len(self.member_raw_detection_indices):
            raise ValueError("group members must retain one digest per raw detection index")
        object.__setattr__(self, "member_digests", self.member_digests)
        if not isinstance(self.representative_digest, str) or not self.representative_digest:
            raise TypeError("representative_digest must be a non-empty string")
        if self.representative_digest not in self.member_digests:
            raise ValueError("representative_digest must identify a group member")


@dataclass(frozen=True, slots=True)
class GroupingResult:
    policy_id: str
    candidates: tuple[CandidateDiagnostic, ...]
    pairwise_evidence: tuple[PairwiseCandidateEvidence, ...]
    groups: tuple[CandidateGroup, ...]
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id:
            raise TypeError("policy_id must be a non-empty string")
        for field_name, expected_type in (
            ("candidates", CandidateDiagnostic),
            ("pairwise_evidence", PairwiseCandidateEvidence),
            ("groups", CandidateGroup),
        ):
            value = getattr(self, field_name)
            if not isinstance(value, tuple):
                raise TypeError(f"{field_name} must be a tuple")
            if any(not isinstance(item, expected_type) for item in value):
                raise TypeError(f"{field_name} must contain {expected_type.__name__} values")
        object.__setattr__(self, "reason_codes", _strings(self.reason_codes, "reason_codes"))


class DuplicateEvidencePolicy(Protocol):
    """Named policy boundary consumed by the later grouping engine."""

    policy_id: str

    def classify(
        self,
        left: CandidateDiagnostic,
        right: CandidateDiagnostic,
        metrics: PairwiseCandidateMetrics,
    ) -> DuplicateVerdict:
        ...


def _support_points(person: PersonPose) -> tuple[tuple[int, float, float, float], ...]:
    points: list[tuple[int, float, float, float]] = []
    for landmark in person.landmarks:
        values = (landmark.x, landmark.y, landmark.visibility, landmark.presence)
        if not landmark.valid or any(value is None for value in values):
            continue
        try:
            x, y, visibility, presence = (float(value) for value in values)
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(value) for value in (x, y, visibility, presence)):
            continue
        points.append((landmark.index, x, y, (visibility + presence) / 2.0))
    return tuple(points)


def _normalised_shape(points: Sequence[tuple[int, float, float, float]]) -> tuple[tuple[int, float, float], ...]:
    if not points:
        return ()
    center_x = float(median(point[1] for point in points))
    center_y = float(median(point[2] for point in points))
    radii = sorted(
        radius
        for radius in (
            math.hypot(point[1] - center_x, point[2] - center_y)
            for point in points
        )
        if radius > 0 and math.isfinite(radius)
    )
    # A single support point, or a collapsed set of points, has no declared
    # positive body scale.  Preserve that absence instead of manufacturing a
    # unit scale that would look like a valid shape descriptor.
    scale = float(median(radii)) if radii else math.nan
    if not math.isfinite(scale) or scale <= 0:
        return ()
    normalized: list[tuple[int, float, float]] = []
    for index, x, y, _reliability in points:
        normalized_x = (x - center_x) / scale
        normalized_y = (y - center_y) / scale
        if not math.isfinite(normalized_x) or not math.isfinite(normalized_y):
            return ()
        normalized.append((index, normalized_x, normalized_y))
    return tuple(sorted(normalized))


def _normalised_box(points: Sequence[tuple[int, float, float, float]]) -> NormalizedBox | None:
    if not points:
        return None
    left = min(point[1] for point in points)
    top = min(point[2] for point in points)
    right = max(point[1] for point in points)
    bottom = max(point[2] for point in points)
    width = right - left
    height = bottom - top
    area = width * height
    center_x = (left + right) / 2.0
    center_y = (top + bottom) / 2.0
    if not all(math.isfinite(value) for value in (width, height, area, center_x, center_y)):
        return None
    support_indices = tuple(sorted(point[0] for point in points))
    return NormalizedBox(
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        center_x=center_x,
        center_y=center_y,
        area=area,
        contributing_landmark_indices=support_indices,
    )


def _finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return converted if math.isfinite(converted) else None


def _raw_nonfinite(value: object) -> bool:
    if value is None:
        return False
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return True


def _support_diagnostic(landmark: object) -> LandmarkSupportDiagnostic:
    x = _finite_or_none(getattr(landmark, "x", None))
    y = _finite_or_none(getattr(landmark, "y", None))
    visibility = _finite_or_none(getattr(landmark, "visibility", None))
    presence = _finite_or_none(getattr(landmark, "presence", None))
    raw_x = getattr(landmark, "x", None)
    raw_y = getattr(landmark, "y", None)
    raw_visibility = getattr(landmark, "visibility", None)
    raw_presence = getattr(landmark, "presence", None)
    reason_codes: list[str] = []
    if not bool(getattr(landmark, "valid", False)):
        reason_codes.append("invalid_landmark")
    if any(value is None for value in (raw_x, raw_y, raw_visibility, raw_presence)):
        reason_codes.append("missing_channel")
    if _raw_nonfinite(raw_x) or _raw_nonfinite(raw_y):
        reason_codes.append("nonfinite_coordinate")
    if _raw_nonfinite(raw_visibility) or _raw_nonfinite(raw_presence):
        reason_codes.append("nonfinite_channel")
    accepted = not reason_codes
    if accepted:
        reason_codes.append("accepted")
    return LandmarkSupportDiagnostic(
        index=_integer(getattr(landmark, "index"), "landmark index", nonnegative=True),
        x=x,
        y=y,
        visibility=visibility,
        presence=presence,
        valid=bool(getattr(landmark, "valid", False)),
        accepted=accepted,
        reason_codes=tuple(reason_codes),
    )


def _confidence_summary(values: Sequence[object]) -> ConfidenceSummary:
    finite_values: list[float] = []
    missing_count = 0
    nonfinite_count = 0
    for value in values:
        if value is None:
            missing_count += 1
            continue
        converted = _finite_or_none(value)
        if converted is None:
            nonfinite_count += 1
        else:
            finite_values.append(converted)
    if not finite_values:
        return ConfidenceSummary(
            finite_count=0,
            missing_count=missing_count,
            nonfinite_count=nonfinite_count,
            finite_sum=None,
            finite_mean=None,
            finite_min=None,
            finite_max=None,
        )
    finite_sum = math.fsum(finite_values)
    return ConfidenceSummary(
        finite_count=len(finite_values),
        missing_count=missing_count,
        nonfinite_count=nonfinite_count,
        finite_sum=finite_sum,
        finite_mean=finite_sum / len(finite_values),
        finite_min=min(finite_values),
        finite_max=max(finite_values),
    )


def _support_diagnostic_payload(item: LandmarkSupportDiagnostic) -> dict[str, object]:
    return {
        "accepted": item.accepted,
        "index": item.index,
        "presence": item.presence,
        "reason_codes": list(item.reason_codes),
        "valid": item.valid,
        "visibility": item.visibility,
        "x": item.x,
        "y": item.y,
    }


def _confidence_summary_payload(summary: ConfidenceSummary | None) -> dict[str, object] | None:
    if summary is None:
        return None
    return {
        "finite_count": summary.finite_count,
        "finite_max": summary.finite_max,
        "finite_mean": summary.finite_mean,
        "finite_min": summary.finite_min,
        "finite_sum": summary.finite_sum,
        "missing_count": summary.missing_count,
        "nonfinite_count": summary.nonfinite_count,
    }


def _canonical_payload(
    *,
    normalized_box: NormalizedBox | None,
    reliable_landmark_indices: tuple[int, ...],
    aggregate_reliability: float,
    shape_descriptor_version: str,
    normalized_shape: tuple[tuple[int, float, float], ...],
    landmark_support_diagnostics: tuple[LandmarkSupportDiagnostic, ...] = (),
    visibility_summary: ConfidenceSummary | None = None,
    presence_summary: ConfidenceSummary | None = None,
) -> dict[str, object]:
    box_payload: dict[str, object] | None
    if normalized_box is None:
        box_payload = None
    else:
        box_payload = {
            "area": normalized_box.area,
            "bottom": normalized_box.bottom,
            "center_x": normalized_box.center_x,
            "center_y": normalized_box.center_y,
            "contributing_landmark_indices": list(normalized_box.contributing_landmark_indices),
            "left": normalized_box.left,
            "right": normalized_box.right,
            "top": normalized_box.top,
        }
    return {
        "aggregate_reliability": aggregate_reliability,
        "landmark_support_diagnostics": [
            _support_diagnostic_payload(item) for item in landmark_support_diagnostics
        ],
        "normalized_box": box_payload,
        "normalized_shape": [
            {"index": index, "x": x, "y": y}
            for index, x, y in normalized_shape
        ],
        "presence_summary": _confidence_summary_payload(presence_summary),
        "reliable_landmark_indices": list(reliable_landmark_indices),
        "shape_descriptor_version": shape_descriptor_version,
        "visibility_summary": _confidence_summary_payload(visibility_summary),
    }


def build_candidate_diagnostic(person: PersonPose, raw_detection_index: int) -> CandidateDiagnostic:
    """Build a canonical, index-independent diagnostic projection.

    Only finite, valid landmarks with finite visibility and presence values
    contribute to support.  The source ``PersonPose`` and its landmark tuple
    are never modified.
    """

    if not isinstance(person, PersonPose):
        raise TypeError("person must be a PersonPose")
    raw_index = _integer(raw_detection_index, "raw_detection_index", nonnegative=True)
    points = _support_points(person)
    reliable_indices = tuple(point[0] for point in points)
    aggregate_reliability = sum(point[3] for point in points)
    normalized_box = _normalised_box(points)
    normalized_shape = _normalised_shape(points)
    support_diagnostics = tuple(_support_diagnostic(landmark) for landmark in person.landmarks)
    visibility_summary = _confidence_summary(tuple(landmark.visibility for landmark in person.landmarks))
    presence_summary = _confidence_summary(tuple(landmark.presence for landmark in person.landmarks))
    payload = _canonical_payload(
        normalized_box=normalized_box,
        reliable_landmark_indices=reliable_indices,
        aggregate_reliability=aggregate_reliability,
        shape_descriptor_version=SHAPE_DESCRIPTOR_VERSION,
        normalized_shape=normalized_shape,
        landmark_support_diagnostics=support_diagnostics,
        visibility_summary=visibility_summary,
        presence_summary=presence_summary,
    )
    canonical_json = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return CandidateDiagnostic(
        raw_detection_index=raw_index,
        canonical_json=canonical_json,
        canonical_digest=_canonical_digest(payload),
        normalized_box=normalized_box,
        reliable_landmark_indices=reliable_indices,
        aggregate_reliability=aggregate_reliability,
        shape_descriptor_version=SHAPE_DESCRIPTOR_VERSION,
        normalized_shape=normalized_shape,
        landmark_support_diagnostics=support_diagnostics,
        visibility_summary=visibility_summary,
        presence_summary=presence_summary,
    )


def _candidate_sort_key(candidate: CandidateDiagnostic) -> tuple[str, str, int]:
    """Return the stable content ordering used for pair orientation and groups."""

    return (candidate.canonical_digest, candidate.canonical_json, candidate.raw_detection_index)


def _unique_strings(*groups: Sequence[str]) -> tuple[str, ...]:
    values: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for value in group:
            if value not in seen:
                seen.add(value)
                values.append(value)
    return tuple(values)


def _unavailable_box_metrics(*reason_codes: str) -> BoxPairMetrics:
    return BoxPairMetrics(
        availability="unavailable",
        intersection_area=None,
        union_area=None,
        intersection_over_union=None,
        left_contained_by_right=None,
        right_contained_by_left=None,
        center_separation=None,
        reason_codes=tuple(reason_codes),
    )


def _compare_boxes(left: CandidateDiagnostic, right: CandidateDiagnostic) -> BoxPairMetrics:
    left_box = left.normalized_box
    right_box = right.normalized_box
    if left_box is None and right_box is None:
        return _unavailable_box_metrics("box_missing_left", "box_missing_right")
    if left_box is None:
        return _unavailable_box_metrics("box_missing_left")
    if right_box is None:
        return _unavailable_box_metrics("box_missing_right")

    intersection_left = max(left_box.left, right_box.left)
    intersection_top = max(left_box.top, right_box.top)
    intersection_right = min(left_box.right, right_box.right)
    intersection_bottom = min(left_box.bottom, right_box.bottom)
    intersection_width = max(0.0, intersection_right - intersection_left)
    intersection_height = max(0.0, intersection_bottom - intersection_top)
    intersection_area = intersection_width * intersection_height
    union_area = left_box.area + right_box.area - intersection_area
    # The subtraction can only introduce a tiny negative round-off at a
    # degenerate boundary.  Keep the serialized metric finite and semantic.
    union_area = max(0.0, union_area)
    intersection_over_union = (
        intersection_area / union_area if union_area > 0 else None
    )
    left_contained_by_right = (
        intersection_area / left_box.area if left_box.area > 0 else None
    )
    right_contained_by_left = (
        intersection_area / right_box.area if right_box.area > 0 else None
    )
    reason_codes = ["box_measured"]
    if intersection_area == 0:
        reason_codes.append("box_disjoint")
    if union_area == 0:
        reason_codes.append("box_zero_union")
    if left_box.area == 0:
        reason_codes.append("box_left_zero_area")
    if right_box.area == 0:
        reason_codes.append("box_right_zero_area")
    return BoxPairMetrics(
        availability="available",
        intersection_area=intersection_area,
        union_area=union_area,
        intersection_over_union=intersection_over_union,
        left_contained_by_right=left_contained_by_right,
        right_contained_by_left=right_contained_by_left,
        center_separation=math.hypot(
            left_box.center_x - right_box.center_x,
            left_box.center_y - right_box.center_y,
        ),
        reason_codes=tuple(reason_codes),
    )


def _compare_shapes(left: CandidateDiagnostic, right: CandidateDiagnostic) -> ShapePairMetrics:
    left_shape = {index: (x, y) for index, x, y in left.normalized_shape}
    right_shape = {index: (x, y) for index, x, y in right.normalized_shape}
    common_indices = tuple(sorted(set(left_shape).intersection(right_shape)))
    descriptor_version = (
        left.shape_descriptor_version
        if left.shape_descriptor_version == right.shape_descriptor_version
        else "mixed"
    )
    if not common_indices:
        reason_codes = ["shape_missing_common_support"]
        if not left_shape:
            reason_codes.append("shape_missing_left")
        if not right_shape:
            reason_codes.append("shape_missing_right")
        return ShapePairMetrics(
            availability="unavailable",
            descriptor_version=descriptor_version,
            common_landmark_indices=(),
            common_landmark_count=0,
            normalized_residual=None,
            reason_codes=tuple(reason_codes),
        )
    if descriptor_version == "mixed":
        return ShapePairMetrics(
            availability="unavailable",
            descriptor_version=descriptor_version,
            common_landmark_indices=common_indices,
            common_landmark_count=len(common_indices),
            normalized_residual=None,
            reason_codes=("shape_descriptor_mismatch",),
        )
    residual = sum(
        math.hypot(
            left_shape[index][0] - right_shape[index][0],
            left_shape[index][1] - right_shape[index][1],
        )
        for index in common_indices
    ) / len(common_indices)
    if not math.isfinite(residual):
        return ShapePairMetrics(
            availability="unavailable",
            descriptor_version=descriptor_version,
            common_landmark_indices=common_indices,
            common_landmark_count=len(common_indices),
            normalized_residual=None,
            reason_codes=("shape_nonfinite_residual",),
        )
    return ShapePairMetrics(
        availability="available",
        descriptor_version=descriptor_version,
        common_landmark_indices=common_indices,
        common_landmark_count=len(common_indices),
        normalized_residual=residual,
        reason_codes=("shape_measured",),
    )


def _support_reason_references(
    candidate: CandidateDiagnostic,
    indices: Sequence[int],
    other: CandidateDiagnostic | None = None,
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    reasons_by_index = {
        item.index: item.reason_codes for item in candidate.landmark_support_diagnostics
    }
    other_reasons_by_index = (
        {
            item.index: item.reason_codes for item in other.landmark_support_diagnostics
        }
        if other is not None
        else {}
    )
    references: list[tuple[int, tuple[str, ...]]] = []
    for index in indices:
        reason_codes = list(reasons_by_index.get(index, ("accepted",)))
        for reason in other_reasons_by_index.get(index, ("accepted",)):
            if reason not in reason_codes:
                reason_codes.append(reason)
        references.append((index, tuple(reason_codes)))
    return tuple(references)


def _compare_support(left: CandidateDiagnostic, right: CandidateDiagnostic) -> SupportPairMetrics:
    left_indices = set(left.reliable_landmark_indices)
    right_indices = set(right.reliable_landmark_indices)
    common_indices = tuple(sorted(left_indices.intersection(right_indices)))
    left_only_indices = tuple(sorted(left_indices.difference(right_indices)))
    right_only_indices = tuple(sorted(right_indices.difference(left_indices)))
    reason_codes: list[str] = []
    if not left_indices:
        reason_codes.append("support_missing_left")
    if not right_indices:
        reason_codes.append("support_missing_right")
    if common_indices:
        reason_codes.append("support_common_measured")
    else:
        reason_codes.append("support_no_common_indices")
    availability: MetricAvailability = (
        "available" if left_indices and right_indices else "unavailable"
    )
    if availability == "available":
        reason_codes.insert(0, "support_measured")
    return SupportPairMetrics(
        availability=availability,
        common_landmark_indices=common_indices,
        common_landmark_count=len(common_indices),
        left_only_landmark_indices=left_only_indices,
        right_only_landmark_indices=right_only_indices,
        reason_codes=tuple(reason_codes),
        common_landmark_reason_codes=_support_reason_references(left, common_indices, right),
        left_only_landmark_reason_codes=_support_reason_references(left, left_only_indices),
        right_only_landmark_reason_codes=_support_reason_references(right, right_only_indices),
    )


def compare_candidate_diagnostics(
    left: CandidateDiagnostic,
    right: CandidateDiagnostic,
) -> PairwiseCandidateMetrics:
    """Compute policy-free geometry, shape, and support measurements.

    The metric fields retain the supplied left/right orientation.  Callers that
    need input-order invariance (the group engine) canonically sort candidates
    before invoking this function.  No policy, verdict, threshold, or policy
    reason code is introduced at this stage.
    """

    if not isinstance(left, CandidateDiagnostic) or not isinstance(right, CandidateDiagnostic):
        raise TypeError("compare_candidate_diagnostics requires CandidateDiagnostic values")
    box = _compare_boxes(left, right)
    shape = _compare_shapes(left, right)
    support = _compare_support(left, right)
    availability_codes = (
        f"box_{box.availability}",
        f"shape_{shape.availability}",
        f"support_{support.availability}",
    )
    reason_codes = _unique_strings(box.reason_codes, shape.reason_codes, support.reason_codes)
    return PairwiseCandidateMetrics(
        left_digest=left.canonical_digest,
        right_digest=right.canonical_digest,
        box=box,
        shape=shape,
        support=support,
        availability_codes=availability_codes,
        reason_codes=reason_codes,
    )


@dataclass(frozen=True, slots=True)
class _AuditOnlyPolicy:
    policy_id: str = "audit_only_content_identity_v1"

    def classify(
        self,
        left: CandidateDiagnostic,
        right: CandidateDiagnostic,
        metrics: PairwiseCandidateMetrics,
    ) -> DuplicateVerdict:
        del metrics
        if left.canonical_json == right.canonical_json:
            return "duplicate"
        return "distinct_or_uncertain"


AUDIT_ONLY_POLICY: Final[DuplicateEvidencePolicy] = _AuditOnlyPolicy()


def evaluate_candidate_pair(
    left: CandidateDiagnostic,
    right: CandidateDiagnostic,
    *,
    evidence_policy: DuplicateEvidencePolicy,
) -> PairwiseCandidateEvidence:
    """Evaluate one policy after computing the immutable raw pair metrics."""

    if not isinstance(left, CandidateDiagnostic) or not isinstance(right, CandidateDiagnostic):
        raise TypeError("evaluate_candidate_pair requires CandidateDiagnostic values")
    metrics = compare_candidate_diagnostics(left, right)
    verdict = evidence_policy.classify(left, right, metrics)
    return PairwiseCandidateEvidence(
        policy_id=evidence_policy.policy_id,
        metrics=metrics,
        duplicate_verdict=verdict,
        policy_reason_codes=(
            "policy_returned_duplicate"
            if verdict == "duplicate"
            else "policy_returned_distinct_or_uncertain",
        ),
    )


def _group_id(member_digests: Sequence[str]) -> str:
    payload = {"member_digests": list(member_digests)}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return f"group-{hashlib.sha256(encoded).hexdigest()}"


def _representative_digest(
    members: Sequence[CandidateDiagnostic],
    pairwise_by_position: Mapping[frozenset[int], PairwiseCandidateEvidence],
    positions: Sequence[int],
) -> str:
    residuals: dict[int, float] = {}
    for position in positions:
        values: list[float] = []
        for other in positions:
            if position == other:
                continue
            evidence = pairwise_by_position[frozenset((position, other))]
            residual = evidence.metrics.shape.normalized_residual
            values.append(residual if residual is not None else math.inf)
        residuals[position] = sum(values) if values else 0.0
    ranked = sorted(
        positions,
        key=lambda position: (
            -len(members[position].reliable_landmark_indices),
            -members[position].aggregate_reliability,
            residuals[position],
            members[position].canonical_digest,
            members[position].canonical_json,
        ),
    )
    return members[ranked[0]].canonical_digest


def group_pose_hypotheses(
    people: tuple[PersonPose, ...],
    *,
    evidence_policy: DuplicateEvidencePolicy = AUDIT_ONLY_POLICY,
) -> GroupingResult:
    """Build complete-link candidate groups from synthetic/in-memory poses."""

    if not isinstance(people, tuple):
        raise TypeError("people must be a tuple of PersonPose values")
    if any(not isinstance(person, PersonPose) for person in people):
        raise TypeError("people must contain PersonPose values")
    raw_indices = tuple(person.detection_index for person in people)
    if len(set(raw_indices)) != len(raw_indices):
        raise ValueError("people must have unique detection indices")
    candidates = tuple(
        sorted(
            (
                build_candidate_diagnostic(person, raw_detection_index=person.detection_index)
                for person in people
            ),
            key=_candidate_sort_key,
        )
    )
    pairwise_by_position: dict[frozenset[int], PairwiseCandidateEvidence] = {}
    pairwise_evidence: list[PairwiseCandidateEvidence] = []
    duplicate_adjacency: dict[int, set[int]] = defaultdict(set)
    for left_position, right_position in combinations(range(len(candidates)), 2):
        evidence = evaluate_candidate_pair(
            candidates[left_position],
            candidates[right_position],
            evidence_policy=evidence_policy,
        )
        pair_key = frozenset((left_position, right_position))
        pairwise_by_position[pair_key] = evidence
        pairwise_evidence.append(evidence)
        if evidence.duplicate_verdict == "duplicate":
            duplicate_adjacency[left_position].add(right_position)
            duplicate_adjacency[right_position].add(left_position)

    components: list[tuple[int, ...]] = []
    visited: set[int] = set()
    for start in range(len(candidates)):
        if start in visited:
            continue
        pending = [start]
        component: list[int] = []
        while pending:
            position = pending.pop()
            if position in visited:
                continue
            visited.add(position)
            component.append(position)
            pending.extend(duplicate_adjacency[position] - visited)
        components.append(tuple(sorted(component)))

    groups: list[CandidateGroup] = []
    partition_uncertain = False
    for component in components:
        is_clique = all(
            frozenset((left_position, right_position)) in pairwise_by_position
            and pairwise_by_position[frozenset((left_position, right_position))].duplicate_verdict
            == "duplicate"
            for left_position, right_position in combinations(component, 2)
        )
        if len(component) > 1 and not is_clique:
            partition_uncertain = True
            positions_to_group = tuple((position,) for position in component)
        else:
            positions_to_group = (component,)
        for positions in positions_to_group:
            member_digests = tuple(
                sorted(
                    (
                        candidates[position].canonical_digest
                        for position in positions
                    )
                )
            )
            member_indices = tuple(
                sorted(candidates[position].raw_detection_index for position in positions)
            )
            groups.append(
                CandidateGroup(
                    group_id=_group_id(member_digests),
                    member_raw_detection_indices=member_indices,
                    member_digests=member_digests,
                    representative_digest=_representative_digest(
                        candidates,
                        pairwise_by_position,
                        positions,
                    ),
                )
            )
    groups.sort(key=lambda group: group.group_id)
    reason_codes = ("grouping_partition_uncertain",) if partition_uncertain else ()
    return GroupingResult(
        policy_id=evidence_policy.policy_id,
        candidates=candidates,
        pairwise_evidence=tuple(pairwise_evidence),
        groups=tuple(groups),
        reason_codes=reason_codes,
    )


__all__ = [
    "MetricAvailability",
    "DuplicateVerdict",
    "SHAPE_DESCRIPTOR_VERSION",
    "SUPPORT_REASON_CODES",
    "ConfidenceSummary",
    "LandmarkConfidenceSummary",
    "LandmarkSupportDiagnostic",
    "SupportLandmarkDiagnostic",
    "NormalizedBox",
    "CandidateDiagnostic",
    "BoxPairMetrics",
    "ShapePairMetrics",
    "SupportPairMetrics",
    "PairwiseCandidateMetrics",
    "PairwiseCandidateEvidence",
    "CandidateGroup",
    "GroupingResult",
    "DuplicateEvidencePolicy",
    "AUDIT_ONLY_POLICY",
    "build_candidate_diagnostic",
    "compare_candidate_diagnostics",
    "evaluate_candidate_pair",
    "group_pose_hypotheses",
]
