"""Bounded pose-feasibility measurement and compact report publication.

This stage deliberately stops at a measurement gate.  It does not clean pose
landmarks, infer performer quality, or publish a full landmark table.  A small
deterministic RGB sample is run through the supplied estimator, passed through
``PrimaryPersonTracker``, and projected into a collision-safe JSON/Markdown
pair.  An explicit human ``--decision`` is a separate file and is never
invented by the measurement transaction.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import statistics
import tempfile
import time
from typing import Literal

from ..fingerprint import FileFingerprint, fingerprint_file, verify_unchanged
from ..frame_stream import FrameObservation, iter_ros_frames
from ..recording_catalog import CatalogEntry, CatalogResult
from ..recording_config import RecordingRegistry
from ..run_paths import allocate_run_dir
from .mediapipe_adapter import PoseEstimator
from .schema import LANDMARK_COUNT, PoseFrame
from .grouping import (
    AUDIT_ONLY_POLICY,
    BoxPairMetrics,
    CandidateDiagnostic,
    CandidateGroup,
    ConfidenceSummary,
    GroupingResult,
    LandmarkSupportDiagnostic,
    NormalizedBox,
    PairwiseCandidateEvidence,
    PairwiseCandidateMetrics,
    ShapePairMetrics,
    SupportPairMetrics,
    _group_id,
    compare_candidate_diagnostics,
    group_pose_hypotheses,
)
from .tracking import (
    GroupScore,
    PrimaryPersonTracker,
    TemporalEvidence,
    TrackDecision,
    TrackingLineage,
)


DecisionKind = Literal["proceed", "adjust_tracking", "change_baseline"]
OverlayStatus = Literal["written", "failed", "suppressed", "not_requested"]
InferenceStatus = Literal["succeeded", "failed"]
POSE_FEASIBILITY_POLICY_ID = AUDIT_ONLY_POLICY.policy_id
POSE_FEASIBILITY_SCHEMA_VERSION = 2
MAX_RGB_FRAMES_PER_RECORDING = 25
_GENERATION_OWNER_MARKER = ".pose-generation-owner"
_IMAGE_TYPES = {"sensor_msgs/Image", "sensor_msgs/msg/Image", "sensor_msgs/CompressedImage", "sensor_msgs/msg/CompressedImage"}


class PoseEvidenceError(RuntimeError, ValueError):
    """Stable error for invalid or unpublished pose-evidence generations."""


@dataclass(frozen=True, slots=True)
class EstimatorLifecycle:
    """Machine-readable lifecycle evidence for one estimator instance."""

    recording_id: str
    estimator_instance_id: str
    creation_status: str
    close_attempted: bool
    close_succeeded: bool
    close_error_code: str | None
    publication_waited_for_close: bool

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id.strip():
            raise ValueError("estimator lifecycle recording_id must be non-empty")
        if not isinstance(self.estimator_instance_id, str) or not self.estimator_instance_id.strip():
            raise ValueError("estimator lifecycle instance ID must be non-empty")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.estimator_instance_id):
            raise ValueError("estimator lifecycle instance ID must be portable")
        if not isinstance(self.creation_status, str) or not self.creation_status.strip():
            raise ValueError("estimator lifecycle creation status must be non-empty")
        for name in ("close_attempted", "close_succeeded", "publication_waited_for_close"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"estimator lifecycle {name} must be a bool")
        if self.close_succeeded and not self.close_attempted:
            raise ValueError("estimator lifecycle close success requires an attempted close")
        if self.close_succeeded and self.close_error_code is not None:
            raise ValueError("successful estimator close cannot carry an error code")
        if self.close_error_code is not None and (
            not isinstance(self.close_error_code, str) or not self.close_error_code.strip()
        ):
            raise ValueError("estimator lifecycle close error code must be non-empty or None")
        if self.publication_waited_for_close and not self.close_succeeded:
            raise ValueError("publication cannot wait for an unsuccessful estimator close")


@dataclass(frozen=True, slots=True)
class OverlayDisposition:
    """Total, portable evidence for one requested or skipped overlay."""

    status: OverlayStatus
    path: str | None
    sha256: str | None
    reason: str | None
    error_code: str | None
    exception_type: str | None
    sanitized_message: str | None
    # The metadata is intentionally outside the schema contract.  It keeps the
    # schema-v1 helper's candidate rows available to callers while the v2
    # report serializes only the portable disposition fields.
    metadata: Mapping[str, object] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.status not in {"written", "failed", "suppressed", "not_requested"}:
            raise ValueError("unsupported overlay disposition status")
        if self.path is not None:
            if not isinstance(self.path, str) or not self.path:
                raise ValueError("overlay path must be a non-empty portable relative POSIX path")
            portable = PurePosixPath(self.path)
            if (
                portable.is_absolute()
                or re.match(r"^[A-Za-z]:", self.path) is not None
                or "\\" in self.path
                or ".." in portable.parts
            ):
                raise ValueError("overlay path must be portable relative and non-traversing")
        if self.sha256 is not None:
            if not isinstance(self.sha256, str) or re.fullmatch(r"[0-9a-fA-F]{64}", self.sha256) is None:
                raise ValueError("overlay sha256 must be a 64-character hexadecimal digest")
        text_fields = (self.reason, self.error_code, self.exception_type, self.sanitized_message)
        if any(value is not None and (not isinstance(value, str) or not value.strip()) for value in text_fields):
            raise ValueError("overlay disposition text fields must be non-empty strings or None")
        if self.status == "written":
            if self.path is None or self.sha256 is None:
                raise ValueError("written overlay requires a portable path and SHA-256 digest")
            if any(value is not None for value in (self.reason, self.error_code, self.exception_type, self.sanitized_message)):
                raise ValueError("written overlay cannot carry failure or suppression fields")
        elif self.status == "failed":
            if self.path is not None or self.sha256 is not None:
                raise ValueError("failed overlay cannot carry an artifact path or hash")
            if not all(isinstance(value, str) and value.strip() for value in (
                self.error_code,
                self.exception_type,
                self.sanitized_message,
            )):
                raise ValueError("failed overlay requires stable error code, exception type, and sanitized message")
            if self.reason is not None:
                raise ValueError("failed overlay cannot carry a suppression reason")
        elif self.status == "suppressed":
            if not isinstance(self.reason, str) or not self.reason.strip():
                raise ValueError("suppressed overlay requires an explicit policy reason")
            if any(value is not None for value in (
                self.path,
                self.sha256,
                self.error_code,
                self.exception_type,
                self.sanitized_message,
            )):
                raise ValueError("suppressed overlay cannot carry artifact or failure fields")
        else:
            if any(value is not None for value in (
                self.path,
                self.sha256,
                self.error_code,
                self.exception_type,
                self.sanitized_message,
            )):
                raise ValueError("not-requested overlay cannot carry artifact or failure fields")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("overlay metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __getitem__(self, key: str) -> object:
        """Expose legacy mapping keys without changing the v2 contract."""

        if key in {
            "status",
            "path",
            "sha256",
            "reason",
            "error_code",
            "exception_type",
            "sanitized_message",
        }:
            return getattr(self, key)
        return self.metadata[key]

    def get(self, key: str, default: object = None) -> object:
        try:
            return self[key]
        except KeyError:
            return default


@dataclass(frozen=True, slots=True)
class SamplePoseOutcome:
    """Complete evidence for one sampled RGB frame."""

    lineage: TrackingLineage
    inference_status: InferenceStatus
    inference_diagnostic_codes: tuple[str, ...]
    tracking_attempted: bool
    tracking_decision: TrackDecision | None
    raw_hypothesis_count: int
    candidate_group_count: int
    grouping: GroupingResult | None
    overlay: OverlayDisposition

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, TrackingLineage):
            raise TypeError("lineage must be a TrackingLineage")
        if self.inference_status not in {"succeeded", "failed"}:
            raise ValueError("unsupported inference status")
        if not isinstance(self.inference_diagnostic_codes, tuple) or any(
            not isinstance(code, str) or not code for code in self.inference_diagnostic_codes
        ):
            raise TypeError("inference_diagnostic_codes must be a tuple of non-empty strings")
        if not isinstance(self.tracking_attempted, bool):
            raise TypeError("tracking_attempted must be a bool")
        if self.tracking_decision is not None and not isinstance(self.tracking_decision, TrackDecision):
            raise TypeError("tracking_decision must be a TrackDecision or None")
        has_decision = self.tracking_decision is not None
        if self.tracking_attempted != has_decision:
            raise ValueError("tracking_attempted must match whether a TrackDecision is present")
        for field_name in ("raw_hypothesis_count", "candidate_group_count"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        if self.grouping is not None and not isinstance(self.grouping, GroupingResult):
            raise TypeError("grouping must be a GroupingResult or None")
        if self.grouping is None:
            if self.tracking_attempted or self.raw_hypothesis_count or self.candidate_group_count:
                raise ValueError("tracking attempts require a GroupingResult and matching counts")
        else:
            if self.grouping.policy_id != POSE_FEASIBILITY_POLICY_ID:
                raise ValueError("production samples must use the audit-only grouping policy")
            if self.candidate_group_count != len(self.grouping.groups):
                raise ValueError("candidate_group_count must match grouping groups")
            if self.raw_hypothesis_count != len(self.grouping.candidates):
                raise ValueError("raw_hypothesis_count must match grouping candidates")
        if self.tracking_decision is not None:
            if self.grouping is None or self.tracking_decision.grouping is not self.grouping:
                raise ValueError("TrackDecision grouping must match the sample GroupingResult")
            if self.tracking_decision.status == "selected":
                if self.tracking_decision.track_id is None or self.tracking_decision.person is None:
                    raise ValueError("selected tracking evidence requires a track ID and person")
            elif self.tracking_decision.status == "missing":
                if self.tracking_decision.track_id is not None or self.tracking_decision.person is not None:
                    raise ValueError("missing tracking evidence cannot carry a selected person")
        if not isinstance(self.overlay, OverlayDisposition):
            raise TypeError("overlay must be an OverlayDisposition")
        if self.inference_status == "failed":
            if self.tracking_attempted or self.tracking_decision is not None or self.grouping is not None:
                raise ValueError("inference failure cannot carry tracking or grouping evidence")
            if self.overlay.status != "not_requested":
                raise ValueError("inference failure cannot carry a requested overlay")
        elif not self.tracking_attempted:
            raise ValueError("successful inference must produce a tracking decision")
        if self.tracking_decision is not None and self.tracking_decision.status == "ambiguous":
            if self.overlay.status == "not_requested":
                raise ValueError("ambiguous samples require a requested overlay disposition")

    @property
    def scores(self) -> tuple[object, ...]:
        return () if self.tracking_decision is None else self.tracking_decision.scores

    @property
    def reasons(self) -> tuple[str, ...]:
        return () if self.tracking_decision is None else self.tracking_decision.reasons

    @property
    def temporal_evidence(self):
        return None if self.tracking_decision is None else self.tracking_decision.temporal_evidence

    @property
    def policy_id(self) -> str:
        return POSE_FEASIBILITY_POLICY_ID


@dataclass(frozen=True, slots=True)
class AmbiguityEvent:
    """Full, cap-independent evidence for one ambiguous tracking decision."""

    lineage: TrackingLineage
    decision: TrackDecision
    grouping: GroupingResult
    overlay: OverlayDisposition

    def __post_init__(self) -> None:
        if not isinstance(self.lineage, TrackingLineage):
            raise TypeError("lineage must be a TrackingLineage")
        if not isinstance(self.decision, TrackDecision) or self.decision.status != "ambiguous":
            raise ValueError("ambiguity events require an ambiguous TrackDecision")
        if not isinstance(self.grouping, GroupingResult):
            raise TypeError("grouping must be a GroupingResult")
        if self.grouping.policy_id != POSE_FEASIBILITY_POLICY_ID:
            raise ValueError("production ambiguity events must use the audit-only grouping policy")
        if not isinstance(self.overlay, OverlayDisposition):
            raise TypeError("overlay must be an OverlayDisposition")
        if self.decision.grouping != self.grouping:
            raise ValueError("ambiguity event decision grouping must match event grouping")
        if self.overlay.status == "not_requested":
            raise ValueError("ambiguity events require a requested overlay disposition")

    @property
    def reasons(self) -> tuple[str, ...]:
        return self.decision.reasons

    @property
    def tracking_decision(self) -> TrackDecision:
        return self.decision

    @property
    def temporal_evidence(self):
        return self.decision.temporal_evidence

    @property
    def groups(self):
        return self.grouping.groups

    @property
    def candidates(self):
        return self.grouping.candidates

    @property
    def pairwise_evidence(self):
        return self.grouping.pairwise_evidence

    @property
    def scores(self):
        return self.decision.scores

    @property
    def policy_id(self) -> str:
        return self.grouping.policy_id


@dataclass(frozen=True, slots=True)
class RecordingPoseFeasibility:
    """Compact measurements for one source recording."""

    recording_id: str
    sampled_frame_count: int
    inferred_frame_count: int
    detected_frame_count: int
    selected_frame_count: int
    coverage: float
    visibility_quantiles: Mapping[str, float | None]
    missing_landmark_rate: float | None
    landmark_denominator: int
    framing_failure_count: int
    framing_failure_rate: float | None
    framing_denominator: int
    ambiguity_count: int
    background_event_count: int
    inference_timing_ms: Mapping[str, float | None]
    source_fingerprint: Mapping[str, object]
    track_ids: tuple[int, ...]
    sample_lineage: tuple[Mapping[str, object], ...]
    diagnostics: tuple[str, ...] = ()
    overlays: tuple[Mapping[str, object], ...] = ()
    # Schema-v2 audit evidence.  Defaults retain construction compatibility
    # for callers that only consume the historical compact measurements.
    tracking_decision_count: int = 0
    ambiguity_denominator: int = 0
    ambiguity_rate: float | None = None
    raw_multi_hypothesis_frame_count: int = 0
    distinct_multi_group_frame_count: int = 0
    sample_outcomes: tuple[SamplePoseOutcome, ...] = ()
    ambiguity_events: tuple[AmbiguityEvent, ...] = ()

    def __post_init__(self) -> None:
        integer_fields = (
            "sampled_frame_count",
            "tracking_decision_count",
            "ambiguity_denominator",
            "ambiguity_count",
            "raw_multi_hypothesis_frame_count",
            "distinct_multi_group_frame_count",
        )
        if any(
            isinstance(getattr(self, name), bool)
            or not isinstance(getattr(self, name), int)
            or getattr(self, name) < 0
            for name in integer_fields
        ):
            raise ValueError("recording counts and denominators must be non-negative integers")
        if self.tracking_decision_count < 0 or self.ambiguity_denominator < 0:
            raise ValueError("tracking denominators must be non-negative")
        if self.ambiguity_denominator != self.tracking_decision_count:
            raise ValueError("ambiguity_denominator must equal tracking_decision_count")
        if self.ambiguity_rate is not None and not math.isfinite(float(self.ambiguity_rate)):
            raise ValueError("ambiguity_rate must be finite or None")
        if self.ambiguity_denominator == 0:
            if self.ambiguity_rate is not None:
                raise ValueError("ambiguity_rate must be None when denominator is zero")
        elif self.ambiguity_rate is None:
            raise ValueError("ambiguity_rate is required when denominator is non-zero")
        if not isinstance(self.sample_outcomes, tuple) or any(
            not isinstance(item, SamplePoseOutcome) for item in self.sample_outcomes
        ):
            raise TypeError("sample_outcomes must be a tuple of SamplePoseOutcome values")
        if not isinstance(self.ambiguity_events, tuple) or any(
            not isinstance(item, AmbiguityEvent) for item in self.ambiguity_events
        ):
            raise TypeError("ambiguity_events must be a tuple of AmbiguityEvent values")
        if len(self.sample_outcomes) != self.sampled_frame_count:
            raise ValueError("one SamplePoseOutcome is required per sampled frame")
        expected_decisions = sum(item.tracking_attempted for item in self.sample_outcomes)
        expected_ambiguities = sum(
            item.tracking_decision is not None
            and item.tracking_decision.status == "ambiguous"
            for item in self.sample_outcomes
        )
        if expected_decisions != self.tracking_decision_count:
            raise ValueError("tracking_decision_count does not match sample outcomes")
        if expected_ambiguities != self.ambiguity_count:
            raise ValueError("ambiguity_count does not match sample outcomes")
        if len(self.ambiguity_events) != self.ambiguity_count:
            raise ValueError("ambiguity event count must match ambiguity_count")
        if any(event.decision.status != "ambiguous" for event in self.ambiguity_events):
            raise ValueError("ambiguity_events must contain only ambiguous decisions")
        ambiguous_outcomes = tuple(
            item
            for item in self.sample_outcomes
            if item.tracking_decision is not None
            and item.tracking_decision.status == "ambiguous"
        )
        if len(ambiguous_outcomes) != len(self.ambiguity_events):
            raise ValueError("ambiguity events must map one-to-one to ambiguous sample outcomes")
        outcome_lineages = tuple(item.lineage for item in ambiguous_outcomes)
        event_lineages = tuple(item.lineage for item in self.ambiguity_events)
        if len(set(outcome_lineages)) != len(outcome_lineages) or len(set(event_lineages)) != len(event_lineages):
            raise ValueError("ambiguity event/sample lineage mapping must be unique")
        for event, outcome in zip(self.ambiguity_events, ambiguous_outcomes, strict=True):
            if (
                event.lineage != outcome.lineage
                or event.decision != outcome.tracking_decision
                or event.grouping != outcome.grouping
                or event.overlay != outcome.overlay
            ):
                raise ValueError("ambiguity event does not correspond to its ambiguous sample outcome")
        expected_raw_multi = sum(item.raw_hypothesis_count > 1 for item in self.sample_outcomes)
        expected_group_multi = sum(item.candidate_group_count > 1 for item in self.sample_outcomes)
        if expected_raw_multi != self.raw_multi_hypothesis_frame_count:
            raise ValueError("raw_multi_hypothesis_frame_count does not match sample outcomes")
        if expected_group_multi != self.distinct_multi_group_frame_count:
            raise ValueError("distinct_multi_group_frame_count does not match sample outcomes")
        if self.ambiguity_count > 0 and self.ambiguity_denominator == 0:
            raise ValueError("ambiguity cannot be reported with a zero denominator")
        if self.ambiguity_denominator:
            expected_rate = self.ambiguity_count / self.ambiguity_denominator
            if self.ambiguity_rate is None or not math.isclose(
                float(self.ambiguity_rate), expected_rate, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("ambiguity_rate does not match ambiguity count and denominator")

    @property
    def landmark_visibility_quantiles(self) -> Mapping[str, float | None]:
        return self.visibility_quantiles

    @property
    def visibility_distribution(self) -> Mapping[str, float | None]:
        return self.visibility_quantiles

    @property
    def invalid_landmark_rate(self) -> float | None:
        return self.missing_landmark_rate

    @property
    def full_body_framing_failure_rate(self) -> float | None:
        return self.framing_failure_rate

    @property
    def ambiguity_event_count(self) -> int:
        return len(self.ambiguity_events)

    @property
    def policy_id(self) -> str:
        return POSE_FEASIBILITY_POLICY_ID


@dataclass(frozen=True, slots=True)
class PoseFeasibilityResult:
    """Published pose-feasibility measurements and the evidence-based gate."""

    run_id: str
    catalog_generation_token: str
    recording_ids: tuple[str, ...]
    recordings: tuple[RecordingPoseFeasibility, ...]
    decision: DecisionKind | None
    decision_basis: tuple[str, ...]
    model_id: str
    model_version: str
    model_sha256: str
    source_fingerprints: tuple[Mapping[str, object], ...]
    diagnostics: tuple[str, ...] = ()
    measurement_status: str = "measured_only"
    valid_for_full_extraction: bool = False
    json_path: Path | None = None
    markdown_path: Path | None = None
    decision_path: Path | None = None
    generation_token: str = ""
    policy_id: str = POSE_FEASIBILITY_POLICY_ID
    estimator_lifecycle: tuple[EstimatorLifecycle, ...] = ()
    report_published_after_all_estimator_closes: bool = False

    def __post_init__(self) -> None:
        if self.policy_id != POSE_FEASIBILITY_POLICY_ID:
            raise ValueError("production pose feasibility reports use the audit-only grouping policy")
        if not isinstance(self.estimator_lifecycle, tuple) or any(
            not isinstance(item, EstimatorLifecycle) for item in self.estimator_lifecycle
        ):
            raise TypeError("estimator_lifecycle must be a tuple of EstimatorLifecycle values")
        if len({item.estimator_instance_id for item in self.estimator_lifecycle}) != len(self.estimator_lifecycle):
            raise ValueError("estimator lifecycle instance IDs must be unique")
        if not isinstance(self.report_published_after_all_estimator_closes, bool):
            raise TypeError("report_published_after_all_estimator_closes must be a bool")
        if self.report_published_after_all_estimator_closes and any(
            not item.close_succeeded for item in self.estimator_lifecycle
        ):
            raise ValueError("report publication requires every estimator close to succeed")
        payload = generation_projection(self)
        token = _generation_token_for_payload(payload)
        object.__setattr__(self, "generation_token", token)

    @property
    def measurements(self) -> tuple[RecordingPoseFeasibility, ...]:
        return self.recordings

    @property
    def by_recording(self) -> Mapping[str, RecordingPoseFeasibility]:
        return {item.recording_id: item for item in self.recordings}

    @property
    def model(self) -> Mapping[str, str]:
        return {
            "id": self.model_id,
            "version": self.model_version,
            "sha256": self.model_sha256,
        }

    @property
    def model_package_version(self) -> str:
        return self.model_version

    @property
    def model_checksum(self) -> str:
        return self.model_sha256

    @property
    def inference_timing(self) -> Mapping[str, float | None]:
        return self.inference_timing_ms

    @property
    def coverage(self) -> float:
        return _weighted_average((item.coverage, item.sampled_frame_count) for item in self.recordings)

    @property
    def visibility_quantiles(self) -> Mapping[str, float | None]:
        values: dict[str, list[tuple[float, int]]] = {key: [] for key in ("q10", "q50", "q90")}
        for item in self.recordings:
            for key, value in item.visibility_quantiles.items():
                if value is not None:
                    values.setdefault(key, []).append((float(value), item.sampled_frame_count))
        return {
            key: _weighted_average(items) if items else None
            for key, items in values.items()
        }

    @property
    def missing_landmark_rate(self) -> float | None:
        return _weighted_average(
            ((item.missing_landmark_rate, item.landmark_denominator) for item in self.recordings),
            empty_value=None,
        )

    @property
    def ambiguity_count(self) -> int:
        return sum(item.ambiguity_count for item in self.recordings)

    @property
    def tracking_decision_count(self) -> int:
        return sum(item.tracking_decision_count for item in self.recordings)

    @property
    def ambiguity_denominator(self) -> int:
        return sum(item.ambiguity_denominator for item in self.recordings)

    @property
    def ambiguity_rate(self) -> float | None:
        denominator = self.ambiguity_denominator
        return None if denominator == 0 else self.ambiguity_count / denominator

    @property
    def framing_failure_rate(self) -> float | None:
        return _weighted_average(
            ((item.framing_failure_rate, item.framing_denominator) for item in self.recordings),
            empty_value=None,
        )

    @property
    def inference_timing_ms(self) -> Mapping[str, float | None]:
        values: dict[str, list[tuple[float, int]]] = {key: [] for key in ("min", "median", "mean", "max")}
        for item in self.recordings:
            for key, value in item.inference_timing_ms.items():
                if value is not None:
                    values.setdefault(key, []).append((float(value), item.inferred_frame_count))
        return {key: _weighted_average(items) if items else None for key, items in values.items()}


FrameIterator = Callable[..., Iterable[FrameObservation]]
EstimatorFactory = Callable[[str], PoseEstimator]


def _weighted_average(
    values: Iterable[tuple[float | None, int]], *, empty_value: float | None = 0.0
) -> float | None:
    rows = [
        (float(value), int(weight))
        for value, weight in values
        if value is not None and int(weight) > 0
    ]
    if not rows:
        return empty_value
    denominator = sum(weight for _value, weight in rows)
    return sum(value * weight for value, weight in rows) / denominator


def _json_value(value: object) -> object:
    if isinstance(value, OverlayDisposition):
        return _overlay_dict(value)
    if isinstance(value, TrackingLineage):
        return _lineage_dict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return str(value)


def _lineage_dict(lineage: TrackingLineage) -> dict[str, object]:
    return {
        "recording_id": lineage.recording_id,
        "source_frame_index": lineage.source_frame_index,
        "bag_timestamp_ns": lineage.bag_timestamp_ns,
    }


def _temporal_dict(evidence: object) -> dict[str, object]:
    return {
        "applied": bool(getattr(evidence, "applied", False)),
        "previous": (
            _lineage_dict(evidence.previous)
            if isinstance(getattr(evidence, "previous", None), TrackingLineage)
            else None
        ),
        "frame_delta": getattr(evidence, "frame_delta", None),
        "timestamp_delta_ns": getattr(evidence, "timestamp_delta_ns", None),
        "reset_reason": getattr(evidence, "reset_reason", None),
    }


def _candidate_dict(candidate: CandidateDiagnostic) -> dict[str, object]:
    payload = json.loads(candidate.canonical_json)
    return {
        "raw_detection_index": candidate.raw_detection_index,
        "canonical_json": candidate.canonical_json,
        "canonical_digest": candidate.canonical_digest,
        "normalized_box": payload.get("normalized_box"),
        "reliable_landmark_indices": list(candidate.reliable_landmark_indices),
        "aggregate_reliability": candidate.aggregate_reliability,
        "shape_descriptor_version": candidate.shape_descriptor_version,
        "normalized_shape": list(candidate.normalized_shape),
        "landmark_support_diagnostics": payload.get("landmark_support_diagnostics", []),
        "visibility_summary": payload.get("visibility_summary"),
        "presence_summary": payload.get("presence_summary"),
    }


def _metrics_dict(metrics: PairwiseCandidateMetrics) -> dict[str, object]:
    def _record(value: object) -> dict[str, object]:
        return {
            key: _json_value(getattr(value, key))
            for key in value.__dataclass_fields__  # type: ignore[attr-defined]
        }

    return {
        "left_digest": metrics.left_digest,
        "right_digest": metrics.right_digest,
        "box": _record(metrics.box),
        "shape": _record(metrics.shape),
        "support": _record(metrics.support),
        "availability_codes": list(metrics.availability_codes),
        "reason_codes": list(metrics.reason_codes),
    }


def _pairwise_evidence_dict(evidence: PairwiseCandidateEvidence) -> dict[str, object]:
    return {
        "policy_id": evidence.policy_id,
        "metrics": _metrics_dict(evidence.metrics),
        "duplicate_verdict": evidence.duplicate_verdict,
        "policy_reason_codes": list(evidence.policy_reason_codes),
    }


def _group_dict(group: CandidateGroup) -> dict[str, object]:
    return {
        "group_id": group.group_id,
        "member_raw_detection_indices": list(group.member_raw_detection_indices),
        "member_digests": list(group.member_digests),
        "representative_digest": group.representative_digest,
    }


def _grouping_dict(grouping: GroupingResult | None) -> dict[str, object] | None:
    if grouping is None:
        return None
    return {
        "policy_id": grouping.policy_id,
        "candidates": [_candidate_dict(item) for item in grouping.candidates],
        "pairwise_evidence": [_pairwise_evidence_dict(item) for item in grouping.pairwise_evidence],
        "groups": [_group_dict(item) for item in grouping.groups],
        "reason_codes": list(grouping.reason_codes),
    }


def _score_dict(score: object) -> dict[str, object]:
    return {
        "group_id": getattr(score, "group_id"),
        "total": getattr(score, "total"),
        "area": getattr(score, "area"),
        "track_proximity": getattr(score, "track_proximity"),
        "image_center": getattr(score, "image_center"),
        "pose_continuity": getattr(score, "pose_continuity"),
    }


def _decision_dict(decision: TrackDecision | None) -> dict[str, object] | None:
    if decision is None:
        return None
    candidates: list[object] = []
    for candidate in decision.candidates:
        if isinstance(candidate, CandidateDiagnostic):
            candidates.append(_candidate_dict(candidate))
        else:
            candidates.append({
                "raw_detection_index": getattr(candidate, "detection_index", None),
                "body_box": _json_value(getattr(candidate, "body_box", None)),
            })
    return {
        "status": decision.status,
        "track_id": decision.track_id,
        "reasons": list(decision.reasons),
        "group_ids": list(decision.group_ids),
        "selected_group_id": decision.selected_group_id,
        "local_segment_id": decision.local_segment_id,
        "scores": [_score_dict(item) for item in decision.scores],
        "candidates": candidates,
        "representative_diagnostics": [_candidate_dict(item) for item in decision.representative_diagnostics],
        "temporal_evidence": _temporal_dict(decision.temporal_evidence),
        "grouping": _grouping_dict(decision.grouping),
    }


def _overlay_dict(overlay: OverlayDisposition) -> dict[str, object]:
    return {
        "status": overlay.status,
        "path": overlay.path,
        "sha256": overlay.sha256,
        "reason": overlay.reason,
        "error_code": overlay.error_code,
        "exception_type": overlay.exception_type,
        "sanitized_message": overlay.sanitized_message,
    }


def _lifecycle_dict(lifecycle: EstimatorLifecycle) -> dict[str, object]:
    return {
        "recording_id": lifecycle.recording_id,
        "estimator_instance_id": lifecycle.estimator_instance_id,
        "creation_status": lifecycle.creation_status,
        "close_attempted": lifecycle.close_attempted,
        "close_succeeded": lifecycle.close_succeeded,
        "close_error_code": lifecycle.close_error_code,
        "publication_waited_for_close": lifecycle.publication_waited_for_close,
    }


def _sample_outcome_dict(outcome: SamplePoseOutcome) -> dict[str, object]:
    return {
        "lineage": _lineage_dict(outcome.lineage),
        "inference_status": outcome.inference_status,
        "inference_diagnostic_codes": list(outcome.inference_diagnostic_codes),
        "tracking_attempted": outcome.tracking_attempted,
        "tracking_decision": _decision_dict(outcome.tracking_decision),
        "raw_hypothesis_count": outcome.raw_hypothesis_count,
        "candidate_group_count": outcome.candidate_group_count,
        "grouping": _grouping_dict(outcome.grouping),
        "policy_id": outcome.grouping.policy_id if outcome.grouping is not None else POSE_FEASIBILITY_POLICY_ID,
        "overlay": _overlay_dict(outcome.overlay),
    }


def _ambiguity_event_dict(event: AmbiguityEvent) -> dict[str, object]:
    decision = event.decision
    return {
        "lineage": _lineage_dict(event.lineage),
        "reasons": list(event.reasons),
        "temporal_evidence": _temporal_dict(event.temporal_evidence),
        "tracking_decision": _decision_dict(decision),
        "groups": [_group_dict(item) for item in event.groups],
        "candidates": [_candidate_dict(item) for item in event.candidates],
        "pairwise_evidence": [_pairwise_evidence_dict(item) for item in event.pairwise_evidence],
        "scores": [_score_dict(item) for item in event.scores],
        "overlay": _overlay_dict(event.overlay),
        "policy_id": event.grouping.policy_id,
    }


def _recording_dict(item: RecordingPoseFeasibility) -> dict[str, object]:
    return {
        "recording_id": item.recording_id,
        "policy_id": POSE_FEASIBILITY_POLICY_ID,
        "sampled_frame_count": item.sampled_frame_count,
        "inferred_frame_count": item.inferred_frame_count,
        "detected_frame_count": item.detected_frame_count,
        "selected_frame_count": item.selected_frame_count,
        "coverage": item.coverage,
        "visibility_quantiles": _json_value(item.visibility_quantiles),
        "missing_landmark_rate": item.missing_landmark_rate,
        "landmark_denominator": item.landmark_denominator,
        "framing_failure_count": item.framing_failure_count,
        "framing_failure_rate": item.framing_failure_rate,
        "framing_denominator": item.framing_denominator,
        "ambiguity_count": item.ambiguity_count,
        "tracking_decision_count": item.tracking_decision_count,
        "ambiguity_denominator": item.ambiguity_denominator,
        "ambiguity_rate": item.ambiguity_rate,
        "raw_multi_hypothesis_frame_count": item.raw_multi_hypothesis_frame_count,
        "distinct_multi_group_frame_count": item.distinct_multi_group_frame_count,
        # Historical schema-v1 named this raw excess count
        # ``background_event_count``.  Keep the evidence but make its meaning
        # explicit in schema v2 rather than claiming a background person.
        "legacy_raw_hypothesis_excess_count": item.background_event_count,
        "inference_timing_ms": _json_value(item.inference_timing_ms),
        "source_fingerprint": _json_value(item.source_fingerprint),
        "track_ids": list(item.track_ids),
        "sample_lineage": [_json_value(value) for value in item.sample_lineage],
        "diagnostics": list(item.diagnostics),
        "overlays": [_json_value(value) for value in item.overlays],
        "sample_outcomes": [_sample_outcome_dict(value) for value in item.sample_outcomes],
        "ambiguity_events": [_ambiguity_event_dict(value) for value in item.ambiguity_events],
    }


def _result_payload(result: PoseFeasibilityResult, *, include_token: bool = True) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": POSE_FEASIBILITY_SCHEMA_VERSION,
        "policy_id": result.policy_id,
        "run_id": result.run_id,
        "catalog_generation_token": result.catalog_generation_token,
        "recording_ids": list(result.recording_ids),
        "decision": result.decision,
        "decision_basis": list(result.decision_basis),
        "model": {
            "id": result.model_id,
            "version": result.model_version,
            "sha256": result.model_sha256,
        },
        "source_fingerprints": [_json_value(value) for value in result.source_fingerprints],
        "recordings": [_recording_dict(value) for value in result.recordings],
        "diagnostics": list(result.diagnostics),
        "measurement_status": result.measurement_status,
        "valid_for_full_extraction": result.valid_for_full_extraction,
        "estimator_lifecycle": [_lifecycle_dict(value) for value in result.estimator_lifecycle],
        "report_published_after_all_estimator_closes": result.report_published_after_all_estimator_closes,
    }
    if include_token:
        payload["generation_token"] = result.generation_token
    return payload


def generation_projection(result: PoseFeasibilityResult) -> Mapping[str, object]:
    """Return the sole schema-v2 projection used to derive a generation token."""

    if not isinstance(result, PoseFeasibilityResult):
        raise TypeError("generation_projection requires a PoseFeasibilityResult")
    return _result_payload(result, include_token=False)


def _generation_token_for_payload(payload: Mapping[str, object]) -> str:
    try:
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError("pose evidence contains non-finite or non-serializable values") from exc
    return hashlib.sha256(encoded).hexdigest()


def _validate_finite_values(value: object, *, path: str = "payload") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise PoseEvidenceError(f"non-finite diagnostic at {path}")
    if isinstance(value, Mapping):
        for key, nested in value.items():
            _validate_finite_values(nested, path=f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, nested in enumerate(value):
            _validate_finite_values(nested, path=f"{path}[{index}]")


def _validate_portable_artifact_path(value: object, *, field: str) -> None:
    if not isinstance(value, str) or not value:
        raise PoseEvidenceError(f"{field} must be a non-empty portable relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or re.match(r"^[A-Za-z]:", value) is not None or "\\" in value or ".." in path.parts:
        raise PoseEvidenceError(f"{field} must be portable, relative, and contained")


def _validate_overlay_payload(value: object, *, field: str) -> None:
    if not isinstance(value, Mapping):
        raise PoseEvidenceError(f"{field} overlay disposition is invalid")
    status = value.get("status")
    if status not in {"written", "failed", "suppressed", "not_requested"}:
        raise PoseEvidenceError(f"{field} overlay disposition status is invalid")
    path = value.get("path")
    digest = value.get("sha256")
    if path is not None:
        _validate_portable_artifact_path(path, field=f"{field}.path")
    if digest is not None and (
        not isinstance(digest, str) or re.fullmatch(r"[0-9a-fA-F]{64}", digest) is None
    ):
        raise PoseEvidenceError(f"{field}.sha256 is invalid")
    for name in ("reason", "error_code", "exception_type", "sanitized_message"):
        nested = value.get(name)
        if nested is not None and (not isinstance(nested, str) or not nested.strip()):
            raise PoseEvidenceError(f"{field}.{name} must be a non-empty string or null")
    if status == "written":
        if path is None or digest is None:
            raise PoseEvidenceError(f"{field} written disposition requires path and SHA-256")
        if any(value.get(name) is not None for name in ("reason", "error_code", "exception_type", "sanitized_message")):
            raise PoseEvidenceError(f"{field} written disposition carries failure fields")
    elif status == "failed":
        if path is not None or digest is not None:
            raise PoseEvidenceError(f"{field} failed disposition cannot carry an artifact")
        if any(not isinstance(value.get(name), str) or not value.get(name, "").strip() for name in (
            "error_code", "exception_type", "sanitized_message"
        )):
            raise PoseEvidenceError(f"{field} failed disposition is incomplete")
    elif status == "suppressed":
        if not isinstance(value.get("reason"), str) or not value.get("reason", "").strip():
            raise PoseEvidenceError(f"{field} suppressed disposition requires a reason")
        if any(value.get(name) is not None for name in ("path", "sha256", "error_code", "exception_type", "sanitized_message")):
            raise PoseEvidenceError(f"{field} suppressed disposition carries artifact or failure fields")
    else:
        if any(value.get(name) is not None for name in ("path", "sha256", "error_code", "exception_type", "sanitized_message")):
            raise PoseEvidenceError(f"{field} not-requested disposition carries artifact or failure fields")


def _validate_grouping_payload(value: object, *, field: str, policy_id: str) -> None:
    if value is None:
        return
    if not isinstance(value, Mapping):
        raise PoseEvidenceError(f"{field} grouping evidence is invalid")
    if value.get("policy_id") != policy_id:
        raise PoseEvidenceError(f"{field} grouping policy does not match the generation policy")
    candidates = value.get("candidates")
    groups = value.get("groups")
    pairwise = value.get("pairwise_evidence")
    if not isinstance(candidates, list) or not isinstance(groups, list) or not isinstance(pairwise, list):
        raise PoseEvidenceError(f"{field} grouping membership is incomplete")
    candidate_indexes: list[int] = []
    candidate_digests: list[str] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, Mapping):
            raise PoseEvidenceError(f"{field}.candidates[{index}] is invalid")
        raw_index = candidate.get("raw_detection_index")
        digest = candidate.get("canonical_digest")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int) or raw_index in candidate_indexes:
            raise PoseEvidenceError(f"{field} candidate detection memberships are invalid")
        if not isinstance(digest, str) or not digest:
            raise PoseEvidenceError(f"{field} candidate digests are invalid")
        candidate_indexes.append(raw_index)
        candidate_digests.append(digest)
    grouped_indexes: list[int] = []
    candidate_digest_by_index = dict(zip(candidate_indexes, candidate_digests, strict=True))
    group_ids: set[str] = set()
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            raise PoseEvidenceError(f"{field}.groups[{index}] is invalid")
        group_id = group.get("group_id")
        members = group.get("member_raw_detection_indices")
        digests = group.get("member_digests")
        representative = group.get("representative_digest")
        if not isinstance(group_id, str) or not group_id or group_id in group_ids:
            raise PoseEvidenceError(f"{field} group IDs are not unique")
        if not isinstance(members, list) or not isinstance(digests, list) or len(members) != len(digests) or not members:
            raise PoseEvidenceError(f"{field} group membership is incomplete")
        group_ids.add(group_id)
        for raw_index, digest in zip(members, digests, strict=True):
            if raw_index not in candidate_indexes or raw_index in grouped_indexes:
                raise PoseEvidenceError(f"{field} group membership is overlapping or incomplete")
            if digest != candidate_digest_by_index[raw_index]:
                raise PoseEvidenceError(f"{field} group digest membership is overlapping or incomplete")
            grouped_indexes.append(raw_index)
        if representative not in digests:
            raise PoseEvidenceError(f"{field} representative is not a group member")
    if set(grouped_indexes) != set(candidate_indexes):
        raise PoseEvidenceError(f"{field} group membership is incomplete")
    for index, evidence in enumerate(pairwise):
        if not isinstance(evidence, Mapping):
            raise PoseEvidenceError(f"{field}.pairwise_evidence[{index}] is invalid")
        if evidence.get("policy_id") != policy_id:
            raise PoseEvidenceError(f"{field} pair policy does not match the generation policy")
        metrics = evidence.get("metrics")
        if not isinstance(metrics, Mapping):
            raise PoseEvidenceError(f"{field} pair metrics are missing")
        if "duplicate_verdict" in metrics:
            raise PoseEvidenceError(f"{field} policy-free metrics contain a duplicate verdict")
        if metrics.get("left_digest") not in candidate_digests or metrics.get("right_digest") not in candidate_digests:
            raise PoseEvidenceError(f"{field} pair digests do not match candidates")
        if evidence.get("duplicate_verdict") not in {"duplicate", "distinct_or_uncertain"}:
            raise PoseEvidenceError(f"{field} pair verdict is invalid")


def _validate_v2_payload(payload: Mapping[str, object]) -> None:
    if payload.get("schema_version") != POSE_FEASIBILITY_SCHEMA_VERSION:
        raise PoseEvidenceError("unsupported pose feasibility schema version")
    policy_id = payload.get("policy_id")
    if policy_id != POSE_FEASIBILITY_POLICY_ID:
        raise PoseEvidenceError("pose feasibility report uses a non-audit grouping policy")
    if payload.get("decision") is not None:
        raise PoseEvidenceError("fresh pose feasibility measurement must have decision=null")
    if payload.get("valid_for_full_extraction") is not False:
        raise PoseEvidenceError("fresh pose feasibility measurement cannot authorize full extraction")
    if payload.get("report_published_after_all_estimator_closes") is not True:
        raise PoseEvidenceError("pose report was not published after all estimator closes")
    lifecycle = payload.get("estimator_lifecycle")
    if not isinstance(lifecycle, list) or not lifecycle:
        raise PoseEvidenceError("estimator lifecycle evidence is missing")
    lifecycle_ids: set[str] = set()
    for index, row in enumerate(lifecycle):
        if not isinstance(row, Mapping):
            raise PoseEvidenceError(f"estimator lifecycle row {index} is invalid")
        instance_id = row.get("estimator_instance_id")
        if not isinstance(instance_id, str) or not instance_id or instance_id in lifecycle_ids:
            raise PoseEvidenceError("estimator lifecycle instance IDs must be unique")
        lifecycle_ids.add(instance_id)
        if row.get("creation_status") != "created":
            raise PoseEvidenceError("estimator lifecycle creation status is invalid")
        if row.get("close_attempted") is not True or row.get("close_succeeded") is not True:
            raise PoseEvidenceError("all estimator lifecycle rows must close successfully")
        if row.get("close_error_code") is not None:
            raise PoseEvidenceError("successful estimator lifecycle row carries a close error")
        if row.get("publication_waited_for_close") is not True:
            raise PoseEvidenceError("estimator lifecycle row was not closed before publication")
    recording_ids = payload.get("recording_ids")
    recordings = payload.get("recordings")
    if not isinstance(recording_ids, list) or not isinstance(recordings, list):
        raise PoseEvidenceError("pose feasibility recording evidence is missing")
    for recording_id in recording_ids:
        if not isinstance(recording_id, str):
            raise PoseEvidenceError("recording IDs are not safe portable identifiers")
        try:
            _validate_recording_id(recording_id)
        except ValueError as exc:
            raise PoseEvidenceError("recording IDs are not safe portable identifiers") from exc
    if len(recording_ids) != len(recordings) or len(set(recording_ids)) != len(recording_ids):
        raise PoseEvidenceError("recording membership is incomplete or overlapping")
    recording_set = set(recording_ids)
    if any(row.get("recording_id") not in recording_set for row in lifecycle if isinstance(row, Mapping)):
        raise PoseEvidenceError("estimator lifecycle recording membership is invalid")
    ambiguous_events_total = 0
    for recording_index, recording in enumerate(recordings):
        field = f"recordings[{recording_index}]"
        if (
            not isinstance(recording, Mapping)
            or not isinstance(recording.get("recording_id"), str)
            or recording.get("recording_id") not in recording_set
        ):
            raise PoseEvidenceError(f"{field} recording identity is invalid")
        sampled = recording.get("sampled_frame_count")
        tracking_count = recording.get("tracking_decision_count")
        ambiguity_denominator = recording.get("ambiguity_denominator")
        ambiguity_count = recording.get("ambiguity_count")
        count_values = (
            sampled,
            recording.get("inferred_frame_count"),
            recording.get("detected_frame_count"),
            recording.get("selected_frame_count"),
            recording.get("landmark_denominator"),
            recording.get("framing_failure_count"),
            recording.get("framing_denominator"),
            tracking_count,
            ambiguity_denominator,
            ambiguity_count,
            recording.get("raw_multi_hypothesis_frame_count"),
            recording.get("distinct_multi_group_frame_count"),
        )
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in count_values):
            raise PoseEvidenceError(f"{field} counts are invalid")
        for rate_name in ("coverage", "missing_landmark_rate", "framing_failure_rate"):
            rate_value = recording.get(rate_name)
            if rate_value is not None and (not isinstance(rate_value, (int, float)) or not math.isfinite(float(rate_value))):
                raise PoseEvidenceError(f"{field}.{rate_name} is non-finite")
            if rate_value is not None and not 0.0 <= float(rate_value) <= 1.0:
                raise PoseEvidenceError(f"{field}.{rate_name} is outside [0, 1]")
        if ambiguity_denominator != tracking_count:
            raise PoseEvidenceError(f"{field} ambiguity denominator does not match tracking decisions")
        rate = recording.get("ambiguity_rate")
        if ambiguity_denominator == 0:
            if rate is not None:
                raise PoseEvidenceError(f"{field} zero ambiguity denominator requires a null rate")
        else:
            if rate is None or isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)):
                raise PoseEvidenceError(f"{field} ambiguity rate is invalid")
            if not math.isclose(float(rate), ambiguity_count / ambiguity_denominator, rel_tol=1e-12, abs_tol=1e-12):
                raise PoseEvidenceError(f"{field} ambiguity rate does not match its denominator")
        outcomes = recording.get("sample_outcomes")
        events = recording.get("ambiguity_events")
        if not isinstance(outcomes, list) or not isinstance(events, list) or len(outcomes) != sampled:
            raise PoseEvidenceError(f"{field} sample outcome membership is incomplete")
        ambiguous_outcomes: list[Mapping[str, object]] = []
        expected_raw_multi = 0
        expected_group_multi = 0
        expected_tracking = 0
        for outcome_index, outcome in enumerate(outcomes):
            outcome_field = f"{field}.sample_outcomes[{outcome_index}]"
            if not isinstance(outcome, Mapping):
                raise PoseEvidenceError(f"{outcome_field} is invalid")
            tracking = outcome.get("tracking_decision")
            attempted = outcome.get("tracking_attempted")
            inference_status = outcome.get("inference_status")
            if inference_status not in {"succeeded", "failed"}:
                raise PoseEvidenceError(f"{outcome_field} inference status is invalid")
            raw_count = outcome.get("raw_hypothesis_count")
            group_count = outcome.get("candidate_group_count")
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (raw_count, group_count)):
                raise PoseEvidenceError(f"{outcome_field} hypothesis counts are invalid")
            if not isinstance(attempted, bool) or (attempted != (tracking is not None)):
                raise PoseEvidenceError(f"{outcome_field} tracking attempt does not match decision evidence")
            if inference_status == "failed" and attempted:
                raise PoseEvidenceError(f"{outcome_field} inference failure carries tracking evidence")
            if inference_status == "succeeded" and not attempted:
                raise PoseEvidenceError(f"{outcome_field} successful inference lacks tracking evidence")
            if attempted:
                expected_tracking += 1
                if not isinstance(tracking, Mapping):
                    raise PoseEvidenceError(f"{outcome_field} tracking decision is invalid")
                if tracking.get("status") not in {"selected", "missing", "ambiguous"}:
                    raise PoseEvidenceError(f"{outcome_field} tracking status is invalid")
                if tracking.get("status") == "ambiguous":
                    ambiguous_outcomes.append(outcome)
                grouping = outcome.get("grouping")
                if not isinstance(grouping, Mapping):
                    raise PoseEvidenceError(f"{outcome_field} tracking attempt lacks grouping evidence")
                groups = grouping.get("groups")
                candidates = grouping.get("candidates")
                if isinstance(groups, list) and group_count != len(groups):
                    raise PoseEvidenceError(f"{outcome_field} candidate group count does not match grouping")
                if isinstance(candidates, list) and raw_count != len(candidates):
                    raise PoseEvidenceError(f"{outcome_field} raw hypothesis count does not match grouping")
            elif raw_count != 0 or group_count != 0:
                raise PoseEvidenceError(f"{outcome_field} missing tracking cannot carry hypothesis counts")
            if raw_count > 1:
                expected_raw_multi += 1
            if group_count > 1:
                expected_group_multi += 1
            _validate_overlay_payload(outcome.get("overlay"), field=f"{outcome_field}.overlay")
            if tracking is not None and tracking.get("status") == "ambiguous" and outcome.get("overlay", {}).get("status") == "not_requested":
                raise PoseEvidenceError(f"{outcome_field} ambiguity overlay cannot be not-requested")
            _validate_grouping_payload(outcome.get("grouping"), field=outcome_field, policy_id=policy_id)
            if isinstance(tracking, Mapping):
                _validate_grouping_payload(tracking.get("grouping"), field=f"{outcome_field}.tracking_decision", policy_id=policy_id)
                _validate_finite_values(tracking.get("temporal_evidence"), path=f"{outcome_field}.temporal_evidence")
        if expected_tracking != tracking_count:
            raise PoseEvidenceError(f"{field} tracking decision count does not match outcomes")
        if len(events) != ambiguity_count or len(ambiguous_outcomes) != ambiguity_count:
            raise PoseEvidenceError(f"{field} ambiguity events are incomplete")
        for event_index, event in enumerate(events):
            event_field = f"{field}.ambiguity_events[{event_index}]"
            if not isinstance(event, Mapping) or not isinstance(event.get("tracking_decision"), Mapping):
                raise PoseEvidenceError(f"{event_field} is incomplete")
            if event["tracking_decision"].get("status") != "ambiguous":
                raise PoseEvidenceError(f"{event_field} is not an ambiguous decision")
            ambiguous_outcome = ambiguous_outcomes[event_index]
            if (
                event.get("lineage") != ambiguous_outcome.get("lineage")
                or event.get("tracking_decision") != ambiguous_outcome.get("tracking_decision")
                or event.get("overlay") != ambiguous_outcome.get("overlay")
            ):
                raise PoseEvidenceError(f"{event_field} does not correspond to its ambiguous sample outcome")
            _validate_overlay_payload(event.get("overlay"), field=f"{event_field}.overlay")
            if event.get("overlay", {}).get("status") == "not_requested":
                raise PoseEvidenceError(f"{event_field} ambiguity overlay cannot be not-requested")
            _validate_grouping_payload(
                {
                    "policy_id": event.get("policy_id"),
                    "candidates": event.get("candidates"),
                    "groups": event.get("groups"),
                    "pairwise_evidence": event.get("pairwise_evidence"),
                },
                field=event_field,
                policy_id=policy_id,
            )
            _validate_finite_values(event.get("temporal_evidence"), path=f"{event_field}.temporal_evidence")
        if recording.get("raw_multi_hypothesis_frame_count") != expected_raw_multi:
            raise PoseEvidenceError(f"{field} raw hypothesis count does not match outcomes")
        if recording.get("distinct_multi_group_frame_count") != expected_group_multi:
            raise PoseEvidenceError(f"{field} group count does not match outcomes")
        ambiguous_events_total += ambiguity_count
        for overlay_index, overlay in enumerate(recording.get("overlays", [])):
            _validate_overlay_payload(overlay, field=f"{field}.overlays[{overlay_index}]")
    if ambiguous_events_total != sum(
        int(recording.get("ambiguity_count", 0)) for recording in recordings if isinstance(recording, Mapping)
    ):
        raise PoseEvidenceError("ambiguity event aggregate is inconsistent")
    _validate_finite_values(payload)


def _strict_mapping(value: object, *, field: str, keys: set[str]) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise PoseEvidenceError(f"{field} must be an object")
    if set(value) != keys:
        missing = sorted(keys - set(value))
        extra = sorted(set(value) - keys)
        details = []
        if missing:
            details.append(f"missing={','.join(missing)}")
        if extra:
            details.append(f"extra={','.join(extra)}")
        raise PoseEvidenceError(f"{field} has an invalid schema ({'; '.join(details)})")
    return value


def _strict_list(value: object, *, field: str) -> list[object]:
    if not isinstance(value, list):
        raise PoseEvidenceError(f"{field} must be a list")
    return value


def _rehydrate_lineage(value: object, *, field: str) -> TrackingLineage:
    row = _strict_mapping(
        value,
        field=field,
        keys={"recording_id", "source_frame_index", "bag_timestamp_ns"},
    )
    try:
        return TrackingLineage(
            recording_id=row["recording_id"],
            source_frame_index=row["source_frame_index"],
            bag_timestamp_ns=row["bag_timestamp_ns"],
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} lineage is invalid") from exc


def _rehydrate_temporal(value: object, *, field: str) -> TemporalEvidence:
    row = _strict_mapping(
        value,
        field=field,
        keys={"applied", "previous", "frame_delta", "timestamp_delta_ns", "reset_reason"},
    )
    previous = (
        None
        if row["previous"] is None
        else _rehydrate_lineage(row["previous"], field=f"{field}.previous")
    )
    try:
        evidence = TemporalEvidence(
            applied=row["applied"],
            previous=previous,
            frame_delta=row["frame_delta"],
            timestamp_delta_ns=row["timestamp_delta_ns"],
            reset_reason=row["reset_reason"],
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} temporal evidence is invalid") from exc
    valid_reset_reasons = {
        "no_previous_accepted_lineage",
        "legacy_lineage_unavailable",
        "recording_changed",
        "source_frame_missing",
        "source_frame_not_adjacent",
        "bag_timestamp_missing",
        "bag_timestamp_not_increasing",
    }
    if evidence.applied:
        if evidence.previous is None or evidence.frame_delta != 1:
            raise PoseEvidenceError(f"{field} applied temporal evidence is incomplete")
        if evidence.timestamp_delta_ns is None or evidence.timestamp_delta_ns <= 0:
            raise PoseEvidenceError(f"{field} applied temporal timestamp delta is invalid")
    else:
        if evidence.reset_reason not in valid_reset_reasons:
            raise PoseEvidenceError(f"{field} temporal reset reason is invalid")
        if evidence.previous is None and (
            evidence.frame_delta is not None or evidence.timestamp_delta_ns is not None
        ):
            raise PoseEvidenceError(f"{field} temporal absence carries deltas")
    return evidence


def _rehydrate_summary(value: object, *, field: str) -> ConfidenceSummary:
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "finite_count",
            "finite_max",
            "finite_mean",
            "finite_min",
            "finite_sum",
            "missing_count",
            "nonfinite_count",
        },
    )
    try:
        return ConfidenceSummary(**row)
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} confidence summary is invalid") from exc


def _rehydrate_box(value: object, *, field: str) -> NormalizedBox | None:
    if value is None:
        return None
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "area",
            "bottom",
            "center_x",
            "center_y",
            "contributing_landmark_indices",
            "left",
            "right",
            "top",
        },
    )
    indices = row["contributing_landmark_indices"]
    if not isinstance(indices, list):
        raise PoseEvidenceError(f"{field}.contributing_landmark_indices must be a list")
    try:
        return NormalizedBox(
            left=row["left"],
            top=row["top"],
            right=row["right"],
            bottom=row["bottom"],
            center_x=row["center_x"],
            center_y=row["center_y"],
            area=row["area"],
            contributing_landmark_indices=tuple(indices),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} normalized box is invalid") from exc


def _rehydrate_support(value: object, *, field: str) -> LandmarkSupportDiagnostic:
    row = _strict_mapping(
        value,
        field=field,
        keys={"accepted", "index", "presence", "reason_codes", "valid", "visibility", "x", "y"},
    )
    reasons = row["reason_codes"]
    if not isinstance(reasons, list):
        raise PoseEvidenceError(f"{field}.reason_codes must be a list")
    try:
        return LandmarkSupportDiagnostic(
            index=row["index"],
            x=row["x"],
            y=row["y"],
            visibility=row["visibility"],
            presence=row["presence"],
            valid=row["valid"],
            accepted=row["accepted"],
            reason_codes=tuple(reasons),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} landmark support is invalid") from exc


def _rehydrate_candidate(value: object, *, field: str) -> CandidateDiagnostic:
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "raw_detection_index",
            "canonical_json",
            "canonical_digest",
            "normalized_box",
            "reliable_landmark_indices",
            "aggregate_reliability",
            "shape_descriptor_version",
            "normalized_shape",
            "landmark_support_diagnostics",
            "visibility_summary",
            "presence_summary",
        },
    )
    reliable = row["reliable_landmark_indices"]
    shape = row["normalized_shape"]
    supports = row["landmark_support_diagnostics"]
    if not isinstance(reliable, list) or not isinstance(shape, list) or not isinstance(supports, list):
        raise PoseEvidenceError(f"{field} candidate arrays are invalid")
    parsed_shape: list[tuple[int, float, float]] = []
    for index, item in enumerate(shape):
        if not isinstance(item, list) or len(item) != 3:
            raise PoseEvidenceError(f"{field}.normalized_shape[{index}] is invalid")
        parsed_shape.append((item[0], item[1], item[2]))
    parsed_support = tuple(
        _rehydrate_support(item, field=f"{field}.landmark_support_diagnostics[{index}]")
        for index, item in enumerate(supports)
    )
    try:
        return CandidateDiagnostic(
            raw_detection_index=row["raw_detection_index"],
            canonical_json=row["canonical_json"],
            canonical_digest=row["canonical_digest"],
            normalized_box=_rehydrate_box(row["normalized_box"], field=f"{field}.normalized_box"),
            reliable_landmark_indices=tuple(reliable),
            aggregate_reliability=row["aggregate_reliability"],
            shape_descriptor_version=row["shape_descriptor_version"],
            normalized_shape=tuple(parsed_shape),
            landmark_support_diagnostics=parsed_support,
            visibility_summary=_rehydrate_summary(row["visibility_summary"], field=f"{field}.visibility_summary"),
            presence_summary=_rehydrate_summary(row["presence_summary"], field=f"{field}.presence_summary"),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} candidate canonical diagnostic is invalid") from exc


def _rehydrate_pair_metrics(value: object, *, field: str) -> PairwiseCandidateMetrics:
    row = _strict_mapping(
        value,
        field=field,
        keys={"left_digest", "right_digest", "box", "shape", "support", "availability_codes", "reason_codes"},
    )
    box_row = _strict_mapping(
        row["box"],
        field=f"{field}.box",
        keys={
            "availability",
            "intersection_area",
            "union_area",
            "intersection_over_union",
            "left_contained_by_right",
            "right_contained_by_left",
            "center_separation",
            "reason_codes",
        },
    )
    shape_row = _strict_mapping(
        row["shape"],
        field=f"{field}.shape",
        keys={
            "availability",
            "descriptor_version",
            "common_landmark_indices",
            "common_landmark_count",
            "normalized_residual",
            "reason_codes",
        },
    )
    support_row = _strict_mapping(
        row["support"],
        field=f"{field}.support",
        keys={
            "availability",
            "common_landmark_indices",
            "common_landmark_count",
            "left_only_landmark_indices",
            "right_only_landmark_indices",
            "reason_codes",
            "common_landmark_reason_codes",
            "left_only_landmark_reason_codes",
            "right_only_landmark_reason_codes",
        },
    )

    def _indices(value: object, name: str) -> tuple[int, ...]:
        if not isinstance(value, list):
            raise PoseEvidenceError(f"{name} must be a list")
        return tuple(value)

    def _strings(value: object, name: str) -> tuple[str, ...]:
        if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
            raise PoseEvidenceError(f"{name} must be a list of non-empty strings")
        return tuple(value)

    def _references(value: object, name: str) -> tuple[tuple[int, tuple[str, ...]], ...]:
        if not isinstance(value, list):
            raise PoseEvidenceError(f"{name} must be a list")
        result: list[tuple[int, tuple[str, ...]]] = []
        for index, item in enumerate(value):
            if not isinstance(item, list) or len(item) != 2:
                raise PoseEvidenceError(f"{name}[{index}] is invalid")
            result.append((item[0], _strings(item[1], f"{name}[{index}].reasons")))
        return tuple(result)

    try:
        box = BoxPairMetrics(
            availability=box_row["availability"],
            intersection_area=box_row["intersection_area"],
            union_area=box_row["union_area"],
            intersection_over_union=box_row["intersection_over_union"],
            left_contained_by_right=box_row["left_contained_by_right"],
            right_contained_by_left=box_row["right_contained_by_left"],
            center_separation=box_row["center_separation"],
            reason_codes=_strings(box_row["reason_codes"], f"{field}.box.reason_codes"),
        )
        shape = ShapePairMetrics(
            availability=shape_row["availability"],
            descriptor_version=shape_row["descriptor_version"],
            common_landmark_indices=_indices(shape_row["common_landmark_indices"], f"{field}.shape.common_landmark_indices"),
            common_landmark_count=shape_row["common_landmark_count"],
            normalized_residual=shape_row["normalized_residual"],
            reason_codes=_strings(shape_row["reason_codes"], f"{field}.shape.reason_codes"),
        )
        support = SupportPairMetrics(
            availability=support_row["availability"],
            common_landmark_indices=_indices(support_row["common_landmark_indices"], f"{field}.support.common_landmark_indices"),
            common_landmark_count=support_row["common_landmark_count"],
            left_only_landmark_indices=_indices(support_row["left_only_landmark_indices"], f"{field}.support.left_only_landmark_indices"),
            right_only_landmark_indices=_indices(support_row["right_only_landmark_indices"], f"{field}.support.right_only_landmark_indices"),
            reason_codes=_strings(support_row["reason_codes"], f"{field}.support.reason_codes"),
            common_landmark_reason_codes=_references(support_row["common_landmark_reason_codes"], f"{field}.support.common_landmark_reason_codes"),
            left_only_landmark_reason_codes=_references(support_row["left_only_landmark_reason_codes"], f"{field}.support.left_only_landmark_reason_codes"),
            right_only_landmark_reason_codes=_references(support_row["right_only_landmark_reason_codes"], f"{field}.support.right_only_landmark_reason_codes"),
        )
        return PairwiseCandidateMetrics(
            left_digest=row["left_digest"],
            right_digest=row["right_digest"],
            box=box,
            shape=shape,
            support=support,
            availability_codes=_strings(row["availability_codes"], f"{field}.availability_codes"),
            reason_codes=_strings(row["reason_codes"], f"{field}.reason_codes"),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} pair metrics are invalid") from exc


def _rehydrate_pairwise(value: object, *, field: str) -> PairwiseCandidateEvidence:
    row = _strict_mapping(
        value,
        field=field,
        keys={"policy_id", "metrics", "duplicate_verdict", "policy_reason_codes"},
    )
    reasons = row["policy_reason_codes"]
    if not isinstance(reasons, list) or any(not isinstance(item, str) or not item for item in reasons):
        raise PoseEvidenceError(f"{field}.policy_reason_codes is invalid")
    try:
        return PairwiseCandidateEvidence(
            policy_id=row["policy_id"],
            metrics=_rehydrate_pair_metrics(row["metrics"], field=f"{field}.metrics"),
            duplicate_verdict=row["duplicate_verdict"],
            policy_reason_codes=tuple(reasons),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} pairwise evidence is invalid") from exc


def _rehydrate_grouping(value: object, *, field: str) -> GroupingResult | None:
    if value is None:
        return None
    row = _strict_mapping(
        value,
        field=field,
        keys={"policy_id", "candidates", "pairwise_evidence", "groups", "reason_codes"},
    )
    if row["policy_id"] != POSE_FEASIBILITY_POLICY_ID:
        raise PoseEvidenceError(f"{field} grouping policy is not audit-only")
    candidate_rows = _strict_list(row["candidates"], field=f"{field}.candidates")
    pair_rows = _strict_list(row["pairwise_evidence"], field=f"{field}.pairwise_evidence")
    group_rows = _strict_list(row["groups"], field=f"{field}.groups")
    reason_rows = row["reason_codes"]
    if not isinstance(reason_rows, list) or any(not isinstance(item, str) or not item for item in reason_rows):
        raise PoseEvidenceError(f"{field}.reason_codes is invalid")
    candidates = tuple(
        _rehydrate_candidate(item, field=f"{field}.candidates[{index}]")
        for index, item in enumerate(candidate_rows)
    )
    if tuple(sorted(candidates, key=lambda item: (item.canonical_digest, item.canonical_json, item.raw_detection_index))) != candidates:
        raise PoseEvidenceError(f"{field}.candidates are not in canonical order")
    pairwise = tuple(
        _rehydrate_pairwise(item, field=f"{field}.pairwise_evidence[{index}]")
        for index, item in enumerate(pair_rows)
    )
    expected_pair_count = len(candidates) * (len(candidates) - 1) // 2
    if len(pairwise) != expected_pair_count:
        raise PoseEvidenceError(f"{field}.pairwise_evidence is incomplete")
    expected_pairs = tuple(
        (candidates[left].canonical_digest, candidates[right].canonical_digest)
        for left in range(len(candidates))
        for right in range(left + 1, len(candidates))
    )
    for pair_index, evidence in enumerate(pairwise):
        expected_left_digest, expected_right_digest = expected_pairs[pair_index]
        left_digest = evidence.metrics.left_digest
        right_digest = evidence.metrics.right_digest
        if (left_digest, right_digest) != (expected_left_digest, expected_right_digest):
            raise PoseEvidenceError(f"{field}.pairwise_evidence is not in canonical order")
        left_candidates = [item for item in candidates if item.canonical_digest == left_digest]
        right_candidates = [item for item in candidates if item.canonical_digest == right_digest]
        if not left_candidates or not right_candidates:
            raise PoseEvidenceError(f"{field}.pairwise_evidence contains an unknown candidate")
        expected_metrics = compare_candidate_diagnostics(left_candidates[0], right_candidates[0])
        if evidence.metrics != expected_metrics:
            raise PoseEvidenceError(f"{field}.pairwise_evidence metrics do not reproject")
        expected_verdict = (
            "duplicate"
            if left_candidates[0].canonical_json == right_candidates[0].canonical_json
            else "distinct_or_uncertain"
        )
        if evidence.duplicate_verdict != expected_verdict:
            raise PoseEvidenceError(f"{field}.pairwise_evidence verdict does not reproject")
        expected_reason = (
            "policy_returned_duplicate"
            if expected_verdict == "duplicate"
            else "policy_returned_distinct_or_uncertain"
        )
        if evidence.policy_id != POSE_FEASIBILITY_POLICY_ID or evidence.policy_reason_codes != (expected_reason,):
            raise PoseEvidenceError(f"{field}.pairwise_evidence policy reasons do not reproject")
    groups: list[CandidateGroup] = []
    candidate_by_index = {candidate.raw_detection_index: candidate for candidate in candidates}
    if len(candidate_by_index) != len(candidates):
        raise PoseEvidenceError(f"{field}.candidates contain duplicate raw detection indices")
    grouped_indices: set[int] = set()
    for index, item in enumerate(group_rows):
        group = _strict_mapping(
            item,
            field=f"{field}.groups[{index}]",
            keys={"group_id", "member_raw_detection_indices", "member_digests", "representative_digest"},
        )
        members = group["member_raw_detection_indices"]
        digests = group["member_digests"]
        if not isinstance(members, list) or not isinstance(digests, list):
            raise PoseEvidenceError(f"{field}.groups[{index}] membership is invalid")
        try:
            candidate_group = CandidateGroup(
                group_id=group["group_id"],
                member_raw_detection_indices=tuple(members),
                member_digests=tuple(digests),
                representative_digest=group["representative_digest"],
            )
        except (TypeError, ValueError) as exc:
            raise PoseEvidenceError(f"{field}.groups[{index}] is invalid") from exc
        if candidate_group.group_id != _group_id(candidate_group.member_digests):
            raise PoseEvidenceError(f"{field}.groups[{index}] ID does not reproject")
        for raw_index, digest in zip(candidate_group.member_raw_detection_indices, candidate_group.member_digests, strict=True):
            candidate = candidate_by_index.get(raw_index)
            if candidate is None or candidate.canonical_digest != digest or raw_index in grouped_indices:
                raise PoseEvidenceError(f"{field}.groups membership is overlapping or incomplete")
            grouped_indices.add(raw_index)
        groups.append(candidate_group)
    if grouped_indices != set(candidate_by_index):
        raise PoseEvidenceError(f"{field}.groups membership is incomplete")
    if tuple(sorted(groups, key=lambda item: item.group_id)) != tuple(groups):
        raise PoseEvidenceError(f"{field}.groups are not in canonical order")
    # Reconstruct the production audit-only partition from canonical content,
    # rather than trusting serialized membership/IDs.  The audit policy's
    # duplicate relation is exact canonical JSON equality, which forms
    # equivalence classes independently of raw detection order.  Recompute all
    # derived group fields so a re-tokened report cannot merge non-identical
    # candidates or alter representatives/reason codes without detection.
    equivalence_classes: dict[str, list[CandidateDiagnostic]] = {}
    for candidate in candidates:
        equivalence_classes.setdefault(candidate.canonical_json, []).append(candidate)
    expected_groups: list[CandidateGroup] = []
    for members in equivalence_classes.values():
        member_digests = tuple(sorted(item.canonical_digest for item in members))
        member_indices = tuple(sorted(item.raw_detection_index for item in members))
        expected_groups.append(
            CandidateGroup(
                group_id=_group_id(member_digests),
                member_raw_detection_indices=member_indices,
                member_digests=member_digests,
                representative_digest=member_digests[0],
            )
        )
    expected_groups_tuple = tuple(sorted(expected_groups, key=lambda item: item.group_id))
    if tuple(groups) != expected_groups_tuple:
        raise PoseEvidenceError(f"{field}.groups do not match the deterministic audit-only partition")
    if tuple(reason_rows) != ():
        raise PoseEvidenceError(f"{field}.reason_codes do not reproject for the audit-only partition")
    try:
        return GroupingResult(
            policy_id=row["policy_id"],
            candidates=candidates,
            pairwise_evidence=pairwise,
            groups=tuple(groups),
            reason_codes=tuple(reason_rows),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} grouping is invalid") from exc


def _rehydrate_score(value: object, *, field: str) -> GroupScore:
    row = _strict_mapping(
        value,
        field=field,
        keys={"group_id", "total", "area", "track_proximity", "image_center", "pose_continuity"},
    )
    try:
        return GroupScore(**row)
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} score is invalid") from exc


def _rehydrate_overlay(value: object, *, field: str) -> OverlayDisposition:
    row = _strict_mapping(
        value,
        field=field,
        keys={"status", "path", "sha256", "reason", "error_code", "exception_type", "sanitized_message"},
    )
    try:
        return OverlayDisposition(
            status=row["status"],
            path=row["path"],
            sha256=row["sha256"],
            reason=row["reason"],
            error_code=row["error_code"],
            exception_type=row["exception_type"],
            sanitized_message=row["sanitized_message"],
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} overlay disposition is invalid") from exc


def _rehydrate_decision(value: object, *, field: str, expected_grouping: GroupingResult | None = None) -> TrackDecision | None:
    if value is None:
        return None
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "status",
            "track_id",
            "reasons",
            "group_ids",
            "selected_group_id",
            "local_segment_id",
            "scores",
            "candidates",
            "representative_diagnostics",
            "temporal_evidence",
            "grouping",
        },
    )
    grouping = _rehydrate_grouping(row["grouping"], field=f"{field}.grouping")
    if expected_grouping is not None:
        if grouping != expected_grouping:
            raise PoseEvidenceError(f"{field}.grouping does not match sample grouping")
        grouping = expected_grouping
    if grouping is None:
        raise PoseEvidenceError(f"{field} decision lacks grouping evidence")
    reasons = row["reasons"]
    group_ids = row["group_ids"]
    candidate_rows = _strict_list(row["candidates"], field=f"{field}.candidates")
    diagnostic_rows = _strict_list(row["representative_diagnostics"], field=f"{field}.representative_diagnostics")
    scores_rows = _strict_list(row["scores"], field=f"{field}.scores")
    if not isinstance(reasons, list) or any(not isinstance(item, str) or not item for item in reasons):
        raise PoseEvidenceError(f"{field}.reasons is invalid")
    if not isinstance(group_ids, list) or any(not isinstance(item, str) or not item for item in group_ids):
        raise PoseEvidenceError(f"{field}.group_ids is invalid")
    candidates = tuple(
        _rehydrate_candidate(item, field=f"{field}.candidates[{index}]")
        for index, item in enumerate(candidate_rows)
    )
    diagnostics = tuple(
        _rehydrate_candidate(item, field=f"{field}.representative_diagnostics[{index}]")
        for index, item in enumerate(diagnostic_rows)
    )
    if candidates != diagnostics:
        raise PoseEvidenceError(f"{field} candidates do not match representative diagnostics")
    scores = tuple(
        _rehydrate_score(item, field=f"{field}.scores[{index}]")
        for index, item in enumerate(scores_rows)
    )
    temporal = _rehydrate_temporal(row["temporal_evidence"], field=f"{field}.temporal_evidence")
    expected_group_ids = tuple(item.group_id for item in grouping.groups)
    if tuple(group_ids) != expected_group_ids:
        raise PoseEvidenceError(f"{field}.group_ids do not match the grouping group set/order")
    if len(candidates) != len(grouping.groups) or len(diagnostics) != len(grouping.groups):
        raise PoseEvidenceError(f"{field} candidate and representative arrays are incomplete")
    candidate_by_digest = {item.canonical_digest: item for item in grouping.candidates}
    expected_representatives: list[CandidateDiagnostic] = []
    for group in grouping.groups:
        representative = candidate_by_digest.get(group.representative_digest)
        if representative is None or representative.raw_detection_index not in group.member_raw_detection_indices:
            raise PoseEvidenceError(f"{field} representative does not belong to its grouping member set")
        expected_representatives.append(representative)
    expected_representatives_tuple = tuple(expected_representatives)
    if candidates != expected_representatives_tuple or diagnostics != expected_representatives_tuple:
        raise PoseEvidenceError(f"{field} candidate/representative rows do not correspond to grouping representatives")
    if len(scores) != len(grouping.groups) or tuple(item.group_id for item in scores) != expected_group_ids:
        raise PoseEvidenceError(f"{field}.scores do not cover exactly one row per grouping group")
    for score, diagnostic in zip(scores, expected_representatives_tuple, strict=True):
        if diagnostic.normalized_box is None:
            expected_area = 0.0
            center_x = center_y = 0.5
        else:
            expected_area = min(1.0, max(0.0, diagnostic.normalized_box.area))
            center_x = diagnostic.normalized_box.center_x
            center_y = diagnostic.normalized_box.center_y
        expected_image_center = min(
            1.0,
            max(0.0, 1.0 - math.hypot(center_x - 0.5, center_y - 0.5) / math.sqrt(2.0)),
        )
        if not math.isclose(score.area, expected_area, rel_tol=1e-12, abs_tol=1e-12):
            raise PoseEvidenceError(f"{field}.scores area does not reproject from its representative")
        if not math.isclose(score.image_center, expected_image_center, rel_tol=1e-12, abs_tol=1e-12):
            raise PoseEvidenceError(f"{field}.scores image-center component does not reproject")
        if not temporal.applied and (score.track_proximity != 0.0 or score.pose_continuity != 0.0):
            raise PoseEvidenceError(f"{field}.scores temporal components are invalid without applied evidence")
        expected_total = (
            0.25 * score.area
            + 0.35 * score.track_proximity
            + 0.05 * score.image_center
            + 0.35 * score.pose_continuity
        )
        if not math.isclose(score.total, expected_total, rel_tol=1e-12, abs_tol=1e-12):
            raise PoseEvidenceError(f"{field}.scores total does not reproject from its components")
    status = row["status"]
    selected_group_id = row["selected_group_id"]
    if status == "selected":
        if not isinstance(selected_group_id, str):
            raise PoseEvidenceError(f"{field} selected decision lacks a selected group")
        selected_group = next((item for item in grouping.groups if item.group_id == selected_group_id), None)
        if selected_group is None:
            raise PoseEvidenceError(f"{field} selected group is unknown")
        selected_digest = selected_group.representative_digest
        person = next((item for item in diagnostics if item.canonical_digest == selected_digest), None)
        if person is None:
            raise PoseEvidenceError(f"{field} selected representative is unknown")
    elif status in {"missing", "ambiguous"}:
        if selected_group_id is not None:
            raise PoseEvidenceError(f"{field} non-selected decision carries a selected group")
        person = None
    else:
        raise PoseEvidenceError(f"{field} status is invalid")
    if status == "missing" and grouping.groups:
        raise PoseEvidenceError(f"{field} missing decision cannot omit eligible grouping groups")
    if status == "ambiguous" and len(grouping.groups) < 2:
        raise PoseEvidenceError(f"{field} ambiguous decision requires multiple grouping groups")
    try:
        decision = TrackDecision(
            status=status,
            track_id=row["track_id"],
            person=person,
            scores=scores,
            reasons=tuple(reasons),
            candidates=candidates,
            group_ids=tuple(group_ids),
            representative_diagnostics=diagnostics,
            representative_payloads=diagnostics,
            local_segment_id=row["local_segment_id"],
            temporal_evidence=temporal,
            selected_group_id=selected_group_id,
            representative_diagnostic=person if status == "selected" else None,
            representative_payload=person if status == "selected" else None,
            grouping=grouping,
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} tracking decision is invalid") from exc
    if status != "selected" and decision.track_id is not None:
        raise PoseEvidenceError(f"{field} non-selected decision carries a track ID")
    return decision


def _rehydrate_outcome(value: object, *, field: str) -> SamplePoseOutcome:
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "lineage",
            "inference_status",
            "inference_diagnostic_codes",
            "tracking_attempted",
            "tracking_decision",
            "raw_hypothesis_count",
            "candidate_group_count",
            "grouping",
            "policy_id",
            "overlay",
        },
    )
    lineage = _rehydrate_lineage(row["lineage"], field=f"{field}.lineage")
    grouping = _rehydrate_grouping(row["grouping"], field=f"{field}.grouping")
    decision = _rehydrate_decision(
        row["tracking_decision"],
        field=f"{field}.tracking_decision",
        expected_grouping=grouping,
    )
    codes = row["inference_diagnostic_codes"]
    if not isinstance(codes, list) or any(not isinstance(item, str) or not item for item in codes):
        raise PoseEvidenceError(f"{field}.inference_diagnostic_codes is invalid")
    if row["policy_id"] != POSE_FEASIBILITY_POLICY_ID:
        raise PoseEvidenceError(f"{field} policy is not audit-only")
    try:
        return SamplePoseOutcome(
            lineage=lineage,
            inference_status=row["inference_status"],
            inference_diagnostic_codes=tuple(codes),
            tracking_attempted=row["tracking_attempted"],
            tracking_decision=decision,
            raw_hypothesis_count=row["raw_hypothesis_count"],
            candidate_group_count=row["candidate_group_count"],
            grouping=grouping,
            overlay=_rehydrate_overlay(row["overlay"], field=f"{field}.overlay"),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} sample outcome is invalid") from exc


def _rehydrate_event(value: object, *, field: str) -> AmbiguityEvent:
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "lineage",
            "reasons",
            "temporal_evidence",
            "tracking_decision",
            "groups",
            "candidates",
            "pairwise_evidence",
            "scores",
            "overlay",
            "policy_id",
        },
    )
    if row["policy_id"] != POSE_FEASIBILITY_POLICY_ID:
        raise PoseEvidenceError(f"{field} policy is not audit-only")
    decision = _rehydrate_decision(row["tracking_decision"], field=f"{field}.tracking_decision")
    if decision is None or decision.status != "ambiguous" or decision.grouping is None:
        raise PoseEvidenceError(f"{field} decision is not ambiguous")
    grouping = decision.grouping
    candidates = _strict_list(row["candidates"], field=f"{field}.candidates")
    groups = _strict_list(row["groups"], field=f"{field}.groups")
    pairwise = _strict_list(row["pairwise_evidence"], field=f"{field}.pairwise_evidence")
    fragment = {
        "policy_id": row["policy_id"],
        "candidates": candidates,
        "pairwise_evidence": pairwise,
        "groups": groups,
        "reason_codes": _grouping_dict(grouping)["reason_codes"],
    }
    fragment_grouping = _rehydrate_grouping(fragment, field=f"{field}.grouping")
    if fragment_grouping != grouping:
        raise PoseEvidenceError(f"{field} grouping evidence does not match decision")
    reasons = row["reasons"]
    if not isinstance(reasons, list) or tuple(reasons) != decision.reasons:
        raise PoseEvidenceError(f"{field} reasons do not match decision")
    if _rehydrate_temporal(row["temporal_evidence"], field=f"{field}.temporal_evidence") != decision.temporal_evidence:
        raise PoseEvidenceError(f"{field} temporal evidence does not match decision")
    scores = row["scores"]
    if not isinstance(scores, list) or tuple(_rehydrate_score(item, field=f"{field}.scores[{index}]") for index, item in enumerate(scores)) != decision.scores:
        raise PoseEvidenceError(f"{field} scores do not match decision")
    try:
        return AmbiguityEvent(
            lineage=_rehydrate_lineage(row["lineage"], field=f"{field}.lineage"),
            decision=decision,
            grouping=grouping,
            overlay=_rehydrate_overlay(row["overlay"], field=f"{field}.overlay"),
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} ambiguity event is invalid") from exc


def _rehydrate_compact_overlay(value: object, *, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise PoseEvidenceError(f"{field} overlay is invalid")
    disposition_keys = {"status", "path", "sha256", "reason", "error_code", "exception_type", "sanitized_message"}
    if not disposition_keys <= set(value):
        raise PoseEvidenceError(f"{field} overlay disposition is incomplete")
    disposition = _rehydrate_overlay(
        {key: value.get(key) for key in disposition_keys},
        field=f"{field}.disposition",
    )
    allowed_extra = {"frame_index", "tracking_status", "candidate_count", "candidates"}
    extras = {key: value[key] for key in set(value) - disposition_keys}
    if set(extras) - allowed_extra:
        raise PoseEvidenceError(f"{field} overlay metadata is invalid")
    projected = _overlay_dict(disposition)
    projected.update(extras)
    return projected


def _rehydrate_source_fingerprint(
    value: object,
    *,
    field: str,
    expected_recording_id: str | None = None,
) -> Mapping[str, object]:
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "recording_id",
            "path",
            "sha256",
            "size_bytes",
            "unchanged_before_inference",
            "sha256_after_inference",
            "unchanged_after_inference",
        },
    )
    recording_id = row["recording_id"]
    if not isinstance(recording_id, str) or not recording_id.strip() or (
        expected_recording_id is not None and recording_id != expected_recording_id
    ):
        raise PoseEvidenceError(f"{field}.recording_id is invalid")
    if not isinstance(row["path"], str) or not row["path"].strip():
        raise PoseEvidenceError(f"{field}.path is invalid")
    for name in ("sha256", "sha256_after_inference"):
        if not isinstance(row[name], str) or re.fullmatch(r"[0-9a-fA-F]{64}", row[name]) is None:
            raise PoseEvidenceError(f"{field}.{name} is invalid")
    size_bytes = row["size_bytes"]
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
        raise PoseEvidenceError(f"{field}.size_bytes is invalid")
    for name in ("unchanged_before_inference", "unchanged_after_inference"):
        if row[name] is not True:
            raise PoseEvidenceError(f"{field}.{name} must be true")
    return dict(row)


def _validate_tracking_sequence(
    recording: RecordingPoseFeasibility,
    *,
    field: str,
) -> None:
    """Replay schema-v2 tracking decisions in their serialized sample order.

    The report stores grouped diagnostics rather than model frames, and the
    grouped tracker score path is independent of image dimensions.  Replaying
    with a fixed positive size therefore reconstructs the production branch,
    temporal state, local segment, and reason tuple without opening a model or
    making any identity/form claim.  Inference failures are intentionally
    skipped because the production pipeline never calls the tracker for them.
    """

    tracker = PrimaryPersonTracker()
    for index, outcome in enumerate(recording.sample_outcomes):
        if not outcome.tracking_attempted:
            continue
        if outcome.grouping is None or outcome.tracking_decision is None:
            raise PoseEvidenceError(f"{field}.sample_outcomes[{index}] lacks replayable tracking evidence")
        try:
            expected = tracker.select(
                outcome.grouping,
                image_size=(1, 1),
                lineage=outcome.lineage,
            )
        except (TypeError, ValueError) as exc:
            raise PoseEvidenceError(
                f"{field}.sample_outcomes[{index}] cannot be replayed by the deterministic tracker"
            ) from exc
        if outcome.tracking_decision != expected:
            raise PoseEvidenceError(
                f"{field}.sample_outcomes[{index}] tracking decision does not match deterministic tracker replay"
            )


def _rehydrate_recording(value: object, *, field: str) -> RecordingPoseFeasibility:
    row = _strict_mapping(
        value,
        field=field,
        keys={
            "recording_id",
            "policy_id",
            "sampled_frame_count",
            "inferred_frame_count",
            "detected_frame_count",
            "selected_frame_count",
            "coverage",
            "visibility_quantiles",
            "missing_landmark_rate",
            "landmark_denominator",
            "framing_failure_count",
            "framing_failure_rate",
            "framing_denominator",
            "ambiguity_count",
            "tracking_decision_count",
            "ambiguity_denominator",
            "ambiguity_rate",
            "raw_multi_hypothesis_frame_count",
            "distinct_multi_group_frame_count",
            "legacy_raw_hypothesis_excess_count",
            "inference_timing_ms",
            "source_fingerprint",
            "track_ids",
            "sample_lineage",
            "diagnostics",
            "overlays",
            "sample_outcomes",
            "ambiguity_events",
        },
    )
    if row["policy_id"] != POSE_FEASIBILITY_POLICY_ID:
        raise PoseEvidenceError(f"{field} policy is not audit-only")
    outcomes_rows = _strict_list(row["sample_outcomes"], field=f"{field}.sample_outcomes")
    events_rows = _strict_list(row["ambiguity_events"], field=f"{field}.ambiguity_events")
    outcomes = tuple(
        _rehydrate_outcome(item, field=f"{field}.sample_outcomes[{index}]")
        for index, item in enumerate(outcomes_rows)
    )
    events = tuple(
        _rehydrate_event(item, field=f"{field}.ambiguity_events[{index}]")
        for index, item in enumerate(events_rows)
    )
    visibility = row["visibility_quantiles"]
    timing = row["inference_timing_ms"]
    source_fingerprint = row["source_fingerprint"]
    lineage_rows = row["sample_lineage"]
    diagnostics = row["diagnostics"]
    track_ids = row["track_ids"]
    overlays = row["overlays"]
    if not isinstance(visibility, Mapping) or not isinstance(timing, Mapping) or not isinstance(source_fingerprint, Mapping):
        raise PoseEvidenceError(f"{field} compact mappings are invalid")
    source_fingerprint = _rehydrate_source_fingerprint(
        source_fingerprint,
        field=f"{field}.source_fingerprint",
        expected_recording_id=row["recording_id"] if isinstance(row["recording_id"], str) else None,
    )
    if not isinstance(lineage_rows, list) or not isinstance(diagnostics, list) or not isinstance(track_ids, list) or not isinstance(overlays, list):
        raise PoseEvidenceError(f"{field} compact arrays are invalid")
    if any(not isinstance(item, Mapping) for item in lineage_rows):
        raise PoseEvidenceError(f"{field}.sample_lineage is invalid")
    lineage_keys = {
        "sample_index",
        "bag_timestamp_ns",
        "header_timestamp_ns",
        "topic",
        "message_index",
        "frame_index",
        "stride",
    }
    if any(set(item) != lineage_keys for item in lineage_rows):
        raise PoseEvidenceError(f"{field}.sample_lineage schema is invalid")
    if tuple(item["sample_index"] for item in lineage_rows) != tuple(range(len(lineage_rows))):
        raise PoseEvidenceError(f"{field}.sample_lineage indexes are not canonical")
    if set(visibility) != {"q10", "q50", "q90"} or set(timing) != {"min", "median", "mean", "max"}:
        raise PoseEvidenceError(f"{field} quantiles/timing schema is invalid")
    if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))) for value in (*visibility.values(), *timing.values())):
        raise PoseEvidenceError(f"{field} quantiles/timing contain non-finite values")
    if any(value is not None and not 0.0 <= float(value) <= 1.0 for value in visibility.values()):
        raise PoseEvidenceError(f"{field} visibility quantiles are outside [0, 1]")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in track_ids):
        raise PoseEvidenceError(f"{field}.track_ids is invalid")
    if any(not isinstance(item, str) or not item for item in diagnostics):
        raise PoseEvidenceError(f"{field}.diagnostics is invalid")
    compact_overlays = tuple(
        _rehydrate_compact_overlay(item, field=f"{field}.overlays[{index}]")
        for index, item in enumerate(overlays)
    )
    count_values = {
        name: row[name]
        for name in (
            "sampled_frame_count",
            "inferred_frame_count",
            "detected_frame_count",
            "selected_frame_count",
            "landmark_denominator",
            "framing_failure_count",
            "framing_denominator",
            "ambiguity_count",
            "tracking_decision_count",
            "ambiguity_denominator",
            "raw_multi_hypothesis_frame_count",
            "distinct_multi_group_frame_count",
            "legacy_raw_hypothesis_excess_count",
        )
    }
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in count_values.values()):
        raise PoseEvidenceError(f"{field} counts are invalid")
    sampled = count_values["sampled_frame_count"]
    inferred = count_values["inferred_frame_count"]
    detected = count_values["detected_frame_count"]
    selected = count_values["selected_frame_count"]
    if inferred > sampled or detected > inferred or selected > detected:
        raise PoseEvidenceError(f"{field} count relationship is invalid")
    expected_inferred = len(outcomes)
    expected_detected = sum(
        item.grouping is not None and item.raw_hypothesis_count > 0 for item in outcomes
    )
    expected_selected = sum(
        item.tracking_decision is not None and item.tracking_decision.status == "selected"
        for item in outcomes
    )
    expected_track_ids = tuple(
        item.tracking_decision.track_id
        for item in outcomes
        if item.tracking_decision is not None
        and item.tracking_decision.status == "selected"
        and item.tracking_decision.track_id is not None
    )
    if inferred != expected_inferred or detected != expected_detected or selected != expected_selected:
        raise PoseEvidenceError(f"{field} inferred/detected/selected counts do not match outcomes")
    if tuple(track_ids) != expected_track_ids:
        raise PoseEvidenceError(f"{field}.track_ids do not match selected outcomes")
    expected_excess = sum(max(item.raw_hypothesis_count - 1, 0) for item in outcomes)
    if count_values["legacy_raw_hypothesis_excess_count"] != expected_excess:
        raise PoseEvidenceError(f"{field} raw hypothesis excess count does not match outcomes")
    if count_values["landmark_denominator"] != selected * LANDMARK_COUNT:
        raise PoseEvidenceError(f"{field} landmark denominator is invalid")
    if count_values["framing_denominator"] != selected or count_values["framing_failure_count"] > selected:
        raise PoseEvidenceError(f"{field} framing denominator is invalid")
    expected_coverage = selected / sampled if sampled else 0.0
    coverage = row["coverage"]
    if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not math.isfinite(float(coverage)) or not math.isclose(float(coverage), expected_coverage, rel_tol=1e-12, abs_tol=1e-12):
        raise PoseEvidenceError(f"{field} coverage does not match selected/sample counts")
    for name in ("missing_landmark_rate", "framing_failure_rate"):
        rate = row[name]
        if rate is not None and (isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)) or not 0 <= float(rate) <= 1):
            raise PoseEvidenceError(f"{field}.{name} is invalid")
    framing_rate = row["framing_failure_rate"]
    expected_framing_rate = (
        count_values["framing_failure_count"] / count_values["framing_denominator"]
        if count_values["framing_denominator"]
        else None
    )
    if expected_framing_rate is None:
        if framing_rate is not None:
            raise PoseEvidenceError(f"{field}.framing_failure_rate must be null for an empty denominator")
    elif framing_rate is None or not math.isclose(float(framing_rate), expected_framing_rate, rel_tol=1e-12, abs_tol=1e-12):
        raise PoseEvidenceError(f"{field}.framing_failure_rate does not match its denominator")
    ambiguity_rate = row["ambiguity_rate"]
    if ambiguity_rate is not None and (
        isinstance(ambiguity_rate, bool)
        or not isinstance(ambiguity_rate, (int, float))
        or not math.isfinite(float(ambiguity_rate))
        or not 0.0 <= float(ambiguity_rate) <= 1.0
    ):
        raise PoseEvidenceError(f"{field}.ambiguity_rate is invalid")
    try:
        recording = RecordingPoseFeasibility(
            recording_id=row["recording_id"],
            sampled_frame_count=sampled,
            inferred_frame_count=inferred,
            detected_frame_count=detected,
            selected_frame_count=selected,
            coverage=coverage,
            visibility_quantiles=dict(visibility),
            missing_landmark_rate=row["missing_landmark_rate"],
            landmark_denominator=count_values["landmark_denominator"],
            framing_failure_count=count_values["framing_failure_count"],
            framing_failure_rate=row["framing_failure_rate"],
            framing_denominator=count_values["framing_denominator"],
            ambiguity_count=count_values["ambiguity_count"],
            background_event_count=count_values["legacy_raw_hypothesis_excess_count"],
            inference_timing_ms=dict(timing),
            source_fingerprint=dict(source_fingerprint),
            track_ids=tuple(track_ids),
            sample_lineage=tuple(dict(item) if isinstance(item, Mapping) else item for item in lineage_rows),
            diagnostics=tuple(diagnostics),
            overlays=compact_overlays,
            tracking_decision_count=count_values["tracking_decision_count"],
            ambiguity_denominator=count_values["ambiguity_denominator"],
            ambiguity_rate=row["ambiguity_rate"],
            raw_multi_hypothesis_frame_count=count_values["raw_multi_hypothesis_frame_count"],
            distinct_multi_group_frame_count=count_values["distinct_multi_group_frame_count"],
            sample_outcomes=outcomes,
            ambiguity_events=events,
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError(f"{field} recording evidence is invalid") from exc
    _validate_tracking_sequence(recording, field=field)
    return recording


_SCHEMA2_BOOLEAN_EXTENSIONS = (
    "invalidated",
    "tracker_invalidated",
    "new_bounded_feasibility_pass_required",
)


def _schema2_source_invalid(payload: Mapping[str, object]) -> bool:
    """Return the validated invalid/provisional state for a schema-v2 report."""

    status = payload.get("measurement_status", "measured_only")
    if not isinstance(status, str) or not status.strip():
        raise PoseEvidenceError("schema-v2 measurement_status is invalid")
    flags: list[bool] = []
    for name in _SCHEMA2_BOOLEAN_EXTENSIONS:
        if name not in payload:
            flags.append(False)
            continue
        value = payload[name]
        # ``bool`` is deliberately exact: JSON 0/1 must not become a policy
        # flag through Python's int-is-bool relationship.
        if type(value) is not bool:
            raise PoseEvidenceError(f"schema-v2 {name} must be a boolean")
        flags.append(value)
    warning = payload.get("warning")
    if warning is not None and (not isinstance(warning, str) or not warning.strip()):
        raise PoseEvidenceError("schema-v2 warning must be a non-empty string")
    status_invalid = "invalid" in status.strip().lower() or "provisional" in status.strip().lower()
    source_invalid = status_invalid or any(flags)
    if warning is not None and not source_invalid:
        raise PoseEvidenceError("schema-v2 warning requires an invalidated or provisional measurement")
    if any(flags) and not status_invalid:
        raise PoseEvidenceError("schema-v2 invalidation flags require an invalidated/provisional status")
    return source_invalid


def _rehydrate_schema2_result(
    payload: Mapping[str, object],
) -> tuple[PoseFeasibilityResult, dict[str, object]]:
    required = {
        "schema_version",
        "policy_id",
        "run_id",
        "catalog_generation_token",
        "recording_ids",
        "decision",
        "decision_basis",
        "model",
        "source_fingerprints",
        "recordings",
        "diagnostics",
        "measurement_status",
        "valid_for_full_extraction",
        "estimator_lifecycle",
        "report_published_after_all_estimator_closes",
    }
    extension_keys = {
        "invalidated",
        "tracker_invalidated",
        "new_bounded_feasibility_pass_required",
        "warning",
    }
    if set(payload) - (required | {"generation_token"} | extension_keys) or not required <= set(payload):
        raise PoseEvidenceError("schema-v2 payload has an incomplete or unknown top-level schema")
    _schema2_source_invalid(payload)
    if payload["schema_version"] != POSE_FEASIBILITY_SCHEMA_VERSION or payload["policy_id"] != POSE_FEASIBILITY_POLICY_ID:
        raise PoseEvidenceError("unsupported or non-audit schema-v2 payload")
    if not isinstance(payload["run_id"], str) or not payload["run_id"].strip() or "/" in payload["run_id"] or "\\" in payload["run_id"]:
        raise PoseEvidenceError("schema-v2 run_id is not a safe identifier")
    if not isinstance(payload["catalog_generation_token"], str) or not payload["catalog_generation_token"].strip():
        raise PoseEvidenceError("schema-v2 catalog generation token is invalid")
    if payload["decision"] is not None or payload["valid_for_full_extraction"] is not False:
        raise PoseEvidenceError("schema-v2 measurement cannot carry a decision or extraction authorization")
    if payload["measurement_status"] != "measured_only":
        if not isinstance(payload["measurement_status"], str) or not payload["measurement_status"].strip():
            raise PoseEvidenceError("schema-v2 measurement_status is invalid")
    if payload["report_published_after_all_estimator_closes"] is not True:
        raise PoseEvidenceError("schema-v2 publication did not wait for estimator closes; generation token rejected")
    recording_ids = payload["recording_ids"]
    recordings_rows = payload["recordings"]
    if not isinstance(recording_ids, list) or not isinstance(recordings_rows, list) or len(recording_ids) != len(recordings_rows):
        raise PoseEvidenceError("schema-v2 recording membership is incomplete")
    try:
        for item in recording_ids:
            _validate_recording_id(item)
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError("schema-v2 recording IDs are invalid") from exc
    recordings = tuple(
        _rehydrate_recording(item, field=f"recordings[{index}]")
        for index, item in enumerate(recordings_rows)
    )
    if not recordings:
        raise PoseEvidenceError("schema-v2 recordings are empty")
    if tuple(item.recording_id for item in recordings) != tuple(recording_ids):
        raise PoseEvidenceError("schema-v2 recording order or identity does not match")
    lifecycle_rows = _strict_list(payload["estimator_lifecycle"], field="estimator_lifecycle")
    if not lifecycle_rows:
        raise PoseEvidenceError("schema-v2 estimator lifecycle is empty")
    if len(lifecycle_rows) != len(recordings):
        raise PoseEvidenceError("schema-v2 estimator lifecycle does not cover recordings exactly")
    lifecycle: list[EstimatorLifecycle] = []
    for index, item in enumerate(lifecycle_rows):
        row = _strict_mapping(
            item,
            field=f"estimator_lifecycle[{index}]",
            keys={
                "recording_id",
                "estimator_instance_id",
                "creation_status",
                "close_attempted",
                "close_succeeded",
                "close_error_code",
                "publication_waited_for_close",
            },
        )
        try:
            lifecycle.append(EstimatorLifecycle(**row))
        except (TypeError, ValueError) as exc:
            raise PoseEvidenceError(f"estimator_lifecycle[{index}] is invalid") from exc
        if lifecycle[-1].creation_status != "created" or not lifecycle[-1].close_succeeded or not lifecycle[-1].publication_waited_for_close:
            raise PoseEvidenceError("schema-v2 lifecycle rows must close successfully before publication")
        if lifecycle[-1].recording_id not in recording_ids:
            raise PoseEvidenceError("schema-v2 lifecycle recording is unknown")
    lifecycle_recording_ids = tuple(item.recording_id for item in lifecycle)
    if lifecycle_recording_ids != tuple(recording_ids):
        raise PoseEvidenceError("schema-v2 estimator lifecycle recording coverage/order is invalid")
    if len(set(lifecycle_recording_ids)) != len(lifecycle_recording_ids):
        raise PoseEvidenceError("schema-v2 estimator lifecycle recording IDs are duplicated")
    lifecycle_instance_ids = tuple(item.estimator_instance_id for item in lifecycle)
    if len(set(lifecycle_instance_ids)) != len(lifecycle_instance_ids):
        raise PoseEvidenceError("schema-v2 estimator lifecycle instance IDs are duplicated")
    diagnostics = payload["diagnostics"]
    decision_basis = payload["decision_basis"]
    source_fingerprints = payload["source_fingerprints"]
    if not isinstance(diagnostics, list) or any(not isinstance(item, str) or not item for item in diagnostics):
        raise PoseEvidenceError("schema-v2 diagnostics are invalid")
    if not isinstance(decision_basis, list) or any(not isinstance(item, str) or not item for item in decision_basis):
        raise PoseEvidenceError("schema-v2 decision_basis is invalid")
    if not isinstance(source_fingerprints, list) or len(source_fingerprints) != len(recordings):
        raise PoseEvidenceError("schema-v2 source fingerprints are incomplete")
    parsed_source_fingerprints = tuple(
        _rehydrate_source_fingerprint(
            item,
            field=f"source_fingerprints[{index}]",
            expected_recording_id=recording.recording_id,
        )
        for index, (item, recording) in enumerate(zip(source_fingerprints, recordings, strict=True))
    )
    if tuple(recording.source_fingerprint for recording in recordings) != parsed_source_fingerprints:
        raise PoseEvidenceError("schema-v2 source fingerprints do not match recording evidence")
    if not isinstance(payload["model"], Mapping) or set(payload["model"]) != {"id", "version", "sha256"}:
        raise PoseEvidenceError("schema-v2 model metadata is invalid")
    model = payload["model"]
    if any(not isinstance(model[key], str) or not model[key].strip() for key in ("id", "version", "sha256")):
        raise PoseEvidenceError("schema-v2 model metadata is invalid")
    try:
        result = PoseFeasibilityResult(
            run_id=payload["run_id"],
            catalog_generation_token=payload["catalog_generation_token"],
            recording_ids=tuple(recording_ids),
            recordings=recordings,
            decision=None,
            decision_basis=tuple(decision_basis),
            model_id=model["id"],
            model_version=model["version"],
            model_sha256=model["sha256"],
            source_fingerprints=parsed_source_fingerprints,
            diagnostics=tuple(diagnostics),
            measurement_status=payload["measurement_status"],
            valid_for_full_extraction=False,
            policy_id=payload["policy_id"],
            estimator_lifecycle=tuple(lifecycle),
            report_published_after_all_estimator_closes=True,
        )
    except (TypeError, ValueError) as exc:
        raise PoseEvidenceError("schema-v2 result contract is invalid") from exc
    projection = json.loads(
        json.dumps(generation_projection(result), ensure_ascii=False, sort_keys=True, allow_nan=False)
    )
    expected_projection = {key: payload[key] for key in required}
    if projection != expected_projection:
        raise PoseEvidenceError("schema-v2 payload does not exactly match its canonical projection")
    return result, projection


def _rehydrate_schema2_projection(payload: Mapping[str, object]) -> dict[str, object]:
    """Rehydrate and return the canonical schema-v2 generation projection."""

    _result, projection = _rehydrate_schema2_result(payload)
    return projection


def _validate_v2_payload(payload: Mapping[str, object]) -> None:
    _rehydrate_schema2_projection(payload)


def verify_pose_generation(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Validate a compact report and verify its schema-specific generation token."""

    if not isinstance(payload, Mapping):
        raise PoseEvidenceError("pose feasibility report payload is not an object")
    stored_token = payload.get("generation_token")
    if not isinstance(stored_token, str) or re.fullmatch(r"[0-9a-fA-F]{64}", stored_token) is None:
        raise PoseEvidenceError("pose feasibility report generation token is missing")
    schema_version = payload.get("schema_version")
    if schema_version == POSE_FEASIBILITY_SCHEMA_VERSION:
        # Rehydrate and reproject before consulting the caller-supplied token;
        # a token recomputed over a semantically false payload cannot bypass
        # the immutable evidence contracts.
        _validate_v2_payload(payload)
    elif schema_version not in {1}:
        raise PoseEvidenceError("unsupported pose feasibility schema version")
    token_payload = {key: value for key, value in payload.items() if key != "generation_token"}
    expected_token = _generation_token_for_payload(token_payload)
    if expected_token != stored_token:
        raise PoseEvidenceError("pose feasibility report generation token integrity check failed")
    # Historical schema-v1 reports retain their original canonical payload;
    # schema-v2 was already rehydrated above before token verification.
    return dict(payload)


def verify_pose_generation_pair(
    report_path: Path,
    *,
    approved_root: Path | None = None,
    generation_root: Path | None = None,
) -> Mapping[str, object]:
    """Verify one complete, owned schema-v2 JSON/Markdown generation pair.

    ``approved_root`` is supplied by the latest-generation resolver.  Direct
    callers may instead pass ``generation_root``; without either argument the
    normal ``<root>/generations/<run-id>`` shape is inferred from the report
    path.  Schema-v1 reports intentionally skip generation ownership and
    Markdown requirements so the historical decision-only path remains
    compatible.
    """

    source = Path(report_path)
    if source.name != "pose_feasibility.json":
        raise PoseEvidenceError("pose feasibility report basename must be pose_feasibility.json")
    if source.is_symlink():
        raise PoseEvidenceError("pose feasibility report must not be a symlink")
    try:
        loaded = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PoseEvidenceError("pose feasibility report could not be loaded") from exc
    payload = verify_pose_generation(loaded)
    if payload.get("schema_version") != POSE_FEASIBILITY_SCHEMA_VERSION:
        return payload

    generation = source.parent
    if generation.is_symlink() or not generation.is_dir():
        raise PoseEvidenceError("schema-v2 report is not in an owned generation directory")
    resolved_generation = generation.resolve()
    if generation_root is not None:
        try:
            expected_generation = Path(generation_root).resolve()
        except OSError as exc:
            raise PoseEvidenceError("schema-v2 generation root is invalid") from exc
        if resolved_generation != expected_generation:
            raise PoseEvidenceError("schema-v2 report is outside the supplied generation root")
    elif approved_root is not None:
        expected_parent_path = Path(approved_root) / "generations"
        if expected_parent_path.is_symlink():
            raise PoseEvidenceError("schema-v2 generation parent must not be a symlink")
        expected_parent = expected_parent_path.resolve()
        if generation.parent.is_symlink():
            raise PoseEvidenceError("schema-v2 generation parent must not be a symlink")
        if resolved_generation.parent != expected_parent:
            raise PoseEvidenceError("schema-v2 report is outside the approved generation root")
    elif generation.parent.is_symlink() or resolved_generation.parent.name != "generations":
        raise PoseEvidenceError("schema-v2 report is not beneath a generations directory")

    if payload.get("run_id") != generation.name:
        raise PoseEvidenceError("schema-v2 report run_id does not match its generation directory")
    marker = generation / _GENERATION_OWNER_MARKER
    if marker.is_symlink() or not marker.is_file():
        raise PoseEvidenceError("schema-v2 generation ownership marker is missing")
    try:
        owner = marker.read_text(encoding="ascii")
    except (OSError, UnicodeError) as exc:
        raise PoseEvidenceError("schema-v2 generation ownership marker is invalid") from exc
    if re.fullmatch(r"[0-9]+:[0-9]+:[0-9a-f]{32}", owner) is None:
        raise PoseEvidenceError("schema-v2 generation ownership marker is invalid")

    markdown = generation / "pose_feasibility.md"
    if markdown.is_symlink() or not markdown.is_file():
        raise PoseEvidenceError("schema-v2 Markdown report is missing")
    try:
        markdown_bytes = markdown.read_bytes()
    except (OSError, UnicodeError) as exc:
        raise PoseEvidenceError("schema-v2 Markdown report could not be loaded") from exc
    _rehydrated_result, _projection = _rehydrate_schema2_result(payload)
    expected_markdown_bytes = _markdown_report(
        _rehydrated_result,
        generation_token=str(payload["generation_token"]),
    ).encode("utf-8")
    if markdown_bytes != expected_markdown_bytes:
        raise PoseEvidenceError("schema-v2 Markdown does not exactly match the verified JSON generation")
    markdown_lines = markdown_bytes.decode("utf-8").splitlines()
    required_markers = (
        ("policy_id", f"- policy_id: `{payload.get('policy_id')}`"),
        ("schema_version", f"- Schema version: `{payload.get('schema_version')}`"),
        ("run_id", f"- Run ID: `{payload.get('run_id')}`"),
        ("generation_token", f"- Report generation token: `{payload.get('generation_token')}`"),
        (
            "publication",
            "- Report published after all estimator closes: `true`",
        ),
    )
    for label, expected in required_markers:
        prefix = expected.split(":", 1)[0] + ":"
        matching = [line for line in markdown_lines if line.startswith(prefix)]
        if matching != [expected]:
            raise PoseEvidenceError(f"schema-v2 Markdown {label} marker does not match JSON")
    return payload


def latest_pose_feasibility_report(output_root: Path) -> Path:
    """Resolve the newest schema-v2 generation without touching schema-v1 files."""

    root = Path(output_root)
    historical = root / "pose_feasibility.json"
    generations = root / "generations"
    valid_generations: list[tuple[str, int, Path]] = []
    if generations.is_dir() and not generations.is_symlink():
        try:
            generation_dirs = tuple(
                path
                for path in generations.iterdir()
                if path.is_dir() and not path.name.startswith(".")
            )
        except OSError:
            generation_dirs = ()
        for generation_dir in generation_dirs:
            report = generation_dir / "pose_feasibility.json"
            if not report.is_file():
                continue
            try:
                verified = verify_pose_generation_pair(report, approved_root=root)
                if verified.get("schema_version") != POSE_FEASIBILITY_SCHEMA_VERSION:
                    continue
                if verified.get("run_id") != generation_dir.name:
                    continue
                timestamp = report.stat().st_mtime_ns
            except (OSError, json.JSONDecodeError, AttributeError, PoseEvidenceError):
                continue
            valid_generations.append((generation_dir.name, timestamp, report))
    if valid_generations:
        # Run IDs are timestamped and collision-safe; mtime is a deterministic
        # tie-breaker for synthetic fixtures with identical names.
        return max(valid_generations, key=lambda item: (item[0], item[1]))[2]
    if historical.is_file():
        return historical
    raise PoseEvidenceError("pose feasibility report could not be found")


def pose_feasibility_to_dict(result: PoseFeasibilityResult) -> dict[str, object]:
    """Serialize a result without exposing absolute artifact paths."""

    return _result_payload(result)


def record_pose_feasibility_decision(
    report_path: Path,
    decision: DecisionKind,
    *,
    rationale: str,
    decision_path: Path | None = None,
) -> Path:
    """Record an explicit gate decision without opening models or recordings."""

    if decision not in {"proceed", "adjust_tracking", "change_baseline"}:
        raise ValueError("decision must be proceed, adjust_tracking, or change_baseline")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("rationale must be a non-empty free-text explanation")
    source = Path(report_path)
    payload = verify_pose_generation_pair(source)
    stored_token = str(payload["generation_token"])
    schema2_generation = payload.get("schema_version") == POSE_FEASIBILITY_SCHEMA_VERSION
    source_status = payload.get("measurement_status", "measured_only")
    if not isinstance(source_status, str):
        raise ValueError("pose feasibility report measurement_status is invalid")
    normalized_status = source_status.strip().lower()
    source_invalid = (
        _schema2_source_invalid(payload)
        if schema2_generation
        else (
            "invalid" in normalized_status
            or "provisional" in normalized_status
            or payload.get("invalidated") is True
            or payload.get("tracker_invalidated") is True
            or payload.get("new_bounded_feasibility_pass_required") is True
        )
    )
    if decision == "proceed" and source_invalid:
        raise ValueError(
            "cannot record proceed from an invalidated/provisional pose feasibility report"
        )
    primary_destination = source.with_name("decision.json")
    requested_destination = Path(decision_path) if decision_path is not None else primary_destination
    if schema2_generation:
        # A schema-v2 decision is part of the verified generation directory;
        # aliases at the historical root or elsewhere would make the audit
        # decision ambiguous and could overwrite unrelated files.
        if ".." in requested_destination.parts:
            raise PoseEvidenceError("schema-v2 decision path must not contain traversal")
        try:
            requested_resolved = requested_destination.resolve()
            primary_resolved = primary_destination.resolve()
        except OSError as exc:
            raise PoseEvidenceError("schema-v2 decision path is invalid") from exc
        if requested_resolved != primary_resolved:
            raise PoseEvidenceError(
                "schema-v2 decision path must be the verified generation decision.json sibling"
            )
    else:
        try:
            requested_destination.resolve().relative_to(source.resolve().parent)
        except ValueError as exc:
            raise PoseEvidenceError("decision path must be contained beside the measurement report") from exc
    evidence = []
    for item in payload.get("recordings", ()):
        if isinstance(item, Mapping):
            evidence.append(
                {
                    "recording_id": item.get("recording_id"),
                    "coverage": item.get("coverage"),
                    "ambiguity_count": item.get("ambiguity_count"),
                    "missing_landmark_rate": item.get("missing_landmark_rate"),
                    "framing_failure_rate": item.get("framing_failure_rate"),
                }
            )
    decision_payload = {
        "schema_version": payload.get("schema_version", 1),
        "run_id": payload.get("run_id"),
        "catalog_generation_token": payload.get("catalog_generation_token"),
        "measurement_generation_token": stored_token,
        "measurement_status": source_status if source_invalid else "measured_only",
        "decision": decision,
        "rationale": rationale.strip(),
        "valid_for_full_extraction": decision == "proceed" if not source_invalid else False,
        "recording_ids": payload.get("recording_ids", []),
        "evidence": evidence,
    }
    if payload.get("schema_version") == POSE_FEASIBILITY_SCHEMA_VERSION:
        decision_payload["policy_id"] = payload.get("policy_id", POSE_FEASIBILITY_POLICY_ID)
    if source_invalid:
        decision_payload["new_bounded_feasibility_pass_required"] = True
        warning = payload.get("warning")
        if isinstance(warning, str) and warning.strip():
            decision_payload["warning"] = warning
        else:
            decision_payload["warning"] = (
                "The source pose feasibility report is invalid or provisional; a new bounded feasibility pass is required."
            )
    primary_destination.parent.mkdir(parents=True, exist_ok=True)
    with primary_destination.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(decision_payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    if requested_destination.resolve() == primary_destination.resolve():
        return primary_destination
    requested_destination.parent.mkdir(parents=True, exist_ok=True)
    with requested_destination.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(decision_payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return requested_destination


def _markdown_report(
    result: PoseFeasibilityResult,
    *,
    generation_token: str | None = None,
) -> str:
    projection = generation_projection(result)
    rendered_generation_token = result.generation_token if generation_token is None else generation_token
    lines = [
        "# Pose feasibility",
        "",
        f"- policy_id: `{projection['policy_id']}`",
        f"- Schema version: `{projection['schema_version']}`",
        f"- Run ID: `{projection['run_id']}`",
        f"- Catalog generation token: `{projection['catalog_generation_token']}`",
        f"- Report generation token: `{rendered_generation_token}`",
        f"- Model: `{projection['model']['id']}` ({projection['model']['version']})",
        f"- Model SHA256: `{projection['model']['sha256']}`",
        f"- Measurement status: `{projection['measurement_status']}`",
        f"- Valid for full extraction: `{str(projection['valid_for_full_extraction']).lower()}`",
        f"- Estimator lifecycle rows: `{len(projection['estimator_lifecycle'])}`",
        "- Report published after all estimator closes: `"
        f"{str(projection['report_published_after_all_estimator_closes']).lower()}`",
        "- Decision: `unrecorded; explicit reviewer decision required`",
        "",
        "This is a bounded pose-model feasibility measurement; it makes no performer-identity or quality claim.",
        "",
        "| Recording | Sampled | Inferred | Detected | Tracking decisions | Coverage | Missing landmarks (selected denominator) | Framing failures (selected denominator) | Ambiguous frames | Ambiguity rate (decision denominator) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in result.recordings:
        lines.append(
            f"| `{item.recording_id}` | {item.sampled_frame_count} | {item.inferred_frame_count} "
            f"| {item.detected_frame_count} | {item.tracking_decision_count} | {item.coverage:.3f} "
            f"| {_format_number(item.missing_landmark_rate)} ({item.landmark_denominator}) "
            f"| {item.framing_failure_count} ({_format_number(item.framing_failure_rate)}; {item.framing_denominator}) "
            f"| {item.ambiguity_count} | {_format_number(item.ambiguity_rate)} ({item.ambiguity_denominator}) |"
        )
    lines.extend(("", "## Hypothesis and group counts", ""))
    for item in result.recordings:
        lines.append(
            f"- `{item.recording_id}`: raw multi-hypothesis frames "
            f"`{item.raw_multi_hypothesis_frame_count}`; distinct multi-group frames "
            f"`{item.distinct_multi_group_frame_count}`."
        )
    lines.extend(("", "Ambiguity rate uses the explicit tracking-decision denominator; `unavailable` means no tracking decision was attempted.", ""))
    lines.extend(("", "## Visibility quantiles", ""))
    quantiles = result.visibility_quantiles
    lines.append(
        "- q10: `{}`; q50: `{}`; q90: `{}`".format(
            _format_number(quantiles.get("q10")),
            _format_number(quantiles.get("q50")),
            _format_number(quantiles.get("q90")),
        )
    )
    lines.extend(("", "## Decision gate", "", "Measurements are reported without an automatic threshold or recommendation.", "An explicit reviewer decision and free-text rationale are required before extraction.", ""))
    if result.diagnostics:
        lines.extend(("## Diagnostics", "", *[f"- `{value}`" for value in result.diagnostics], ""))
    return "\n".join(lines)


def _format_number(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.3f}"


def _connection_value(value: object, name: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _validate_recording_id(value: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or Path(value).is_absolute():
        raise ValueError("recording_id must be a safe relative identifier")
    if "/" in value or "\\" in value or ".." in Path(value).parts:
        raise ValueError("recording_id must not contain path traversal")
    return value


def _project_root(catalog: CatalogResult, output_root: Path | None = None) -> Path | None:
    if catalog.json_path is not None:
        return catalog.json_path.resolve().parent.parent
    if output_root is not None:
        return output_root.resolve().parent
    return None


def _validate_output_root(catalog: CatalogResult, output_root: Path) -> Path:
    destination = output_root.resolve()
    project_root = _project_root(catalog, destination)
    if project_root is not None:
        try:
            destination.relative_to(project_root)
        except ValueError as exc:
            raise PoseEvidenceError("pose feasibility output root must be contained under the project root") from exc
    for entry in catalog.entries:
        _validate_recording_id(entry.recording_id)
    return destination


def _is_color_topic(topic: str) -> bool:
    lowered = topic.casefold()
    return "color" in lowered or "rgb" in lowered


def _topic_and_bounds(entry: CatalogEntry) -> tuple[str, int | None, int | None, int | None]:
    structural = entry.structural
    if structural is None:
        return "", None, None, None
    candidates: list[tuple[str, int | None, int | None, int | None]] = []
    for connection in structural.connections:
        topic = str(_connection_value(connection, "topic", ""))
        msgtype = str(_connection_value(connection, "msgtype", ""))
        if msgtype not in _IMAGE_TYPES and not msgtype.endswith("/Image"):
            continue
        values = (
            topic,
            _optional_int(_connection_value(connection, "start_ns")),
            _optional_int(_connection_value(connection, "end_ns")),
            _optional_int(_connection_value(connection, "count")),
        )
        if _is_color_topic(topic):
            candidates.append(values)
    selected = sorted(candidates, key=lambda value: value[0])
    if not selected:
        return "", _optional_int(structural.start_ns), _optional_int(structural.end_ns), None
    topic, start, end, count = selected[0]
    if start is None:
        start = _optional_int(structural.start_ns)
    if end is None:
        end = _optional_int(structural.end_ns)
    return topic, start, end, count


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _sample_frames(
    entry: CatalogEntry,
    *,
    frame_iterator: FrameIterator,
    max_frames: int,
) -> tuple[FrameObservation, ...]:
    topic, start_ns, end_ns, count = _topic_and_bounds(entry)
    if not topic:
        raise ValueError(f"recording has no structurally identified RGB/color topic: {entry.recording_id}")
    if start_ns is None or end_ns is None or start_ns > end_ns:
        return ()
    # ``iter_ros_frames`` applies stride before decoding, so this keeps real
    # inference and retained RGB observations bounded even for long bags.
    stride = max(1, math.ceil(count / max_frames)) if count and count > 0 else 1
    values = frame_iterator(
        entry.source_bag,
        (topic,),
        start_ns=start_ns,
        end_ns=end_ns,
        stride=stride,
    )
    selected: list[FrameObservation] = []
    for frame in values:
        if frame.topic != topic:
            continue
        selected.append(frame)
        if len(selected) >= max_frames:
            break
    return tuple(selected)


def _visibility_values(pose: PoseFrame, selected_index: int | None = None) -> list[float]:
    values: list[float] = []
    people = pose.people if selected_index is None else tuple(
        person for person in pose.people if person.detection_index == selected_index
    )
    for person in people:
        for landmark in person.landmarks:
            if landmark.valid and landmark.visibility is not None and math.isfinite(landmark.visibility):
                values.append(min(1.0, max(0.0, float(landmark.visibility))))
    return values


def _quantiles(values: Sequence[float]) -> Mapping[str, float | None]:
    if not values:
        return {"q10": None, "q50": None, "q90": None}
    ordered = sorted(float(value) for value in values)

    def percentile(position: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        index = position * (len(ordered) - 1)
        lower = math.floor(index)
        upper = math.ceil(index)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)

    return {"q10": percentile(0.1), "q50": percentile(0.5), "q90": percentile(0.9)}


def _full_body_framing_failure(pose: PoseFrame, decision: TrackDecision) -> bool:
    if decision.status != "selected":
        return False
    person = decision.person
    if person is not None and not hasattr(person, "body_box"):
        raw_index = getattr(person, "raw_detection_index", None)
        person = next(
            (candidate for candidate in pose.people if candidate.detection_index == raw_index),
            None,
        )
    if person is None:
        return True
    left, top, right, bottom = person.body_box
    if pose.image_width > 0 and pose.image_height > 0 and max(abs(left), abs(top), abs(right), abs(bottom)) > 1.5:
        left /= pose.image_width
        right /= pose.image_width
        top /= pose.image_height
        bottom /= pose.image_height
    if right <= left or bottom <= top:
        return True
    if left < -0.02 or top < -0.02 or right > 1.02 or bottom > 1.02:
        return True
    required = (11, 12, 23, 24, 27, 28, 31, 32)
    by_index = {item.index: item for item in person.landmarks}
    return any(index not in by_index or not by_index[index].valid for index in required)


def _model_metadata(registry: RecordingRegistry, estimator: PoseEstimator) -> tuple[str, str, str]:
    model_path = getattr(estimator, "model_path", registry.pose_model)
    model_id = Path(model_path).name or "pose-model"
    model_sha256 = str(getattr(estimator, "model_sha256", registry.pose_model_sha256)).lower()
    model_version = str(
        getattr(estimator, "model_version", "")
        or getattr(estimator, "package_version", "")
        or _package_version("mediapipe")
    )
    return model_id, model_version or "unknown", model_sha256


def _verify_model_lineage(registry: RecordingRegistry, estimator: PoseEstimator) -> None:
    """Verify the configured model hash before any sampled inference."""

    model_path = Path(getattr(estimator, "model_path", registry.pose_model))
    expected = str(registry.pose_model_sha256).lower()
    if not model_path.exists():
        # A synthetic estimator may intentionally use an in-memory model; the
        # fake still records the configured checksum in its result metadata.
        return
    actual = fingerprint_file(model_path).sha256.lower()
    if actual != expected:
        raise RuntimeError("pose model fingerprint changed")
    observed = str(getattr(estimator, "model_sha256", expected)).lower()
    if observed and observed != actual:
        raise RuntimeError("pose model fingerprint changed")


def _package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unavailable"


def _overlay(
    frame: FrameObservation,
    decision: TrackDecision,
    destination: Path,
    transaction_output_root: Path | None = None,
    *,
    suppression_reason: str | None = None,
    people: Sequence[object] | None = None,
) -> OverlayDisposition:
    """Write one PNG overlay and return a disposition on every code path.

    ``transaction_output_root`` is the only root from which a written path is
    published.  The optional suppression reason is reserved for a future
    separately approved artifact policy; production currently requests every
    ambiguity overlay.
    """

    if suppression_reason is not None:
        return OverlayDisposition(
            "suppressed",
            None,
            None,
            suppression_reason,
            None,
            None,
            None,
        )
    try:
        destination = Path(destination)
        root = Path(transaction_output_root or destination.parent).resolve()
    except Exception as exc:
        return _failed_overlay("path_containment_failed", exc)
    try:
        destination.resolve().relative_to(root)
    except Exception:
        return _failed_overlay("path_containment_failed", ValueError("overlay destination is outside transaction root"))
    try:
        import numpy as np
        from PIL import Image, ImageDraw
    except Exception as exc:
        return _failed_overlay("image_library_unavailable", exc)
    try:
        values = np.asarray(frame.values)
        if values.ndim != 3 or values.shape[2] != 3:
            raise ValueError("RGB array must have shape (height, width, 3)")
        if frame.width <= 0 or frame.height <= 0:
            raise ValueError("RGB frame dimensions must be positive")
        if values.shape[0] != frame.height or values.shape[1] != frame.width:
            raise ValueError("RGB array dimensions do not match frame metadata")
    except Exception as exc:
        return _failed_overlay("malformed_rgb", exc)
    try:
        if values.dtype != np.uint8:
            values = np.clip(values, 0, 255).astype(np.uint8)
        image = Image.fromarray(values, mode="RGB")
        image.thumbnail((640, 640))
        draw = ImageDraw.Draw(image)
        scale_x = image.width / max(1, frame.width)
        scale_y = image.height / max(1, frame.height)

        # Grouped production decisions retain diagnostic candidates while
        # representative payloads carry drawable PersonPose boxes.  The tuple
        # compatibility path retains raw PersonPose candidates directly.
        people_by_index = {
            int(getattr(item, "detection_index")): item
            for item in (people or ())
            if hasattr(item, "detection_index") and hasattr(item, "body_box")
        }
        payloads = tuple(item for item in decision.representative_payloads if hasattr(item, "body_box"))
        if not payloads and people_by_index and decision.representative_diagnostics:
            payloads = tuple(
                people_by_index[item.raw_detection_index]
                for item in decision.representative_diagnostics
                if item.raw_detection_index in people_by_index
            )
        if not payloads:
            payloads = tuple(item for item in decision.candidates if hasattr(item, "body_box"))
        selected_person = decision.person
        if selected_person is not None and not hasattr(selected_person, "body_box"):
            selected_person = people_by_index.get(getattr(selected_person, "raw_detection_index", -1))
        if not payloads and selected_person is not None and hasattr(selected_person, "body_box"):
            payloads = (selected_person,)
        legacy_scores = dict(decision.legacy_candidate_scores)
        score_by_group = {score.group_id: float(score.total) for score in decision.scores}
        candidate_rows: list[dict[str, object]] = []
        for position, person in enumerate(payloads):
            left, top, right, bottom = person.body_box
            if max(abs(left), abs(top), abs(right), abs(bottom)) <= 1.5:
                left *= frame.width
                right *= frame.width
                top *= frame.height
                bottom *= frame.height
            draw.rectangle(
                (left * scale_x, top * scale_y, right * scale_x, bottom * scale_y),
                outline=(0, 255, 0)
                if selected_person is not None and person == selected_person
                else (255, 165, 0),
                width=max(1, int(round(2 * scale_x))),
            )
            raw_index = int(person.detection_index)
            score = legacy_scores.get(raw_index)
            if score is None and position < len(decision.scores):
                score = score_by_group.get(decision.scores[position].group_id)
            draw.text(
                (left * scale_x, max(0.0, top * scale_y - 12.0)),
                f"#{raw_index} {float(score or 0.0):.3f} {decision.status}",
                fill=(255, 255, 0),
            )
            candidate_rows.append(
                {
                    "detection_index": raw_index,
                    "score": None if score is None else float(score),
                    "status": decision.status,
                }
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="PNG", optimize=True)
        try:
            with destination.open("rb") as artifact:
                os.fsync(artifact.fileno())
        except OSError:
            pass
    except Exception as exc:
        return _failed_overlay("encoding_failed", exc)
    try:
        resolved_destination = destination.resolve()
        resolved_destination.relative_to(root)
        relative_path = resolved_destination.relative_to(root).as_posix()
        digest = fingerprint_file(resolved_destination).sha256
    except Exception as exc:
        return _failed_overlay("path_containment_failed", exc)
    return OverlayDisposition(
        "written",
        relative_path,
        digest,
        None,
        None,
        None,
        None,
        metadata={
            "frame_index": getattr(frame, "frame_index", None),
            "status": decision.status,
            "candidate_count": len(candidate_rows),
            "candidates": candidate_rows,
        },
    )


def _sanitize_overlay_message(message: str) -> str:
    text = str(message).replace("\\", "/")
    # Absolute drive/rooted paths can contain temporary directories, user
    # names, or environment data.  Preserve a useful error tail only.
    text = re.sub(r"[A-Za-z]:", "<drive>", text)
    text = re.sub(r"(?<![A-Za-z0-9])/(?:[^/]+/)*[^/]+", "<path>", text)
    return text[:240]


def _failed_overlay(error_code: str, exc: BaseException) -> OverlayDisposition:
    sanitized_message = _sanitize_overlay_message(str(exc)).strip()
    if not sanitized_message:
        sanitized_message = f"{error_code}:{type(exc).__name__}"
    return OverlayDisposition(
        "failed",
        None,
        None,
        None,
        error_code,
        type(exc).__name__,
        sanitized_message,
    )


def _not_requested_overlay(reason: str = "overlay_not_requested") -> OverlayDisposition:
    return OverlayDisposition("not_requested", None, None, reason, None, None, None)


def _source_gate(
    registry: RecordingRegistry,
    entry: CatalogEntry,
) -> FileFingerprint:
    if entry.fingerprint_before is None or entry.fingerprint_after is None:
        raise RuntimeError(f"catalog source fingerprints are incomplete: {entry.recording_id}")
    verify_unchanged(entry.fingerprint_before, entry.fingerprint_after)
    spec = next((value for value in registry.recordings if value.recording_id == entry.recording_id), None)
    if spec is None:
        raise ValueError(f"recording is absent from registry: {entry.recording_id}")
    if spec.source_bag.resolve() != entry.source_bag.resolve():
        raise ValueError(f"catalog source path does not match config: {entry.recording_id}")
    current = fingerprint_file(entry.source_bag)
    verify_unchanged(entry.fingerprint_after, current)
    if spec.expected_sha256 and current.sha256 != spec.expected_sha256:
        raise RuntimeError(f"current source fingerprint does not match expected: {entry.recording_id}")
    return current


def _source_after(entry: CatalogEntry, before: FileFingerprint) -> FileFingerprint:
    after = fingerprint_file(entry.source_bag)
    verify_unchanged(before, after)
    return after


def _prepare_pose_temp(path: Path, text: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".txn.tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


_ARTIFACT_OWNER_MARKER = ".pose-artifact-owner"


def _claim_artifact_root(artifact_root: Path, artifact_parent: Path) -> str:
    """Claim an allocated catalog run directory for this transaction.

    ``allocate_run_dir`` gives us an exclusive directory name, but cleanup
    must still prove that the directory is ours before removing it.  The
    random owner marker is written with exclusive creation and flushed before
    any work starts, so a foreign same-name directory or sentinel is never
    mistaken for a failed run's artifact root.
    """

    root = Path(artifact_root)
    parent = Path(artifact_parent)
    try:
        root.resolve().relative_to(parent.resolve())
    except (OSError, ValueError) as exc:
        raise PoseEvidenceError("pose feasibility artifact root escapes its approved parent") from exc
    if not root.is_dir():
        raise PoseEvidenceError("pose feasibility artifact root is not a directory")
    marker = root / _ARTIFACT_OWNER_MARKER
    owner = f"{os.getpid()}:{time.time_ns()}:{os.urandom(16).hex()}"
    try:
        with marker.open("x", encoding="ascii", newline="") as handle:
            handle.write(owner)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(root)
        _fsync_directory(parent)
    except OSError as exc:
        raise PoseEvidenceError("pose feasibility artifact ownership marker could not be written") from exc
    return owner


def _create_generation_transaction(output_root: Path, run_id: str) -> tuple[Path, Path, str]:
    """Create an exclusive generation directory and its non-overwriting target."""

    parent = Path(output_root) / "generations"
    parent.mkdir(parents=True, exist_ok=True)
    try:
        resolved_parent = parent.resolve()
        resolved_output = Path(output_root).resolve()
        resolved_parent.relative_to(resolved_output)
    except (OSError, ValueError) as exc:
        raise PoseEvidenceError("pose feasibility generation parent escapes the output root") from exc
    final_root = parent / run_id
    if final_root.exists():
        raise PoseEvidenceError("pose feasibility generation collision")
    try:
        temporary_root = Path(tempfile.mkdtemp(prefix=f".{run_id}.txn-", dir=parent))
    except OSError as exc:
        raise PoseEvidenceError("pose feasibility generation transaction could not be created") from exc
    marker = temporary_root / _GENERATION_OWNER_MARKER
    owner = f"{os.getpid()}:{time.time_ns()}:{os.urandom(16).hex()}"
    try:
        with marker.open("x", encoding="ascii", newline="\n") as handle:
            handle.write(owner)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        shutil.rmtree(temporary_root, ignore_errors=True)
        raise PoseEvidenceError("pose feasibility generation ownership marker could not be written") from exc
    return temporary_root, final_root, owner


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _publish_pose_pair(
    json_path: Path,
    json_text: str,
    markdown_path: Path,
    markdown_text: str,
    *,
    generation_token: str,
) -> tuple[Path, Path]:
    """Validate and replace a JSON/Markdown pair with owned rollback."""

    json_path = Path(json_path)
    markdown_path = Path(markdown_path)
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise PoseEvidenceError("pose JSON publication is not valid JSON") from exc
    verified = verify_pose_generation(parsed)
    if verified.get("generation_token") != generation_token:
        raise PoseEvidenceError("pose JSON and Markdown generation tokens do not match")
    required_markers = (
        f"- policy_id: `{verified.get('policy_id')}`",
        f"- Schema version: `{verified.get('schema_version')}`",
        f"- Report generation token: `{generation_token}`",
        "- Report published after all estimator closes: `true`",
    )
    if any(marker not in markdown_text for marker in required_markers):
        raise PoseEvidenceError("pose Markdown generation token does not match JSON")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_temporary: Path | None = None
    markdown_temporary: Path | None = None
    owned_links: list[Path] = []
    backups: list[tuple[Path, Path | None]] = []
    try:
        json_temporary = _prepare_pose_temp(json_path, json_text)
        markdown_temporary = _prepare_pose_temp(markdown_path, markdown_text)
        targets = ((json_path, json_temporary), (markdown_path, markdown_temporary))
        for target, temporary in targets:
            owned = temporary.with_name(f".{temporary.name}.owned")
            os.link(str(temporary), str(owned))
            owned_links.append(owned)
            backup: Path | None = None
            if target.exists():
                backup = _prepare_pose_temp(target, target.read_text(encoding="utf-8"))
            backups.append((target, backup))
        for target, temporary in targets:
            os.replace(str(temporary), str(target))
    except Exception:
        for (target, backup), owned in zip(backups, owned_links, strict=False):
            try:
                if target.exists() and os.path.samefile(str(target), str(owned)):
                    if backup is not None and backup.exists():
                        os.replace(str(backup), str(target))
                    else:
                        target.unlink()
            except (FileNotFoundError, OSError):
                pass
        raise
    finally:
        for temporary in (json_temporary, markdown_temporary, *owned_links):
            try:
                if temporary is not None and temporary.exists():
                    temporary.unlink()
            except FileNotFoundError:
                pass
        for _target, backup in backups:
            if backup is not None:
                try:
                    if backup.exists():
                        backup.unlink()
                except FileNotFoundError:
                    pass
    return json_path, markdown_path


def _cleanup_pose_transaction(
    output_root: Path,
    overlay_root: Path | None,
    artifact_root: Path | None,
    transaction_root: Path | None = None,
    transaction_owner: str | None = None,
    *,
    artifact_owner: str | None = None,
    artifact_parent: Path | None = None,
) -> None:
    """Remove only files/directories allocated by this failed transaction."""

    transaction_was_supplied = transaction_root is not None
    if transaction_root is not None:
        try:
            resolved = transaction_root.resolve()
            parent = (Path(output_root) / "generations").resolve()
            resolved.relative_to(parent)
            marker = resolved / _GENERATION_OWNER_MARKER
            marker_owner = marker.read_text(encoding="ascii") if marker.is_file() else None
            if marker_owner is None or transaction_owner is None or marker_owner != transaction_owner:
                transaction_root = None
        except (OSError, ValueError):
            transaction_root = None
        if transaction_root is not None and transaction_root.exists():
            shutil.rmtree(transaction_root)
    if overlay_root is not None and transaction_root is None and not transaction_was_supplied:
        try:
            overlay_root.resolve().relative_to(output_root.resolve())
        except ValueError:
            overlay_root = None
        if overlay_root is not None and overlay_root.exists():
            shutil.rmtree(overlay_root)
    if artifact_root is not None and artifact_owner is not None and artifact_parent is not None:
        try:
            resolved_artifact = artifact_root.resolve()
            resolved_parent = Path(artifact_parent).resolve()
            resolved_artifact.relative_to(resolved_parent)
            marker = resolved_artifact / _ARTIFACT_OWNER_MARKER
            marker_owner = marker.read_text(encoding="ascii") if marker.is_file() else None
            if marker_owner != artifact_owner:
                artifact_root = None
        except (OSError, ValueError):
            artifact_root = None
        if artifact_root is not None and artifact_root.exists():
            shutil.rmtree(artifact_root)


def run_pose_feasibility(
    registry: RecordingRegistry,
    catalog: CatalogResult,
    estimator: PoseEstimator,
    recording_ids: tuple[str, ...],
    *,
    frame_iterator: FrameIterator | None = None,
    output_root: Path | None = None,
    estimator_factory: EstimatorFactory | None = None,
    max_frames_per_recording: int = MAX_RGB_FRAMES_PER_RECORDING,
    now: datetime | None = None,
) -> PoseFeasibilityResult:
    """Measure at most 25 deterministic RGB frames per selected recording.

    ``estimator_factory`` is optional and is used by the CLI to create one
    VIDEO estimator per recording (MediaPipe timestamps are local to a single
    recording).  Tests and callers may pass one reusable fake estimator.
    """

    if not isinstance(recording_ids, tuple) or not recording_ids:
        raise ValueError("recording_ids must be a non-empty tuple")
    if (
        isinstance(max_frames_per_recording, bool)
        or not isinstance(max_frames_per_recording, int)
        or not 1 <= max_frames_per_recording <= MAX_RGB_FRAMES_PER_RECORDING
    ):
        raise ValueError("max_frames_per_recording must be an integer at most 25")
    if frame_iterator is None:
        frame_iterator = iter_ros_frames
    selected_ids = tuple(dict.fromkeys(str(item) for item in recording_ids))
    entries_by_id = {entry.recording_id: entry for entry in catalog.entries if entry.enabled}
    if any(recording_id not in entries_by_id for recording_id in selected_ids):
        missing = next(recording_id for recording_id in selected_ids if recording_id not in entries_by_id)
        raise ValueError(f"recording ID is not enabled in catalog: {missing}")
    for recording_id in selected_ids:
        _validate_recording_id(recording_id)
        if not _topic_and_bounds(entries_by_id[recording_id])[0]:
            raise ValueError(f"recording has no structurally identified RGB/color topic: {recording_id}")
    if output_root is None:
        output_root = (
            catalog.json_path.parent / "pose_feasibility"
            if catalog.json_path is not None
            else Path("reports/pose_feasibility")
        )
    output_root = _validate_output_root(catalog, Path(output_root))
    project_root = _project_root(catalog, output_root)
    if project_root is not None:
        try:
            Path(registry.catalog_root).resolve().relative_to(project_root)
        except ValueError as exc:
            raise PoseEvidenceError("pose feasibility artifact root must be contained under the project root") from exc
    output_root.mkdir(parents=True, exist_ok=True)
    # Allocate the catalog run root only after the estimator has been
    # registered.  Metadata access is part of the owned lifecycle and must
    # therefore be covered by the close/failure transaction below.
    artifact_root: Path | None = None
    artifact_owner: str | None = None
    transaction_root: Path | None = None
    generation_root: Path | None = None
    transaction_owner: str | None = None
    overlay_root: Path | None = None
    model_id = model_version = model_sha256 = ""
    measurements: list[RecordingPoseFeasibility] = []
    source_fingerprints: list[Mapping[str, object]] = []
    global_diagnostics: list[str] = []
    lifecycle_rows: list[dict[str, object]] = []
    created_estimators: list[tuple[PoseEstimator, dict[str, object]]] = []
    estimator_object_ids: set[int] = set()
    active_estimator: PoseEstimator | None = None
    run_error: BaseException | None = None

    def register_estimator(recording_id: str, candidate: PoseEstimator) -> dict[str, object]:
        candidate_identity = id(candidate)
        if candidate_identity in estimator_object_ids:
            raise PoseEvidenceError("pose estimator instance reuse is not supported")
        row: dict[str, object] = {
            "recording_id": recording_id,
            "estimator_instance_id": f"estimator-{len(lifecycle_rows):04d}",
            "creation_status": "created",
            "close_attempted": False,
            "close_succeeded": False,
            "close_error_code": None,
            "publication_waited_for_close": False,
        }
        lifecycle_rows.append(row)
        created_estimators.append((candidate, row))
        estimator_object_ids.add(candidate_identity)
        return row

    register_estimator(selected_ids[0], estimator)

    try:
        if len(selected_ids) > 1 and estimator_factory is None:
            raise PoseEvidenceError(
                "estimator_factory is required when measuring multiple recordings"
            )
        model_id, model_version, model_sha256 = _model_metadata(registry, estimator)
        _verify_model_lineage(registry, estimator)
        try:
            artifact_root = allocate_run_dir(registry.catalog_root, "pose-feasibility", now)
        except FileExistsError as exc:
            raise PoseEvidenceError("pose feasibility generation collision") from exc
        artifact_owner = _claim_artifact_root(artifact_root, registry.catalog_root)
        transaction_root, generation_root, transaction_owner = _create_generation_transaction(
            output_root,
            artifact_root.name,
        )
        overlay_root = transaction_root / "overlays"
        for recording_id in selected_ids:
            entry = entries_by_id[recording_id]
            before = _source_gate(registry, entry)
            source_fingerprints.append(
                {
                    "recording_id": recording_id,
                    "path": str(entry.source_bag),
                    "sha256": before.sha256,
                    "size_bytes": before.size_bytes,
                    "unchanged_before_inference": True,
                }
            )
            frames: tuple[FrameObservation, ...]
            diagnostics: list[str] = []
            try:
                frames = _sample_frames(entry, frame_iterator=frame_iterator, max_frames=max_frames_per_recording)
            except Exception as exc:
                frames = ()
                diagnostics.append(f"frame_sampling_failed:{type(exc).__name__}:{exc}")
            tracker = PrimaryPersonTracker()
            inferred = 0
            detected = 0
            selected_count = 0
            ambiguity_count = 0
            background_count = 0
            tracking_decision_count = 0
            raw_multi_hypothesis_frame_count = 0
            distinct_multi_group_frame_count = 0
            framing_failures = 0
            missing_landmarks = 0
            visibility: list[float] = []
            timings: list[float] = []
            track_ids: list[int] = []
            sample_lineage: list[Mapping[str, object]] = []
            overlays: list[Mapping[str, object]] = []
            sample_outcomes: list[SamplePoseOutcome] = []
            ambiguity_events: list[AmbiguityEvent] = []
            if estimator_factory is not None and recording_id != selected_ids[0]:
                try:
                    active_estimator = estimator_factory(recording_id)
                except Exception as exc:
                    lifecycle_rows.append(
                        {
                            "recording_id": recording_id,
                            "estimator_instance_id": f"estimator-{len(lifecycle_rows):04d}",
                            "creation_status": "failed",
                            "close_attempted": False,
                            "close_succeeded": False,
                            "close_error_code": "creation_failed",
                            "publication_waited_for_close": False,
                        }
                    )
                    raise PoseEvidenceError("pose estimator creation failed") from exc
                register_estimator(recording_id, active_estimator)
                factory_metadata = _model_metadata(registry, active_estimator)
                if factory_metadata != (model_id, model_version, model_sha256):
                    raise PoseEvidenceError("pose estimator model metadata changed across recordings")
            else:
                active_estimator = estimator
            for frame_index, frame in enumerate(frames):
                lineage = TrackingLineage(
                    recording_id=recording_id,
                    source_frame_index=frame.source_frame_index,
                    bag_timestamp_ns=frame.bag_timestamp_ns,
                )
                sample_lineage.append(
                    {
                        "sample_index": frame_index,
                        "bag_timestamp_ns": frame.bag_timestamp_ns,
                        "header_timestamp_ns": frame.header_timestamp_ns,
                        "topic": frame.topic,
                        "message_index": frame.message_index,
                        "frame_index": frame.frame_index,
                        "stride": frame.sample_stride,
                    }
                )
                started = time.perf_counter_ns()
                inference_codes = tuple(frame.diagnostic_codes)
                inference_status: InferenceStatus = "succeeded"
                try:
                    pose = active_estimator.estimate(frame, frame_index)
                except Exception as exc:
                    diagnostics.append(f"inference_failed:frame={frame_index}:{type(exc).__name__}:{exc}")
                    inference_codes = tuple(dict.fromkeys((*inference_codes, "inference_failed", type(exc).__name__)))
                    inference_status = "failed"
                    pose = None
                elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                timings.append(elapsed_ms)
                inferred += 1
                if pose is None:
                    if inference_status == "succeeded":
                        inference_status = "failed"
                        inference_codes = tuple(dict.fromkeys((*inference_codes, "inference_failed")))
                    sample_outcomes.append(
                        SamplePoseOutcome(
                            lineage=lineage,
                            inference_status=inference_status,
                            inference_diagnostic_codes=inference_codes,
                            tracking_attempted=False,
                            tracking_decision=None,
                            raw_hypothesis_count=0,
                            candidate_group_count=0,
                            grouping=None,
                            overlay=_not_requested_overlay("inference_failed"),
                        )
                    )
                    continue
                if pose.people:
                    detected += 1
                    if len(pose.people) > 1:
                        raw_multi_hypothesis_frame_count += 1
                        background_count += len(pose.people) - 1
                grouping = group_pose_hypotheses(tuple(pose.people), evidence_policy=AUDIT_ONLY_POLICY)
                if len(grouping.groups) > 1:
                    distinct_multi_group_frame_count += 1
                decision = tracker.select(
                    grouping,
                    image_size=(max(1, pose.image_width), max(1, pose.image_height)),
                    lineage=lineage,
                )
                tracking_decision_count += 1
                if decision.status == "ambiguous":
                    ambiguity_count += 1
                if decision.status == "selected":
                    selected_count += 1
                    assert decision.person is not None
                    track_ids.append(int(decision.track_id))
                    selected_raw_index = getattr(decision.person, "raw_detection_index", None)
                    if selected_raw_index is None:
                        selected_raw_index = getattr(decision.person, "detection_index", None)
                    visibility.extend(_visibility_values(pose, selected_raw_index))
                person = decision.person
                if person is not None and not hasattr(person, "body_box"):
                    raw_index = getattr(person, "raw_detection_index", None)
                    person = next(
                        (candidate for candidate in pose.people if candidate.detection_index == raw_index),
                        None,
                    )
                if person is not None and decision.status == "selected":
                    missing_landmarks += sum(1 for item in person.landmarks if not item.valid)
                if _full_body_framing_failure(pose, decision):
                    framing_failures += 1
                requested = decision.status == "ambiguous" or (
                    len(overlays) < 6
                    and (
                        frame_index in {0, len(frames) - 1}
                        or frame_index % max(1, len(frames) // 4) == 0
                    )
                )
                if requested:
                    prefix = "ambiguity" if decision.status == "ambiguous" else "selected"
                    assert overlay_root is not None and transaction_root is not None
                    destination = overlay_root / f"{recording_id}-{prefix}-frame-{frame_index:03d}.png"
                    overlay = _overlay(
                        frame,
                        decision,
                        destination,
                        transaction_root,
                        people=pose.people,
                    )
                    if decision.status != "ambiguous" and len(overlays) < 6:
                        # Preserve the historical compact top-level overlay
                        # list while every sample retains its full disposition.
                        overlay_metadata = dict(overlay.metadata)
                        if "status" in overlay_metadata:
                            # ``status`` is the schema disposition key; keep
                            # the legacy tracking status under a distinct
                            # audit-only metadata key in compact schema-v2
                            # overlays.
                            overlay_metadata["tracking_status"] = overlay_metadata.pop("status")
                        overlays.append({**_overlay_dict(overlay), **overlay_metadata})
                else:
                    overlay = _not_requested_overlay()
                outcome = SamplePoseOutcome(
                    lineage=lineage,
                    inference_status=inference_status,
                    inference_diagnostic_codes=tuple(dict.fromkeys((*inference_codes, *pose.diagnostic_codes))),
                    tracking_attempted=True,
                    tracking_decision=decision,
                    raw_hypothesis_count=len(pose.people),
                    candidate_group_count=len(grouping.groups),
                    grouping=grouping,
                    overlay=overlay,
                )
                sample_outcomes.append(outcome)
                if decision.status == "ambiguous":
                    ambiguity_events.append(
                        AmbiguityEvent(
                            lineage=lineage,
                            decision=decision,
                            grouping=grouping,
                            overlay=overlay,
                        )
                    )
            after = _source_after(entry, before)
            source_fingerprints[-1] = {
                **source_fingerprints[-1],
                "sha256_after_inference": after.sha256,
                "unchanged_after_inference": after.sha256 == before.sha256,
            }
            sample_count = len(frames)
            landmark_denominator = selected_count * 33
            framing_denominator = selected_count
            ambiguity_denominator = tracking_decision_count
            ambiguity_rate = (
                None
                if ambiguity_denominator == 0
                else ambiguity_count / ambiguity_denominator
            )
            if len(ambiguity_events) != ambiguity_count:
                raise RuntimeError("ambiguity event count does not match ambiguity count")
            measurements.append(
                RecordingPoseFeasibility(
                    recording_id=recording_id,
                    sampled_frame_count=sample_count,
                    inferred_frame_count=inferred,
                    detected_frame_count=detected,
                    selected_frame_count=selected_count,
                    coverage=(selected_count / sample_count) if sample_count else 0.0,
                    visibility_quantiles=_quantiles(visibility),
                    missing_landmark_rate=(missing_landmarks / landmark_denominator) if landmark_denominator else None,
                    landmark_denominator=landmark_denominator,
                    framing_failure_count=framing_failures,
                    framing_failure_rate=(framing_failures / framing_denominator) if framing_denominator else None,
                    framing_denominator=framing_denominator,
                    ambiguity_count=ambiguity_count,
                    background_event_count=background_count,
                    inference_timing_ms=(
                        {
                            "min": min(timings),
                            "median": statistics.median(timings),
                            "mean": statistics.fmean(timings),
                            "max": max(timings),
                        }
                        if timings
                        else {"min": None, "median": None, "mean": None, "max": None}
                    ),
                    source_fingerprint=source_fingerprints[-1],
                    track_ids=tuple(track_ids),
                    sample_lineage=tuple(sample_lineage),
                    diagnostics=tuple(diagnostics),
                    overlays=tuple(overlays),
                    tracking_decision_count=tracking_decision_count,
                    ambiguity_denominator=ambiguity_denominator,
                    ambiguity_rate=ambiguity_rate,
                    raw_multi_hypothesis_frame_count=raw_multi_hypothesis_frame_count,
                    distinct_multi_group_frame_count=distinct_multi_group_frame_count,
                    sample_outcomes=tuple(sample_outcomes),
                    ambiguity_events=tuple(ambiguity_events),
                )
            )
            global_diagnostics.extend(diagnostics)
    except BaseException as exc:
        run_error = exc
    finally:
        close_errors: list[BaseException] = []
        for candidate, row in created_estimators:
            row["close_attempted"] = True
            try:
                candidate.close()
            except BaseException as exc:
                row["close_succeeded"] = False
                row["close_error_code"] = "close_failed"
                close_errors.append(exc)
            else:
                row["close_succeeded"] = True
        all_closes_succeeded = bool(created_estimators) and not close_errors and all(
            bool(row["close_succeeded"]) for _candidate, row in created_estimators
        )
        for _candidate, row in created_estimators:
            row["publication_waited_for_close"] = all_closes_succeeded

    lifecycle = tuple(EstimatorLifecycle(**row) for row in lifecycle_rows)
    if close_errors:
        _cleanup_pose_transaction(
            output_root,
            overlay_root,
            artifact_root,
            transaction_root,
            transaction_owner,
            artifact_owner=artifact_owner,
            artifact_parent=registry.catalog_root,
        )
        error = PoseEvidenceError("pose estimator close failed; compact publication aborted")
        error.lifecycle = lifecycle  # type: ignore[attr-defined]
        error.diagnostics = tuple(dict.fromkeys(global_diagnostics))  # type: ignore[attr-defined]
        raise error from close_errors[0]
    if run_error is not None:
        _cleanup_pose_transaction(
            output_root,
            overlay_root,
            artifact_root,
            transaction_root,
            transaction_owner,
            artifact_owner=artifact_owner,
            artifact_parent=registry.catalog_root,
        )
        raise run_error

    if artifact_root is None or transaction_root is None or generation_root is None:
        raise PoseEvidenceError("pose feasibility generation transaction was not initialized")
    run_id = artifact_root.name
    provisional = PoseFeasibilityResult(
        run_id=run_id,
        catalog_generation_token=catalog.generation_token,
        recording_ids=selected_ids,
        recordings=tuple(measurements),
        decision=None,
        decision_basis=(),
        model_id=model_id,
        model_version=model_version,
        model_sha256=model_sha256,
        source_fingerprints=tuple(source_fingerprints),
        diagnostics=tuple(dict.fromkeys(global_diagnostics)),
        policy_id=POSE_FEASIBILITY_POLICY_ID,
        estimator_lifecycle=lifecycle,
        report_published_after_all_estimator_closes=True,
    )
    payload = json.dumps(pose_feasibility_to_dict(provisional), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    markdown = _markdown_report(provisional)
    try:
        json_path, markdown_path = _publish_pose_pair(
            transaction_root / "pose_feasibility.json",
            payload,
            transaction_root / "pose_feasibility.md",
            markdown,
            generation_token=provisional.generation_token,
        )
        if generation_root.exists():
            raise PoseEvidenceError("pose feasibility generation collision")
        _fsync_directory(transaction_root)
        os.rename(str(transaction_root), str(generation_root))
        transaction_root = None
        _fsync_directory(generation_root)
        _fsync_directory(generation_root.parent)
        json_path = generation_root / "pose_feasibility.json"
        markdown_path = generation_root / "pose_feasibility.md"
    except FileExistsError as exc:
        _cleanup_pose_transaction(
            output_root,
            overlay_root,
            artifact_root,
            transaction_root,
            transaction_owner,
            artifact_owner=artifact_owner,
            artifact_parent=registry.catalog_root,
        )
        raise PoseEvidenceError("pose feasibility generation collision") from exc
    except BaseException:
        _cleanup_pose_transaction(
            output_root,
            overlay_root,
            artifact_root,
            transaction_root,
            transaction_owner,
            artifact_owner=artifact_owner,
            artifact_parent=registry.catalog_root,
        )
        raise
    return PoseFeasibilityResult(
        run_id=provisional.run_id,
        catalog_generation_token=provisional.catalog_generation_token,
        recording_ids=provisional.recording_ids,
        recordings=provisional.recordings,
        decision=None,
        decision_basis=provisional.decision_basis,
        model_id=provisional.model_id,
        model_version=provisional.model_version,
        model_sha256=provisional.model_sha256,
        source_fingerprints=provisional.source_fingerprints,
        diagnostics=provisional.diagnostics,
        json_path=json_path,
        markdown_path=markdown_path,
        policy_id=provisional.policy_id,
        estimator_lifecycle=provisional.estimator_lifecycle,
        report_published_after_all_estimator_closes=provisional.report_published_after_all_estimator_closes,
    )


__all__ = [
    "MAX_RGB_FRAMES_PER_RECORDING",
    "POSE_FEASIBILITY_POLICY_ID",
    "POSE_FEASIBILITY_SCHEMA_VERSION",
    "PoseEvidenceError",
    "EstimatorLifecycle",
    "OverlayDisposition",
    "SamplePoseOutcome",
    "AmbiguityEvent",
    "PoseFeasibilityResult",
    "RecordingPoseFeasibility",
    "generation_projection",
    "pose_feasibility_to_dict",
    "latest_pose_feasibility_report",
    "record_pose_feasibility_decision",
    "run_pose_feasibility",
    "verify_pose_generation",
    "verify_pose_generation_pair",
]
