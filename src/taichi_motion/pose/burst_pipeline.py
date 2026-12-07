"""Planning and orchestration for the bounded temporal-burst audit.

This module initially exposes only the read-only authoritative-input planner.
Later implementation tasks add injected processing and owned publication while
preserving this exact gate.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from time import perf_counter
from typing import Final, Protocol
from uuid import uuid4

from ..fingerprint import FileFingerprint, fingerprint_file, verify_unchanged
from ..frame_stream import (
    FrameIndexWindow,
    FrameObservation,
    WindowFrameObservation,
    iter_ros_frame_windows,
)
from .burst_evidence import (
    AdjacentCandidateEvidence,
    BurstAnchor,
    BurstFrameEvidence,
    BurstTemporalTrace,
    RegionalCandidateEvidence,
    classify_burst_outcome,
    compare_adjacent_candidates,
    measure_candidate_regions,
)
from .burst_render import render_burst_contact_sheet
from .grouping import AUDIT_ONLY_POLICY, GroupingResult, group_pose_hypotheses
from .pipeline import (
    PoseEvidenceError,
    _decision_dict,
    _grouping_dict,
    _rehydrate_decision,
    _rehydrate_grouping,
    verify_pose_generation_pair,
)
from .schema import PoseFrame
from .tracking import PrimaryPersonTracker, TrackDecision, TrackingLineage


EXPECTED_INPUT_RUN_ID: Final = "20260810T103412.797486Z-pose-feasibility"
EXPECTED_INPUT_GENERATION_TOKEN: Final = (
    "de75521402cc797e099a39b82d144aa57250439df5979f45e252c3c7885c40cf"
)
EXPECTED_CATALOG_GENERATION_TOKEN: Final = (
    "776d23b0e6cb23b4c02d2a5de02f0393955595630ac6beb627fc658bc46a6dbf"
)
EXPECTED_POLICY_ID: Final = "audit_only_content_identity_v1"
EXPECTED_MODEL_SHA256: Final = (
    "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"
)
EXPECTED_RGB_TOPIC: Final = "/device_0/sensor_1/Color_0/image/data"
TEMPORAL_BURST_SCHEMA_VERSION: Final = 1


@dataclass(frozen=True, slots=True)
class _ExpectedAnchor:
    anchor_id: str
    recording_id: str
    sample_index: int
    source_frame_index: int
    bag_timestamp_ns: int
    margin_reason: str
    candidate_digests: tuple[str, str]
    pairwise_evidence_digest: str


EXPECTED_ANCHORS: Final = (
    _ExpectedAnchor(
        "A01",
        "20240321_184704",
        10,
        1770,
        59025060300,
        "margin=0.031880",
        (
            "03dd341578d57f7a215ad3dc8389eaed83d6a14563bfc42bd37c750a0919d413",
            "fd5e7f52bc0ab03b9a3ff27bc7cf0e247f5afe330a66177b3a65d47f3c7399ec",
        ),
        "3f468d4ca2ad0980769e1827026e1365b40fa39a30e4bd0b5733274c2d47bc71",
    ),
    _ExpectedAnchor(
        "A02",
        "20240321_184704",
        15,
        2655,
        88537646700,
        "margin=0.002925",
        (
            "4c1841d0ecf153512dd1512c1269d972bbbfcc88a99ad38a19dfc0759646d25c",
            "d2b08ad44e8c84e227c43ab78e39f1bb3747b46548e0e448f8cf7457beecef42",
        ),
        "af7f09fa43e35d063a4b1ddd01c5bcfb2aa55629d15413143f5c641401145c59",
    ),
    _ExpectedAnchor(
        "A03",
        "20240321_184704",
        17,
        3009,
        100343102500,
        "margin=0.017909",
        (
            "1fd2edf8dc16d43e4ad0217f61623df013c2c6181ea128e8498af1909770a3df",
            "aa6c59a456c0f3fa28d744c1133a0740f71b5aacff1e68042bb17e1482f437a6",
        ),
        "35b17ab2ffdc2d3a65d8bb5ccbbe5f40f9d4fe3b22328a28d181867d845780f5",
    ),
    _ExpectedAnchor(
        "A04",
        "20240321_184704",
        20,
        3540,
        118050375900,
        "margin=0.003303",
        (
            "03a004171604489b4402213cd9117107b446781fd90b626e72585c155f0087d1",
            "98cf78fd782153b38a990ce7838116c4d66847025aed654b0721d176578d2e35",
        ),
        "637c4770ade7b97b96b9aa5d8f7c094425c8304f33dfe4acf1f85ac69a093fd6",
    ),
    _ExpectedAnchor(
        "A05",
        "20240321_185711",
        18,
        3150,
        105746887500,
        "margin=0.004513",
        (
            "373119b29d5ad3de8ef8938c32933bb52489ab03919eee14ae6f68f1e3cf7df4",
            "b997326e22cdb239cbc84ab67a940fbc9bb797a553acb018c476202fbbada7c5",
        ),
        "004416b2e8c1afceb5d37c1249b83b9f94172198f6bf0da72e2776f211ac70aa",
    ),
)


class TemporalBurstPlanError(ValueError):
    """The verified feasibility evidence cannot authorize the fixed burst plan."""


@dataclass(frozen=True, slots=True)
class TemporalBurstPlan:
    input_run_id: str
    input_generation_token: str
    catalog_generation_token: str
    policy_id: str
    model_sha256: str
    anchors: tuple[BurstAnchor, ...]
    windows_by_recording: tuple[tuple[str, tuple[FrameIndexWindow, ...]], ...]

    def __post_init__(self) -> None:
        if self.input_run_id != EXPECTED_INPUT_RUN_ID:
            raise TemporalBurstPlanError("temporal burst plan run ID is not authoritative")
        if self.input_generation_token != EXPECTED_INPUT_GENERATION_TOKEN:
            raise TemporalBurstPlanError("temporal burst plan generation token is not authoritative")
        if self.catalog_generation_token != EXPECTED_CATALOG_GENERATION_TOKEN:
            raise TemporalBurstPlanError("temporal burst plan catalog token is not authoritative")
        if self.policy_id != EXPECTED_POLICY_ID:
            raise TemporalBurstPlanError("temporal burst plan policy is not authoritative")
        if self.model_sha256 != EXPECTED_MODEL_SHA256:
            raise TemporalBurstPlanError("temporal burst plan model is not authoritative")
        if not isinstance(self.anchors, tuple) or len(self.anchors) != 5 or any(
            not isinstance(anchor, BurstAnchor) for anchor in self.anchors
        ):
            raise TemporalBurstPlanError("temporal burst plan requires exactly five anchors")
        if tuple(anchor.anchor_id for anchor in self.anchors) != tuple(
            expected.anchor_id for expected in EXPECTED_ANCHORS
        ):
            raise TemporalBurstPlanError("temporal burst anchor order is not authoritative")
        if not isinstance(self.windows_by_recording, tuple):
            raise TypeError("windows_by_recording must be a tuple")
        flattened = tuple(
            window.window_id
            for recording_id, windows in self.windows_by_recording
            for window in windows
            if isinstance(recording_id, str) and isinstance(windows, tuple)
        )
        if flattened != tuple(anchor.anchor_id for anchor in self.anchors):
            raise TemporalBurstPlanError("temporal burst windows do not match anchor order")


class _Estimator(Protocol):
    def estimate(self, frame: FrameObservation, frame_index: int) -> PoseFrame: ...


@dataclass(frozen=True, slots=True)
class AdjacentFrameSection:
    left_offset: int
    right_offset: int
    candidate_pairs: tuple[AdjacentCandidateEvidence, ...]
    disposition: str
    reason_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.right_offset != self.left_offset + 1:
            raise ValueError("adjacent frame sections require consecutive offsets")
        if self.disposition not in ("measured", "unavailable", "inference_failed"):
            raise ValueError("adjacent frame section disposition is invalid")
        if not isinstance(self.candidate_pairs, tuple) or any(
            not isinstance(item, AdjacentCandidateEvidence) for item in self.candidate_pairs
        ):
            raise TypeError("candidate_pairs must contain adjacent candidate evidence")
        if self.disposition == "inference_failed" and self.candidate_pairs:
            raise ValueError("failed adjacent sections cannot carry candidate pairs")
        if not isinstance(self.reason_codes, tuple) or not self.reason_codes:
            raise ValueError("adjacent frame sections require reason codes")


@dataclass(frozen=True, slots=True)
class TemporalBurstMeasurement:
    anchor: BurstAnchor
    frames: tuple[BurstFrameEvidence, ...]
    adjacent_sections: tuple[AdjacentFrameSection, ...]
    trace: BurstTemporalTrace

    def __post_init__(self) -> None:
        if tuple(frame.offset for frame in self.frames) != tuple(range(-5, 6)):
            raise ValueError("temporal burst measurement requires eleven ordered frames")
        if tuple((item.left_offset, item.right_offset) for item in self.adjacent_sections) != tuple(
            (offset, offset + 1) for offset in range(-5, 5)
        ):
            raise ValueError("temporal burst measurement requires ten adjacent sections")
        if self.trace.frames != self.frames[:6]:
            raise ValueError("temporal trace must be the pre-anchor measurement prefix")


@dataclass(frozen=True, slots=True)
class TemporalBurstResult:
    plan: TemporalBurstPlan
    bursts: tuple[TemporalBurstMeasurement, ...]
    decision: None = None
    valid_for_full_extraction: bool = False
    downstream_authorized: bool = False

    def __post_init__(self) -> None:
        if not self.bursts or any(
            not isinstance(item, TemporalBurstMeasurement) for item in self.bursts
        ):
            raise ValueError("temporal burst result requires measured bursts")
        if tuple(item.anchor.anchor_id for item in self.bursts) != tuple(
            anchor.anchor_id for anchor in self.plan.anchors[: len(self.bursts)]
        ):
            raise ValueError("measured burst order must follow the authoritative plan")
        if self.decision is not None or self.valid_for_full_extraction or self.downstream_authorized:
            raise ValueError("temporal burst evidence cannot authorize downstream work")


def _object(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TemporalBurstPlanError(f"{field} must be an object")
    return value


def _list(value: object, field: str) -> list[object]:
    if not isinstance(value, list):
        raise TemporalBurstPlanError(f"{field} must be a list")
    return value


def _integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TemporalBurstPlanError(f"{field} must be an integer")
    return value


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise TemporalBurstPlanError(f"{field} must be a non-empty string")
    return value


def _canonical_digest(value: object) -> str:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise TemporalBurstPlanError("pairwise anchor evidence is not canonical JSON") from exc
    return hashlib.sha256(encoded).hexdigest()


def _strict_json(path: Path, field: str) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise TemporalBurstPlanError(f"{field} is missing")
    try:
        loaded = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant: {value}")
            ),
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise TemporalBurstPlanError(f"{field} is invalid") from exc
    return _object(loaded, field)


def _validate_generation(payload: Mapping[str, object]) -> None:
    exact = {
        "schema_version": 2,
        "run_id": EXPECTED_INPUT_RUN_ID,
        "generation_token": EXPECTED_INPUT_GENERATION_TOKEN,
        "catalog_generation_token": EXPECTED_CATALOG_GENERATION_TOKEN,
        "policy_id": EXPECTED_POLICY_ID,
        "valid_for_full_extraction": False,
    }
    for field, expected in exact.items():
        if payload.get(field) != expected:
            raise TemporalBurstPlanError(
                f"authoritative schema-v2 generation has a nonmatching {field}"
            )
    model = _object(payload.get("model"), "model")
    if model.get("sha256") != EXPECTED_MODEL_SHA256:
        raise TemporalBurstPlanError("authoritative schema-v2 generation model is nonmatching")


def _validate_decision(decision: Mapping[str, object]) -> None:
    exact = {
        "schema_version": 2,
        "run_id": EXPECTED_INPUT_RUN_ID,
        "measurement_generation_token": EXPECTED_INPUT_GENERATION_TOKEN,
        "catalog_generation_token": EXPECTED_CATALOG_GENERATION_TOKEN,
        "policy_id": EXPECTED_POLICY_ID,
        "decision": "adjust_tracking",
        "measurement_status": "measured_only",
        "valid_for_full_extraction": False,
    }
    for field, expected in exact.items():
        if decision.get(field) != expected:
            raise TemporalBurstPlanError(
                f"generation-local decision has a nonmatching {field}"
            )
    if decision.get("recording_ids") != ["20240321_184704", "20240321_185711"]:
        raise TemporalBurstPlanError("generation-local decision recording IDs are nonmatching")


def _recording(payload: Mapping[str, object], recording_id: str) -> Mapping[str, object]:
    recordings = _list(payload.get("recordings"), "recordings")
    matches = [
        _object(item, "recording")
        for item in recordings
        if isinstance(item, Mapping) and item.get("recording_id") == recording_id
    ]
    if len(matches) != 1:
        raise TemporalBurstPlanError(
            f"authoritative ambiguity recording is missing or duplicated: {recording_id}"
        )
    return matches[0]


def _anchor_from_payload(
    payload: Mapping[str, object],
    expected: _ExpectedAnchor,
) -> BurstAnchor:
    recording = _recording(payload, expected.recording_id)
    if recording.get("policy_id") != EXPECTED_POLICY_ID:
        raise TemporalBurstPlanError("authoritative ambiguity recording policy is nonmatching")
    events = _list(recording.get("ambiguity_events"), "ambiguity_events")
    matches = [
        _object(event, "ambiguity event")
        for event in events
        if isinstance(event, Mapping)
        and isinstance(event.get("lineage"), Mapping)
        and event["lineage"].get("source_frame_index") == expected.source_frame_index
    ]
    if len(matches) != 1:
        raise TemporalBurstPlanError(
            f"authoritative ambiguity anchor is missing or duplicated: {expected.anchor_id}"
        )
    event = matches[0]
    if event.get("policy_id") != EXPECTED_POLICY_ID:
        raise TemporalBurstPlanError("authoritative ambiguity anchor policy is nonmatching")
    lineage = _object(event.get("lineage"), "ambiguity lineage")
    if (
        lineage.get("recording_id") != expected.recording_id
        or _integer(lineage.get("bag_timestamp_ns"), "ambiguity timestamp")
        != expected.bag_timestamp_ns
    ):
        raise TemporalBurstPlanError("authoritative ambiguity anchor lineage is nonmatching")

    sample_outcomes = _list(recording.get("sample_outcomes"), "sample_outcomes")
    if expected.sample_index >= len(sample_outcomes):
        raise TemporalBurstPlanError("authoritative ambiguity sample index is missing")
    sample = _object(sample_outcomes[expected.sample_index], "sample outcome")
    sample_lineage = _object(sample.get("lineage"), "sample outcome lineage")
    if sample_lineage.get("source_frame_index") != expected.source_frame_index:
        raise TemporalBurstPlanError("authoritative ambiguity sample index is nonmatching")

    lineage_rows = _list(recording.get("sample_lineage"), "sample_lineage")
    if expected.sample_index >= len(lineage_rows):
        raise TemporalBurstPlanError("authoritative ambiguity sample lineage is missing")
    lineage_row = _object(lineage_rows[expected.sample_index], "sample lineage")
    if (
        lineage_row.get("sample_index") != expected.sample_index
        or lineage_row.get("frame_index") != expected.source_frame_index
        or lineage_row.get("bag_timestamp_ns") != expected.bag_timestamp_ns
        or lineage_row.get("topic") != EXPECTED_RGB_TOPIC
    ):
        raise TemporalBurstPlanError("authoritative ambiguity topic or sample lineage is nonmatching")

    reasons = tuple(_string(item, "ambiguity reason") for item in _list(event.get("reasons"), "reasons"))
    expected_reasons = ("candidate_scores_within_ambiguity_margin", expected.margin_reason)
    if reasons != expected_reasons:
        raise TemporalBurstPlanError("authoritative ambiguity reasons are nonmatching")
    candidates = _list(event.get("candidates"), "ambiguity candidates")
    candidate_digests = tuple(
        _string(_object(item, "ambiguity candidate").get("canonical_digest"), "candidate digest")
        for item in candidates
    )
    if candidate_digests != expected.candidate_digests:
        raise TemporalBurstPlanError("authoritative ambiguity candidate digests are nonmatching")
    pairwise = event.get("pairwise_evidence")
    pairwise_digest = _canonical_digest(pairwise)
    if pairwise_digest != expected.pairwise_evidence_digest:
        raise TemporalBurstPlanError("authoritative pairwise evidence is nonmatching")
    return BurstAnchor(
        anchor_id=expected.anchor_id,
        recording_id=expected.recording_id,
        verified_sample_index=expected.sample_index,
        source_frame_index=expected.source_frame_index,
        bag_timestamp_ns=expected.bag_timestamp_ns,
        topic=EXPECTED_RGB_TOPIC,
        observed_reasons=reasons,
        candidate_digests=candidate_digests,
        pairwise_evidence_digest=pairwise_digest,
        input_run_id=EXPECTED_INPUT_RUN_ID,
        input_generation_token=EXPECTED_INPUT_GENERATION_TOKEN,
    )


def _validate_exact_event_inventory(payload: Mapping[str, object]) -> None:
    rows: list[tuple[str, int]] = []
    for recording_id in ("20240321_184704", "20240321_185711"):
        recording = _recording(payload, recording_id)
        for event in _list(recording.get("ambiguity_events"), "ambiguity_events"):
            event_object = _object(event, "ambiguity event")
            lineage = _object(event_object.get("lineage"), "ambiguity lineage")
            rows.append(
                (
                    _string(lineage.get("recording_id"), "ambiguity recording ID"),
                    _integer(lineage.get("source_frame_index"), "ambiguity source frame"),
                )
            )
    expected_rows = [
        (anchor.recording_id, anchor.source_frame_index) for anchor in EXPECTED_ANCHORS
    ]
    if sorted(rows) != sorted(expected_rows) or len(rows) != 5:
        raise TemporalBurstPlanError("authoritative ambiguity inventory is not exactly five anchors")


def _windows_by_recording(
    anchors: tuple[BurstAnchor, ...],
) -> tuple[tuple[str, tuple[FrameIndexWindow, ...]], ...]:
    recording_order: list[str] = []
    grouped: dict[str, list[FrameIndexWindow]] = {}
    for anchor in anchors:
        if anchor.recording_id not in grouped:
            grouped[anchor.recording_id] = []
            recording_order.append(anchor.recording_id)
        grouped[anchor.recording_id].append(
            FrameIndexWindow(
                anchor.anchor_id,
                anchor.source_frame_index - 5,
                anchor.source_frame_index + 5,
            )
        )
    return tuple(
        (recording_id, tuple(grouped[recording_id])) for recording_id in recording_order
    )


def load_temporal_burst_plan(generation_json: Path) -> TemporalBurstPlan:
    """Verify and project the sole approved five-anchor temporal burst plan."""

    source = Path(generation_json)
    try:
        payload = verify_pose_generation_pair(source)
    except PoseEvidenceError as exc:
        raise TemporalBurstPlanError("authoritative generation pair verification failed") from exc
    _validate_generation(payload)
    decision = _strict_json(source.with_name("decision.json"), "generation-local decision")
    _validate_decision(decision)
    _validate_exact_event_inventory(payload)
    anchors = tuple(_anchor_from_payload(payload, expected) for expected in EXPECTED_ANCHORS)
    return TemporalBurstPlan(
        input_run_id=EXPECTED_INPUT_RUN_ID,
        input_generation_token=EXPECTED_INPUT_GENERATION_TOKEN,
        catalog_generation_token=EXPECTED_CATALOG_GENERATION_TOKEN,
        policy_id=EXPECTED_POLICY_ID,
        model_sha256=EXPECTED_MODEL_SHA256,
        anchors=anchors,
        windows_by_recording=_windows_by_recording(anchors),
    )


def _group_id_for_candidate(frame: BurstFrameEvidence, digest: str) -> str | None:
    if frame.grouping is None:
        return None
    for group in frame.grouping.groups:
        if digest in group.member_digests:
            return group.group_id
    return None


def _adjacent_section(
    left: BurstFrameEvidence,
    right: BurstFrameEvidence,
) -> AdjacentFrameSection:
    if left.inference_status == "failed" or right.inference_status == "failed":
        return AdjacentFrameSection(
            left.offset,
            right.offset,
            (),
            "inference_failed",
            ("adjacent_endpoint_inference_failed",),
        )
    pairs = tuple(
        replace(
            compare_adjacent_candidates(
                left_candidate,
                right_candidate,
                left_offset=left.offset,
                right_offset=right.offset,
            ),
            left_group_id=_group_id_for_candidate(left, left_candidate.canonical_digest),
            right_group_id=_group_id_for_candidate(right, right_candidate.canonical_digest),
        )
        for left_candidate in left.regional_candidates
        for right_candidate in right.regional_candidates
    )
    if not pairs:
        disposition = "unavailable"
        reasons = ("adjacent_candidates_unavailable",)
    elif all(pair.disposition == "measured" for pair in pairs):
        disposition = "measured"
        reasons = ("complete_cartesian_candidate_pairs_measured",)
    else:
        disposition = "unavailable"
        reasons = ("one_or_more_candidate_pairs_unavailable",)
    return AdjacentFrameSection(
        left.offset,
        right.offset,
        pairs,
        disposition,
        reasons,
    )


def _failed_frame(
    anchor: BurstAnchor,
    item: WindowFrameObservation,
    exc: Exception,
    duration_ms: float,
) -> BurstFrameEvidence:
    message = " ".join(str(exc).split()) or "exception message unavailable"
    return BurstFrameEvidence(
        anchor_id=anchor.anchor_id,
        offset=item.offset,
        lineage=TrackingLineage(
            anchor.recording_id,
            item.observation.frame_index,
            item.observation.bag_timestamp_ns,
        ),
        inference_status="failed",
        inference_duration_ms=duration_ms,
        raw_hypothesis_count=0,
        grouping=None,
        decision=None,
        regional_candidates=(),
        diagnostic_codes=(
            "pose_inference_failed",
            f"exception_type={type(exc).__name__}",
            f"message={message}",
        ),
        post_anchor=item.offset > 0,
    )


def _measure_one_burst(
    anchor: BurstAnchor,
    observations: tuple[WindowFrameObservation, ...],
    estimator: _Estimator,
) -> TemporalBurstMeasurement:
    if tuple(item.offset for item in observations) != tuple(range(-5, 6)):
        raise ValueError("burst processing requires exact offsets -5 through 5")
    if any(item.window_id != anchor.anchor_id for item in observations):
        raise ValueError("window observations must match the burst anchor")
    expected_indices = tuple(anchor.source_frame_index + offset for offset in range(-5, 6))
    if tuple(item.observation.frame_index for item in observations) != expected_indices:
        raise ValueError("window observations must match authoritative source frame indices")

    tracker = PrimaryPersonTracker(
        ambiguity_margin=0.05,
        area_weight=0.25,
        track_weight=0.35,
        center_weight=0.05,
        continuity_weight=0.35,
    )
    frames: list[BurstFrameEvidence] = []
    for item in observations:
        started = perf_counter()
        try:
            pose_frame = estimator.estimate(
                item.observation,
                item.observation.frame_index if item.observation.frame_index is not None else 0,
            )
        except Exception as exc:
            frames.append(
                _failed_frame(
                    anchor,
                    item,
                    exc,
                    (perf_counter() - started) * 1_000,
                )
            )
            continue
        if not isinstance(pose_frame, PoseFrame):
            raise TypeError("pose estimator must return PoseFrame")
        if (
            pose_frame.recording_id != anchor.recording_id
            or pose_frame.bag_timestamp_ns != item.observation.bag_timestamp_ns
            or pose_frame.frame_index != item.observation.frame_index
        ):
            raise ValueError("pose estimator output lineage is nonmatching")
        grouping = group_pose_hypotheses(
            pose_frame.people,
            evidence_policy=AUDIT_ONLY_POLICY,
        )
        lineage = TrackingLineage(
            anchor.recording_id,
            item.observation.frame_index,
            item.observation.bag_timestamp_ns,
        )
        decision = tracker.select(
            grouping,
            image_size=(item.observation.width, item.observation.height),
            lineage=lineage,
        )
        regional = tuple(measure_candidate_regions(candidate) for candidate in grouping.candidates)
        frames.append(
            BurstFrameEvidence(
                anchor_id=anchor.anchor_id,
                offset=item.offset,
                lineage=lineage,
                inference_status="succeeded",
                inference_duration_ms=(perf_counter() - started) * 1_000,
                raw_hypothesis_count=len(pose_frame.people),
                grouping=grouping,
                decision=decision,
                regional_candidates=regional,
                diagnostic_codes=tuple(pose_frame.diagnostic_codes),
                post_anchor=item.offset > 0,
            )
        )
    frame_rows = tuple(frames)
    adjacent = tuple(
        _adjacent_section(frame_rows[position], frame_rows[position + 1])
        for position in range(10)
    )
    return TemporalBurstMeasurement(
        anchor=anchor,
        frames=frame_rows,
        adjacent_sections=adjacent,
        trace=classify_burst_outcome(frame_rows),
    )


def measure_temporal_bursts(
    plan: TemporalBurstPlan,
    observations_by_anchor: tuple[tuple[str, tuple[WindowFrameObservation, ...]], ...],
    estimators_by_recording: Mapping[str, _Estimator],
) -> TemporalBurstResult:
    """Measure injected, bounded bursts without source I/O or publication."""

    if not isinstance(plan, TemporalBurstPlan):
        raise TypeError("plan must be TemporalBurstPlan")
    anchor_ids = tuple(anchor_id for anchor_id, _rows in observations_by_anchor)
    if not anchor_ids or anchor_ids != tuple(anchor.anchor_id for anchor in plan.anchors[: len(anchor_ids)]):
        raise ValueError("observations must follow the authoritative anchor prefix")
    if len(set(anchor_ids)) != len(anchor_ids):
        raise ValueError("burst anchor observations must be unique")
    anchors = {anchor.anchor_id: anchor for anchor in plan.anchors}
    bursts = tuple(
        _measure_one_burst(
            anchors[anchor_id],
            rows,
            estimators_by_recording[anchors[anchor_id].recording_id],
        )
        for anchor_id, rows in observations_by_anchor
    )
    return TemporalBurstResult(plan=plan, bursts=bursts)


def _json_value(value):
    if isinstance(value, GroupingResult):
        return _json_value(_grouping_dict(value))
    if isinstance(value, TrackDecision):
        return _json_value(_decision_dict(value))
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return value.as_posix()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("temporal burst evidence cannot contain non-finite numbers")
        return value
    raise TypeError(f"unsupported temporal burst evidence value: {type(value).__name__}")


def _canonical_bytes(payload: Mapping[str, object]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _generation_token(payload: Mapping[str, object]) -> str:
    covered = dict(payload)
    covered.pop("generation_token", None)
    return hashlib.sha256(_canonical_bytes(covered)).hexdigest()


def temporal_burst_to_dict(
    result: TemporalBurstResult,
    *,
    run_id: str,
    contact_sheet_dispositions: tuple[object, ...],
    source_fingerprints: tuple[Mapping[str, object], ...],
    estimator_lifecycle: tuple[Mapping[str, object], ...],
) -> dict[str, object]:
    """Return the sole canonical projection for one measurement-only generation."""

    if not isinstance(result, TemporalBurstResult) or len(result.bursts) != 5:
        raise ValueError("canonical temporal burst evidence requires exactly five bursts")
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) is None:
        raise ValueError("run_id must be a safe non-empty identifier")
    payload: dict[str, object] = {
        "schema_version": TEMPORAL_BURST_SCHEMA_VERSION,
        "run_id": run_id,
        "input_run_id": result.plan.input_run_id,
        "input_generation_token": result.plan.input_generation_token,
        "catalog_generation_token": result.plan.catalog_generation_token,
        "policy_id": result.plan.policy_id,
        "model_sha256": result.plan.model_sha256,
        "measurement_only": True,
        "valid_for_full_extraction": False,
        "downstream_authorized": False,
        "burst_count": len(result.bursts),
        "frame_count": sum(len(item.frames) for item in result.bursts),
        "edge_section_count": sum(len(item.adjacent_sections) for item in result.bursts),
        "bursts": _json_value(result.bursts),
        "contact_sheet_dispositions": _json_value(contact_sheet_dispositions),
        "source_fingerprints": _json_value(source_fingerprints),
        "estimator_lifecycle": _json_value(estimator_lifecycle),
    }
    payload["generation_token"] = _generation_token(payload)
    return payload


_GENERATION_KEYS = {
    "schema_version",
    "run_id",
    "input_run_id",
    "input_generation_token",
    "catalog_generation_token",
    "policy_id",
    "model_sha256",
    "measurement_only",
    "valid_for_full_extraction",
    "downstream_authorized",
    "burst_count",
    "frame_count",
    "edge_section_count",
    "bursts",
    "contact_sheet_dispositions",
    "source_fingerprints",
    "estimator_lifecycle",
    "generation_token",
}


def _strict_payload(source: Mapping[str, object] | Path) -> dict[str, object]:
    if isinstance(source, Path):
        try:
            value = json.loads(
                source.read_text(encoding="utf-8"),
                parse_constant=lambda item: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON constant {item}")
                ),
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise TemporalBurstPlanError("temporal burst JSON is invalid") from exc
    else:
        value = deepcopy(source) if isinstance(source, dict) else dict(source)
    if not isinstance(value, dict):
        raise TemporalBurstPlanError("temporal burst JSON must be an object")
    return value


def _require_digest(value: object, field: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise TemporalBurstPlanError(f"{field} must be a SHA-256 digest")
    return value


def verify_temporal_burst_generation(
    source: Mapping[str, object] | Path,
) -> dict[str, object]:
    """Strictly validate a canonical temporal-burst JSON projection."""

    payload = _strict_payload(source)
    if set(payload) != _GENERATION_KEYS:
        raise TemporalBurstPlanError("temporal burst schema has unknown or missing fields")
    if payload["schema_version"] != TEMPORAL_BURST_SCHEMA_VERSION:
        raise TemporalBurstPlanError("temporal burst schema version is unsupported")
    if payload["input_run_id"] != EXPECTED_INPUT_RUN_ID or payload["input_generation_token"] != EXPECTED_INPUT_GENERATION_TOKEN:
        raise TemporalBurstPlanError("temporal burst authoritative input is nonmatching")
    if payload["catalog_generation_token"] != EXPECTED_CATALOG_GENERATION_TOKEN:
        raise TemporalBurstPlanError("temporal burst catalog token is nonmatching")
    if payload["policy_id"] != EXPECTED_POLICY_ID or payload["model_sha256"] != EXPECTED_MODEL_SHA256:
        raise TemporalBurstPlanError("temporal burst policy or model is nonmatching")
    if payload["measurement_only"] is not True or payload["valid_for_full_extraction"] is not False or payload["downstream_authorized"] is not False:
        raise TemporalBurstPlanError("temporal burst evidence cannot authorize downstream work")
    if _require_digest(payload["generation_token"], "generation_token") != _generation_token(payload):
        raise TemporalBurstPlanError("temporal burst generation token mismatch")
    bursts = payload["bursts"]
    sheets = payload["contact_sheet_dispositions"]
    if not isinstance(bursts, list) or len(bursts) != 5:
        raise TemporalBurstPlanError("temporal burst schema requires five bursts")
    if payload["burst_count"] != 5 or payload["frame_count"] != 55 or payload["edge_section_count"] != 50:
        raise TemporalBurstPlanError("temporal burst count invariant failed")
    if not isinstance(sheets, list) or len(sheets) != 5:
        raise TemporalBurstPlanError("temporal burst schema requires five sheet dispositions")
    for position, (burst, expected) in enumerate(zip(bursts, EXPECTED_ANCHORS, strict=True)):
        if not isinstance(burst, dict) or not isinstance(burst.get("anchor"), dict):
            raise TemporalBurstPlanError("temporal burst evidence is malformed")
        if burst["anchor"].get("anchor_id") != expected.anchor_id:
            raise TemporalBurstPlanError("temporal burst anchor invariant failed")
        frames = burst.get("frames")
        sections = burst.get("adjacent_sections")
        trace = burst.get("trace")
        if not isinstance(frames, list) or [item.get("offset") for item in frames if isinstance(item, dict)] != list(range(-5, 6)):
            raise TemporalBurstPlanError("temporal burst frame invariant failed")
        if not isinstance(sections, list) or len(sections) != 10:
            raise TemporalBurstPlanError("temporal burst edge invariant failed")
        if not isinstance(trace, dict) or trace.get("outcome") not in (
            "temporally_supported_candidate",
            "persistent_competition",
            "unresolved",
        ):
            raise TemporalBurstPlanError("temporal burst trace invariant failed")
        rehydrated_groupings: list[GroupingResult | None] = []
        measured_regions: list[tuple[RegionalCandidateEvidence, ...]] = []
        for frame_position, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise TemporalBurstPlanError("temporal burst frame evidence is malformed")
            if frame.get("anchor_id") != expected.anchor_id or frame.get("post_anchor") is not (frame_position > 5):
                raise TemporalBurstPlanError("temporal burst frame provenance is invalid")
            lineage = frame.get("lineage")
            if not isinstance(lineage, dict) or lineage.get("recording_id") != expected.recording_id or lineage.get("source_frame_index") != expected.source_frame_index + frame_position - 5:
                raise TemporalBurstPlanError("temporal burst frame lineage is invalid")
            grouping_value = frame.get("grouping")
            decision_value = frame.get("decision")
            status = frame.get("inference_status")
            try:
                grouping = _rehydrate_grouping(
                    grouping_value,
                    field=f"bursts[{position}].frames[{frame_position}].grouping",
                )
                decision = _rehydrate_decision(
                    decision_value,
                    field=f"bursts[{position}].frames[{frame_position}].decision",
                    expected_grouping=grouping,
                )
            except PoseEvidenceError as exc:
                raise TemporalBurstPlanError("temporal burst grouping or tracker evidence is invalid") from exc
            rehydrated_groupings.append(grouping)
            regional = frame.get("regional_candidates")
            if status == "succeeded":
                if grouping is None or decision is None or not isinstance(regional, list) or len(regional) != len(grouping.candidates):
                    raise TemporalBurstPlanError("successful burst frame evidence is incomplete")
                if frame.get("raw_hypothesis_count") != len(grouping.candidates):
                    raise TemporalBurstPlanError("raw hypothesis count does not match grouping")
                for regional_row, candidate in zip(regional, grouping.candidates, strict=True):
                    if not isinstance(regional_row, dict) or regional_row.get("canonical_digest") != candidate.canonical_digest:
                        raise TemporalBurstPlanError("regional candidate evidence is nonmatching")
                    region_rows = regional_row.get("regions")
                    if not isinstance(region_rows, list) or [item.get("region_id") for item in region_rows if isinstance(item, dict)] != ["head", "torso", "left_arm", "right_arm", "left_leg", "right_leg"]:
                        raise TemporalBurstPlanError("regional evidence does not cover six fixed regions")
                    for region_row in region_rows:
                        assert isinstance(region_row, dict)
                        availability = region_row.get("availability")
                        center = region_row.get("center")
                        extent = region_row.get("extent")
                        reasons = region_row.get("reason_codes")
                        if availability == "available":
                            if not isinstance(center, list) or len(center) != 2 or not isinstance(extent, list) or len(extent) != 2:
                                raise TemporalBurstPlanError("available regional evidence lacks geometry")
                        elif availability == "unavailable":
                            if center is not None or extent is not None:
                                raise TemporalBurstPlanError("unavailable regional evidence carries geometry")
                        else:
                            raise TemporalBurstPlanError("regional availability is invalid")
                        if not isinstance(reasons, list) or not reasons:
                            raise TemporalBurstPlanError("regional evidence lacks reason codes")
                expected_regional = tuple(
                    measure_candidate_regions(candidate) for candidate in grouping.candidates
                )
                if regional != _json_value(expected_regional):
                    raise TemporalBurstPlanError("regional evidence does not reproject")
                measured_regions.append(expected_regional)
            elif status == "failed":
                if grouping is not None or decision is not None or regional != []:
                    raise TemporalBurstPlanError("failed burst frame carries fabricated evidence")
                measured_regions.append(())
            else:
                raise TemporalBurstPlanError("burst inference status is invalid")
        for section_position, section in enumerate(sections):
            if not isinstance(section, dict) or section.get("left_offset") != section_position - 5 or section.get("right_offset") != section_position - 4:
                raise TemporalBurstPlanError("adjacent edge section provenance is invalid")
            left = frames[section_position]
            right = frames[section_position + 1]
            pairs = section.get("candidate_pairs")
            if not isinstance(pairs, list):
                raise TemporalBurstPlanError("adjacent candidate pairs are malformed")
            if left["inference_status"] == "failed" or right["inference_status"] == "failed":
                if section.get("disposition") != "inference_failed" or pairs:
                    raise TemporalBurstPlanError("failed adjacent edge disposition is invalid")
            elif len(pairs) != left["raw_hypothesis_count"] * right["raw_hypothesis_count"]:
                raise TemporalBurstPlanError("adjacent Cartesian candidate evidence is incomplete")
            elif section.get("disposition") not in ("measured", "unavailable"):
                raise TemporalBurstPlanError("adjacent edge disposition is invalid")
            else:
                left_grouping = rehydrated_groupings[section_position]
                right_grouping = rehydrated_groupings[section_position + 1]
                assert left_grouping is not None and right_grouping is not None

                def group_id(grouping: GroupingResult, digest: str) -> str | None:
                    return next(
                        (
                            group.group_id
                            for group in grouping.groups
                            if digest in group.member_digests
                        ),
                        None,
                    )

                expected_pairs = tuple(
                    replace(
                        compare_adjacent_candidates(
                            left_candidate,
                            right_candidate,
                            left_offset=section_position - 5,
                            right_offset=section_position - 4,
                        ),
                        left_group_id=group_id(
                            left_grouping, left_candidate.canonical_digest
                        ),
                        right_group_id=group_id(
                            right_grouping, right_candidate.canonical_digest
                        ),
                    )
                    for left_candidate in measured_regions[section_position]
                    for right_candidate in measured_regions[section_position + 1]
                )
                if pairs != _json_value(expected_pairs):
                    raise TemporalBurstPlanError("adjacent candidate evidence does not reproject")
        if trace.get("frames") != frames[:6] or trace.get("anchor_decision") != frames[5].get("decision"):
            raise TemporalBurstPlanError("temporal trace does not match the pre-anchor frames")
        preanchor_complete = all(
            frame.get("inference_status") == "succeeded"
            and all(
                region.get("availability") == "available"
                for candidate in frame.get("regional_candidates", [])
                if isinstance(candidate, dict)
                for region in candidate.get("regions", [])
                if isinstance(region, dict)
            )
            for frame in frames[:6]
        )
        anchor_decision = frames[5].get("decision")
        expected_outcome = "unresolved"
        if preanchor_complete and isinstance(anchor_decision, dict):
            temporal = anchor_decision.get("temporal_evidence")
            if isinstance(temporal, dict) and temporal.get("applied") is True:
                if anchor_decision.get("status") == "selected":
                    expected_outcome = "temporally_supported_candidate"
                elif anchor_decision.get("status") == "ambiguous" and len(
                    frames[5]["grouping"]["groups"]
                ) >= 2:
                    expected_outcome = "persistent_competition"
        if trace.get("outcome") != expected_outcome:
            raise TemporalBurstPlanError("temporal trace outcome does not reproject")
        expected_trace_reasons = {
            "temporally_supported_candidate": [
                "anchor_selected_with_complete_temporal_context"
            ],
            "persistent_competition": [
                "anchor_competition_with_complete_temporal_context"
            ],
        }.get(expected_outcome)
        if expected_trace_reasons is not None and trace.get("reason_codes") != expected_trace_reasons:
            raise TemporalBurstPlanError("temporal trace reasons do not reproject")
        sheet = sheets[position]
        if not isinstance(sheet, dict) or set(sheet) != {
            "status", "path", "sha256", "error_code", "exception_type", "sanitized_message"
        } or sheet.get("status") not in ("written", "failed"):
            raise TemporalBurstPlanError("contact sheet disposition invariant failed")
        if sheet.get("status") == "written":
            if sheet.get("path") != f"contact_sheets/{expected.anchor_id}.png":
                raise TemporalBurstPlanError("contact sheet path is noncanonical")
            _require_digest(sheet.get("sha256"), "contact sheet hash")
    sources = payload["source_fingerprints"]
    if not isinstance(sources, list) or len(sources) != 2:
        raise TemporalBurstPlanError("source fingerprint evidence is incomplete")
    if [row.get("recording_id") for row in sources if isinstance(row, dict)] != [
        "20240321_184704",
        "20240321_185711",
    ]:
        raise TemporalBurstPlanError("source fingerprint recording IDs are invalid")
    for row in sources:
        if not isinstance(row, dict) or set(row) != {"recording_id", "before", "after"} or not isinstance(row.get("before"), dict) or not isinstance(row.get("after"), dict):
            raise TemporalBurstPlanError("source fingerprint evidence is malformed")
        for fingerprint in (row["before"], row["after"]):
            if set(fingerprint) != {"path", "size_bytes", "created_utc", "modified_utc", "sha256"}:
                raise TemporalBurstPlanError("source fingerprint fields are invalid")
            _require_digest(fingerprint.get("sha256"), "source fingerprint hash")
        if row["before"].get("size_bytes") != row["after"].get("size_bytes") or row["before"].get("sha256") != row["after"].get("sha256"):
            raise TemporalBurstPlanError("source fingerprint changed")
    lifecycle = payload["estimator_lifecycle"]
    if not isinstance(lifecycle, list) or len(lifecycle) != 2:
        raise TemporalBurstPlanError("estimator lifecycle evidence is incomplete")
    if [row.get("recording_id") for row in lifecycle if isinstance(row, dict)] != [
        "20240321_184704",
        "20240321_185711",
    ]:
        raise TemporalBurstPlanError("estimator lifecycle recording IDs are invalid")
    for row in lifecycle:
        if not isinstance(row, dict) or set(row) != {"recording_id", "created", "close_attempted", "close_succeeded", "close_error", "report_published_after_close"} or row.get("created") is not True or row.get("close_attempted") is not True or row.get("close_succeeded") is not True or row.get("close_error") is not None or row.get("report_published_after_close") is not True:
            raise TemporalBurstPlanError("estimator close lifecycle is invalid")
    return payload


def _markdown(payload: Mapping[str, object]) -> str:
    bursts = payload["bursts"]
    assert isinstance(bursts, list)
    lines = [
        "# Temporal burst tracking evidence",
        "",
        f"- Schema version: {payload['schema_version']}",
        f"- Run ID: {payload['run_id']}",
        f"- Generation token: {payload['generation_token']}",
        f"- Input generation token: {payload['input_generation_token']}",
        f"- Policy ID: {payload['policy_id']}",
        "- Measurement only: true",
        "- Valid for full extraction: false",
        "- TCC authorization: none",
        f"- Counts: {payload['burst_count']} bursts, {payload['frame_count']} frames, {payload['edge_section_count']} adjacent sections",
        "",
        "## Anchor outcomes",
        "",
    ]
    for burst in bursts:
        assert isinstance(burst, dict)
        anchor = burst["anchor"]
        trace = burst["trace"]
        assert isinstance(anchor, dict) and isinstance(trace, dict)
        lines.append(f"- {anchor['anchor_id']}: {trace['outcome']}")
    lines.extend(("", "No identity, form-quality, extraction, or TCC decision is made by this report.", ""))
    return "\n".join(lines)


def _write_fsync(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _copy_fsync(source: Path, destination: Path) -> None:
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer)
        writer.flush()
        os.fsync(writer.fileno())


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


def publish_temporal_burst_generation(
    source: Mapping[str, object] | Path,
    output_root: Path,
    artifact_root: Path,
) -> Path:
    """Publish one verified generation through an owned atomic directory rename."""

    payload = verify_temporal_burst_generation(source)
    run_id = payload["run_id"]
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) is None:
        raise TemporalBurstPlanError("temporal burst run ID is unsafe")
    generations = Path(output_root).resolve() / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    final = generations / run_id
    if final.exists():
        raise FileExistsError("temporal burst generation already exists")
    transaction = generations / f".{run_id}.txn-{uuid4().hex}"
    transaction.mkdir()
    owner = uuid4().hex
    try:
        _write_fsync(
            transaction / ".owner.json",
            _canonical_bytes({"owner": owner, "run_id": run_id}),
        )
        sheets = payload["contact_sheet_dispositions"]
        assert isinstance(sheets, list)
        for sheet in sheets:
            assert isinstance(sheet, dict)
            if sheet["status"] != "written":
                continue
            relative = Path(str(sheet["path"]))
            if relative.is_absolute() or ".." in relative.parts:
                raise TemporalBurstPlanError("contact sheet path escapes generation")
            source_artifact = (Path(artifact_root).resolve() / relative).resolve()
            if Path(artifact_root).resolve() not in source_artifact.parents:
                raise TemporalBurstPlanError("contact sheet source escapes artifact root")
            if hashlib.sha256(source_artifact.read_bytes()).hexdigest() != sheet["sha256"]:
                raise TemporalBurstPlanError("contact sheet hash mismatch")
            destination = transaction / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_fsync(source_artifact, destination)
        _write_fsync(
            transaction / "temporal_bursts.json",
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n",
        )
        _write_fsync(transaction / "temporal_bursts.md", _markdown(payload).encode("utf-8"))
        verify_temporal_burst_generation_pair(transaction / "temporal_bursts.json")
        _fsync_directory(transaction)
        os.rename(transaction, final)
        _fsync_directory(generations)
    except Exception:
        if transaction.exists():
            marker = transaction / ".owner.json"
            try:
                marker_payload = json.loads(marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                marker_payload = {}
            if marker_payload.get("owner") == owner:
                shutil.rmtree(transaction)
        raise
    return final / "temporal_bursts.json"


def verify_temporal_burst_generation_pair(report_path: Path) -> dict[str, object]:
    report = Path(report_path).resolve()
    if report.name != "temporal_bursts.json" or report.parent.parent.name != "generations":
        raise TemporalBurstPlanError("temporal burst report is not an owned generation")
    marker = report.with_name(".owner.json")
    markdown = report.with_name("temporal_bursts.md")
    if not marker.is_file() or not markdown.is_file():
        raise TemporalBurstPlanError("temporal burst generation pair is incomplete")
    payload = verify_temporal_burst_generation(report)
    try:
        owner = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TemporalBurstPlanError("temporal burst generation owner marker is invalid") from exc
    if not isinstance(owner, dict) or set(owner) != {"owner", "run_id"} or not isinstance(owner["owner"], str) or not owner["owner"] or owner["run_id"] != payload["run_id"]:
        raise TemporalBurstPlanError("temporal burst generation owner marker is invalid")
    if markdown.read_text(encoding="utf-8") != _markdown(payload):
        raise TemporalBurstPlanError("temporal burst Markdown is nonmatching")
    sheets = payload["contact_sheet_dispositions"]
    assert isinstance(sheets, list)
    for sheet in sheets:
        assert isinstance(sheet, dict)
        if sheet["status"] == "written":
            artifact = (report.parent / str(sheet["path"])).resolve()
            if report.parent not in artifact.parents or hashlib.sha256(artifact.read_bytes()).hexdigest() != sheet["sha256"]:
                raise TemporalBurstPlanError("temporal burst artifact is invalid")
    return payload


def _fingerprint_payload(fingerprint: FileFingerprint) -> dict[str, object]:
    return {
        "path": fingerprint.path,
        "size_bytes": fingerprint.size_bytes,
        "created_utc": fingerprint.created_utc,
        "modified_utc": fingerprint.modified_utc,
        "sha256": fingerprint.sha256,
    }


def run_temporal_burst_audit(
    registry,
    catalog,
    input_generation: Path,
    output_root: Path,
    *,
    estimator_factory,
    frame_window_iterator=iter_ros_frame_windows,
) -> Path:
    """Run the fixed 5x11 audit once and publish only after close/source gates."""

    plan = load_temporal_burst_plan(Path(input_generation))
    if registry.pose_model_sha256 != plan.model_sha256:
        raise TemporalBurstPlanError("configured pose model is not authoritative")
    recording_ids = tuple(recording_id for recording_id, _windows in plan.windows_by_recording)
    specs = {item.recording_id: item for item in registry.recordings}
    entries = {item.recording_id: item for item in catalog.entries}
    if tuple(recording_ids) != ("20240321_184704", "20240321_185711"):
        raise TemporalBurstPlanError("temporal burst recordings are not authoritative")
    for recording_id in recording_ids:
        spec = specs.get(recording_id)
        entry = entries.get(recording_id)
        if spec is None or entry is None or not spec.enabled or not entry.enabled:
            raise TemporalBurstPlanError("temporal burst recording is missing or disabled")
        if spec.role != "full_candidate" or entry.role != "full_candidate":
            raise TemporalBurstPlanError("temporal burst recording role is invalid")
        if spec.expected_sha256 != entry.expected_sha256:
            raise TemporalBurstPlanError("temporal burst source checksum binding is invalid")
    if Path(registry.pose_model).resolve().is_relative_to(Path(output_root).resolve()):
        raise TemporalBurstPlanError("pose model cannot be inside the burst output root")

    output = Path(output_root).resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ-temporal-bursts")
    artifact_root = output / f".{run_id}.artifacts-{uuid4().hex}"
    artifact_root.mkdir()
    owner = uuid4().hex
    (artifact_root / ".owner").write_text(owner, encoding="utf-8")
    before: dict[str, FileFingerprint] = {}
    estimators: dict[str, object] = {}
    observations: list[tuple[str, tuple[WindowFrameObservation, ...]]] = []
    lifecycle: list[dict[str, object]] = []
    result: TemporalBurstResult | None = None
    try:
        for recording_id, windows in plan.windows_by_recording:
            spec = specs[recording_id]
            source_before = fingerprint_file(spec.source_bag)
            if source_before.sha256 != spec.expected_sha256:
                raise TemporalBurstPlanError("temporal burst source checksum is nonmatching")
            before[recording_id] = source_before
            estimator = estimator_factory(recording_id)
            if any(estimator is existing for existing in estimators.values()):
                raise TemporalBurstPlanError("estimator instances must be unique per recording")
            if getattr(estimator, "model_sha256", None) != registry.pose_model_sha256:
                raise TemporalBurstPlanError("estimator model checksum is nonmatching")
            estimators[recording_id] = estimator
            rows = tuple(
                frame_window_iterator(
                    spec.source_bag,
                    EXPECTED_RGB_TOPIC,
                    windows,
                )
            )
            for window in windows:
                window_rows = tuple(row for row in rows if row.window_id == window.window_id)
                observations.append((window.window_id, window_rows))
        result = measure_temporal_bursts(plan, tuple(observations), estimators)
    finally:
        close_error: BaseException | None = None
        for recording_id, estimator in estimators.items():
            row = {
                "recording_id": recording_id,
                "created": True,
                "close_attempted": True,
                "close_succeeded": False,
                "close_error": None,
                "report_published_after_close": False,
            }
            try:
                estimator.close()
                row["close_succeeded"] = True
            except BaseException as exc:
                row["close_error"] = " ".join(str(exc).split()) or "exception message unavailable"
                if close_error is None:
                    close_error = exc
            lifecycle.append(row)
        if result is None or close_error is not None:
            marker = artifact_root / ".owner"
            if artifact_root.exists() and marker.is_file() and marker.read_text(encoding="utf-8") == owner:
                shutil.rmtree(artifact_root)
        if close_error is not None:
            raise close_error
    try:
        assert result is not None
        source_rows: list[dict[str, object]] = []
        for recording_id in recording_ids:
            after = fingerprint_file(specs[recording_id].source_bag)
            verify_unchanged(before[recording_id], after)
            source_rows.append(
                {
                    "recording_id": recording_id,
                    "before": _fingerprint_payload(before[recording_id]),
                    "after": _fingerprint_payload(after),
                }
            )
        dispositions = tuple(
            render_burst_contact_sheet(rows, burst, artifact_root)
            for (_anchor_id, rows), burst in zip(observations, result.bursts, strict=True)
        )
        finalized_lifecycle = tuple(
            {**row, "report_published_after_close": True} for row in lifecycle
        )
        payload = temporal_burst_to_dict(
            result,
            run_id=run_id,
            contact_sheet_dispositions=dispositions,
            source_fingerprints=tuple(source_rows),
            estimator_lifecycle=finalized_lifecycle,
        )
        report = publish_temporal_burst_generation(payload, output, artifact_root)
        verify_temporal_burst_generation_pair(report)
        return report
    finally:
        marker = artifact_root / ".owner"
        if artifact_root.exists() and marker.is_file() and marker.read_text(encoding="utf-8") == owner:
            shutil.rmtree(artifact_root)


__all__ = [
    "AdjacentFrameSection",
    "EXPECTED_ANCHORS",
    "EXPECTED_CATALOG_GENERATION_TOKEN",
    "EXPECTED_INPUT_GENERATION_TOKEN",
    "EXPECTED_INPUT_RUN_ID",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_POLICY_ID",
    "TEMPORAL_BURST_SCHEMA_VERSION",
    "TemporalBurstPlan",
    "TemporalBurstPlanError",
    "TemporalBurstMeasurement",
    "TemporalBurstResult",
    "load_temporal_burst_plan",
    "measure_temporal_bursts",
    "publish_temporal_burst_generation",
    "run_temporal_burst_audit",
    "temporal_burst_to_dict",
    "verify_temporal_burst_generation",
    "verify_temporal_burst_generation_pair",
]
