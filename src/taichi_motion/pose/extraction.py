"""Streamed raw-pose extraction contracts and orchestration."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Callable, Iterator
from uuid import UUID, uuid4

from ..fingerprint import FileFingerprint, fingerprint_file, verify_unchanged
from ..frame_stream import FrameObservation, iter_ros_frames
from ..recording_catalog import CatalogEntry, CatalogResult
from ..recording_config import RecordingRegistry, RecordingSpec
from ..run_paths import allocate_run_dir
from .extraction_gate import EXPECTED_MODEL_SHA256, EXPECTED_RECORDING_IDS, ExtractionDecision
from .grouping import (
    AUDIT_ONLY_POLICY,
    GroupingResult,
    build_candidate_diagnostic,
    group_pose_hypotheses,
)
from .schema import POSE_LANDMARK_NAMES, PoseFrame
from .storage import PoseParquetSink, PoseTableSummary, RawPoseRow, verify_pose_table
from .tracking import PrimaryPersonTracker, TrackDecision, TrackingLineage


_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")
_IMAGE_TYPES = frozenset({"sensor_msgs/msg/Image", "sensor_msgs/Image"})
FrameIterator = Callable[..., Iterator[FrameObservation]]
EstimatorFactory = Callable[..., object]


@dataclass(frozen=True, slots=True)
class RecordingPoseManifest:
    """Verified evidence for one streamed raw-pose table."""

    recording_id: str
    role: str
    expected_source_sha256: str
    source_before: FileFingerprint
    source_after: FileFingerprint
    model_basename: str
    model_sha256: str
    selected_topic: str
    first_source_frame_index: int
    last_source_frame_index: int
    first_bag_timestamp_ns: int
    last_bag_timestamp_ns: int
    frame_count: int
    row_count: int
    selected_frame_count: int
    ambiguous_frame_count: int
    unavailable_frame_count: int
    inference_failed_frame_count: int
    decoder_diagnostic_frame_count: int
    invalid_landmark_count: int
    table: PoseTableSummary
    estimator_created: bool
    estimator_close_succeeded: bool
    manifest_built_after_estimator_close: bool
    evidence_policy_id: str
    decision_token: str
    burst_generation_token: str
    catalog_generation_token: str
    overlay_candidate_frame_indices: tuple[int, ...]
    overlays: tuple["PoseOverlayArtifact", ...]

    def __post_init__(self) -> None:
        if _SAFE_ID.fullmatch(self.recording_id) is None:
            raise ValueError("recording manifest ID is unsafe")
        if self.frame_count <= 0 or self.row_count != self.frame_count * 33:
            raise ValueError("recording manifest frame and row counts are nonmatching")
        outcomes = (
            self.selected_frame_count
            + self.ambiguous_frame_count
            + self.unavailable_frame_count
        )
        if outcomes != self.frame_count:
            raise ValueError("recording manifest outcome counts are nonmatching")
        if self.table.frame_count != self.frame_count or self.table.row_count != self.row_count:
            raise ValueError("recording manifest and table counts are nonmatching")
        if (
            self.table.recording_id != self.recording_id
            or self.table.source_sha256 != self.source_before.sha256
            or self.table.model_sha256 != self.model_sha256
        ):
            raise ValueError("recording manifest table provenance is nonmatching")
        if (
            self.source_before.sha256 != self.expected_source_sha256
            or self.source_after.sha256 != self.expected_source_sha256
            or self.source_before.size_bytes != self.source_after.size_bytes
        ):
            raise ValueError("recording manifest source provenance is nonmatching")
        if not self.estimator_created or not self.estimator_close_succeeded:
            raise ValueError("recording manifest requires successful estimator lifecycle")
        if not self.manifest_built_after_estimator_close:
            raise ValueError("recording manifest must be built after estimator close")
        if not self.overlays:
            raise ValueError("recording manifest requires compact overlays")
        if any(overlay.recording_id != self.recording_id for overlay in self.overlays):
            raise ValueError("recording overlay provenance is nonmatching")


@dataclass(frozen=True, slots=True)
class PoseOverlayArtifact:
    recording_id: str
    role: str
    source_frame_index: int
    tracking_status: str
    path: Path
    width: int
    height: int
    byte_size: int
    sha256: str

    def __post_init__(self) -> None:
        if _SAFE_ID.fullmatch(self.recording_id) is None:
            raise ValueError("overlay recording ID is unsafe")
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("overlay role must be non-empty")
        _nonnegative_integer(self.source_frame_index, "overlay source frame index")
        if self.tracking_status not in {"selected", "ambiguous", "unavailable"}:
            raise ValueError("overlay tracking status is invalid")
        if self.width <= 0 or self.height <= 0 or self.byte_size <= 0:
            raise ValueError("overlay dimensions and byte size must be positive")
        _sha(self.sha256, "overlay hash")


@dataclass(frozen=True, slots=True)
class PoseExtractionCollection:
    """Canonical paired raw-pose extraction result."""

    run_id: str
    decision: ExtractionDecision
    recordings: tuple[RecordingPoseManifest, ...]
    generation_token: str = ""

    def __post_init__(self) -> None:
        if re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-pose-extraction", self.run_id) is None:
            raise ValueError("pose extraction run ID is invalid")
        if tuple(row.recording_id for row in self.recordings) != EXPECTED_RECORDING_IDS:
            raise ValueError("recordings must contain both sorted authorized recording IDs")
        if tuple(row.recording_id for row in self.recordings) != self.decision.recording_ids:
            raise ValueError("recordings and extraction decision are nonmatching")
        if len({row.model_sha256 for row in self.recordings}) != 1:
            raise ValueError("recording model hashes are nonmatching")
        if any(row.decision_token != self.decision.decision_token for row in self.recordings):
            raise ValueError("recording decision tokens are nonmatching")
        if any(row.evidence_policy_id != AUDIT_ONLY_POLICY.policy_id for row in self.recordings):
            raise ValueError("recording evidence policy is nonmatching")
        expected = hashlib.sha256(_canonical_bytes(_collection_payload(self, include_token=False))).hexdigest()
        if self.generation_token and self.generation_token != expected:
            raise ValueError("pose extraction generation token is nonmatching")
        object.__setattr__(self, "generation_token", expected)


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _fingerprint_payload(value: FileFingerprint) -> dict[str, object]:
    return {
        "basename": Path(value.path).name,
        "size_bytes": value.size_bytes,
        "created_utc": value.created_utc,
        "modified_utc": value.modified_utc,
        "sha256": value.sha256,
    }


def _table_payload(value: PoseTableSummary) -> dict[str, object]:
    return {
        "relative_path": f"{value.recording_id}/raw_pose.parquet",
        "byte_size": value.byte_size,
        "sha256": value.sha256,
        "schema_sha256": value.schema_sha256,
        "recording_id": value.recording_id,
        "source_sha256": value.source_sha256,
        "model_sha256": value.model_sha256,
        "frame_count": value.frame_count,
        "row_count": value.row_count,
        "row_group_count": value.row_group_count,
    }


def _recording_payload(value: RecordingPoseManifest) -> dict[str, object]:
    return {
        "recording_id": value.recording_id,
        "role": value.role,
        "expected_source_sha256": value.expected_source_sha256,
        "source_before": _fingerprint_payload(value.source_before),
        "source_after": _fingerprint_payload(value.source_after),
        "model_basename": value.model_basename,
        "model_sha256": value.model_sha256,
        "selected_topic": value.selected_topic,
        "first_source_frame_index": value.first_source_frame_index,
        "last_source_frame_index": value.last_source_frame_index,
        "first_bag_timestamp_ns": value.first_bag_timestamp_ns,
        "last_bag_timestamp_ns": value.last_bag_timestamp_ns,
        "frame_count": value.frame_count,
        "row_count": value.row_count,
        "selected_frame_count": value.selected_frame_count,
        "ambiguous_frame_count": value.ambiguous_frame_count,
        "unavailable_frame_count": value.unavailable_frame_count,
        "inference_failed_frame_count": value.inference_failed_frame_count,
        "decoder_diagnostic_frame_count": value.decoder_diagnostic_frame_count,
        "invalid_landmark_count": value.invalid_landmark_count,
        "table": _table_payload(value.table),
        "estimator_created": value.estimator_created,
        "estimator_close_succeeded": value.estimator_close_succeeded,
        "manifest_built_after_estimator_close": value.manifest_built_after_estimator_close,
        "evidence_policy_id": value.evidence_policy_id,
        "decision_token": value.decision_token,
        "burst_generation_token": value.burst_generation_token,
        "catalog_generation_token": value.catalog_generation_token,
        "overlay_candidate_frame_indices": list(value.overlay_candidate_frame_indices),
        "overlays": [
            {
                "relative_path": f"overlays/{overlay.recording_id}/{overlay.path.name}",
                "role": overlay.role,
                "source_frame_index": overlay.source_frame_index,
                "tracking_status": overlay.tracking_status,
                "width": overlay.width,
                "height": overlay.height,
                "byte_size": overlay.byte_size,
                "sha256": overlay.sha256,
            }
            for overlay in value.overlays
        ],
    }


def _collection_payload(
    value: PoseExtractionCollection, *, include_token: bool = True
) -> dict[str, object]:
    recordings = [_recording_payload(row) for row in value.recordings]
    payload: dict[str, object] = {
        "schema_version": 1,
        "run_id": value.run_id,
        "decision_token": value.decision.decision_token,
        "burst_run_id": value.decision.burst_run_id,
        "burst_generation_token": value.decision.burst_generation_token,
        "catalog_generation_token": value.decision.catalog_generation_token,
        "model_sha256": value.recordings[0].model_sha256,
        "evidence_policy_id": AUDIT_ONLY_POLICY.policy_id,
        "recordings": recordings,
        "frame_count": sum(row.frame_count for row in value.recordings),
        "row_count": sum(row.row_count for row in value.recordings),
        "selected_frame_count": sum(row.selected_frame_count for row in value.recordings),
        "ambiguous_frame_count": sum(row.ambiguous_frame_count for row in value.recordings),
        "unavailable_frame_count": sum(row.unavailable_frame_count for row in value.recordings),
        "inference_failed_frame_count": sum(row.inference_failed_frame_count for row in value.recordings),
        "invalid_landmark_count": sum(row.invalid_landmark_count for row in value.recordings),
        "raw_pose_only": True,
        "full_rgb_retained": False,
        "depth_extracted": False,
        "valid_for_cleaning_review": False,
        "tcc_authorized": False,
        "form_or_quality_assessment_authorized": False,
    }
    if include_token:
        payload["generation_token"] = value.generation_token
    return payload


def pose_extraction_to_dict(value: PoseExtractionCollection) -> dict[str, object]:
    """Project a paired collection into its exact canonical JSON mapping."""

    return _collection_payload(value)


_COLLECTION_KEYS = frozenset(
    {
        "schema_version", "run_id", "decision_token", "burst_run_id",
        "burst_generation_token", "catalog_generation_token", "model_sha256",
        "evidence_policy_id", "recordings", "frame_count", "row_count",
        "selected_frame_count", "ambiguous_frame_count", "unavailable_frame_count",
        "inference_failed_frame_count", "invalid_landmark_count", "raw_pose_only",
        "full_rgb_retained", "depth_extracted", "valid_for_cleaning_review",
        "tcc_authorized", "form_or_quality_assessment_authorized", "generation_token",
    }
)
_RECORDING_PAYLOAD_KEYS = frozenset(
    {
        "recording_id", "role", "expected_source_sha256", "source_before", "source_after",
        "model_basename", "model_sha256", "selected_topic", "first_source_frame_index",
        "last_source_frame_index", "first_bag_timestamp_ns", "last_bag_timestamp_ns",
        "frame_count", "row_count", "selected_frame_count", "ambiguous_frame_count",
        "unavailable_frame_count", "inference_failed_frame_count",
        "decoder_diagnostic_frame_count", "invalid_landmark_count", "table",
        "estimator_created", "estimator_close_succeeded",
        "manifest_built_after_estimator_close", "evidence_policy_id", "decision_token",
        "burst_generation_token", "catalog_generation_token",
        "overlay_candidate_frame_indices",
        "overlays",
    }
)
_FINGERPRINT_KEYS = frozenset(
    {"basename", "size_bytes", "created_utc", "modified_utc", "sha256"}
)
_TABLE_KEYS = frozenset(
    {
        "relative_path", "byte_size", "sha256", "schema_sha256", "recording_id",
        "source_sha256", "model_sha256", "frame_count", "row_count", "row_group_count",
    }
)


def _exact_mapping(value: object, keys: frozenset[str], context: str) -> dict[str, object]:
    if not isinstance(value, dict) or frozenset(value) != keys:
        raise ValueError(f"{context} keys are nonmatching")
    return value


def _sha(value: object, context: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{context} must be a lowercase SHA-256")
    return value


def _count(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-negative integer")
    return value


def _validate_recording_payload(
    value: object,
    *,
    expected_id: str,
    collection: dict[str, object],
) -> dict[str, object]:
    row = _exact_mapping(value, _RECORDING_PAYLOAD_KEYS, "recording manifest")
    if row["recording_id"] != expected_id or row["role"] != "full_candidate":
        raise ValueError("recording manifest identity is nonmatching")
    source_hash = _sha(row["expected_source_sha256"], "expected source hash")
    for field in ("source_before", "source_after"):
        fingerprint = _exact_mapping(row[field], _FINGERPRINT_KEYS, field)
        if _sha(fingerprint["sha256"], f"{field} hash") != source_hash:
            raise ValueError("recording source fingerprints are nonmatching")
        _count(fingerprint["size_bytes"], f"{field} size")
    if row["model_sha256"] != collection["model_sha256"]:
        raise ValueError("recording model hash is nonmatching")
    if row["decision_token"] != collection["decision_token"]:
        raise ValueError("recording decision token is nonmatching")
    if row["burst_generation_token"] != collection["burst_generation_token"]:
        raise ValueError("recording burst token is nonmatching")
    if row["catalog_generation_token"] != collection["catalog_generation_token"]:
        raise ValueError("recording catalog token is nonmatching")
    if row["evidence_policy_id"] != collection["evidence_policy_id"]:
        raise ValueError("recording policy is nonmatching")
    for field in ("estimator_created", "estimator_close_succeeded", "manifest_built_after_estimator_close"):
        if row[field] is not True:
            raise ValueError("recording estimator lifecycle is incomplete")
    frame_count = _count(row["frame_count"], "recording frame count")
    row_count = _count(row["row_count"], "recording row count")
    if frame_count <= 0 or row_count != frame_count * 33:
        raise ValueError("recording frame and row counts are nonmatching")
    outcomes = sum(
        _count(row[field], field)
        for field in ("selected_frame_count", "ambiguous_frame_count", "unavailable_frame_count")
    )
    if outcomes != frame_count:
        raise ValueError("recording outcome counts are nonmatching")
    table = _exact_mapping(row["table"], _TABLE_KEYS, "pose table")
    if (
        table["relative_path"] != f"{expected_id}/raw_pose.parquet"
        or table["recording_id"] != expected_id
        or table["source_sha256"] != source_hash
        or table["model_sha256"] != row["model_sha256"]
        or table["frame_count"] != frame_count
        or table["row_count"] != row_count
    ):
        raise ValueError("pose table manifest is nonmatching")
    _sha(table["sha256"], "pose table hash")
    _sha(table["schema_sha256"], "pose table schema hash")
    _count(table["byte_size"], "pose table byte size")
    if _count(table["row_group_count"], "pose table row groups") <= 0:
        raise ValueError("pose table must contain row groups")
    indices = row["overlay_candidate_frame_indices"]
    if not isinstance(indices, list) or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices
    ) or len(indices) != len(set(indices)):
        raise ValueError("overlay candidate frame indices are invalid")
    overlays = row["overlays"]
    overlay_keys = frozenset(
        {"relative_path", "role", "source_frame_index", "tracking_status", "width", "height", "byte_size", "sha256"}
    )
    if not isinstance(overlays, list) or not overlays:
        raise ValueError("recording compact overlays are missing")
    for overlay in overlays:
        item = _exact_mapping(overlay, overlay_keys, "pose overlay")
        expected_prefix = f"overlays/{expected_id}/"
        relative = item["relative_path"]
        if (
            not isinstance(relative, str)
            or not relative.startswith(expected_prefix)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise ValueError("pose overlay path is invalid")
        _sha(item["sha256"], "pose overlay hash")
        for field in ("source_frame_index", "width", "height", "byte_size"):
            if _count(item[field], f"pose overlay {field}") <= (0 if field != "source_frame_index" else -1):
                raise ValueError("pose overlay dimensions are invalid")
        if item["tracking_status"] not in {"selected", "ambiguous", "unavailable"}:
            raise ValueError("pose overlay tracking status is invalid")
    return row


def verify_pose_extraction_generation(source: Path | dict[str, object]) -> dict[str, object]:
    """Strictly verify one canonical pose-extraction JSON projection."""

    if isinstance(source, Path):
        try:
            payload = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("pose extraction JSON is unreadable") from exc
    else:
        payload = source
    result = _exact_mapping(payload, _COLLECTION_KEYS, "pose extraction")
    if result["schema_version"] != 1:
        raise ValueError("pose extraction schema version is unsupported")
    if re.fullmatch(r"\d{8}T\d{6}\.\d{6}Z-pose-extraction", str(result["run_id"])) is None:
        raise ValueError("pose extraction run ID is invalid")
    for field in ("decision_token", "burst_generation_token", "catalog_generation_token", "model_sha256"):
        _sha(result[field], field)
    if result["evidence_policy_id"] != AUDIT_ONLY_POLICY.policy_id:
        raise ValueError("pose extraction evidence policy is nonmatching")
    flags = {
        "raw_pose_only": True,
        "full_rgb_retained": False,
        "depth_extracted": False,
        "valid_for_cleaning_review": False,
        "tcc_authorized": False,
        "form_or_quality_assessment_authorized": False,
    }
    if any(result[field] is not expected for field, expected in flags.items()):
        raise ValueError("pose extraction stage flags are nonmatching")
    recordings = result["recordings"]
    if not isinstance(recordings, list) or len(recordings) != 2:
        raise ValueError("pose extraction requires two recording manifests")
    rows = [
        _validate_recording_payload(recordings[index], expected_id=recording_id, collection=result)
        for index, recording_id in enumerate(EXPECTED_RECORDING_IDS)
    ]
    aggregates = {
        "frame_count": "frame_count",
        "row_count": "row_count",
        "selected_frame_count": "selected_frame_count",
        "ambiguous_frame_count": "ambiguous_frame_count",
        "unavailable_frame_count": "unavailable_frame_count",
        "inference_failed_frame_count": "inference_failed_frame_count",
        "invalid_landmark_count": "invalid_landmark_count",
    }
    for aggregate, field in aggregates.items():
        if _count(result[aggregate], aggregate) != sum(int(row[field]) for row in rows):
            raise ValueError(f"pose extraction {aggregate} is nonmatching")
    token = _sha(result["generation_token"], "generation token")
    semantic = dict(result)
    del semantic["generation_token"]
    if hashlib.sha256(_canonical_bytes(semantic)).hexdigest() != token:
        raise ValueError("pose extraction generation token is nonmatching")
    return result


def _pose_extraction_markdown(payload: dict[str, object]) -> str:
    rows = payload["recordings"]
    assert isinstance(rows, list)
    lines = [
        "# Raw Pose Extraction Evidence",
        "",
        f"- Run ID: `{payload['run_id']}`",
        f"- Generation token: `{payload['generation_token']}`",
        f"- Decision token: `{payload['decision_token']}`",
        f"- Burst generation token: `{payload['burst_generation_token']}`",
        f"- Catalog generation token: `{payload['catalog_generation_token']}`",
        "- Scope: raw pose only; no cleaning, depth extraction, TCC, form, or quality assessment.",
        "",
        "| Recording | Frames | Rows | Selected | Ambiguous | Unavailable |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        assert isinstance(row, dict)
        lines.append(
            f"| {row['recording_id']} | {row['frame_count']} | {row['row_count']} | "
            f"{row['selected_frame_count']} | {row['ambiguous_frame_count']} | "
            f"{row['unavailable_frame_count']} |"
        )
    return "\n".join(lines) + "\n"


def _verify_pose_extraction_pair(
    json_path: Path, *, require_final_name: bool
) -> dict[str, object]:
    source = Path(json_path).resolve()
    if source.name != "pose_extraction.json":
        raise ValueError("pose extraction JSON basename is invalid")
    payload = verify_pose_extraction_generation(source)
    if require_final_name and source.parent.name != payload["run_id"]:
        raise ValueError("pose extraction generation directory is nonmatching")
    marker_path = source.parent / ".transaction-owner.json"
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("pose extraction owner marker is unreadable") from exc
    marker = _exact_mapping(marker, frozenset({"owner", "run_id"}), "owner marker")
    if marker["run_id"] != payload["run_id"] or not isinstance(marker["owner"], str):
        raise ValueError("pose extraction owner marker is nonmatching")
    try:
        UUID(marker["owner"])
    except (ValueError, AttributeError) as exc:
        raise ValueError("pose extraction owner marker is invalid") from exc
    markdown = source.with_name("pose_extraction.md")
    if not markdown.is_file() or markdown.read_bytes() != _pose_extraction_markdown(payload).encode("utf-8"):
        raise ValueError("pose extraction Markdown projection is nonmatching")
    recordings = payload["recordings"]
    assert isinstance(recordings, list)
    for recording in recordings:
        assert isinstance(recording, dict)
        overlays = recording["overlays"]
        assert isinstance(overlays, list)
        for overlay in overlays:
            assert isinstance(overlay, dict)
            artifact = (source.parent / str(overlay["relative_path"])).resolve()
            try:
                artifact.relative_to(source.parent)
            except ValueError as exc:
                raise ValueError("pose overlay escapes generation directory") from exc
            if (
                not artifact.is_file()
                or artifact.stat().st_size != overlay["byte_size"]
                or _file_digest(artifact) != overlay["sha256"]
            ):
                raise ValueError("pose overlay artifact is nonmatching")
            from PIL import Image

            with Image.open(artifact) as image:
                if image.size != (overlay["width"], overlay["height"]):
                    raise ValueError("pose overlay dimensions are nonmatching")
    return payload


def verify_pose_extraction_generation_pair(json_path: Path) -> dict[str, object]:
    """Verify one owner-marked canonical JSON/Markdown generation pair."""

    return _verify_pose_extraction_pair(json_path, require_final_name=True)


def _nonnegative_integer(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be non-negative")
    return value


def _diagnostics(*values: Iterable[str]) -> tuple[str, ...]:
    codes: set[str] = set()
    for collection in values:
        for code in collection:
            if not isinstance(code, str) or not code:
                raise ValueError("diagnostic codes must be non-empty strings")
            codes.add(code)
    return tuple(sorted(codes))


def next_mediapipe_timestamp_ms(
    bag_timestamp_ns: int,
    previous_ms: int | None,
) -> tuple[int, tuple[str, ...]]:
    """Convert source nanoseconds to a strictly increasing video timestamp."""

    timestamp_ns = _nonnegative_integer(bag_timestamp_ns, "bag_timestamp_ns")
    if previous_ms is not None:
        previous = _nonnegative_integer(previous_ms, "previous_ms")
    else:
        previous = None
    converted = timestamp_ns // 1_000_000
    if previous is not None and converted <= previous:
        return previous + 1, ("mediapipe_timestamp_adjusted_for_monotonicity",)
    return converted, ()


def _frame_index(frame: FrameObservation) -> int:
    if frame.frame_index is None:
        raise ValueError("pose extraction requires a source frame index")
    return _nonnegative_integer(frame.frame_index, "source_frame_index")


def _invalid_rows(
    frame: FrameObservation,
    *,
    recording_id: str,
    source_sha256: str,
    model_sha256: str,
    mediapipe_timestamp_ms: int,
    tracking_status: str,
    raw_hypothesis_count: int,
    group_count: int,
    codes: tuple[str, ...],
) -> tuple[RawPoseRow, ...]:
    return tuple(
        RawPoseRow(
            recording_id=recording_id,
            source_sha256=source_sha256,
            model_sha256=model_sha256,
            bag_timestamp_ns=frame.bag_timestamp_ns,
            header_timestamp_ns=frame.header_timestamp_ns,
            source_frame_index=_frame_index(frame),
            mediapipe_timestamp_ms=mediapipe_timestamp_ms,
            image_width=frame.width,
            image_height=frame.height,
            landmark_index=index,
            landmark_name=name,
            track_id=None,
            raw_hypothesis_count=raw_hypothesis_count,
            group_count=group_count,
            tracking_status=tracking_status,
            x=None,
            y=None,
            z=None,
            world_x=None,
            world_y=None,
            world_z=None,
            visibility=None,
            presence=None,
            valid=False,
            variant="raw",
            diagnostic_codes=codes,
        )
        for index, name in enumerate(POSE_LANDMARK_NAMES)
    )


def project_failed_frame(
    frame: FrameObservation,
    *,
    codes: tuple[str, ...],
    recording_id: str,
    source_sha256: str,
    model_sha256: str,
    mediapipe_timestamp_ms: int,
) -> tuple[RawPoseRow, ...]:
    """Represent a decoded frame whose inference produced no pose payload."""

    if not isinstance(codes, tuple) or not codes:
        raise ValueError("failed frame codes must be a non-empty tuple")
    return _invalid_rows(
        frame,
        recording_id=recording_id,
        source_sha256=source_sha256,
        model_sha256=model_sha256,
        mediapipe_timestamp_ms=mediapipe_timestamp_ms,
        tracking_status="unavailable",
        raw_hypothesis_count=0,
        group_count=0,
        codes=_diagnostics(frame.diagnostic_codes, codes),
    )


def _validate_pose_lineage(
    frame: FrameObservation,
    pose: PoseFrame,
    recording_id: str,
) -> None:
    if (
        pose.recording_id != recording_id
        or pose.bag_timestamp_ns != frame.bag_timestamp_ns
        or pose.header_timestamp_ns != frame.header_timestamp_ns
        or pose.frame_index != _frame_index(frame)
        or pose.image_width != frame.width
        or pose.image_height != frame.height
    ):
        raise ValueError("pose estimator output lineage is nonmatching")


def project_pose_frame(
    frame: FrameObservation,
    pose: PoseFrame,
    grouping: GroupingResult,
    decision: TrackDecision,
    *,
    recording_id: str,
    source_sha256: str,
    model_sha256: str,
    mediapipe_timestamp_ms: int,
) -> tuple[RawPoseRow, ...]:
    """Project one grouped/tracked pose result into exactly 33 raw rows."""

    if not isinstance(frame, FrameObservation):
        raise TypeError("frame must be FrameObservation")
    if not isinstance(pose, PoseFrame):
        raise TypeError("pose must be PoseFrame")
    if not isinstance(grouping, GroupingResult):
        raise TypeError("grouping must be GroupingResult")
    if not isinstance(decision, TrackDecision):
        raise TypeError("decision must be TrackDecision")
    _validate_pose_lineage(frame, pose, recording_id)
    if decision.grouping != grouping:
        raise ValueError("tracking decision grouping is nonmatching")
    raw_count = len(pose.people)
    group_count = len(grouping.groups)
    base_codes = _diagnostics(
        frame.diagnostic_codes,
        pose.diagnostic_codes,
        decision.reasons,
    )
    if decision.status != "selected":
        status = "ambiguous" if decision.status == "ambiguous" else "unavailable"
        return _invalid_rows(
            frame,
            recording_id=recording_id,
            source_sha256=source_sha256,
            model_sha256=model_sha256,
            mediapipe_timestamp_ms=mediapipe_timestamp_ms,
            tracking_status=status,
            raw_hypothesis_count=raw_count,
            group_count=group_count,
            codes=base_codes,
        )
    selected_diagnostic = decision.representative_diagnostic
    if selected_diagnostic is None or decision.track_id is None:
        raise ValueError("selected tracking decision has no person or track ID")
    selected_people = tuple(
        person
        for person in pose.people
        if person.detection_index == selected_diagnostic.raw_detection_index
        and build_candidate_diagnostic(person, person.detection_index) == selected_diagnostic
    )
    if len(selected_people) != 1:
        raise ValueError("selected tracking payload is absent from pose hypotheses")
    selected_person = selected_people[0]
    rows: list[RawPoseRow] = []
    for landmark in selected_person.landmarks:
        valid = landmark.valid
        rows.append(
            RawPoseRow(
                recording_id=recording_id,
                source_sha256=source_sha256,
                model_sha256=model_sha256,
                bag_timestamp_ns=frame.bag_timestamp_ns,
                header_timestamp_ns=frame.header_timestamp_ns,
                source_frame_index=_frame_index(frame),
                mediapipe_timestamp_ms=mediapipe_timestamp_ms,
                image_width=frame.width,
                image_height=frame.height,
                landmark_index=landmark.index,
                landmark_name=landmark.name,
                track_id=decision.track_id,
                raw_hypothesis_count=raw_count,
                group_count=group_count,
                tracking_status="selected",
                x=landmark.x if valid else None,
                y=landmark.y if valid else None,
                z=landmark.z if valid else None,
                world_x=landmark.world_x if valid else None,
                world_y=landmark.world_y if valid else None,
                world_z=landmark.world_z if valid else None,
                visibility=landmark.visibility if valid else None,
                presence=landmark.presence if valid else None,
                valid=valid,
                variant="raw",
                diagnostic_codes=_diagnostics(base_codes, landmark.diagnostic_codes),
            )
        )
    return tuple(rows)


def _connection_value(connection: object, field: str) -> object | None:
    if isinstance(connection, dict):
        return connection.get(field)
    return getattr(connection, field, None)


def _color_topic(entry: CatalogEntry) -> tuple[str, int | None, int | None, int | None]:
    if entry.structural is None:
        raise ValueError("catalog entry has no structural observation")
    candidates: list[tuple[str, int | None, int | None, int | None]] = []
    for connection in entry.structural.connections:
        topic = str(_connection_value(connection, "topic") or "")
        msgtype = str(_connection_value(connection, "msgtype") or "")
        lowered = topic.casefold()
        if msgtype not in _IMAGE_TYPES and not msgtype.endswith("/Image"):
            continue
        if "color" not in lowered and "rgb" not in lowered:
            continue
        start = _connection_value(connection, "start_ns")
        end = _connection_value(connection, "end_ns")
        count = _connection_value(connection, "count")
        candidates.append(
            (
                topic,
                start if isinstance(start, int) and not isinstance(start, bool) else entry.structural.start_ns,
                end if isinstance(end, int) and not isinstance(end, bool) else entry.structural.end_ns,
                count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else None,
            )
        )
    if len(candidates) != 1:
        raise ValueError("catalog entry must expose exactly one RGB/color image topic")
    return candidates[0]


def _preflight_recording(
    spec: RecordingSpec,
    entry: CatalogEntry,
    decision: ExtractionDecision,
    model_path: Path,
    model_sha256: str,
) -> tuple[FileFingerprint, str, int | None, int | None, int | None]:
    if _SAFE_ID.fullmatch(spec.recording_id) is None:
        raise ValueError("recording ID must be a safe identifier")
    if (
        entry.recording_id != spec.recording_id
        or entry.source_bag.resolve() != spec.source_bag.resolve()
        or entry.role != spec.role
        or entry.enabled != spec.enabled
    ):
        raise ValueError("registry and catalog recording entries are nonmatching")
    if not spec.enabled or spec.role != "full_candidate" or entry.status != "complete":
        raise ValueError("recording must be an enabled complete full candidate")
    if spec.recording_id not in decision.recording_ids:
        raise ValueError("recording is absent from extraction authorization")
    if spec.expected_sha256 is None or entry.expected_sha256 != spec.expected_sha256:
        raise ValueError("registry and catalog expected source hashes are nonmatching")
    before = fingerprint_file(spec.source_bag)
    if before.sha256 != spec.expected_sha256:
        raise ValueError("current source hash is nonmatching")
    for catalog_fingerprint in (entry.fingerprint_before, entry.fingerprint_after):
        if catalog_fingerprint is None or catalog_fingerprint.sha256 != before.sha256:
            raise ValueError("catalog and current source fingerprints are nonmatching")
    model = fingerprint_file(model_path)
    if model.sha256 != model_sha256:
        raise ValueError("current model hash is nonmatching")
    topic, start_ns, end_ns, count = _color_topic(entry)
    return before, topic, start_ns, end_ns, count


def _cleanup_recording_run(run_dir: Path) -> None:
    for name in ("raw_pose.parquet", "recording_manifest.json"):
        candidate = run_dir / name
        if candidate.is_file():
            candidate.unlink()
    overlays = run_dir / "overlays"
    if overlays.is_dir():
        shutil.rmtree(overlays)
    if run_dir.is_dir() and not any(run_dir.iterdir()):
        run_dir.rmdir()


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_pose_overlay(
    frame: FrameObservation,
    rows: tuple[RawPoseRow, ...],
    grouping: GroupingResult | None,
    *,
    recording_id: str,
    role: str,
    path: Path,
) -> PoseOverlayArtifact:
    from PIL import Image, ImageDraw

    image = Image.fromarray(frame.values).convert("RGB")
    draw = ImageDraw.Draw(image)
    if grouping is not None:
        for candidate in grouping.candidates:
            box = candidate.normalized_box
            if box is None:
                continue
            draw.rectangle(
                (
                    round(box.left * frame.width),
                    round(box.top * frame.height),
                    round(box.right * frame.width),
                    round(box.bottom * frame.height),
                ),
                outline=(255, 80, 80),
                width=2,
            )
    for row in rows:
        if row.valid and row.x is not None and row.y is not None:
            x = round(row.x * frame.width)
            y = round(row.y * frame.height)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(80, 255, 80))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)
    return PoseOverlayArtifact(
        recording_id=recording_id,
        role=role,
        source_frame_index=_frame_index(frame),
        tracking_status=rows[0].tracking_status,
        path=path.resolve(),
        width=image.width,
        height=image.height,
        byte_size=path.stat().st_size,
        sha256=_file_digest(path),
    )


def extract_pose_recording(
    spec: RecordingSpec,
    entry: CatalogEntry,
    decision: ExtractionDecision,
    model_path: Path,
    model_sha256: str,
    run_dir: Path,
    *,
    estimator_factory: EstimatorFactory,
    frame_iterator: FrameIterator = iter_ros_frames,
    batch_frames: int = 300,
) -> RecordingPoseManifest:
    """Stream one complete RGB recording into a verified raw-pose Parquet table."""

    if isinstance(batch_frames, bool) or not isinstance(batch_frames, int) or not 1 <= batch_frames <= 300:
        raise ValueError("batch_frames must be between 1 and 300")
    before, topic, start_ns, end_ns, structural_count = _preflight_recording(
        spec, entry, decision, Path(model_path), model_sha256
    )
    destination = Path(run_dir).resolve()
    destination.mkdir(parents=False, exist_ok=False)
    estimator: object | None = None
    close_error: BaseException | None = None
    body_error: BaseException | None = None
    table_summary: PoseTableSummary | None = None
    counts = {"selected": 0, "ambiguous": 0, "unavailable": 0, "inference": 0, "decoder": 0}
    invalid_landmarks = 0
    first_frame: FrameObservation | None = None
    last_frame: FrameObservation | None = None
    event_indices: dict[str, list[int]] = {"ambiguous": [], "unavailable": [], "inference": []}
    overlay_artifacts: dict[str, PoseOverlayArtifact] = {}
    event_overlay_counts = {"ambiguous": 0, "unavailable": 0, "inference": 0}
    frames_seen = 0
    middle_target = (structural_count - 1) // 2 if structural_count else None
    last_overlay_state: tuple[FrameObservation, tuple[RawPoseRow, ...], GroupingResult | None] | None = None
    try:
        try:
            estimator = estimator_factory(
                Path(model_path), model_sha256, recording_id=spec.recording_id
            )
            estimate = getattr(estimator, "estimate", None)
            estimate_at_timestamp = getattr(estimator, "estimate_at_timestamp", None)
            close = getattr(estimator, "close", None)
            if not callable(estimate) or not callable(close):
                raise TypeError("estimator factory returned an invalid estimator")
            tracker = PrimaryPersonTracker()
            batch: list[RawPoseRow] = []
            previous_ms: int | None = None
            with PoseParquetSink(destination / "raw_pose.parquet", batch_frames=batch_frames) as sink:
                frames = frame_iterator(
                    spec.source_bag,
                    (topic,),
                    start_ns=start_ns,
                    end_ns=end_ns,
                    stride=1,
                )
                for frame in frames:
                    frames_seen += 1
                    if frame.topic != topic or frame.frame_index is None:
                        raise ValueError("decoded frame lineage is nonmatching")
                    media_ms, timestamp_codes = next_mediapipe_timestamp_ms(
                        frame.bag_timestamp_ns, previous_ms
                    )
                    previous_ms = media_ms
                    try:
                        if callable(estimate_at_timestamp):
                            pose = estimate_at_timestamp(
                                frame, frame.frame_index, media_ms
                            )
                        else:
                            pose = estimate(frame, frame.frame_index)
                    except Exception as exc:
                        grouping = None
                        rows = project_failed_frame(
                            frame,
                            codes=(f"inference_failed:{type(exc).__name__}", *timestamp_codes),
                            recording_id=spec.recording_id,
                            source_sha256=before.sha256,
                            model_sha256=model_sha256,
                            mediapipe_timestamp_ms=media_ms,
                        )
                        outcome = "unavailable"
                        counts["inference"] += 1
                        if len(event_indices["inference"]) < 3:
                            event_indices["inference"].append(frame.frame_index)
                        event_kind = "inference"
                    else:
                        if not isinstance(pose, PoseFrame):
                            raise TypeError("pose estimator returned an invalid result")
                        grouping = group_pose_hypotheses(
                            pose.people, evidence_policy=AUDIT_ONLY_POLICY
                        )
                        tracking = tracker.select(
                            grouping,
                            image_size=(frame.width, frame.height),
                            lineage=TrackingLineage(
                                spec.recording_id,
                                frame.frame_index,
                                frame.bag_timestamp_ns,
                            ),
                        )
                        rows = project_pose_frame(
                            frame,
                            pose,
                            grouping,
                            tracking,
                            recording_id=spec.recording_id,
                            source_sha256=before.sha256,
                            model_sha256=model_sha256,
                            mediapipe_timestamp_ms=media_ms,
                        )
                        if timestamp_codes:
                            rows = tuple(
                                replace(
                                    row,
                                    diagnostic_codes=_diagnostics(
                                        row.diagnostic_codes, timestamp_codes
                                    ),
                                )
                                for row in rows
                            )
                        outcome = rows[0].tracking_status
                        if outcome in event_indices and len(event_indices[outcome]) < 3:
                            event_indices[outcome].append(frame.frame_index)
                        event_kind = outcome if outcome in event_overlay_counts else None
                    counts[outcome] += 1
                    if frame.diagnostic_codes:
                        counts["decoder"] += 1
                    invalid_landmarks += sum(not row.valid for row in rows)
                    roles: list[str] = []
                    if frames_seen == 1:
                        roles.append("beginning")
                    if middle_target is not None and frame.frame_index == middle_target:
                        roles.append("middle")
                    last_overlay_state = (frame, rows, grouping)
                    if event_kind is not None and event_overlay_counts[event_kind] < 3:
                        event_overlay_counts[event_kind] += 1
                        roles.append(f"{event_kind}-{event_overlay_counts[event_kind]:02d}")
                    for role in roles:
                        overlay_artifacts[role] = _write_pose_overlay(
                            frame,
                            rows,
                            grouping,
                            recording_id=spec.recording_id,
                            role=role,
                            path=destination / "overlays" / f"{role}.png",
                        )
                    batch.extend(rows)
                    if first_frame is None:
                        first_frame = frame
                    last_frame = frame
                    if len(batch) == batch_frames * 33:
                        sink.append_frames(batch)
                        batch.clear()
                if last_overlay_state is not None:
                    end_frame, end_rows, end_grouping = last_overlay_state
                    overlay_artifacts["end"] = _write_pose_overlay(
                        end_frame,
                        end_rows,
                        end_grouping,
                        recording_id=spec.recording_id,
                        role="end",
                        path=destination / "overlays" / "end.png",
                    )
                if batch:
                    sink.append_frames(batch)
                table_summary = sink.finish()
        except BaseException as exc:
            body_error = exc
        finally:
            if estimator is not None:
                try:
                    estimator.close()  # type: ignore[attr-defined]
                except BaseException as exc:
                    close_error = exc

        after = fingerprint_file(spec.source_bag)
        try:
            verify_unchanged(before, after)
        except BaseException:
            raise
        if close_error is not None:
            raise close_error
        if body_error is not None:
            raise body_error
        if table_summary is None or first_frame is None or last_frame is None:
            raise RuntimeError("pose extraction produced no frames")
        verify_pose_table(table_summary.path, table_summary)
        bounded_indices = tuple(
            dict.fromkeys(
                overlay.source_frame_index
                for overlay in sorted(overlay_artifacts.values(), key=lambda item: item.role)
            )
        )
        assert first_frame.frame_index is not None and last_frame.frame_index is not None
        return RecordingPoseManifest(
            recording_id=spec.recording_id,
            role=spec.role,
            expected_source_sha256=spec.expected_sha256,
            source_before=before,
            source_after=after,
            model_basename=Path(model_path).name,
            model_sha256=model_sha256,
            selected_topic=topic,
            first_source_frame_index=first_frame.frame_index,
            last_source_frame_index=last_frame.frame_index,
            first_bag_timestamp_ns=first_frame.bag_timestamp_ns,
            last_bag_timestamp_ns=last_frame.bag_timestamp_ns,
            frame_count=table_summary.frame_count,
            row_count=table_summary.row_count,
            selected_frame_count=counts["selected"],
            ambiguous_frame_count=counts["ambiguous"],
            unavailable_frame_count=counts["unavailable"],
            inference_failed_frame_count=counts["inference"],
            decoder_diagnostic_frame_count=counts["decoder"],
            invalid_landmark_count=invalid_landmarks,
            table=table_summary,
            estimator_created=True,
            estimator_close_succeeded=True,
            manifest_built_after_estimator_close=True,
            evidence_policy_id=AUDIT_ONLY_POLICY.policy_id,
            decision_token=decision.decision_token,
            burst_generation_token=decision.burst_generation_token,
            catalog_generation_token=decision.catalog_generation_token,
            overlay_candidate_frame_indices=bounded_indices,
            overlays=tuple(
                overlay_artifacts[role] for role in sorted(overlay_artifacts)
            ),
        )
    except BaseException:
        _cleanup_recording_run(destination)
        raise


def _write_fsync(path: Path, data: bytes, *, exclusive: bool = True) -> None:
    mode = "xb" if exclusive else "wb"
    with path.open(mode) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _owner_payload(owner: str, run_id: str) -> bytes:
    return _canonical_bytes({"owner": owner, "run_id": run_id}) + b"\n"


def _write_owner(root: Path, owner: str, run_id: str) -> None:
    _write_fsync(root / ".transaction-owner.json", _owner_payload(owner, run_id))


def _owner_matches(root: Path, owner: str, run_id: str) -> bool:
    marker = root / ".transaction-owner.json"
    try:
        return marker.read_bytes() == _owner_payload(owner, run_id)
    except OSError:
        return False


def _cleanup_owned_root(root: Path, owner: str, run_id: str) -> None:
    if root.is_dir() and _owner_matches(root, owner, run_id):
        shutil.rmtree(root)


def _publish_pose_extraction_generation(
    collection: PoseExtractionCollection,
    reports_root: Path,
) -> Path:
    payload = pose_extraction_to_dict(collection)
    verify_pose_extraction_generation(payload)
    generations = Path(reports_root).resolve() / "generations"
    generations.mkdir(parents=True, exist_ok=True)
    final = generations / collection.run_id
    if final.exists():
        raise FileExistsError(final)
    owner = str(uuid4())
    temporary = generations / f".{collection.run_id}.{owner}.tmp"
    temporary.mkdir(exist_ok=False)
    try:
        _write_owner(temporary, owner, collection.run_id)
        for recording in collection.recordings:
            for overlay in recording.overlays:
                destination = temporary / "overlays" / recording.recording_id / overlay.path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise FileExistsError(destination)
                shutil.copyfile(overlay.path, destination)
                if (
                    destination.stat().st_size != overlay.byte_size
                    or _file_digest(destination) != overlay.sha256
                ):
                    raise ValueError("copied pose overlay is nonmatching")
        json_path = temporary / "pose_extraction.json"
        markdown_path = temporary / "pose_extraction.md"
        _write_fsync(json_path, _canonical_bytes(payload) + b"\n")
        _write_fsync(markdown_path, _pose_extraction_markdown(payload).encode("utf-8"))
        _verify_pose_extraction_pair(json_path, require_final_name=False)
        os.rename(temporary, final)
        return_path = final / "pose_extraction.json"
        verify_pose_extraction_generation_pair(return_path)
        return return_path
    except BaseException:
        _cleanup_owned_root(temporary, owner, collection.run_id)
        raise


def _project_root_from_registry(registry: RecordingRegistry) -> Path:
    catalog_root = registry.catalog_root.resolve()
    if len(catalog_root.parents) < 3:
        raise ValueError("registry catalog root cannot establish a project root")
    return catalog_root.parents[2]


def _contained_root(value: Path, project_root: Path, context: str) -> Path:
    resolved = Path(value).resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{context} must be contained under the project root") from exc
    if not relative.parts:
        raise ValueError(f"{context} must be beneath the project root")
    return resolved


def run_pose_extraction_collection(
    registry: RecordingRegistry,
    catalog: CatalogResult,
    decision: ExtractionDecision,
    run_root: Path,
    reports_root: Path,
    *,
    estimator_factory: EstimatorFactory,
    frame_iterator: FrameIterator = iter_ros_frames,
    batch_frames: int = 300,
    now: datetime | None = None,
) -> Path:
    """Extract both authorized recordings and atomically publish one compact pair."""

    if catalog.generation_token != decision.catalog_generation_token:
        raise ValueError("catalog generation token is nonmatching")
    specs = tuple(
        spec
        for spec in registry.recordings
        if spec.enabled and spec.role == "full_candidate"
    )
    if tuple(spec.recording_id for spec in specs) != EXPECTED_RECORDING_IDS:
        raise ValueError("registry full-candidate membership is nonmatching")
    entries_by_id = {entry.recording_id: entry for entry in catalog.entries}
    try:
        entries = tuple(entries_by_id[recording_id] for recording_id in EXPECTED_RECORDING_IDS)
    except KeyError as exc:
        raise ValueError("catalog full-candidate membership is incomplete") from exc
    if registry.pose_model_sha256 != EXPECTED_MODEL_SHA256:
        raise ValueError("registry model hash is nonmatching")
    project_root = _project_root_from_registry(registry)
    transaction_base = _contained_root(Path(run_root), project_root, "pose extraction run root")
    report_base = _contained_root(Path(reports_root), project_root, "pose extraction report root")
    transaction = allocate_run_dir(transaction_base, "pose-extraction", now)
    owner = str(uuid4())
    _write_owner(transaction, owner, transaction.name)
    seen_estimators: set[int] = set()
    retained_estimators: list[object] = []

    def unique_estimator(*args: object, **kwargs: object) -> object:
        estimator = estimator_factory(*args, **kwargs)
        identity = id(estimator)
        if identity in seen_estimators:
            raise ValueError("estimator factory reused an estimator object")
        seen_estimators.add(identity)
        retained_estimators.append(estimator)
        return estimator

    try:
        manifests = tuple(
            extract_pose_recording(
                spec,
                entry,
                decision,
                registry.pose_model,
                registry.pose_model_sha256,
                transaction / spec.recording_id,
                estimator_factory=unique_estimator,
                frame_iterator=frame_iterator,
                batch_frames=batch_frames,
            )
            for spec, entry in zip(specs, entries, strict=True)
        )
        collection = PoseExtractionCollection(
            run_id=transaction.name,
            decision=decision,
            recordings=manifests,
        )
        payload = pose_extraction_to_dict(collection)
        verify_pose_extraction_generation(payload)
        _write_fsync(
            transaction / "collection_manifest.json",
            _canonical_bytes(payload) + b"\n",
        )
        return _publish_pose_extraction_generation(collection, report_base)
    except BaseException:
        _cleanup_owned_root(transaction, owner, transaction.name)
        raise


__all__ = [
    "RecordingPoseManifest",
    "PoseExtractionCollection",
    "extract_pose_recording",
    "next_mediapipe_timestamp_ms",
    "project_failed_frame",
    "project_pose_frame",
    "pose_extraction_to_dict",
    "run_pose_extraction_collection",
    "verify_pose_extraction_generation",
    "verify_pose_extraction_generation_pair",
]
