from __future__ import annotations

import hashlib
import json
import numpy as np
import pytest

from taichi_motion.frame_stream import FrameObservation
from taichi_motion.pose.extraction import (
    PoseExtractionCollection,
    RecordingPoseManifest,
    extract_pose_recording,
    next_mediapipe_timestamp_ms,
    pose_extraction_to_dict,
    project_failed_frame,
    project_pose_frame,
    verify_pose_extraction_generation,
    verify_pose_extraction_generation_pair,
)
from taichi_motion.pose import extraction as extraction_module
from taichi_motion.fingerprint import fingerprint_file
from taichi_motion.recording_catalog import CatalogEntry, StructuralObservation
from taichi_motion.recording_config import RecordingSpec
from taichi_motion.pose.extraction_gate import (
    EXPECTED_BURST_GENERATION_TOKEN,
    EXPECTED_BURST_RUN_ID,
    EXPECTED_CATALOG_GENERATION_TOKEN,
    EXPECTED_RECORDING_IDS,
    ExtractionDecision,
)
from taichi_motion.pose.grouping import AUDIT_ONLY_POLICY, group_pose_hypotheses
from taichi_motion.pose.schema import Landmark, POSE_LANDMARK_NAMES, PersonPose, PoseFrame
from taichi_motion.pose.tracking import PrimaryPersonTracker, TrackingLineage


SOURCE_SHA = "1" * 64
MODEL_SHA = "2" * 64
RECORDING_ID = "20240321_184704"


def _person(
    index: int,
    box: tuple[float, float, float, float],
    *,
    x_offset: float,
) -> PersonPose:
    landmarks = tuple(
        Landmark(
            landmark_index,
            POSE_LANDMARK_NAMES[landmark_index],
            x_offset + landmark_index / 1000,
            0.2 + landmark_index / 1000,
            -0.1,
            0.01,
            0.02,
            0.03,
            0.95,
            0.9,
            True,
            ("landmark_observed",),
        )
        for landmark_index in range(33)
    )
    return PersonPose(index, landmarks, box)


def _frame(frame_index: int = 7, timestamp_ns: int = 1_234_567_890) -> FrameObservation:
    return FrameObservation(
        topic="/device_0/sensor_1/Color_0/image/data",
        msgtype="sensor_msgs/msg/Image",
        bag_timestamp_ns=timestamp_ns,
        header_timestamp_ns=timestamp_ns - 100,
        encoding="rgb8",
        width=640,
        height=480,
        values=np.zeros((480, 640, 3), dtype=np.uint8),
        diagnostic_codes=("frame_observed",),
        message_index=frame_index,
        frame_index=frame_index,
        sample_stride=1,
    )


def _pose(frame: FrameObservation, people: tuple[PersonPose, ...]) -> PoseFrame:
    return PoseFrame(
        recording_id=RECORDING_ID,
        bag_timestamp_ns=frame.bag_timestamp_ns,
        header_timestamp_ns=frame.header_timestamp_ns,
        frame_index=frame.frame_index,
        image_width=frame.width,
        image_height=frame.height,
        people=people,
        diagnostic_codes=() if people else ("no_pose_detected",),
    )


def _decision(frame: FrameObservation, people: tuple[PersonPose, ...]):
    grouping = group_pose_hypotheses(people, evidence_policy=AUDIT_ONLY_POLICY)
    decision = PrimaryPersonTracker().select(
        grouping,
        image_size=(frame.width, frame.height),
        lineage=TrackingLineage(
            RECORDING_ID,
            frame.frame_index,
            frame.bag_timestamp_ns,
        ),
    )
    return grouping, decision


def _provenance() -> dict[str, object]:
    return {
        "recording_id": RECORDING_ID,
        "source_sha256": SOURCE_SHA,
        "model_sha256": MODEL_SHA,
        "mediapipe_timestamp_ms": 1_235,
    }


def test_selected_pose_projects_all_33_raw_landmarks() -> None:
    frame = _frame()
    person = _person(0, (0.1, 0.1, 0.6, 0.9), x_offset=0.3)
    grouping, decision = _decision(frame, (person,))
    assert decision.status == "selected"

    rows = project_pose_frame(
        frame,
        _pose(frame, (person,)),
        grouping,
        decision,
        **_provenance(),
    )

    assert len(rows) == 33
    assert tuple(row.landmark_name for row in rows) == POSE_LANDMARK_NAMES
    assert {row.tracking_status for row in rows} == {"selected"}
    assert {row.valid for row in rows} == {True}
    assert rows[0].world_x == pytest.approx(0.01)
    assert rows[0].raw_hypothesis_count == 1
    assert rows[0].group_count == 1
    assert {"frame_observed", "landmark_observed", "selected_primary_person"}.issubset(
        rows[0].diagnostic_codes
    )
    assert rows[0].diagnostic_codes == tuple(sorted(set(rows[0].diagnostic_codes)))


def test_selected_overlay_draws_grouping_normalized_box_contract(tmp_path) -> None:
    frame = _frame()
    person = _person(0, (0.1, 0.1, 0.6, 0.9), x_offset=0.3)
    grouping, decision = _decision(frame, (person,))
    rows = project_pose_frame(
        frame,
        _pose(frame, (person,)),
        grouping,
        decision,
        **_provenance(),
    )

    artifact = extraction_module._write_pose_overlay(
        frame,
        rows,
        grouping,
        recording_id=RECORDING_ID,
        role="selected-contract",
        path=tmp_path / "selected.png",
    )

    assert artifact.path.is_file()
    assert artifact.tracking_status == "selected"


def test_ambiguous_pose_projects_33_invalid_rows() -> None:
    frame = _frame()
    left = _person(0, (0.1, 0.1, 0.4, 0.9), x_offset=0.1)
    right = _person(1, (0.6, 0.1, 0.9, 0.9), x_offset=0.6)
    grouping, decision = _decision(frame, (left, right))
    assert decision.status == "ambiguous"

    rows = project_pose_frame(
        frame,
        _pose(frame, (left, right)),
        grouping,
        decision,
        **_provenance(),
    )

    assert len(rows) == 33
    assert {row.tracking_status for row in rows} == {"ambiguous"}
    assert {row.valid for row in rows} == {False}
    assert all(row.x is None and row.world_x is None for row in rows)
    assert rows[0].raw_hypothesis_count == 2
    assert rows[0].group_count == 2


def test_missing_pose_projects_33_unavailable_rows() -> None:
    frame = _frame()
    grouping, decision = _decision(frame, ())
    assert decision.status == "missing"

    rows = project_pose_frame(
        frame,
        _pose(frame, ()),
        grouping,
        decision,
        **_provenance(),
    )

    assert len(rows) == 33
    assert {row.tracking_status for row in rows} == {"unavailable"}
    assert {row.valid for row in rows} == {False}
    assert "no_pose_detected" in rows[0].diagnostic_codes


def test_failed_inference_projects_explicit_invalid_rows() -> None:
    rows = project_failed_frame(
        _frame(),
        codes=("inference_failed:RuntimeError",),
        **_provenance(),
    )
    assert len(rows) == 33
    assert {row.tracking_status for row in rows} == {"unavailable"}
    assert {row.valid for row in rows} == {False}
    assert rows[0].diagnostic_codes == (
        "frame_observed",
        "inference_failed:RuntimeError",
    )


def test_pose_projection_rejects_lineage_mismatch() -> None:
    frame = _frame()
    person = _person(0, (0.1, 0.1, 0.6, 0.9), x_offset=0.3)
    grouping, decision = _decision(frame, (person,))
    wrong = PoseFrame(
        recording_id=RECORDING_ID,
        bag_timestamp_ns=frame.bag_timestamp_ns + 1,
        header_timestamp_ns=frame.header_timestamp_ns,
        frame_index=frame.frame_index,
        image_width=frame.width,
        image_height=frame.height,
        people=(person,),
    )
    with pytest.raises(ValueError, match="lineage"):
        project_pose_frame(frame, wrong, grouping, decision, **_provenance())


def test_mediapipe_timestamp_conversion_is_strictly_increasing() -> None:
    first, first_codes = next_mediapipe_timestamp_ms(1_234_567_890, None)
    second, second_codes = next_mediapipe_timestamp_ms(1_234_900_000, first)

    assert (first, first_codes) == (1234, ())
    assert second == 1235
    assert second_codes == ("mediapipe_timestamp_adjusted_for_monotonicity",)


@pytest.mark.parametrize("value", (-1, True, 1.5))
def test_mediapipe_timestamp_rejects_invalid_nanoseconds(value) -> None:
    with pytest.raises((TypeError, ValueError)):
        next_mediapipe_timestamp_ms(value, None)


class _FakeEstimator:
    def __init__(self, recording_id: str, *, close_error: BaseException | None = None) -> None:
        self.recording_id = recording_id
        self.close_calls = 0
        self.close_error = close_error

    def estimate(self, frame: FrameObservation, frame_index: int) -> PoseFrame:
        return PoseFrame(
            recording_id=self.recording_id,
            bag_timestamp_ns=frame.bag_timestamp_ns,
            header_timestamp_ns=frame.header_timestamp_ns,
            frame_index=frame_index,
            image_width=frame.width,
            image_height=frame.height,
            people=(),
            diagnostic_codes=("no_pose_detected",),
        )

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _FailFirstEstimator(_FakeEstimator):
    def __init__(self, recording_id: str) -> None:
        super().__init__(recording_id)
        self.calls = 0

    def estimate(self, frame: FrameObservation, frame_index: int) -> PoseFrame:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("synthetic inference failure")
        return super().estimate(frame, frame_index)


class _TimestampEstimator(_FakeEstimator):
    def __init__(self, recording_id: str) -> None:
        super().__init__(recording_id)
        self.timestamps: list[int] = []

    def estimate_at_timestamp(
        self, frame: FrameObservation, frame_index: int, timestamp_ms: int
    ) -> PoseFrame:
        self.timestamps.append(timestamp_ms)
        return super().estimate(frame, frame_index)


def _authorization() -> ExtractionDecision:
    return ExtractionDecision(
        schema_version=1,
        decision="proceed",
        rationale="Synthetic bounded extraction test.",
        burst_run_id=EXPECTED_BURST_RUN_ID,
        burst_generation_token=EXPECTED_BURST_GENERATION_TOKEN,
        catalog_generation_token=EXPECTED_CATALOG_GENERATION_TOKEN,
        recording_ids=EXPECTED_RECORDING_IDS,
        authorized_stage="raw_pose_extraction",
        valid_for_full_extraction=True,
        tcc_authorized=False,
        form_or_quality_assessment_authorized=False,
    )


def _recording_fixture(tmp_path, recording_id: str = RECORDING_ID):
    source = tmp_path / f"{recording_id}.bag"
    source.write_bytes(b"synthetic source")
    fingerprint = fingerprint_file(source)
    spec = RecordingSpec(
        recording_id=recording_id,
        source_bag=source,
        expected_sha256=fingerprint.sha256,
        role="full_candidate",
        enabled=True,
        notes="synthetic",
    )
    entry = CatalogEntry(
        recording_id=recording_id,
        source_bag=source,
        expected_sha256=fingerprint.sha256,
        role="full_candidate",
        enabled=True,
        notes="synthetic",
        fingerprint=fingerprint,
        structural=StructuralObservation(
            status="complete",
            start_ns=1_000_000_000,
            end_ns=2_000_000_000,
            connections=(
                {
                    "topic": "/device_0/sensor_1/Color_0/image/data",
                    "msgtype": "sensor_msgs/msg/Image",
                    "start_ns": 1_000_000_000,
                    "end_ns": 2_000_000_000,
                    "count": 612,
                },
            ),
        ),
        status="complete",
    )
    model = tmp_path / "model.task"
    model.write_bytes(b"synthetic model")
    return spec, entry, model, fingerprint_file(model).sha256


def _stream_frames(count: int):
    for index in range(count):
        yield _frame(index, 1_000_000_000 + index * 1_000_000)


def test_recording_extraction_streams_batches_and_closes_before_manifest(tmp_path) -> None:
    spec, entry, model, model_sha = _recording_fixture(tmp_path)
    estimator = _FakeEstimator(spec.recording_id)

    manifest = extract_pose_recording(
        spec,
        entry,
        _authorization(),
        model,
        model_sha,
        tmp_path / "recording",
        estimator_factory=lambda *_args, **_kwargs: estimator,
        frame_iterator=lambda *_args, **_kwargs: _stream_frames(612),
    )

    assert isinstance(manifest, RecordingPoseManifest)
    assert manifest.frame_count == 612
    assert manifest.row_count == 612 * 33
    assert manifest.table.row_group_count == 3
    assert estimator.close_calls == 1
    assert manifest.estimator_close_succeeded is True
    assert manifest.manifest_built_after_estimator_close is True


def test_recording_extraction_close_failure_publishes_no_manifest(tmp_path) -> None:
    spec, entry, model, model_sha = _recording_fixture(tmp_path)
    estimator = _FakeEstimator(spec.recording_id, close_error=RuntimeError("close failed"))

    with pytest.raises(RuntimeError, match="close failed"):
        extract_pose_recording(
            spec,
            entry,
            _authorization(),
            model,
            model_sha,
            tmp_path / "recording",
            estimator_factory=lambda *_args, **_kwargs: estimator,
            frame_iterator=lambda *_args, **_kwargs: _stream_frames(2),
        )

    assert estimator.close_calls == 1
    assert not (tmp_path / "recording" / "recording_manifest.json").exists()


def test_recording_extraction_keeps_inference_failure_as_invalid_rows(tmp_path) -> None:
    spec, entry, model, model_sha = _recording_fixture(tmp_path)
    estimator = _FailFirstEstimator(spec.recording_id)

    manifest = extract_pose_recording(
        spec,
        entry,
        _authorization(),
        model,
        model_sha,
        tmp_path / "recording",
        estimator_factory=lambda *_args, **_kwargs: estimator,
        frame_iterator=lambda *_args, **_kwargs: _stream_frames(2),
    )

    assert manifest.frame_count == 2
    assert manifest.inference_failed_frame_count == 1
    assert manifest.unavailable_frame_count == 2
    assert manifest.invalid_landmark_count == 66


def test_recording_extraction_source_mutation_takes_precedence_and_cleans(tmp_path) -> None:
    spec, entry, model, model_sha = _recording_fixture(tmp_path)
    estimator = _FakeEstimator(spec.recording_id, close_error=RuntimeError("close failed"))

    def mutating_frames(*_args, **_kwargs):
        yield from _stream_frames(2)
        spec.source_bag.write_bytes(b"mutated source")

    with pytest.raises(RuntimeError, match="source fingerprint changed"):
        extract_pose_recording(
            spec,
            entry,
            _authorization(),
            model,
            model_sha,
            tmp_path / "recording",
            estimator_factory=lambda *_args, **_kwargs: estimator,
            frame_iterator=mutating_frames,
        )

    assert estimator.close_calls == 1
    assert not (tmp_path / "recording").exists()


def test_recording_extraction_iterator_error_closes_and_cleans(tmp_path) -> None:
    spec, entry, model, model_sha = _recording_fixture(tmp_path)
    estimator = _FakeEstimator(spec.recording_id)

    def broken_frames(*_args, **_kwargs):
        yield next(_stream_frames(1))
        raise OSError("reader failed")

    with pytest.raises(OSError, match="reader failed"):
        extract_pose_recording(
            spec,
            entry,
            _authorization(),
            model,
            model_sha,
            tmp_path / "recording",
            estimator_factory=lambda *_args, **_kwargs: estimator,
            frame_iterator=broken_frames,
        )

    assert estimator.close_calls == 1
    assert not (tmp_path / "recording").exists()


def test_recording_extraction_adjusts_duplicate_millisecond_rows(tmp_path) -> None:
    spec, entry, model, model_sha = _recording_fixture(tmp_path)
    estimator = _TimestampEstimator(spec.recording_id)

    def close_timestamps(*_args, **_kwargs):
        yield _frame(0, 1_000_000_000)
        yield _frame(1, 1_000_500_000)

    manifest = extract_pose_recording(
        spec,
        entry,
        _authorization(),
        model,
        model_sha,
        tmp_path / "recording",
        estimator_factory=lambda *_args, **_kwargs: estimator,
        frame_iterator=close_timestamps,
    )

    assert manifest.frame_count == 2
    assert estimator.timestamps == [1000, 1001]


def _collection_fixture(tmp_path) -> PoseExtractionCollection:
    manifests = []
    for recording_id in EXPECTED_RECORDING_IDS:
        record_root = tmp_path / recording_id
        record_root.mkdir()
        spec, entry, model, model_sha = _recording_fixture(record_root, recording_id)
        manifests.append(
            extract_pose_recording(
                spec,
                entry,
                _authorization(),
                model,
                model_sha,
                record_root / "recording",
                estimator_factory=lambda *_args, _id=recording_id, **_kwargs: _FakeEstimator(_id),
                frame_iterator=lambda *_args, **_kwargs: _stream_frames(2),
            )
        )

    return PoseExtractionCollection(
        run_id="20260811T000000.000000Z-pose-extraction",
        decision=_authorization(),
        recordings=tuple(manifests),
    )


def test_collection_requires_both_sorted_authorized_recordings(tmp_path) -> None:
    result = _collection_fixture(tmp_path)
    payload = pose_extraction_to_dict(result)

    assert [row["recording_id"] for row in payload["recordings"]] == list(
        EXPECTED_RECORDING_IDS
    )
    assert payload["frame_count"] == 4
    assert payload["row_count"] == 132
    assert payload["raw_pose_only"] is True
    assert payload["valid_for_cleaning_review"] is False
    assert payload["tcc_authorized"] is False

    with pytest.raises(ValueError, match="sorted authorized"):
        PoseExtractionCollection(
            run_id="20260811T000000.000000Z-pose-extraction",
            decision=_authorization(),
            recordings=tuple(reversed(result.recordings)),
        )


def _retoken(payload: dict[str, object]) -> None:
    semantic = dict(payload)
    semantic.pop("generation_token", None)
    payload["generation_token"] = hashlib.sha256(
        json.dumps(
            semantic,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def test_collection_verifier_rejects_retokened_aggregate_tamper(tmp_path) -> None:
    payload = pose_extraction_to_dict(_collection_fixture(tmp_path))
    payload["frame_count"] = int(payload["frame_count"]) + 1
    _retoken(payload)

    with pytest.raises(ValueError, match="frame_count"):
        verify_pose_extraction_generation(payload)


def test_collection_pair_requires_exact_markdown(tmp_path) -> None:
    result = _collection_fixture(tmp_path)
    payload = pose_extraction_to_dict(result)
    json_path = extraction_module._publish_pose_extraction_generation(
        result, tmp_path / "reports"
    )
    markdown = extraction_module._pose_extraction_markdown(payload)
    assert verify_pose_extraction_generation_pair(json_path)["generation_token"] == payload["generation_token"]

    json_path.with_name("pose_extraction.md").write_text(markdown + "tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Markdown"):
        verify_pose_extraction_generation_pair(json_path)


def test_collection_publication_is_no_overwrite_and_preserves_first_pair(tmp_path) -> None:
    result = _collection_fixture(tmp_path)
    reports = tmp_path / "reports"

    published = extraction_module._publish_pose_extraction_generation(result, reports)
    before = {
        path.name: path.read_bytes()
        for path in published.parent.iterdir()
        if path.is_file()
    }
    assert verify_pose_extraction_generation_pair(published)["generation_token"] == result.generation_token

    with pytest.raises(FileExistsError):
        extraction_module._publish_pose_extraction_generation(result, reports)
    assert {
        path.name: path.read_bytes()
        for path in published.parent.iterdir()
        if path.is_file()
    } == before
