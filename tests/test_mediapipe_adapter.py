from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import types

import numpy as np
import pytest

from taichi_motion.frame_stream import FrameObservation
from taichi_motion.pose.mediapipe_adapter import MediaPipePoseEstimator


def _frame(
    timestamp_ns: int,
    values: object = "pixels",
    *,
    header_timestamp_ns: int | None = 987_000_000,
    diagnostic_codes: tuple[str, ...] = (),
) -> FrameObservation:
    return FrameObservation(
        topic="/color",
        msgtype="sensor_msgs/Image",
        bag_timestamp_ns=timestamp_ns,
        header_timestamp_ns=header_timestamp_ns,
        encoding="rgb8",
        width=2,
        height=1,
        values=values,
        diagnostic_codes=diagnostic_codes,
    )


@dataclass
class _Point:
    x: float
    y: float
    z: float
    visibility: float = 0.9
    presence: float = 0.8


def _points(offset: float = 0.0) -> list[_Point]:
    return [_Point(x=(index / 40) + offset, y=index / 50, z=-index / 100) for index in range(33)]


class _FakeImage:
    def __init__(self, *, image_format: object, data: object) -> None:
        self.image_format = image_format
        self.data = data


class _FakeLandmarker:
    created_options: object | None = None
    instances: list[_FakeLandmarker] = []
    results: list[object] = []

    @classmethod
    def create_from_options(cls, options: object) -> _FakeLandmarker:
        cls.created_options = options
        instance = cls()
        cls.instances.append(instance)
        return instance

    def detect_for_video(self, image: _FakeImage, timestamp_ms: int) -> object:
        self.calls.append((image, timestamp_ms))
        return self.results.pop(0)

    def __init__(self) -> None:
        self.calls: list[tuple[_FakeImage, int]] = []


class _FakeBaseOptions:
    def __init__(self, *, model_asset_path: str) -> None:
        self.model_asset_path = model_asset_path


class _FakePoseLandmarkerOptions:
    def __init__(self, *, base_options: object, running_mode: object, num_poses: int) -> None:
        self.base_options = base_options
        self.running_mode = running_mode
        self.num_poses = num_poses


def _fake_mp() -> object:
    vision = types.SimpleNamespace(
        PoseLandmarker=_FakeLandmarker,
        PoseLandmarkerOptions=_FakePoseLandmarkerOptions,
        RunningMode=types.SimpleNamespace(VIDEO="VIDEO"),
    )
    tasks = types.SimpleNamespace(BaseOptions=_FakeBaseOptions, vision=vision)
    return types.SimpleNamespace(
        Image=_FakeImage,
        ImageFormat=types.SimpleNamespace(SRGB="SRGB"),
        tasks=tasks,
    )


def _result(*people: list[_Point]) -> object:
    return types.SimpleNamespace(
        pose_landmarks=list(people),
        pose_world_landmarks=list(people),
    )


class _FailIfUsed:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"MediaPipe accessed before checksum verification: {name}")


def test_model_checksum_is_verified_before_mediapipe_creation(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    with pytest.raises(RuntimeError, match="pose model fingerprint changed"):
        MediaPipePoseEstimator.create(model, "0" * 64, mp_module=_FailIfUsed())


def test_video_adapter_configures_multiple_poses_and_converts_all_people(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = [_result(_points(), _points(0.1))]
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())

    output = estimator.estimate(
        _frame(1_234_567_890, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=4
    )

    assert len(output.people) == 2
    assert output.people[0].detection_index == 0
    assert output.people[1].detection_index == 1
    assert output.people[0].landmarks[0].world_coordinate_frame == "model_relative"
    assert output.bag_timestamp_ns == 1_234_567_890
    assert output.header_timestamp_ns == 987_000_000
    assert (output.image_width, output.image_height) == (2, 1)
    assert output.people[0].landmarks[0].visibility == 0.9
    assert output.people[0].landmarks[0].presence == 0.8
    options = _FakeLandmarker.created_options
    assert options is not None
    assert options.running_mode == "VIDEO"
    assert options.num_poses > 1
    assert _FakeLandmarker.instances[-1].calls[0][1] == 1_234
    assert isinstance(_FakeLandmarker.instances[-1].calls[0][1], int)
    image = _FakeLandmarker.instances[-1].calls[0][0]
    assert image.image_format == "SRGB"
    np.testing.assert_array_equal(image.data, np.zeros((1, 2, 3), dtype=np.uint8))


def test_adapter_marks_world_person_count_mismatch_without_dropping_screen_people(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = [
        types.SimpleNamespace(
            pose_landmarks=[_points(), _points(0.1)],
            pose_world_landmarks=[_points()],
        )
    ]
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())

    output = estimator.estimate(
        _frame(1_234_567_890, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=0
    )

    assert len(output.people) == 2
    assert all(value is None for value in (output.people[1].landmarks[0].world_x,
                                           output.people[1].landmarks[0].world_y,
                                           output.people[1].landmarks[0].world_z))
    assert "world_pose_count_mismatch" in output.diagnostic_codes


def test_adapter_rejects_incomplete_per_person_world_landmarks(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = [
        types.SimpleNamespace(
            pose_landmarks=[_points()],
            pose_world_landmarks=[_points()[:-1]],
        )
    ]
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())

    with pytest.raises(ValueError, match="33 ordered landmarks"):
        estimator.estimate(
            _frame(1_234_567_890, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=0
        )


def test_adapter_sanitizes_nonfinite_landmark_values_and_preserves_diagnostics(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    screen = _points()
    screen[4] = _Point(float("nan"), 0.1, 0.2, visibility=float("inf"), presence=0.8)
    world = _points()
    world[5] = _Point(0.1, 0.2, float("-inf"))
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = [
        types.SimpleNamespace(pose_landmarks=[screen], pose_world_landmarks=[world])
    ]
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())

    output = estimator.estimate(
        _frame(1_234_567_890, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=0
    )

    first = output.people[0].landmarks[4]
    second = output.people[0].landmarks[5]
    assert not first.valid and not second.valid
    assert all(value is None for value in (first.x, first.y, first.z, first.world_x,
                                           first.world_y, first.world_z, first.visibility,
                                           first.presence))
    assert all(value is None for value in (second.x, second.y, second.z, second.world_x,
                                           second.world_y, second.world_z, second.visibility,
                                           second.presence))
    assert "nonfinite_landmark" in first.diagnostic_codes
    assert "nonfinite_landmark" in second.diagnostic_codes
    assert "nonfinite_landmark" in output.diagnostic_codes


def test_adapter_emits_no_pose_diagnostic_for_empty_result(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = [_result()]
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())

    output = estimator.estimate(
        _frame(1_234_567_890, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=0
    )
    assert output.people == ()
    assert "no_pose_detected" in output.diagnostic_codes


def test_estimator_close_delegates_once_and_preserves_sdk_error(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = []
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())
    landmarker = _FakeLandmarker.instances[-1]
    calls: list[str] = []

    def close() -> None:
        calls.append("close")
        raise RuntimeError("sdk close failed")

    landmarker.close = close  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match=r"^sdk close failed$"):
        estimator.close()
    estimator.close()
    assert calls == ["close"]


def test_context_closes_on_body_error_and_close_failure_takes_precedence_with_note(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = []
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())
    landmarker = _FakeLandmarker.instances[-1]

    def close() -> None:
        raise RuntimeError("sdk close failed")

    landmarker.close = close  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match=r"sdk close failed") as raised:
        with estimator:
            raise ValueError("body failed")
    assert any("body failed" in note for note in raised.value.__notes__)


def test_context_propagates_body_error_after_successful_close(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = []
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())
    landmarker = _FakeLandmarker.instances[-1]
    calls: list[str] = []

    def close() -> None:
        calls.append("close")

    landmarker.close = close  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match=r"^body failed$"):
        with estimator:
            raise ValueError("body failed")
    estimator.close()
    assert calls == ["close"]


def test_video_adapter_rejects_repeated_millisecond_timestamps(tmp_path: Path) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()
    _FakeLandmarker.instances.clear()
    _FakeLandmarker.results[:] = [_result(_points()), _result(_points())]
    estimator = MediaPipePoseEstimator.create(model, digest, mp_module=_fake_mp())

    estimator.estimate(_frame(1_500_000, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=0)
    with pytest.raises(ValueError, match="strictly increasing milliseconds"):
        estimator.estimate(
            _frame(1_999_999, values=np.zeros((1, 2, 3), dtype=np.uint8)), frame_index=1
        )
    assert len(_FakeLandmarker.instances[-1].calls) == 1


def test_video_adapter_reports_exact_optional_install_instruction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    digest = sha256(b"model").hexdigest()

    def missing() -> object:
        raise ImportError

    monkeypatch.setattr(
        "taichi_motion.pose.mediapipe_adapter._load_mediapipe",
        missing,
    )
    with pytest.raises(
        RuntimeError,
        match=r"^mediapipe is not installed; install only the project \[pose\] optional group$",
    ):
        MediaPipePoseEstimator.create(model, digest)
