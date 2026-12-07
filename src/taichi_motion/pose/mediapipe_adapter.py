"""Lazy MediaPipe Tasks Pose Landmarker VIDEO adapter.

Importing this module never imports MediaPipe.  The optional SDK is loaded only
after the configured model asset has passed its SHA-256 gate, and all tests can
inject a small fake module exposing the same Tasks surface.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Protocol, TYPE_CHECKING, runtime_checkable

from ..fingerprint import fingerprint_file
from .schema import LANDMARK_COUNT, POSE_LANDMARK_NAMES, Landmark, PersonPose, PoseFrame

if TYPE_CHECKING:  # pragma: no cover - imported only by static type checkers
    from ..frame_stream import FrameObservation


POSE_INSTALL_INSTRUCTION = "mediapipe is not installed; install only the project [pose] optional group"
@runtime_checkable
class PoseEstimator(Protocol):
    """Minimal estimator contract consumed by later pose pipeline stages."""

    def estimate(self, frame: "FrameObservation", frame_index: int) -> PoseFrame:
        ...

    def close(self) -> None:
        ...

    def __enter__(self) -> "PoseEstimator":
        ...

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool | None:
        ...


def _load_mediapipe() -> object:
    import mediapipe as mp  # type: ignore[import-not-found]

    return mp


def _verify_model(model_path: Path, expected_sha256: str) -> str:
    expected = str(expected_sha256).strip().lower()
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
    actual = fingerprint_file(Path(model_path)).sha256.lower()
    if actual != expected:
        raise RuntimeError("pose model fingerprint changed")
    return actual


def _tasks_modules(mp_module: object) -> tuple[object, object]:
    tasks = getattr(mp_module, "tasks")
    vision = getattr(tasks, "vision", None)
    if vision is None:
        python_tasks = getattr(tasks, "python", None)
        vision = getattr(python_tasks, "vision", None)
    if vision is None:
        raise RuntimeError("mediapipe Tasks vision module is unavailable")
    base_options = getattr(tasks, "BaseOptions", None)
    if base_options is None:
        python_tasks = getattr(tasks, "python", None)
        base_options = getattr(python_tasks, "BaseOptions", None)
    if base_options is None:
        raise RuntimeError("mediapipe Tasks BaseOptions is unavailable")
    return vision, base_options


def _point_value(point: object, name: str) -> float | None:
    value = getattr(point, name, None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _person_landmarks(
    screen: object,
    world: object | None,
) -> tuple[tuple[Landmark, ...], tuple[str, ...]]:
    values = tuple(screen) if screen is not None else ()
    if len(values) != LANDMARK_COUNT:
        raise ValueError("each person must contain 33 ordered landmarks")
    world_values = tuple(world) if world is not None else None
    if world_values is not None and len(world_values) != LANDMARK_COUNT:
        raise ValueError("each person must contain 33 ordered landmarks")
    landmarks: list[Landmark] = []
    diagnostics: list[str] = []
    for index, point in enumerate(values):
        world_point = world_values[index] if world_values is not None else None
        x = _point_value(point, "x")
        y = _point_value(point, "y")
        z = _point_value(point, "z")
        world_x = _point_value(world_point, "x") if world_point is not None else None
        world_y = _point_value(world_point, "y") if world_point is not None else None
        world_z = _point_value(world_point, "z") if world_point is not None else None
        visibility = _point_value(point, "visibility")
        presence = _point_value(point, "presence")
        values = (x, y, z, world_x, world_y, world_z, visibility, presence)
        has_nonfinite = any(value is not None and not math.isfinite(value) for value in values)
        missing_required_screen = any(value is None for value in (x, y, z))
        landmark_diagnostics: tuple[str, ...] = ()
        if has_nonfinite:
            # Clear every field consistently: a partially retained point could
            # otherwise be mistaken for a valid 2-D/world hybrid downstream.
            x = y = z = world_x = world_y = world_z = visibility = presence = None
            valid = False
            landmark_diagnostics = ("nonfinite_landmark",)
            if "nonfinite_landmark" not in diagnostics:
                diagnostics.append("nonfinite_landmark")
        elif missing_required_screen:
            valid = False
            landmark_diagnostics = ("invalid_landmark",)
            if "invalid_landmark" not in diagnostics:
                diagnostics.append("invalid_landmark")
        else:
            valid = True
        landmarks.append(
            Landmark(
                index=index,
                name=POSE_LANDMARK_NAMES[index],
                x=x,
                y=y,
                z=z,
                world_x=world_x,
                world_y=world_y,
                world_z=world_z,
                visibility=visibility,
                presence=presence,
                valid=valid,
                diagnostic_codes=landmark_diagnostics,
            )
        )
    return tuple(landmarks), tuple(diagnostics)


def _body_box(landmarks: tuple[Landmark, ...]) -> tuple[float, float, float, float]:
    coordinates = [
        (landmark.x, landmark.y)
        for landmark in landmarks
        if landmark.x is not None
        and landmark.y is not None
        and math.isfinite(landmark.x)
        and math.isfinite(landmark.y)
    ]
    if not coordinates:
        return (0.0, 0.0, 0.0, 0.0)
    xs, ys = zip(*coordinates, strict=True)
    return (min(xs), min(ys), max(xs), max(ys))


def convert_result(
    result: object,
    frame: "FrameObservation",
    frame_index: int,
    *,
    recording_id: str = "unknown",
) -> PoseFrame:
    """Convert a Tasks result to the immutable pose contract."""

    raw_screen = tuple(getattr(result, "pose_landmarks", None) or ())
    raw_world = tuple(getattr(result, "pose_world_landmarks", None) or ())
    people: list[PersonPose] = []
    diagnostics = list(frame.diagnostic_codes)
    if len(raw_screen) != len(raw_world):
        diagnostics.append("world_pose_count_mismatch")
    for detection_index, screen in enumerate(raw_screen):
        world = raw_world[detection_index] if detection_index < len(raw_world) else None
        landmarks, landmark_diagnostics = _person_landmarks(screen, world)
        for code in landmark_diagnostics:
            if code not in diagnostics:
                diagnostics.append(code)
        people.append(
            PersonPose(
                detection_index=detection_index,
                landmarks=landmarks,
                body_box=_body_box(landmarks),
            )
        )
    if not people and "no_pose_detected" not in diagnostics:
        diagnostics.append("no_pose_detected")
    return PoseFrame(
        recording_id=recording_id,
        bag_timestamp_ns=frame.bag_timestamp_ns,
        header_timestamp_ns=frame.header_timestamp_ns,
        frame_index=frame_index,
        image_width=frame.width,
        image_height=frame.height,
        people=tuple(people),
        diagnostic_codes=tuple(dict.fromkeys(diagnostics)),
    )


def _to_mp_image(mp_module: object, values: object) -> object:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - MediaPipe itself depends on NumPy
        raise RuntimeError(POSE_INSTALL_INSTRUCTION) from exc
    array = np.asarray(values)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("pose input must be an RGB array with shape (height, width, 3)")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    array = np.ascontiguousarray(array)
    image_format = getattr(getattr(mp_module, "ImageFormat", object()), "SRGB", None)
    image_factory = getattr(mp_module, "Image", None)
    if not callable(image_factory):
        raise RuntimeError("mediapipe Image API is unavailable")
    try:
        return image_factory(image_format=image_format, data=array)
    except TypeError:
        # A tiny injected fake may expose the SDK's two positional arguments
        # without accepting the production keyword spelling.
        return image_factory(image_format, array)


@dataclass(slots=True)
class MediaPipePoseEstimator:
    """MediaPipe Pose Landmarker configured for all-person VIDEO inference."""

    _landmarker: object
    _mp_module: object
    model_path: Path
    model_sha256: str
    recording_id: str = "unknown"
    _last_timestamp_ms: int | None = None
    _closed: bool = False

    @classmethod
    def create(
        cls,
        model_path: Path,
        expected_sha256: str,
        *,
        mp_module: object | None = None,
        recording_id: str = "unknown",
        num_poses: int = 5,
    ) -> "MediaPipePoseEstimator":
        model = Path(model_path)
        actual_sha256 = _verify_model(model, expected_sha256)
        if isinstance(num_poses, bool) or not isinstance(num_poses, int) or num_poses < 2:
            raise ValueError("num_poses must be an integer greater than one")
        if mp_module is None:
            try:
                mp_module = _load_mediapipe()
            except ImportError as exc:
                raise RuntimeError(POSE_INSTALL_INSTRUCTION) from exc
        vision, base_options_factory = _tasks_modules(mp_module)
        running_mode = getattr(getattr(vision, "RunningMode"), "VIDEO")
        base_options = base_options_factory(model_asset_path=str(model))
        options_factory = getattr(vision, "PoseLandmarkerOptions")
        options = options_factory(
            base_options=base_options,
            running_mode=running_mode,
            num_poses=num_poses,
        )
        landmarker_factory = getattr(vision, "PoseLandmarker")
        create_from_options = getattr(landmarker_factory, "create_from_options")
        landmarker = create_from_options(options)
        return cls(
            _landmarker=landmarker,
            _mp_module=mp_module,
            model_path=model,
            model_sha256=actual_sha256,
            recording_id=recording_id,
        )

    def estimate(self, frame: "FrameObservation", frame_index: int) -> PoseFrame:
        timestamp_ms = int(frame.bag_timestamp_ns // 1_000_000)
        return self.estimate_at_timestamp(frame, frame_index, timestamp_ms)

    def estimate_at_timestamp(
        self,
        frame: "FrameObservation",
        frame_index: int,
        timestamp_ms: int,
    ) -> PoseFrame:
        """Run VIDEO inference at the caller's explicit monotonic timestamp."""

        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or timestamp_ms < 0:
            raise ValueError("MediaPipe video timestamp must be a non-negative integer")
        if self._last_timestamp_ms is not None and timestamp_ms <= self._last_timestamp_ms:
            raise ValueError("MediaPipe video timestamps must be strictly increasing milliseconds")
        image = _to_mp_image(self._mp_module, frame.values)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        self._last_timestamp_ms = timestamp_ms
        return convert_result(result, frame, frame_index, recording_id=self.recording_id)

    def close(self) -> None:
        """Close the SDK resource exactly once, preserving its exception text."""

        if self._closed:
            return
        self._closed = True
        close = getattr(self._landmarker, "close", None)
        if not callable(close):
            raise RuntimeError("MediaPipe PoseLandmarker close unavailable")
        close()

    def __enter__(self) -> "MediaPipePoseEstimator":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
        try:
            self.close()
        except BaseException as close_error:
            if exc_value is not None:
                close_error.add_note(f"pose estimator body failed: {exc_value}")
            raise
        return False


__all__ = [
    "MediaPipePoseEstimator",
    "POSE_INSTALL_INSTRUCTION",
    "PoseEstimator",
    "convert_result",
]
