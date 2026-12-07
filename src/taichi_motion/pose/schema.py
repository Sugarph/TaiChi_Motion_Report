"""Immutable contracts for model-relative pose observations.

The schema deliberately contains no SDK imports.  It is safe to use from
catalog, tracking, and storage code even when the optional ``pose`` extra has
not been installed.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final


LANDMARK_COUNT: Final = 33
MODEL_RELATIVE: Final = "model_relative"
WORLD_COORDINATE_FRAME: Final = MODEL_RELATIVE
POSE_LANDMARK_NAMES: Final = (
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
)
# A short compatibility spelling; both names point to the one canonical tuple.
LANDMARK_NAMES: Final = POSE_LANDMARK_NAMES


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if converted != value:
        raise TypeError(f"{name} must be an integer")
    return converted


def _optional_number(value: object, name: str, *, valid: bool) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite number or None")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite number or None") from exc
    if not math.isfinite(converted) and valid:
        raise ValueError(f"{name} must be finite when landmark is valid")
    return converted


def _landmark_sequence(value: object) -> tuple["Landmark", ...]:
    if not isinstance(value, tuple):
        raise TypeError("landmarks must be a tuple")
    if any(not isinstance(item, Landmark) for item in value):
        raise TypeError("landmarks must contain Landmark values")
    if len(value) != LANDMARK_COUNT or tuple(item.index for item in value) != tuple(range(LANDMARK_COUNT)):
        raise ValueError("each person must contain 33 ordered landmarks")
    return value


@dataclass(frozen=True, slots=True)
class Landmark:
    """One MediaPipe landmark and its confidence/validity observations.

    ``world_*`` coordinates come from the model's world-landmark head.  They
    are model-relative and are never camera-calibrated metric coordinates.
    Non-finite values are accepted only for explicitly invalid landmarks so a
    decoder can preserve an invalid measurement without silently repairing it.
    """

    index: int
    name: str
    x: float | None
    y: float | None
    z: float | None
    world_x: float | None
    world_y: float | None
    world_z: float | None
    visibility: float | None
    presence: float | None
    valid: bool
    diagnostic_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        index = _integer(self.index, "index")
        if not 0 <= index < LANDMARK_COUNT:
            raise ValueError(f"index must be between 0 and {LANDMARK_COUNT - 1}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if self.name != POSE_LANDMARK_NAMES[index]:
            raise ValueError("name must match the canonical landmark name for its index")
        if not isinstance(self.valid, bool):
            raise TypeError("valid must be a bool")
        if not isinstance(self.diagnostic_codes, tuple) or any(
            not isinstance(code, str) or not code for code in self.diagnostic_codes
        ):
            raise TypeError("diagnostic_codes must be a tuple of non-empty strings")

        object.__setattr__(self, "index", index)
        for field in (
            "x",
            "y",
            "z",
            "world_x",
            "world_y",
            "world_z",
            "visibility",
            "presence",
        ):
            object.__setattr__(
                self,
                field,
                _optional_number(getattr(self, field), field, valid=self.valid),
            )
        if self.valid and any(getattr(self, field) is None for field in ("x", "y", "z")):
            raise ValueError("valid landmarks require finite screen x, y, and z")

    @property
    def world_coordinate_frame(self) -> str:
        """The semantic frame of ``world_x/world_y/world_z`` coordinates."""

        return MODEL_RELATIVE

    @property
    def world_frame(self) -> str:
        """Compatibility alias making the model-relative label explicit."""

        return MODEL_RELATIVE


@dataclass(frozen=True, slots=True)
class PersonPose:
    """One detected person with all 33 ordered pose landmarks."""

    detection_index: int
    landmarks: tuple[Landmark, ...]
    body_box: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        detection_index = _integer(self.detection_index, "detection_index")
        if detection_index < 0:
            raise ValueError("detection_index must be non-negative")
        landmarks = _landmark_sequence(self.landmarks)
        if not isinstance(self.body_box, tuple) or len(self.body_box) != 4:
            raise ValueError("body_box must contain four finite coordinates")
        try:
            body_box = tuple(float(value) for value in self.body_box)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("body_box must contain four finite coordinates") from exc
        if any(not math.isfinite(value) for value in body_box):
            raise ValueError("body_box must contain four finite coordinates")
        left, top, right, bottom = body_box
        if right < left or bottom < top:
            raise ValueError("body_box coordinates must be ordered")
        object.__setattr__(self, "detection_index", detection_index)
        object.__setattr__(self, "landmarks", landmarks)
        object.__setattr__(self, "body_box", body_box)


@dataclass(frozen=True, slots=True)
class PoseFrame:
    """All detected people for one image frame.

    Empty detections are representable when the adapter supplies the explicit
    ``no_pose_detected`` diagnostic.  A bare empty/default frame is rejected
    because it cannot be distinguished from an incomplete landmark payload.
    """

    recording_id: str
    bag_timestamp_ns: int
    header_timestamp_ns: int | None = None
    frame_index: int = 0
    image_width: int = 0
    image_height: int = 0
    people: tuple[PersonPose, ...] = ()
    diagnostic_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id.strip():
            raise ValueError("recording_id must be a non-empty string")
        bag_timestamp_ns = _integer(self.bag_timestamp_ns, "bag_timestamp_ns")
        frame_index = _integer(self.frame_index, "frame_index")
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if self.header_timestamp_ns is not None:
            header_timestamp_ns = _integer(self.header_timestamp_ns, "header_timestamp_ns")
        else:
            header_timestamp_ns = None
        image_width = _integer(self.image_width, "image_width")
        image_height = _integer(self.image_height, "image_height")
        if image_width < 0 or image_height < 0:
            raise ValueError("image dimensions must be non-negative")
        if not isinstance(self.people, tuple):
            raise TypeError("people must be a tuple")
        if any(not isinstance(item, PersonPose) for item in self.people):
            raise TypeError("people must contain PersonPose values")
        if not self.people and "no_pose_detected" not in self.diagnostic_codes:
            raise ValueError("each person must contain 33 ordered landmarks or no_pose_detected")
        if not isinstance(self.diagnostic_codes, tuple) or any(
            not isinstance(code, str) or not code for code in self.diagnostic_codes
        ):
            raise TypeError("diagnostic_codes must be a tuple of non-empty strings")
        object.__setattr__(self, "bag_timestamp_ns", bag_timestamp_ns)
        object.__setattr__(self, "header_timestamp_ns", header_timestamp_ns)
        object.__setattr__(self, "frame_index", frame_index)
        object.__setattr__(self, "image_width", image_width)
        object.__setattr__(self, "image_height", image_height)

    @property
    def world_coordinate_frame(self) -> str:
        return MODEL_RELATIVE


__all__ = [
    "LANDMARK_COUNT",
    "LANDMARK_NAMES",
    "MODEL_RELATIVE",
    "POSE_LANDMARK_NAMES",
    "WORLD_COORDINATE_FRAME",
    "Landmark",
    "PersonPose",
    "PoseFrame",
]
