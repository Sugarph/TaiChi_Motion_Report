from __future__ import annotations

import math
import subprocess
import sys

import pytest

from taichi_motion.pose.schema import LANDMARK_COUNT, POSE_LANDMARK_NAMES, Landmark, PersonPose, PoseFrame


def _landmark(index: int, *, valid: bool = True) -> Landmark:
    return Landmark(
        index=index,
        name=POSE_LANDMARK_NAMES[index],
        x=index / 100,
        y=index / 100,
        z=0.0,
        world_x=0.0,
        world_y=0.0,
        world_z=0.0,
        visibility=1.0,
        presence=1.0,
        valid=valid,
    )


def _person(count: int = 33) -> PersonPose:
    return PersonPose(
        detection_index=0,
        landmarks=tuple(_landmark(index) for index in range(count)),
        body_box=(0.1, 0.2, 0.8, 0.9),
    )


def test_pose_frame_rejects_nonmonotonic_or_incomplete_landmarks() -> None:
    with pytest.raises(ValueError, match="33 ordered landmarks"):
        PoseFrame(recording_id="take_a", bag_timestamp_ns=10, frame_index=0, people=())

    with pytest.raises(ValueError, match="33 ordered landmarks"):
        PoseFrame(
            recording_id="take_a",
            bag_timestamp_ns=10,
            frame_index=0,
            image_width=640,
            image_height=480,
            people=(_person(32),),
        )

    shuffled = list(_person().landmarks)
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    with pytest.raises(ValueError, match="33 ordered landmarks"):
        PoseFrame(
            recording_id="take_a",
            bag_timestamp_ns=10,
            frame_index=0,
            image_width=640,
            image_height=480,
            people=(
                PersonPose(
                    detection_index=0,
                    landmarks=tuple(shuffled),
                    body_box=(0.1, 0.2, 0.8, 0.9),
                ),
            ),
        )


def test_pose_contracts_are_immutable_and_world_coordinates_are_model_relative() -> None:
    landmark = _landmark(0)
    person = _person()
    frame = PoseFrame(
        recording_id="take_a",
        bag_timestamp_ns=10,
        frame_index=0,
        image_width=640,
        image_height=480,
        people=(person,),
    )

    assert landmark.world_coordinate_frame == "model_relative"
    assert frame.people == (person,)
    with pytest.raises((AttributeError, TypeError)):
        landmark.x = 0.5  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        frame.people = ()  # type: ignore[misc]


def test_landmarks_reject_nonfinite_values_unless_explicitly_invalid() -> None:
    with pytest.raises(ValueError, match="finite"):
        Landmark(
            index=0,
            name="nose",
            x=math.nan,
            y=0.0,
            z=0.0,
            world_x=None,
            world_y=None,
            world_z=None,
            visibility=1.0,
            presence=1.0,
            valid=True,
        )

    invalid = Landmark(
        index=0,
        name="nose",
        x=math.nan,
        y=None,
        z=None,
        world_x=None,
        world_y=None,
        world_z=None,
        visibility=None,
        presence=None,
        valid=False,
    )
    assert invalid.valid is False


def test_landmark_name_must_match_its_canonical_index() -> None:
    with pytest.raises(ValueError, match="name.*index"):
        Landmark(
            index=0,
            name=POSE_LANDMARK_NAMES[1],
            x=0.0,
            y=0.0,
            z=0.0,
            world_x=None,
            world_y=None,
            world_z=None,
            visibility=1.0,
            presence=1.0,
            valid=True,
        )


def test_valid_landmark_requires_finite_screen_coordinates() -> None:
    with pytest.raises(ValueError, match="x.*y.*z|screen"):
        Landmark(
            index=0,
            name=POSE_LANDMARK_NAMES[0],
            x=None,
            y=0.0,
            z=0.0,
            world_x=None,
            world_y=None,
            world_z=None,
            visibility=1.0,
            presence=1.0,
            valid=True,
        )


def test_empty_people_requires_explicit_no_pose_diagnostic() -> None:
    frame = PoseFrame(
        recording_id="take_a",
        bag_timestamp_ns=10,
        frame_index=0,
        image_width=640,
        image_height=480,
        people=(),
        diagnostic_codes=("no_pose_detected",),
    )
    assert frame.people == ()
    assert "no_pose_detected" in frame.diagnostic_codes
    assert LANDMARK_COUNT == len(POSE_LANDMARK_NAMES) == 33


def test_schema_import_does_not_import_optional_mediapipe() -> None:
    code = (
        "import sys; import taichi_motion.pose.schema; "
        "assert 'mediapipe' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
