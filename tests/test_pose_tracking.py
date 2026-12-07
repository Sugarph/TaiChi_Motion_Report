from __future__ import annotations

from dataclasses import replace

import pytest

from taichi_motion.pose.grouping import group_pose_hypotheses
from taichi_motion.pose.schema import Landmark, POSE_LANDMARK_NAMES, PersonPose
from taichi_motion.pose.tracking import PrimaryPersonTracker, TrackingLineage


def _person(index: int, box: tuple[float, float, float, float], offset: float = 0.0) -> PersonPose:
    landmarks = tuple(
        Landmark(
            landmark_index,
            POSE_LANDMARK_NAMES[landmark_index],
            min(1.0, max(0.0, offset + 0.3 + landmark_index / 1000)),
            min(1.0, max(0.0, 0.25 + landmark_index / 1000)),
            0.0,
            0.0,
            0.0,
            0.0,
            0.95,
            0.9,
            True,
        )
        for landmark_index in range(33)
    )
    return PersonPose(index, landmarks, box)


def _variant(person: PersonPose) -> PersonPose:
    landmarks = tuple(
        replace(landmark, y=0.65 - (landmark.index / 1000))
        for landmark in person.landmarks
    )
    return replace(person, landmarks=landmarks)


def _grouped(*people: PersonPose):
    return group_pose_hypotheses(tuple(people))


def _lineage(
    recording_id: str = "recording",
    source_frame_index: int | None = 0,
    bag_timestamp_ns: int | None = 1_000,
) -> TrackingLineage:
    return TrackingLineage(recording_id, source_frame_index, bag_timestamp_ns)


def test_tracker_marks_equal_prominent_candidates_ambiguous() -> None:
    tracker = PrimaryPersonTracker(ambiguity_margin=0.05)
    left = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    right = _person(1, (0.6, 0.1, 0.9, 0.9), offset=0.3)
    decision = tracker.select(
        _grouped(left, right),
        image_size=(640, 480),
        lineage=_lineage(),
    )
    assert decision.status == "ambiguous"
    assert decision.person is None
    assert len(decision.scores) == 2


def test_tracker_prefers_temporal_continuity_over_background_center() -> None:
    tracker = PrimaryPersonTracker(ambiguity_margin=0.05)
    foreground_left = _person(0, (0.08, 0.1, 0.38, 0.9), offset=-0.2)
    background_center = _person(1, (0.35, 0.2, 0.65, 0.8), offset=0.05)
    first = tracker.select(
        _grouped(foreground_left),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=0, bag_timestamp_ns=1_000),
    )
    decision = tracker.select(
        _grouped(foreground_left, background_center),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=1, bag_timestamp_ns=2_000),
    )
    assert first.status == "selected"
    assert decision.status == "selected"
    assert decision.representative_diagnostic is not None
    assert decision.temporal_evidence.applied is True


def test_tracker_reports_missing_without_losing_reacquisition_state() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(2, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    assert tracker.select(
        _grouped(performer),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=0, bag_timestamp_ns=1_000),
    ).track_id == 0
    assert tracker.select(
        _grouped(),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=1, bag_timestamp_ns=2_000),
    ).status == "missing"
    reacquired = tracker.select(
        _grouped(performer),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=2, bag_timestamp_ns=3_000),
    )
    assert reacquired.status == "selected"
    assert reacquired.track_id == 0


def test_tracker_scores_are_deterministic_and_continuity_does_not_switch_identity() -> None:
    first = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    second = _person(1, (0.6, 0.1, 0.9, 0.9), offset=0.3)
    tracker = PrimaryPersonTracker(ambiguity_margin=0.05)
    first_decision = tracker.select(
        _grouped(first),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=0, bag_timestamp_ns=1_000),
    )
    ambiguous = tracker.select(
        _grouped(first, second),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=1, bag_timestamp_ns=2_000),
    )
    replay = PrimaryPersonTracker(ambiguity_margin=0.05)
    assert replay.select(
        _grouped(first),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=0, bag_timestamp_ns=1_000),
    ) == first_decision
    assert replay.select(
        _grouped(first, second),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=1, bag_timestamp_ns=2_000),
    ) == ambiguous
    assert ambiguous.status == "selected"
    assert ambiguous.representative_diagnostic is not None
    assert tracker.active_track_id == first_decision.track_id


def test_tracker_marks_crossing_ambiguous_when_spatial_winner_conflicts_with_shape_continuity() -> None:
    """A performer crossing a background person must not inherit the old ID."""

    tracker = PrimaryPersonTracker(ambiguity_margin=0.05)
    performer_left = _person(0, (0.08, 0.1, 0.38, 0.9), offset=-0.2)
    background_old_location = _variant(_person(1, (0.08, 0.1, 0.38, 0.9), offset=-0.2))
    performer_right = _person(2, (0.62, 0.1, 0.92, 0.9), offset=0.3)
    assert tracker.select(
        _grouped(performer_left),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=0, bag_timestamp_ns=1_000),
    ).status == "selected"
    decision = tracker.select(
        _grouped(background_old_location, performer_right),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=1, bag_timestamp_ns=2_000),
    )
    assert decision.status == "ambiguous"
    assert decision.person is None


def test_tracker_rejects_abrupt_distant_reacquisition_without_identity_switch() -> None:
    tracker = PrimaryPersonTracker()
    performer_left = _person(0, (0.08, 0.1, 0.38, 0.9), offset=-0.2)
    unrelated_right = _variant(_person(1, (0.62, 0.1, 0.92, 0.9), offset=0.3))
    tracker.select(
        _grouped(performer_left),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=0, bag_timestamp_ns=1_000),
    )
    decision = tracker.select(
        _grouped(unrelated_right),
        image_size=(640, 480),
        lineage=_lineage(source_frame_index=1, bag_timestamp_ns=2_000),
    )
    assert decision.status == "ambiguous"
    assert decision.person is None
    assert decision.reasons == ("candidate_continuity_insufficient",)


def test_content_identical_raw_hypotheses_share_one_tracking_group() -> None:
    first = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    duplicate = _person(9, (0.1, 0.1, 0.4, 0.9), offset=-0.2)

    decision = PrimaryPersonTracker().select(
        _grouped(first, duplicate),
        image_size=(640, 480),
        lineage=_lineage(),
    )

    assert decision.status == "selected"
    assert len(decision.group_ids) == 1
    assert len(decision.scores) == 1
    assert decision.representative_diagnostic is not None


def test_nested_nonidentical_hypotheses_remain_separate_and_ambiguous() -> None:
    outer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    nested = _person(1, (0.15, 0.2, 0.35, 0.7), offset=-0.2)
    nested = replace(
        nested,
        landmarks=(replace(nested.landmarks[0], visibility=0.94), *nested.landmarks[1:]),
    )

    decision = PrimaryPersonTracker().select(
        _grouped(outer, nested),
        image_size=(640, 480),
        lineage=_lineage(),
    )

    assert decision.status == "ambiguous"
    assert len(decision.group_ids) == 2
    assert decision.person is None


def test_reversed_raw_order_preserves_group_scores_and_decision() -> None:
    left = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    right = _person(1, (0.6, 0.1, 0.9, 0.9), offset=0.3)
    first = PrimaryPersonTracker().select(
        _grouped(left, right),
        image_size=(640, 480),
        lineage=_lineage(),
    )
    second = PrimaryPersonTracker().select(
        _grouped(right, left),
        image_size=(640, 480),
        lineage=_lineage(),
    )

    assert first == second
    assert first.group_scores == second.group_scores


def test_grouped_scores_remain_keyed_by_group_id_not_raw_detection_index() -> None:
    left = _person(7, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    right = _person(19, (0.6, 0.1, 0.9, 0.9), offset=0.3)
    decision = PrimaryPersonTracker().select(
        _grouped(left, right),
        image_size=(640, 480),
        lineage=_lineage(),
    )

    assert all(score.group_id.startswith("group-") for score in decision.scores)
    assert decision.legacy_candidate_scores == ()


def test_adjacent_source_frames_apply_temporal_evidence() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 10, 1_000),
    )
    decision = tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 11, 2_000),
    )

    assert decision.temporal_evidence.applied is True
    assert decision.temporal_evidence.frame_delta == 1
    assert decision.temporal_evidence.timestamp_delta_ns == 1_000
    assert decision.temporal_evidence.reset_reason is None


def test_sparse_source_indices_reset_without_fake_continuity() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 10, 1_000),
    )
    decision = tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 20, 2_000),
    )

    assert decision.temporal_evidence.applied is False
    assert decision.temporal_evidence.frame_delta == 10
    assert decision.temporal_evidence.reset_reason == "source_frame_not_adjacent"


@pytest.mark.parametrize(
    ("previous", "current", "reason"),
    (
        (_lineage("r", 10, 1_000), _lineage("r", 11, 1_000), "bag_timestamp_not_increasing"),
        (_lineage("r", 10, 1_000), _lineage("other", 11, 2_000), "recording_changed"),
        (_lineage("r", None, 1_000), _lineage("r", 11, 2_000), "source_frame_missing"),
        (_lineage("r", 10, None), _lineage("r", 11, 2_000), "bag_timestamp_missing"),
    ),
)
def test_temporal_evidence_resets_for_non_adjacent_lineage(
    previous: TrackingLineage,
    current: TrackingLineage,
    reason: str,
) -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select(_grouped(performer), image_size=(100, 100), lineage=previous)
    decision = tracker.select(_grouped(performer), image_size=(100, 100), lineage=current)

    assert decision.temporal_evidence.applied is False
    assert decision.temporal_evidence.reset_reason == reason


def test_negative_source_frame_delta_is_a_reset_with_explicit_delta() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 10, 1_000),
    )

    decision = tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 9, 2_000),
    )

    assert decision.temporal_evidence.applied is False
    assert decision.temporal_evidence.frame_delta == -1
    assert decision.temporal_evidence.reset_reason == "source_frame_not_adjacent"


def test_legacy_tuple_with_explicit_lineage_uses_exact_adjacency_reset() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select(
        (performer,),
        image_size=(100, 100),
        lineage=_lineage("r", 10, 1_000),
    )

    decision = tracker.select(
        (performer,),
        image_size=(100, 100),
        lineage=_lineage("r", 20, 2_000),
    )

    assert decision.temporal_evidence.applied is False
    assert decision.temporal_evidence.frame_delta == 10
    assert decision.temporal_evidence.reset_reason == "source_frame_not_adjacent"
    assert decision.scores[0].track_proximity == 0.0
    assert decision.scores[0].pose_continuity == 0.0


def test_legacy_tuple_without_lineage_never_fakes_temporal_continuity() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select((performer,), image_size=(100, 100))

    decision = tracker.select((performer,), image_size=(100, 100))

    assert decision.temporal_evidence.applied is False
    assert decision.temporal_evidence.reset_reason == "legacy_lineage_unavailable"
    assert decision.scores[0].track_proximity == 0.0
    assert decision.scores[0].pose_continuity == 0.0


def test_lineage_type_is_validated_before_state_mutation() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    tracker.select(
        _grouped(performer),
        image_size=(100, 100),
        lineage=_lineage("r", 10, 1_000),
    )
    previous = tracker.previous_lineage
    active_track_id = tracker.active_track_id

    with pytest.raises(TypeError, match="lineage"):
        tracker.select(_grouped(performer), image_size=(100, 100), lineage=object())  # type: ignore[arg-type]

    assert tracker.previous_lineage == previous
    assert tracker.active_track_id == active_track_id


def test_ambiguous_and_missing_decisions_preserve_last_accepted_lineage_and_representative() -> None:
    tracker = PrimaryPersonTracker()
    performer = _person(0, (0.1, 0.1, 0.4, 0.9), offset=-0.2)
    rival = _person(1, (0.6, 0.1, 0.9, 0.9), offset=0.3)
    rival = replace(
        rival,
        landmarks=tuple(
            replace(
                landmark,
                x=performer.landmarks[landmark.index].x,
                visibility=0.94 if landmark.index == 0 else landmark.visibility,
            )
            for landmark in rival.landmarks
        ),
    )
    first = tracker.select(
        _grouped(performer), image_size=(100, 100), lineage=_lineage("r", 10, 1_000)
    )
    ambiguous = tracker.select(
        _grouped(performer, rival), image_size=(100, 100), lineage=_lineage("r", 11, 2_000)
    )
    assert ambiguous.status == "ambiguous"
    missing = tracker.select(
        _grouped(), image_size=(100, 100), lineage=_lineage("r", 12, 3_000)
    )
    assert missing.status == "missing"
    recovered = tracker.select(
        _grouped(performer), image_size=(100, 100), lineage=_lineage("r", 11, 4_000)
    )

    assert first.representative_diagnostic is not None
    assert recovered.temporal_evidence.previous == _lineage("r", 10, 1_000)
    assert recovered.representative_diagnostic == first.representative_diagnostic
