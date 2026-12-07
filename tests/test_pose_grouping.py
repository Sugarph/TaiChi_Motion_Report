from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, fields, replace
import hashlib
import json
import math

import pytest

from taichi_motion.pose.grouping import (
    AUDIT_ONLY_POLICY,
    BoxPairMetrics,
    CandidateDiagnostic,
    CandidateGroup,
    ConfidenceSummary,
    DuplicateEvidencePolicy,
    GroupingResult,
    LandmarkSupportDiagnostic,
    PairwiseCandidateEvidence,
    PairwiseCandidateMetrics,
    ShapePairMetrics,
    SupportPairMetrics,
    NormalizedBox,
    build_candidate_diagnostic,
    compare_candidate_diagnostics,
    evaluate_candidate_pair,
    group_pose_hypotheses,
)
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES, Landmark, PersonPose


def _synthetic_pose(*, detection_index: int = 0) -> PersonPose:
    landmarks = tuple(
        Landmark(
            index=index,
            name=POSE_LANDMARK_NAMES[index],
            x=0.20 + 0.01 * (index % 7),
            y=0.15 + 0.012 * (index % 5),
            z=0.01 * index,
            world_x=0.01 * index,
            world_y=0.02 * index,
            world_z=-0.01 * index,
            visibility=0.8 + 0.005 * (index % 4),
            presence=0.7 + 0.006 * (index % 3),
            valid=True,
        )
        for index in range(33)
    )
    return PersonPose(
        detection_index=detection_index,
        landmarks=landmarks,
        body_box=(0.15, 0.10, 0.55, 0.90),
    )


def _pose_variant(
    *,
    detection_index: int,
    x_shift: float = 0.0,
    y_shift: float = 0.0,
    scale: float = 1.0,
    body_box: tuple[float, float, float, float] = (0.15, 0.10, 0.55, 0.90),
    invalid_indices: tuple[int, ...] = (),
    confidence_overrides: dict[int, tuple[float | None, float | None]] | None = None,
) -> PersonPose:
    overrides = confidence_overrides or {}
    landmarks = tuple(
        Landmark(
            index=index,
            name=POSE_LANDMARK_NAMES[index],
            x=(0.20 + 0.01 * (index % 7)) * scale + x_shift,
            y=(0.15 + 0.012 * (index % 5)) * scale + y_shift,
            z=0.01 * index,
            world_x=0.01 * index,
            world_y=0.02 * index,
            world_z=-0.01 * index,
            visibility=(overrides.get(index) or (0.8 + 0.005 * (index % 4), 0.7 + 0.006 * (index % 3)))[0],
            presence=(overrides.get(index) or (0.8 + 0.005 * (index % 4), 0.7 + 0.006 * (index % 3)))[1],
            valid=index not in invalid_indices,
        )
        for index in range(33)
    )
    return PersonPose(detection_index=detection_index, landmarks=landmarks, body_box=body_box)


class _DeclaredPolicy:
    """Synthetic-only policy fixture for the pure complete-link engine."""

    policy_id = "declared_synthetic_v1"

    def __init__(self, labels: dict[str, str], duplicate_pairs: set[frozenset[str]]) -> None:
        self._labels = labels
        self._duplicate_pairs = duplicate_pairs

    def classify(
        self,
        left: CandidateDiagnostic,
        right: CandidateDiagnostic,
        metrics: PairwiseCandidateMetrics,
    ) -> str:
        assert metrics.left_digest == left.canonical_digest
        assert metrics.right_digest == right.canonical_digest
        pair = frozenset((self._labels[left.canonical_digest], self._labels[right.canonical_digest]))
        return "duplicate" if pair in self._duplicate_pairs else "distinct_or_uncertain"


def _declared_policy(
    poses: tuple[PersonPose, ...],
    duplicate_pairs: set[frozenset[str]],
) -> DuplicateEvidencePolicy:
    labels = {
        build_candidate_diagnostic(pose, raw_detection_index=pose.detection_index).canonical_digest: label
        for pose, label in zip(poses, ("a", "b", "c", "d"), strict=False)
    }
    return _DeclaredPolicy(labels, duplicate_pairs)


def _pairwise_metrics() -> PairwiseCandidateMetrics:
    return PairwiseCandidateMetrics(
        left_digest="a" * 64,
        right_digest="b" * 64,
        box=BoxPairMetrics(
            availability="available",
            intersection_area=0.2,
            union_area=0.5,
            intersection_over_union=0.4,
            left_contained_by_right=0.5,
            right_contained_by_left=0.5,
            center_separation=0.1,
            reason_codes=("box_measured",),
        ),
        shape=ShapePairMetrics(
            availability="available",
            descriptor_version="normalized_pose_shape_v1",
            common_landmark_indices=(0, 1, 2),
            common_landmark_count=3,
            normalized_residual=0.25,
            reason_codes=("shape_measured",),
        ),
        support=SupportPairMetrics(
            availability="available",
            common_landmark_indices=(0, 1, 2),
            common_landmark_count=3,
            left_only_landmark_indices=(3,),
            right_only_landmark_indices=(4,),
            reason_codes=("support_measured",),
        ),
        availability_codes=("box_available", "shape_available", "support_available"),
        reason_codes=("pair_measured",),
    )


def test_candidate_contract_is_immutable_and_digest_excludes_raw_detection_index() -> None:
    pose = _synthetic_pose()
    before = pose.landmarks
    first = build_candidate_diagnostic(pose, raw_detection_index=0)
    raw_index_variant = build_candidate_diagnostic(pose, raw_detection_index=9)

    assert first.canonical_json == raw_index_variant.canonical_json
    assert first.canonical_digest == raw_index_variant.canonical_digest
    assert first.raw_detection_index != raw_index_variant.raw_detection_index
    assert pose.landmarks == before
    assert isinstance(first.reliable_landmark_indices, tuple)
    assert isinstance(first.normalized_shape, tuple)
    with pytest.raises(FrozenInstanceError):
        first.aggregate_reliability = 0.0  # type: ignore[misc]


def test_candidate_rejects_canonical_digest_that_does_not_match_canonical_json() -> None:
    candidate = build_candidate_diagnostic(_synthetic_pose(), raw_detection_index=0)

    with pytest.raises(ValueError, match="digest"):
        replace(candidate, canonical_digest="0" * 64)


def test_candidate_rejects_arbitrary_canonical_json_schema() -> None:
    candidate = build_candidate_diagnostic(_synthetic_pose(), raw_detection_index=0)
    canonical_json = json.dumps({"arbitrary": True}, sort_keys=True, separators=(",", ":"))
    canonical_digest = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    with pytest.raises(ValueError, match="canonical"):
        replace(candidate, canonical_json=canonical_json, canonical_digest=canonical_digest)


@pytest.mark.parametrize(
    ("field_name", "replacement"),
    (
        ("normalized_box", None),
        ("reliable_landmark_indices", ()),
        ("aggregate_reliability", 0.0),
        ("shape_descriptor_version", "other_shape_descriptor_v1"),
        ("normalized_shape", ()),
    ),
)
def test_candidate_rejects_canonical_projection_mismatch(
    field_name: str,
    replacement: object,
) -> None:
    candidate = build_candidate_diagnostic(_synthetic_pose(), raw_detection_index=0)

    with pytest.raises(ValueError, match="canonical"):
        replace(candidate, **{field_name: replacement})


def test_pairwise_evidence_contracts_are_frozen_tuple_backed_and_json_projectable() -> None:
    metrics = _pairwise_metrics()
    evidence = PairwiseCandidateEvidence(
        policy_id="audit_only_content_identity_v1",
        metrics=metrics,
        duplicate_verdict="distinct_or_uncertain",
        policy_reason_codes=("canonical_content_differs",),
    )
    group = CandidateGroup(
        group_id="group-0",
        member_raw_detection_indices=(0, 1),
        member_digests=("a" * 64, "b" * 64),
        representative_digest="a" * 64,
    )
    candidate = build_candidate_diagnostic(_synthetic_pose(), raw_detection_index=0)
    result = GroupingResult(
        policy_id="audit_only_content_identity_v1",
        candidates=(candidate,),
        pairwise_evidence=(evidence,),
        groups=(group,),
        reason_codes=("synthetic",),
    )

    assert isinstance(metrics.availability_codes, tuple)
    assert isinstance(metrics.reason_codes, tuple)
    assert isinstance(evidence.policy_reason_codes, tuple)
    assert isinstance(group.member_raw_detection_indices, tuple)
    assert isinstance(result.candidates, tuple)
    assert "duplicate_verdict" not in {field.name for field in fields(metrics)}
    assert evidence.metrics is metrics
    encoded = json.dumps(asdict(result), allow_nan=False, sort_keys=True)
    assert json.loads(encoded)["policy_id"] == "audit_only_content_identity_v1"
    with pytest.raises(FrozenInstanceError):
        evidence.policy_id = "other"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        group.member_digests = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        result.reason_codes = ()  # type: ignore[misc]


def test_metric_contracts_reject_nonfinite_numeric_values() -> None:
    with pytest.raises(ValueError, match="finite"):
        BoxPairMetrics(
            availability="available",
            intersection_area=math.nan,
            union_area=0.5,
            intersection_over_union=0.4,
            left_contained_by_right=0.5,
            right_contained_by_left=0.5,
            center_separation=0.1,
            reason_codes=(),
        )

    with pytest.raises(ValueError, match="finite"):
        ShapePairMetrics(
            availability="available",
            descriptor_version="normalized_pose_shape_v1",
            common_landmark_indices=(0,),
            common_landmark_count=1,
            normalized_residual=math.inf,
            reason_codes=(),
        )


def test_candidate_and_metric_records_have_expected_frozen_contracts() -> None:
    candidate = build_candidate_diagnostic(_synthetic_pose(), raw_detection_index=0)
    assert isinstance(candidate, CandidateDiagnostic)
    assert isinstance(candidate.normalized_box, (NormalizedBox, type(None)))
    assert all(math.isfinite(value) for value in (candidate.aggregate_reliability,))
    assert isinstance(candidate.normalized_shape, tuple)
    metrics = _pairwise_metrics()
    assert isinstance(metrics.box, BoxPairMetrics)
    assert isinstance(metrics.shape, ShapePairMetrics)
    assert isinstance(metrics.support, SupportPairMetrics)
    assert all(
        math.isfinite(value)
        for value in (
            metrics.box.intersection_area,
            metrics.box.union_area,
            metrics.box.intersection_over_union,
            metrics.box.left_contained_by_right,
            metrics.box.right_contained_by_left,
            metrics.box.center_separation,
            metrics.shape.normalized_residual,
        )
        if value is not None
    )


def test_support_geometry_ignores_body_box_and_rejected_finite_outliers() -> None:
    pose = _pose_variant(
        detection_index=7,
        body_box=(0.0, 0.0, 1.0, 1.0),
        invalid_indices=(32,),
    )
    before = pose.landmarks

    candidate = build_candidate_diagnostic(pose, raw_detection_index=7)

    assert candidate.normalized_box is not None
    assert candidate.normalized_box.contributing_landmark_indices == tuple(range(32))
    assert candidate.normalized_box.left == min(landmark.x for landmark in pose.landmarks[:32])
    assert candidate.normalized_box.right == max(landmark.x for landmark in pose.landmarks[:32])
    assert candidate.normalized_box.top == min(landmark.y for landmark in pose.landmarks[:32])
    assert candidate.normalized_box.bottom == max(landmark.y for landmark in pose.landmarks[:32])
    assert candidate.normalized_box != NormalizedBox(
        left=0.0,
        top=0.0,
        right=1.0,
        bottom=1.0,
        center_x=0.5,
        center_y=0.5,
        area=1.0,
        contributing_landmark_indices=tuple(range(32)),
    )
    assert pose.landmarks == before


def test_no_support_makes_box_and_shape_unavailable() -> None:
    pose = _pose_variant(
        detection_index=0,
        invalid_indices=tuple(range(33)),
    )

    candidate = build_candidate_diagnostic(pose, raw_detection_index=0)

    assert candidate.reliable_landmark_indices == ()
    assert candidate.normalized_box is None
    assert candidate.normalized_shape == ()


def test_zero_robust_scale_makes_shape_unavailable() -> None:
    landmarks = tuple(
        replace(
            landmark,
            x=0.4,
            y=0.4,
        )
        for landmark in _synthetic_pose().landmarks
    )
    pose = PersonPose(detection_index=0, landmarks=landmarks, body_box=(0.0, 0.0, 1.0, 1.0))

    candidate = build_candidate_diagnostic(pose, raw_detection_index=0)

    assert candidate.normalized_box is not None
    assert candidate.normalized_shape == ()


def test_box_metrics_enforce_semantic_bounds_and_support_partitions_are_disjoint() -> None:
    with pytest.raises(ValueError, match="intersection_area"):
        BoxPairMetrics(
            availability="available",
            intersection_area=0.8,
            union_area=0.5,
            intersection_over_union=0.4,
            left_contained_by_right=0.5,
            right_contained_by_left=0.5,
            center_separation=0.1,
            reason_codes=(),
        )

    with pytest.raises(ValueError, match="between 0 and 1"):
        BoxPairMetrics(
            availability="available",
            intersection_area=0.2,
            union_area=0.5,
            intersection_over_union=1.1,
            left_contained_by_right=0.5,
            right_contained_by_left=0.5,
            center_separation=0.1,
            reason_codes=(),
        )

    with pytest.raises(ValueError, match="disjoint"):
        SupportPairMetrics(
            availability="available",
            common_landmark_indices=(0,),
            common_landmark_count=1,
            left_only_landmark_indices=(1, 2),
            right_only_landmark_indices=(2, 3),
            reason_codes=(),
        )


def test_compare_metrics_are_policy_free_and_evaluation_nests_them_unchanged() -> None:
    left = build_candidate_diagnostic(_pose_variant(detection_index=0), raw_detection_index=0)
    right = build_candidate_diagnostic(_pose_variant(detection_index=1, x_shift=0.001), raw_detection_index=1)
    metrics = compare_candidate_diagnostics(left, right)

    assert "duplicate_verdict" not in {field.name for field in fields(metrics)}
    policy = _DeclaredPolicy(
        {left.canonical_digest: "a", right.canonical_digest: "b"},
        {frozenset(("a", "b"))},
    )
    evidence = evaluate_candidate_pair(left, right, evidence_policy=policy)

    assert evidence.metrics == metrics
    assert evidence.metrics is not metrics  # evaluation recomputes the immutable record
    assert evidence.policy_id == policy.policy_id
    assert evidence.duplicate_verdict == "duplicate"
    assert evidence.policy_reason_codes == ("policy_returned_duplicate",)


def test_audit_only_groups_content_identical_diagnostics_and_retains_raw_indices() -> None:
    poses = (
        _pose_variant(detection_index=4),
        _pose_variant(detection_index=9),
    )

    result = group_pose_hypotheses(poses)

    assert result.policy_id == AUDIT_ONLY_POLICY.policy_id == "audit_only_content_identity_v1"
    assert len(result.groups) == 1
    assert result.groups[0].member_raw_detection_indices == (4, 9)
    assert result.groups[0].member_digests == (
        result.candidates[0].canonical_digest,
        result.candidates[1].canonical_digest,
    )
    assert result.groups[0].representative_digest == result.candidates[0].canonical_digest
    assert result.pairwise_evidence[0].duplicate_verdict == "duplicate"


def test_audit_only_keeps_nested_nonidentical_same_pose_separate() -> None:
    poses = (
        _pose_variant(detection_index=0, body_box=(0.0, 0.0, 1.0, 1.0)),
        _pose_variant(
            detection_index=1,
            body_box=(0.2, 0.15, 0.45, 0.7),
            invalid_indices=(0,),
        ),
    )

    result = group_pose_hypotheses(poses)
    evidence = result.pairwise_evidence[0]

    assert len(result.groups) == 2
    assert evidence.duplicate_verdict == "distinct_or_uncertain"
    assert evidence.metrics.box.availability == "available"
    assert evidence.metrics.box.left_contained_by_right is not None
    assert evidence.metrics.shape.availability == "available"
    assert evidence.metrics.support.availability == "available"
    assert evidence.metrics.shape.normalized_residual is not None
    assert all("cutoff" not in reason for reason in evidence.metrics.reason_codes)


def test_reversed_input_has_identical_canonical_grouping_evidence() -> None:
    poses = (
        _pose_variant(detection_index=4),
        _pose_variant(detection_index=1, x_shift=0.08),
        _pose_variant(detection_index=8),
    )

    forward = group_pose_hypotheses(poses)
    reverse = group_pose_hypotheses(tuple(reversed(poses)))

    assert forward.policy_id == reverse.policy_id
    assert forward.groups == reverse.groups
    assert forward.pairwise_evidence == reverse.pairwise_evidence
    assert forward.reason_codes == reverse.reason_codes


def test_content_identical_pair_plus_distinct_candidate_yields_two_groups() -> None:
    poses = (
        _pose_variant(detection_index=0),
        _pose_variant(detection_index=1),
        _pose_variant(detection_index=2, x_shift=0.1),
    )

    result = group_pose_hypotheses(poses)

    assert tuple(len(group.member_digests) for group in result.groups) == (1, 2)
    assert sum(e.duplicate_verdict == "duplicate" for e in result.pairwise_evidence) == 1


def test_declared_policy_complete_link_and_representative_order_are_deterministic() -> None:
    poses = (
        _pose_variant(detection_index=0, scale=1.0),
        _pose_variant(
            detection_index=1,
            scale=1.05,
            confidence_overrides={index: (1.0, 1.0) for index in range(33)},
        ),
        _pose_variant(detection_index=2, scale=0.95),
    )
    policy = _declared_policy(
        poses,
        {frozenset(("a", "b")), frozenset(("a", "c")), frozenset(("b", "c"))},
    )

    forward = group_pose_hypotheses(poses, evidence_policy=policy)
    reverse = group_pose_hypotheses(tuple(reversed(poses)), evidence_policy=policy)

    assert tuple(len(group.member_digests) for group in forward.groups) == (3,)
    assert forward.groups == reverse.groups
    representative = max(
        forward.candidates,
        key=lambda candidate: (len(candidate.reliable_landmark_indices), candidate.aggregate_reliability),
    )
    assert forward.groups[0].representative_digest == representative.canonical_digest


def test_non_transitive_declared_policy_stays_singletons_and_marks_uncertainty() -> None:
    poses = (
        _pose_variant(detection_index=0),
        _pose_variant(detection_index=1, x_shift=0.01),
        _pose_variant(detection_index=2, x_shift=0.02),
    )
    policy = _declared_policy(
        poses,
        {frozenset(("a", "b")), frozenset(("b", "c"))},
    )

    result = group_pose_hypotheses(poses, evidence_policy=policy)

    assert tuple(len(group.member_digests) for group in result.groups) == (1, 1, 1)
    assert "grouping_partition_uncertain" in result.reason_codes


def test_candidate_support_diagnostics_preserve_channels_and_reason_codes() -> None:
    base = _pose_variant(detection_index=0, invalid_indices=(0,))
    landmarks = list(base.landmarks)
    landmarks[1] = replace(landmarks[1], visibility=None, valid=False)
    landmarks[2] = replace(landmarks[2], x=math.nan, valid=False)
    landmarks[3] = replace(landmarks[3], presence=math.inf, valid=False)
    pose = replace(base, landmarks=tuple(landmarks))

    candidate = build_candidate_diagnostic(pose, raw_detection_index=0)

    assert isinstance(candidate.visibility_summary, ConfidenceSummary)
    assert isinstance(candidate.presence_summary, ConfidenceSummary)
    assert isinstance(candidate.landmark_support_diagnostics, tuple)
    assert len(candidate.landmark_support_diagnostics) == 33
    assert all(isinstance(item, LandmarkSupportDiagnostic) for item in candidate.landmark_support_diagnostics)
    by_index = {item.index: item for item in candidate.landmark_support_diagnostics}
    assert by_index[0].accepted is False
    assert by_index[0].reason_codes == ("invalid_landmark",)
    assert by_index[1].reason_codes == ("invalid_landmark", "missing_channel")
    assert by_index[2].x is None
    assert by_index[2].reason_codes == ("invalid_landmark", "nonfinite_coordinate")
    assert by_index[3].presence is None
    assert by_index[3].reason_codes == ("invalid_landmark", "nonfinite_channel")
    assert by_index[4].accepted is True
    assert by_index[4].reason_codes == ("accepted",)
    assert by_index[4].visibility == pose.landmarks[4].visibility
    assert by_index[4].presence == pose.landmarks[4].presence
    assert candidate.reliable_landmark_indices == tuple(
        item.index for item in candidate.landmark_support_diagnostics if item.accepted
    )
    assert candidate.aggregate_reliability == pytest.approx(
        sum(
            (item.visibility + item.presence) / 2.0
            for item in candidate.landmark_support_diagnostics
            if item.accepted and item.visibility is not None and item.presence is not None
        )
    )
    payload = json.loads(candidate.canonical_json)
    assert "landmark_support_diagnostics" in payload
    assert "visibility_summary" in payload
    assert "presence_summary" in payload
    assert payload["landmark_support_diagnostics"][2]["x"] is None


def test_confidence_redistribution_changes_canonical_identity_even_when_aggregate_matches() -> None:
    first = _pose_variant(
        detection_index=0,
        confidence_overrides={0: (0.2, 0.2), 1: (0.8, 0.8)},
    )
    second = _pose_variant(
        detection_index=1,
        confidence_overrides={0: (0.5, 0.5), 1: (0.5, 0.5)},
    )

    left = build_candidate_diagnostic(first, raw_detection_index=0)
    right = build_candidate_diagnostic(second, raw_detection_index=1)

    assert left.aggregate_reliability == pytest.approx(right.aggregate_reliability)
    assert left.reliable_landmark_indices == right.reliable_landmark_indices
    assert left.canonical_json != right.canonical_json
    assert left.canonical_digest != right.canonical_digest


def test_support_diagnostic_tampering_is_rejected_and_roundtrip_is_immutable() -> None:
    candidate = build_candidate_diagnostic(_synthetic_pose(), raw_detection_index=0)
    diagnostics = list(candidate.landmark_support_diagnostics)
    diagnostics[0] = replace(diagnostics[0], accepted=False, reason_codes=("invalid_landmark",))

    with pytest.raises(ValueError, match="canonical"):
        replace(candidate, landmark_support_diagnostics=tuple(diagnostics))
    assert candidate.visibility_summary is not None
    with pytest.raises(ValueError, match="canonical|confidence summary"):
        replace(
            candidate,
            visibility_summary=replace(
                candidate.visibility_summary,
                finite_sum=candidate.visibility_summary.finite_sum + 0.25,
            ),
        )
    with pytest.raises(FrozenInstanceError):
        candidate.landmark_support_diagnostics = ()  # type: ignore[misc]

    payload = json.loads(candidate.canonical_json)
    assert tuple(payload["landmark_support_diagnostics"][0].keys()) == (
        "accepted",
        "index",
        "presence",
        "reason_codes",
        "valid",
        "visibility",
        "x",
        "y",
    )


def test_pair_support_metrics_retain_partition_reason_references() -> None:
    left = build_candidate_diagnostic(
        _pose_variant(detection_index=0, invalid_indices=(0,)),
        raw_detection_index=0,
    )
    right = build_candidate_diagnostic(
        _pose_variant(detection_index=1, invalid_indices=(1,)),
        raw_detection_index=1,
    )

    support = compare_candidate_diagnostics(left, right).support

    assert support.common_landmark_reason_codes
    assert support.left_only_landmark_reason_codes
    assert support.right_only_landmark_reason_codes
    assert tuple(index for index, _ in support.common_landmark_reason_codes) == support.common_landmark_indices
    assert tuple(index for index, _ in support.left_only_landmark_reason_codes) == support.left_only_landmark_indices
    assert tuple(index for index, _ in support.right_only_landmark_reason_codes) == support.right_only_landmark_indices
