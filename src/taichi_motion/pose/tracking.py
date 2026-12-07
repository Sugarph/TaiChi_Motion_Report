"""Deterministic primary-person selection after immutable pose grouping.

The tracker is deliberately downstream of :mod:`taichi_motion.pose.grouping`.
It scores one deterministic representative per candidate group and retains the
grouping and lineage evidence on every decision.  Temporal proximity and pose
continuity are eligible only when the accepted source frame is immediately
adjacent and its bag timestamp is strictly increasing; sparse feasibility
anchors therefore start independent local track segments.

The tuple/list entry point remains as a small compatibility shim for the
schema-v1 feasibility code.  New callers should pass a ``GroupingResult`` and
an explicit ``TrackingLineage``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

from .grouping import CandidateDiagnostic, CandidateGroup, GroupingResult, group_pose_hypotheses
from .schema import PersonPose


def _optional_int(value: object, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _optional_delta(value: object, name: str) -> int | None:
    """Validate an observed signed delta without applying a domain cutoff."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None")
    return value


@dataclass(frozen=True, slots=True)
class TrackingLineage:
    """Source identity supplied to one tracking decision.

    ``source_frame_index`` and ``bag_timestamp_ns`` may be unavailable.  The
    tracker preserves those absences and refuses to claim temporal continuity
    until both values are present for the previous accepted sample as well.
    """

    recording_id: str
    source_frame_index: int | None
    bag_timestamp_ns: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id.strip():
            raise ValueError("recording_id must be a non-empty string")
        object.__setattr__(
            self,
            "source_frame_index",
            _optional_int(self.source_frame_index, "source_frame_index"),
        )
        object.__setattr__(
            self,
            "bag_timestamp_ns",
            _optional_int(self.bag_timestamp_ns, "bag_timestamp_ns"),
        )


@dataclass(frozen=True, slots=True)
class TemporalEvidence:
    """Whether the accepted previous sample was eligible for continuity."""

    applied: bool
    previous: TrackingLineage | None
    frame_delta: int | None
    timestamp_delta_ns: int | None
    reset_reason: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.applied, bool):
            raise TypeError("applied must be a bool")
        if self.previous is not None and not isinstance(self.previous, TrackingLineage):
            raise TypeError("previous must be TrackingLineage or None")
        object.__setattr__(self, "frame_delta", _optional_delta(self.frame_delta, "frame_delta"))
        object.__setattr__(
            self,
            "timestamp_delta_ns",
            _optional_delta(self.timestamp_delta_ns, "timestamp_delta_ns"),
        )
        if self.reset_reason is not None and (
            not isinstance(self.reset_reason, str) or not self.reset_reason
        ):
            raise TypeError("reset_reason must be a non-empty string or None")
        if self.applied and self.reset_reason is not None:
            raise ValueError("applied temporal evidence cannot carry a reset reason")


def _score_value(value: object, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    if not 0.0 <= converted <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return converted


@dataclass(frozen=True, slots=True)
class GroupScore:
    """All score components used for one candidate-group representative."""

    group_id: str
    total: float
    area: float
    track_proximity: float
    image_center: float
    pose_continuity: float

    def __post_init__(self) -> None:
        if not isinstance(self.group_id, str) or not self.group_id:
            raise TypeError("group_id must be a non-empty string")
        for field_name in ("total", "area", "track_proximity", "image_center", "pose_continuity"):
            object.__setattr__(self, field_name, _score_value(getattr(self, field_name), field_name))

    def __iter__(self):
        """Yield the compact ``(group_id, total)`` view used by schema-v1 overlays."""

        yield self.group_id
        yield self.total


@dataclass(frozen=True, slots=True)
class TrackDecision:
    """One deterministic primary-person decision for a grouped pose frame."""

    status: Literal["selected", "missing", "ambiguous"]
    track_id: int | None
    person: object | None
    scores: tuple[GroupScore, ...]
    reasons: tuple[str, ...]
    candidates: tuple[object, ...] = ()
    group_ids: tuple[str, ...] = ()
    representative_diagnostics: tuple[CandidateDiagnostic, ...] = ()
    representative_payloads: tuple[object, ...] = ()
    local_segment_id: int | None = None
    temporal_evidence: TemporalEvidence = TemporalEvidence(
        applied=False,
        previous=None,
        frame_delta=None,
        timestamp_delta_ns=None,
        reset_reason="no_previous_accepted_lineage",
    )
    selected_group_id: str | None = None
    representative_diagnostic: CandidateDiagnostic | None = None
    representative_payload: object | None = None
    grouping: GroupingResult | None = None

    def __post_init__(self) -> None:
        if self.status not in ("selected", "missing", "ambiguous"):
            raise ValueError("status must be selected, missing, or ambiguous")
        if self.track_id is not None:
            if isinstance(self.track_id, bool) or not isinstance(self.track_id, int) or self.track_id < 0:
                raise ValueError("track_id must be a non-negative integer or None")
        if not isinstance(self.scores, tuple) or any(not isinstance(item, GroupScore) for item in self.scores):
            raise TypeError("scores must be a tuple of GroupScore values")
        if not isinstance(self.reasons, tuple) or any(not isinstance(item, str) or not item for item in self.reasons):
            raise TypeError("reasons must be a tuple of non-empty strings")
        if not isinstance(self.candidates, tuple):
            raise TypeError("candidates must be a tuple")
        if not isinstance(self.group_ids, tuple) or any(not isinstance(item, str) or not item for item in self.group_ids):
            raise TypeError("group_ids must be a tuple of non-empty strings")
        if tuple(score.group_id for score in self.scores) != self.group_ids:
            raise ValueError("group_ids must match score order")
        if not isinstance(self.representative_diagnostics, tuple) or any(
            not isinstance(item, CandidateDiagnostic) for item in self.representative_diagnostics
        ):
            raise TypeError("representative_diagnostics must be a tuple of CandidateDiagnostic values")
        if len(self.representative_diagnostics) != len(self.scores):
            raise ValueError("one representative diagnostic is required per group score")
        if not isinstance(self.representative_payloads, tuple):
            raise TypeError("representative_payloads must be a tuple")
        if len(self.representative_payloads) != len(self.scores):
            raise ValueError("one representative payload is required per group score")
        if self.local_segment_id is not None:
            if isinstance(self.local_segment_id, bool) or not isinstance(self.local_segment_id, int):
                raise TypeError("local_segment_id must be an integer or None")
            if self.local_segment_id < 0:
                raise ValueError("local_segment_id must be non-negative")
        if self.selected_group_id is not None and self.selected_group_id not in self.group_ids:
            raise ValueError("selected_group_id must identify a scored group")
        if self.representative_diagnostic is not None and self.representative_diagnostic not in self.representative_diagnostics:
            raise ValueError("representative_diagnostic must identify a scored representative")

    @property
    def group_scores(self) -> tuple[GroupScore, ...]:
        """Alias used by report serializers for the component score rows."""

        return self.scores

    @property
    def component_scores(self) -> tuple[GroupScore, ...]:
        return self.scores

    @property
    def score_pairs(self) -> tuple[tuple[str, float], ...]:
        """Schema-v1-compatible compact score projection."""

        return tuple((score.group_id, score.total) for score in self.scores)

    @property
    def legacy_candidate_scores(self) -> tuple[tuple[int, float], ...]:
        """Numeric detection-index score projection for the schema-v1 shim.

        Group scores remain keyed by canonical group ID.  The temporary
        tuple/list compatibility path still exposes a detection-index view so
        the unchanged schema-v1 overlay can annotate the correct raw person.
        Grouped production decisions intentionally return an empty projection.
        """

        if len(self.candidates) != len(self.scores) or not all(
            isinstance(candidate, PersonPose) for candidate in self.candidates
        ):
            return ()
        return tuple(
            (candidate.detection_index, float(score.total))
            for candidate, score in zip(self.candidates, self.scores, strict=True)
        )

    @property
    def local_track_segment_id(self) -> int | None:
        return self.local_segment_id


@dataclass(frozen=True, slots=True)
class _Scorable:
    group: CandidateGroup
    diagnostic: CandidateDiagnostic
    payload: object
    legacy: bool


def _finite(value: object, default: float = 0.0) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return converted if math.isfinite(converted) else default


def _image_size(value: object) -> tuple[float, float]:
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError("image_size must be a (width, height) tuple")
    width, height = (_finite(item) for item in value)
    if width <= 0 or height <= 0:
        raise ValueError("image_size must contain positive dimensions")
    return width, height


def _normalise_point(value: float | None, extent: float) -> float | None:
    """Return an image-normalized coordinate for legacy pose payloads."""

    if value is None or not math.isfinite(value):
        return None
    if -0.05 <= value <= 1.05:
        return float(value)
    return float(value) / extent


def _legacy_box_metrics(person: PersonPose, image_size: tuple[float, float]) -> tuple[float, float, float]:
    width, height = image_size
    left, top, right, bottom = person.body_box
    left_n = _normalise_point(left, width)
    right_n = _normalise_point(right, width)
    top_n = _normalise_point(top, height)
    bottom_n = _normalise_point(bottom, height)
    assert left_n is not None and right_n is not None and top_n is not None and bottom_n is not None
    left_n = min(1.0, max(0.0, left_n))
    right_n = min(1.0, max(0.0, right_n))
    top_n = min(1.0, max(0.0, top_n))
    bottom_n = min(1.0, max(0.0, bottom_n))
    box_width = max(0.0, right_n - left_n)
    box_height = max(0.0, bottom_n - top_n)
    area = min(1.0, box_width * box_height)
    return area, (left_n + right_n) / 2.0, (top_n + bottom_n) / 2.0


def _legacy_landmark_points(person: PersonPose, image_size: tuple[float, float]) -> dict[int, tuple[float, float]]:
    width, height = image_size
    points: dict[int, tuple[float, float]] = {}
    for landmark in person.landmarks:
        if not landmark.valid or landmark.x is None or landmark.y is None:
            continue
        x = _normalise_point(landmark.x, width)
        y = _normalise_point(landmark.y, height)
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            points[landmark.index] = (x, y)
    return points


def _legacy_shape_descriptor(
    person: PersonPose,
    image_size: tuple[float, float],
) -> dict[int, tuple[float, float]]:
    points = _legacy_landmark_points(person, image_size)
    if not points:
        return {}
    center_x = sum(point[0] for point in points.values()) / len(points)
    center_y = sum(point[1] for point in points.values()) / len(points)
    spread = math.sqrt(
        sum((point[0] - center_x) ** 2 + (point[1] - center_y) ** 2 for point in points.values())
        / len(points)
    )
    if spread < 1e-6:
        spread = 1.0
    return {
        index: ((point[0] - center_x) / spread, (point[1] - center_y) / spread)
        for index, point in points.items()
    }


def _diagnostic_box_metrics(diagnostic: CandidateDiagnostic) -> tuple[float, float, float]:
    box = diagnostic.normalized_box
    if box is None:
        return 0.0, 0.5, 0.5
    return min(1.0, max(0.0, box.area)), box.center_x, box.center_y


def _diagnostic_shape_descriptor(diagnostic: CandidateDiagnostic) -> dict[int, tuple[float, float]]:
    return {index: (x, y) for index, x, y in diagnostic.normalized_shape}


def _distance_score(left: tuple[float, float], right: tuple[float, float]) -> float:
    distance = math.hypot(left[0] - right[0], left[1] - right[1])
    return min(1.0, max(0.0, 1.0 - distance / math.sqrt(2.0)))


class PrimaryPersonTracker:
    """Select one deterministic candidate-group representative."""

    def __init__(
        self,
        *,
        ambiguity_margin: float = 0.05,
        area_weight: float = 0.25,
        track_weight: float = 0.35,
        center_weight: float = 0.05,
        continuity_weight: float = 0.35,
    ) -> None:
        values = (ambiguity_margin, area_weight, track_weight, center_weight, continuity_weight)
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("tracking weights must be finite")
        if ambiguity_margin < 0:
            raise ValueError("ambiguity_margin must be non-negative")
        if any(float(value) < 0 for value in values[1:]):
            raise ValueError("tracking weights must be non-negative")
        if sum(float(value) for value in values[1:]) <= 0:
            raise ValueError("at least one tracking weight must be positive")
        self.ambiguity_margin = float(ambiguity_margin)
        self.area_weight = float(area_weight)
        self.track_weight = float(track_weight)
        self.center_weight = float(center_weight)
        self.continuity_weight = float(continuity_weight)
        self._next_track_id = 0
        self._active_track_id: int | None = None
        self._previous_person: object | None = None
        self._previous_diagnostic: CandidateDiagnostic | None = None
        self._previous_lineage: TrackingLineage | None = None
        self._previous_image_size: tuple[float, float] | None = None
        self._local_segment_id: int | None = None

    @property
    def active_track_id(self) -> int | None:
        """The currently established ID, or ``None`` before first selection."""

        return self._active_track_id

    @property
    def previous_lineage(self) -> TrackingLineage | None:
        """The last lineage whose outcome was actually selected."""

        return self._previous_lineage

    @property
    def local_segment_id(self) -> int | None:
        return self._local_segment_id

    def reset(self) -> None:
        """Forget temporal state while retaining deterministic ID allocation."""

        self._active_track_id = None
        self._previous_person = None
        self._previous_diagnostic = None
        self._previous_lineage = None
        self._previous_image_size = None
        self._local_segment_id = None

    def _temporal_evidence(
        self,
        lineage: TrackingLineage | None,
    ) -> TemporalEvidence:
        previous = self._previous_lineage
        if lineage is None:
            return TemporalEvidence(
                applied=False,
                previous=previous,
                frame_delta=None,
                timestamp_delta_ns=None,
                reset_reason="legacy_lineage_unavailable",
            )
        if previous is None:
            return TemporalEvidence(
                applied=False,
                previous=None,
                frame_delta=None,
                timestamp_delta_ns=None,
                reset_reason="no_previous_accepted_lineage",
            )
        frame_delta = (
            lineage.source_frame_index - previous.source_frame_index
            if lineage.source_frame_index is not None and previous.source_frame_index is not None
            else None
        )
        timestamp_delta = (
            lineage.bag_timestamp_ns - previous.bag_timestamp_ns
            if lineage.bag_timestamp_ns is not None and previous.bag_timestamp_ns is not None
            else None
        )
        if lineage.recording_id != previous.recording_id:
            reason = "recording_changed"
        elif lineage.source_frame_index is None or previous.source_frame_index is None:
            reason = "source_frame_missing"
        elif frame_delta != 1:
            reason = "source_frame_not_adjacent"
        elif lineage.bag_timestamp_ns is None or previous.bag_timestamp_ns is None:
            reason = "bag_timestamp_missing"
        elif timestamp_delta is None or timestamp_delta <= 0:
            reason = "bag_timestamp_not_increasing"
        else:
            return TemporalEvidence(
                applied=True,
                previous=previous,
                frame_delta=frame_delta,
                timestamp_delta_ns=timestamp_delta,
                reset_reason=None,
            )
        return TemporalEvidence(
            applied=False,
            previous=previous,
            frame_delta=frame_delta,
            timestamp_delta_ns=timestamp_delta,
            reset_reason=reason,
        )

    def _legacy_score_components(
        self,
        person: PersonPose,
        image_size: tuple[float, float],
        *,
        temporal_applied: bool,
    ) -> tuple[float, float, float, float]:
        area, center_x, center_y = _legacy_box_metrics(person, image_size)
        image_center = _distance_score((center_x, center_y), (0.5, 0.5))
        if not temporal_applied or not isinstance(self._previous_person, PersonPose):
            return area, 0.0, image_center, 0.0
        _previous_area, previous_x, previous_y = _legacy_box_metrics(
            self._previous_person,
            self._previous_image_size or image_size,
        )
        track_center = _distance_score((center_x, center_y), (previous_x, previous_y))
        previous_points = _legacy_shape_descriptor(
            self._previous_person,
            self._previous_image_size or image_size,
        )
        current_points = _legacy_shape_descriptor(person, image_size)
        common = sorted(set(previous_points).intersection(current_points))
        continuity = (
            sum(
                _distance_score(previous_points[index], current_points[index])
                for index in common
            )
            / len(common)
            if common
            else 0.0
        )
        return area, track_center, image_center, continuity

    def _diagnostic_score_components(
        self,
        diagnostic: CandidateDiagnostic,
        *,
        temporal_applied: bool,
    ) -> tuple[float, float, float, float]:
        area, center_x, center_y = _diagnostic_box_metrics(diagnostic)
        image_center = _distance_score((center_x, center_y), (0.5, 0.5))
        if not temporal_applied or self._previous_diagnostic is None:
            return area, 0.0, image_center, 0.0
        _previous_area, previous_x, previous_y = _diagnostic_box_metrics(self._previous_diagnostic)
        track_center = _distance_score((center_x, center_y), (previous_x, previous_y))
        previous_points = _diagnostic_shape_descriptor(self._previous_diagnostic)
        current_points = _diagnostic_shape_descriptor(diagnostic)
        common = sorted(set(previous_points).intersection(current_points))
        continuity = (
            sum(
                _distance_score(previous_points[index], current_points[index])
                for index in common
            )
            / len(common)
            if common
            else 0.0
        )
        return area, track_center, image_center, continuity

    def _scorables(
        self,
        grouping: GroupingResult,
        *,
        legacy_people: tuple[PersonPose, ...] | None,
    ) -> tuple[_Scorable, ...]:
        candidates_by_digest = {candidate.canonical_digest: candidate for candidate in grouping.candidates}
        people_by_index = {
            person.detection_index: person for person in (legacy_people or ())
        }
        scorables: list[_Scorable] = []
        for group in grouping.groups:
            try:
                diagnostic = candidates_by_digest[group.representative_digest]
            except KeyError as exc:
                raise ValueError("group representative is absent from grouping candidates") from exc
            payload: object = diagnostic
            legacy = legacy_people is not None
            if legacy:
                representative_people = [
                    people_by_index[index]
                    for index in group.member_raw_detection_indices
                    if index in people_by_index
                ]
                representative_people = [
                    person
                    for person in representative_people
                    if any(
                        candidate.raw_detection_index == person.detection_index
                        and candidate.canonical_digest == group.representative_digest
                        for candidate in grouping.candidates
                    )
                ] or representative_people
                if representative_people:
                    payload = representative_people[0]
            scorables.append(_Scorable(group, diagnostic, payload, legacy))
        return tuple(sorted(scorables, key=lambda item: item.group.group_id))

    def _scores(
        self,
        scorables: tuple[_Scorable, ...],
        image_size: tuple[float, float],
        *,
        temporal_applied: bool,
    ) -> tuple[tuple[_Scorable, GroupScore], ...]:
        total_weight = self.area_weight + self.track_weight + self.center_weight + self.continuity_weight
        values: list[tuple[_Scorable, GroupScore]] = []
        for item in scorables:
            if item.legacy and isinstance(item.payload, PersonPose):
                components = self._legacy_score_components(
                    item.payload,
                    image_size,
                    temporal_applied=temporal_applied,
                )
            else:
                components = self._diagnostic_score_components(
                    item.diagnostic,
                    temporal_applied=temporal_applied,
                )
            total = (
                self.area_weight * components[0]
                + self.track_weight * components[1]
                + self.center_weight * components[2]
                + self.continuity_weight * components[3]
            ) / total_weight
            score = GroupScore(
                group_id=item.group.group_id,
                total=min(1.0, max(0.0, total)),
                area=min(1.0, max(0.0, components[0])),
                track_proximity=min(1.0, max(0.0, components[1])),
                image_center=min(1.0, max(0.0, components[2])),
                pose_continuity=min(1.0, max(0.0, components[3])),
            )
            values.append((item, score))
        return tuple(values)

    @staticmethod
    def _decision_context(
        scores: tuple[tuple[_Scorable, GroupScore], ...],
    ) -> tuple[tuple[_Scorable, GroupScore], ...]:
        return tuple(sorted(scores, key=lambda item: (-item[1].total, item[1].group_id)))

    def _make_decision(
        self,
        *,
        status: Literal["selected", "missing", "ambiguous"],
        track_id: int | None,
        person: object | None,
        scored: tuple[tuple[_Scorable, GroupScore], ...],
        reasons: tuple[str, ...],
        temporal_evidence: TemporalEvidence,
        grouping: GroupingResult,
        local_segment_id: int | None,
        selected_group_id: str | None = None,
    ) -> TrackDecision:
        ordered = tuple(sorted(scored, key=lambda item: item[0].group.group_id))
        group_ids = tuple(item[0].group.group_id for item in ordered)
        diagnostics = tuple(item[0].diagnostic for item in ordered)
        payloads = tuple(item[0].payload for item in ordered)
        representative_diagnostic = None
        representative_payload = None
        if selected_group_id is not None:
            selected = next(item for item in ordered if item[0].group.group_id == selected_group_id)
            representative_diagnostic = selected[0].diagnostic
            representative_payload = selected[0].payload
        candidates: tuple[object, ...]
        if all(item[0].legacy for item in ordered):
            candidates = tuple(item[0].payload for item in ordered)
        else:
            candidates = diagnostics
        return TrackDecision(
            status=status,
            track_id=track_id,
            person=person,
            scores=tuple(item[1] for item in ordered),
            reasons=reasons,
            candidates=candidates,
            group_ids=group_ids,
            representative_diagnostics=diagnostics,
            representative_payloads=payloads,
            local_segment_id=local_segment_id,
            temporal_evidence=temporal_evidence,
            selected_group_id=selected_group_id,
            representative_diagnostic=representative_diagnostic,
            representative_payload=representative_payload,
            grouping=grouping,
        )

    def select(
        self,
        grouping: GroupingResult | tuple[PersonPose, ...] | list[PersonPose],
        *,
        image_size: tuple[int, int] | tuple[float, float],
        lineage: TrackingLineage | None = None,
    ) -> TrackDecision:
        """Score grouped representatives and return selected/missing/ambiguous.

        ``GroupingResult`` is the production entry point and requires explicit
        lineage.  A tuple/list of ``PersonPose`` values is accepted only for
        schema-v1 compatibility; it receives a synthetic adjacent lineage and
        retains the historical payload-based score behavior.
        """

        dimensions = _image_size(tuple(image_size)) if not isinstance(image_size, tuple) else _image_size(image_size)
        if lineage is not None and not isinstance(lineage, TrackingLineage):
            raise TypeError("lineage must be a TrackingLineage or None")
        legacy_people: tuple[PersonPose, ...] | None = None
        if isinstance(grouping, GroupingResult):
            if lineage is None:
                raise TypeError("lineage is required when selecting from a GroupingResult")
            grouped = grouping
        elif isinstance(grouping, (tuple, list)):
            if any(not isinstance(person, PersonPose) for person in grouping):
                raise TypeError("people must contain PersonPose values")
            legacy_people = tuple(grouping)
            grouped = group_pose_hypotheses(legacy_people)
        else:
            raise TypeError("grouping must be a GroupingResult or a tuple/list of PersonPose values")
        temporal = self._temporal_evidence(lineage)
        scorables = self._scorables(grouped, legacy_people=legacy_people)
        if not scorables:
            return self._make_decision(
                status="missing",
                track_id=None,
                person=None,
                scored=(),
                reasons=("no_pose_detected",),
                temporal_evidence=temporal,
                grouping=grouped,
                local_segment_id=self._local_segment_id,
            )

        scored = self._scores(
            scorables,
            dimensions,
            temporal_applied=temporal.applied,
        )
        ranked = self._decision_context(scored)
        best_item, best_score = ranked[0]
        second_score = ranked[1][1].total if len(ranked) > 1 else None
        if second_score is not None and best_score.total - second_score < self.ambiguity_margin:
            return self._make_decision(
                status="ambiguous",
                track_id=None,
                person=None,
                scored=scored,
                reasons=(
                    "candidate_scores_within_ambiguity_margin",
                    f"margin={best_score.total - second_score:.6f}",
                ),
                temporal_evidence=temporal,
                grouping=grouped,
                local_segment_id=self._local_segment_id,
            )

        if temporal.applied and len(ranked) > 1:
            spatial_ranked = sorted(
                ranked,
                key=lambda item: (-item[1].track_proximity, -item[1].area, item[1].group_id),
            )
            continuity_ranked = sorted(
                ranked,
                key=lambda item: (-item[1].pose_continuity, -item[1].area, item[1].group_id),
            )
            spatial_winner = spatial_ranked[0]
            continuity_winner = continuity_ranked[0]
            if (
                spatial_winner[0].group.group_id != continuity_winner[0].group.group_id
                and spatial_winner[1].track_proximity > continuity_winner[1].track_proximity + 0.05
                and continuity_winner[1].pose_continuity > spatial_winner[1].pose_continuity + 0.05
            ):
                return self._make_decision(
                    status="ambiguous",
                    track_id=None,
                    person=None,
                    scored=scored,
                    reasons=(
                        "spatial_continuity_conflict",
                        f"spatial_winner={spatial_winner[0].group.group_id}",
                        f"continuity_winner={continuity_winner[0].group.group_id}",
                    ),
                    temporal_evidence=temporal,
                    grouping=grouped,
                    local_segment_id=self._local_segment_id,
                )

        if (
            temporal.applied
            and self._previous_person is not None
            and best_score.track_proximity < 0.70
            and best_score.pose_continuity < 0.50
        ):
            return self._make_decision(
                status="ambiguous",
                track_id=None,
                person=None,
                scored=scored,
                reasons=("candidate_continuity_insufficient",),
                temporal_evidence=temporal,
                grouping=grouped,
                local_segment_id=self._local_segment_id,
            )

        if self._active_track_id is None:
            self._active_track_id = self._next_track_id
            self._next_track_id += 1
        if self._local_segment_id is None:
            next_segment = 0
        elif not temporal.applied:
            next_segment = self._local_segment_id + 1
        else:
            next_segment = self._local_segment_id
        selected_payload = best_item.payload
        selected_diagnostic = best_item.diagnostic
        self._previous_person = selected_payload
        self._previous_diagnostic = selected_diagnostic
        self._previous_lineage = lineage
        self._previous_image_size = dimensions
        self._local_segment_id = next_segment
        return self._make_decision(
            status="selected",
            track_id=self._active_track_id,
            person=selected_payload,
            scored=scored,
            reasons=(
                "selected_primary_person",
                f"body_area={best_score.area:.6f}",
                f"track_proximity={best_score.track_proximity:.6f}",
                f"image_center_prior={best_score.image_center:.6f}",
                f"landmark_continuity={best_score.pose_continuity:.6f}",
            ),
            temporal_evidence=temporal,
            grouping=grouped,
            local_segment_id=next_segment,
            selected_group_id=best_item.group.group_id,
        )


__all__ = [
    "TrackingLineage",
    "TemporalEvidence",
    "GroupScore",
    "PrimaryPersonTracker",
    "TrackDecision",
]
