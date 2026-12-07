"""Experiment 5B -- comparing segmentation methods and preparing human review.

Six policies are run over the same two complete recordings:

=====  =====================================================================
``S0``  Whole sequence.  No boundaries.  Mandatory reference baseline.
``S1``  Fixed 15 s windows.  Deliberately naive: uses no motion evidence, so
        an evidence-driven method has something honest to beat.
``S2``  Experiment 5's motion-energy minima (coarse, quiet-moment cuts).
``S3``  Experiment 5's motion-energy change (finer, transition cuts).
``S4``  PELT change-in-mean over the eight projected joint angles.
``S5``  Kernel change-point segmentation over the same eight angles.
=====  =====================================================================

S4 and S5 see **identical input**, so any difference between them is
attributable to the algorithm family rather than to a quietly swapped signal.
S2 and S3 see the scalar motion energy, as in Experiment 5.

Three deliberate choices about what counts as agreement:

**S1 is excluded from consensus.**  A fixed 15 s grid will coincidentally land
near a real boundary several times per recording, and letting an arbitrary
clock vote would manufacture consensus out of nothing.  Only the four
evidence-driven methods (S2, S3, S4, S5) vote.

**Agreement is not accuracy.**  Two methods placing a boundary at the same
moment agree; they may agree and both be wrong.  Without human anchors there
is no accuracy to report, and none is.

**Nothing is named.**  Every boundary is a candidate, every review row starts
``pending``, and no code path can write any other review status.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..alignment.reference_scope import (
    ENERGY_CHANGE_QUANTILE,
    ENERGY_MINIMUM_FACTOR,
    ENERGY_REFRACTORY_SECONDS,
    ENERGY_SMOOTHING_SECONDS,
    FIXED_WINDOW_SECONDS,
    RecordingSignals,
    detect_energy_change,
    detect_energy_minima,
    fixed_windows,
)
from ..analysis.generation import TableSpec
from .changepoint import (
    KERNEL_PENALTY_WEIGHT,
    PELT_PENALTY_KAPPA,
    kernel_segmentation,
    pelt,
    robust_variance,
)

__all__ = [
    "AGREEMENT_TOLERANCES",
    "ANALYSIS_HZ",
    "CONSENSUS_METHODS",
    "MINIMUM_SEGMENT_SECONDS",
    "REVIEW_GROUPING_SECONDS",
    "BoundarySet",
    "RecordingSegmentation",
    "agreement_matrix",
    "build_tables",
    "consensus_boundaries",
    "review_candidates",
    "segment_recording",
]

#: Grid for the change-point methods, snapped to real frames.  0.1 s resolution
#: is finer than any boundary this study could defend, and keeps the kernel
#: Gram matrix small enough to hold in memory for a ~146 s recording.
ANALYSIS_HZ = 10.0

#: No method may propose a segment shorter than this.  Two seconds is about the
#: shortest interval a human reviewer could sensibly be asked to judge, and it
#: stops the change-point methods reporting single-frame excursions.
MINIMUM_SEGMENT_SECONDS = 2.0

#: Tolerances at which inter-method boundary agreement is reported.
AGREEMENT_TOLERANCES: tuple[float, ...] = (0.25, 0.50, 1.00)

#: Boundaries within this distance are one review item, not several.
REVIEW_GROUPING_SECONDS = 1.0

#: Only evidence-driven methods vote for consensus; see the module docstring.
CONSENSUS_METHODS: tuple[str, ...] = (
    "S2_energy_minima",
    "S3_energy_change",
    "S4_pelt_angles",
    "S5_kernel_angles",
)

#: A review candidate needs at least this many independent supporting methods.
CONSENSUS_MINIMUM_SUPPORT = 2

#: Reported strong consensus.  Three of four independent methods.
STRONG_CONSENSUS_SUPPORT = 3

#: Cap on the review packet per recording, so a reviewer gets a usable set.
REVIEW_CANDIDATE_LIMIT = 20

#: Half-width of the context window published beside each review candidate.
REVIEW_CONTEXT_SECONDS = 1.5

#: The only review status any code path may write.
PENDING_REVIEW = "pending"
REVIEW_STATUS_VOCABULARY: tuple[str, ...] = (
    "pending",
    "meaningful_boundary",
    "not_meaningful",
    "uncertain",
)

METHOD_SIGNALS: Mapping[str, str] = {
    "S0_whole_sequence": "none",
    "S1_fixed_duration": "none (elapsed time only)",
    "S2_energy_minima": "smoothed articulated-body motion energy (scalar)",
    "S3_energy_change": "rate of change of smoothed motion energy (scalar)",
    "S4_pelt_angles": "eight projected joint angles / 180 (8-dimensional)",
    "S5_kernel_angles": "eight projected joint angles / 180 (8-dimensional)",
}

#: Angles are divided by this before the change-point methods see them, so the
#: eight dimensions share one scale.  Declared before any result was examined.
ANGLE_SCALE_DEGREES = 180.0


@dataclass(frozen=True)
class BoundarySet:
    """One method's candidate boundaries for one recording, in real time."""

    method_id: str
    recording_id: str
    seconds: tuple[float, ...]
    source_frames: tuple[int, ...]
    timestamps_ns: tuple[int, ...]
    status: str = "available"
    reason: str = ""
    diagnostics: Mapping[str, float] = field(default_factory=dict)

    def segments(self, duration: float) -> list[tuple[float, float]]:
        edges = [0.0, *self.seconds, duration]
        return [(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]


@dataclass(frozen=True)
class RecordingSegmentation:
    """Every method's output for one recording, plus the signals they saw."""

    recording_id: str
    duration_seconds: float
    grid_seconds: np.ndarray
    grid_frames: np.ndarray
    grid_timestamps_ns: np.ndarray
    angles: np.ndarray
    energy: np.ndarray
    boundary_sets: tuple[BoundarySet, ...]

    def by_method(self, method_id: str) -> BoundarySet:
        return next(item for item in self.boundary_sets if item.method_id == method_id)


def _grid(timestamps_ns: np.ndarray, hz: float) -> np.ndarray:
    """Indices of the frames nearest a fixed-rate grid over real time.

    Snapping to real frames rather than interpolating keeps every grid point
    traceable to an actual sensor timestamp, and keeps each recording's one
    genuine dropout visible instead of smoothed away.
    """

    if timestamps_ns.size == 0:
        return np.zeros(0, dtype=np.int64)
    seconds = (timestamps_ns - timestamps_ns[0]).astype(np.float64) / 1e9
    wanted = np.arange(0.0, seconds[-1] + 1e-9, 1.0 / hz)
    nearest = np.searchsorted(seconds, wanted).clip(0, seconds.size - 1)
    lower = (nearest - 1).clip(0, seconds.size - 1)
    take_lower = np.abs(seconds[lower] - wanted) < np.abs(seconds[nearest] - wanted)
    chosen = np.where(take_lower, lower, nearest)
    return np.unique(np.append(chosen, seconds.size - 1))


def _boundary_set(
    method_id: str,
    signals: RecordingSignals,
    indices: Sequence[int],
    *,
    status: str = "available",
    reason: str = "",
    diagnostics: Mapping[str, float] | None = None,
) -> BoundarySet:
    seconds = signals.seconds
    interior = [int(i) for i in indices if 0 < int(i) < seconds.size - 1]
    return BoundarySet(
        method_id=method_id,
        recording_id=signals.recording_id,
        seconds=tuple(float(seconds[i]) for i in interior),
        source_frames=tuple(int(signals.source_frames[i]) for i in interior),
        timestamps_ns=tuple(int(signals.timestamps_ns[i]) for i in interior),
        status=status,
        reason=reason,
        diagnostics=dict(diagnostics or {}),
    )


def segment_recording(
    signals: RecordingSignals,
    angles_by_frame: Mapping[int, Sequence[float]],
    *,
    hz: float = ANALYSIS_HZ,
    pelt_kappa: float = PELT_PENALTY_KAPPA,
    kernel_weight: float = KERNEL_PENALTY_WEIGHT,
    minimum_segment_seconds: float = MINIMUM_SEGMENT_SECONDS,
) -> RecordingSegmentation:
    """Run all six segmentation policies over one recording."""

    seconds = signals.seconds
    duration = signals.duration_seconds
    grid = _grid(signals.timestamps_ns, hz)
    grid_frames = signals.source_frames[grid]

    angle_rows = [
        [float(v) for v in angles_by_frame.get(int(frame), [])] for frame in grid_frames
    ]
    width = max((len(row) for row in angle_rows), default=0)
    angles = np.full((len(angle_rows), width), np.nan, dtype=np.float64)
    for index, row in enumerate(angle_rows):
        if len(row) == width:
            angles[index] = row
    scaled = angles / ANGLE_SCALE_DEGREES

    grid_seconds = seconds[grid]
    step = float(np.median(np.diff(grid_seconds))) if grid.size > 1 else 1.0 / hz
    minimum_size = max(int(round(minimum_segment_seconds / max(step, 1e-9))), 2)

    sets: list[BoundarySet] = [
        _boundary_set("S0_whole_sequence", signals, (), reason="mandatory_baseline"),
        _boundary_set(
            "S1_fixed_duration",
            signals,
            [int(v) for v in fixed_windows(signals).indices.tolist()],
            reason="uses_no_motion_evidence",
        ),
        _boundary_set(
            "S2_energy_minima",
            signals,
            [int(v) for v in detect_energy_minima(signals).indices.tolist()],
            reason="experiment_5_method_c1",
        ),
        _boundary_set(
            "S3_energy_change",
            signals,
            [int(v) for v in detect_energy_change(signals).indices.tolist()],
            reason="experiment_5_method_c2",
        ),
    ]

    usable = np.isfinite(scaled).all(axis=1)
    if scaled.size and usable.sum() >= 2 * minimum_size:
        # Change-point methods run on the fully supported prefix-to-suffix span
        # of the grid; unsupported rows are dropped rather than imputed, and the
        # surviving row indices are mapped back to real frames afterwards.
        kept = np.flatnonzero(usable)
        dense = scaled[kept]

        variance = robust_variance(dense)
        penalty = pelt_kappa * dense.shape[1] * np.log(dense.shape[0]) * variance
        pelt_positions = pelt(dense, penalty=penalty, minimum_size=minimum_size)
        sets.append(
            _boundary_set(
                "S4_pelt_angles",
                signals,
                [int(grid[kept[p]]) for p in pelt_positions],
                diagnostics={
                    "penalty": float(penalty),
                    "robust_variance": float(variance),
                    "grid_points_used": float(dense.shape[0]),
                },
            )
        )

        kernel_positions, info = kernel_segmentation(
            dense, penalty_weight=kernel_weight, minimum_size=minimum_size
        )
        sets.append(
            _boundary_set(
                "S5_kernel_angles",
                signals,
                [int(grid[kept[p]]) for p in kernel_positions],
                diagnostics={**{k: float(v) for k, v in info.items()},
                             "grid_points_used": float(dense.shape[0])},
            )
        )
    else:
        for method_id in ("S4_pelt_angles", "S5_kernel_angles"):
            sets.append(
                _boundary_set(
                    method_id,
                    signals,
                    (),
                    status="unavailable",
                    reason="insufficient_supported_angle_rows",
                )
            )

    return RecordingSegmentation(
        recording_id=signals.recording_id,
        duration_seconds=duration,
        grid_seconds=grid_seconds,
        grid_frames=grid_frames,
        grid_timestamps_ns=signals.timestamps_ns[grid],
        angles=angles,
        energy=signals.motion_energy[grid],
        boundary_sets=tuple(sets),
    )


# ---------------------------------------------------------------------------
# Agreement and consensus
# ---------------------------------------------------------------------------


def agreement_matrix(
    segmentation: RecordingSegmentation,
    tolerance: float,
    *,
    methods: Sequence[str] | None = None,
) -> dict[tuple[str, str], tuple[int, int, float]]:
    """Directed boundary agreement between every ordered method pair.

    For ``(a, b)`` the value is ``(matched, total_in_a, fraction)``: how many of
    method *a*'s boundaries have some boundary of *b* within ``tolerance``.  The
    relation is deliberately not symmetric -- a method with three boundaries can
    have all three matched by a method with thirty while matching few of them
    back, and collapsing that to one number would hide over-segmentation.
    """

    names = list(methods) if methods is not None else [
        item.method_id for item in segmentation.boundary_sets
    ]
    positions = {
        item.method_id: np.asarray(item.seconds, dtype=np.float64)
        for item in segmentation.boundary_sets
    }

    result: dict[tuple[str, str], tuple[int, int, float]] = {}
    for first in names:
        left = positions.get(first, np.zeros(0))
        for second in names:
            right = positions.get(second, np.zeros(0))
            if left.size == 0:
                result[(first, second)] = (0, 0, float("nan"))
                continue
            if right.size == 0:
                result[(first, second)] = (0, int(left.size), 0.0)
                continue
            distances = np.abs(left[:, None] - right[None, :]).min(axis=1)
            matched = int((distances <= tolerance).sum())
            result[(first, second)] = (matched, int(left.size), matched / left.size)
    return result


def consensus_boundaries(
    segmentation: RecordingSegmentation,
    *,
    tolerance: float = REVIEW_GROUPING_SECONDS,
    methods: Sequence[str] = CONSENSUS_METHODS,
) -> list[dict[str, object]]:
    """Group nearby boundaries from independent methods into single events.

    Grouping is single-linkage over time: boundaries within ``tolerance`` of a
    growing cluster join it.  The reported time is the median of the cluster,
    which resists one method placing its cut slightly late.
    """

    proposals: list[tuple[float, str]] = []
    for method_id in methods:
        try:
            item = segmentation.by_method(method_id)
        except StopIteration:  # pragma: no cover - defensive
            continue
        if item.status != "available":
            continue
        proposals.extend((float(second), method_id) for second in item.seconds)
    if not proposals:
        return []

    proposals.sort()
    clusters: list[list[tuple[float, str]]] = [[proposals[0]]]
    for second, method_id in proposals[1:]:
        if second - clusters[-1][-1][0] <= tolerance:
            clusters[-1].append((second, method_id))
        else:
            clusters.append([(second, method_id)])

    grouped: list[dict[str, object]] = []
    for cluster in clusters:
        times = np.asarray([value for value, _m in cluster], dtype=np.float64)
        supporting = sorted({method_id for _v, method_id in cluster})
        grouped.append(
            {
                "seconds": float(np.median(times)),
                "support": len(supporting),
                "methods": supporting,
                "spread_seconds": float(times.max() - times.min()),
                "proposal_count": len(cluster),
            }
        )
    return grouped


def _local_evidence(
    segmentation: RecordingSegmentation, seconds: float, half_width: float
) -> dict[str, float]:
    """Measured context around one candidate, for a reviewer to read."""

    grid = segmentation.grid_seconds
    window = (grid >= seconds - half_width) & (grid <= seconds + half_width)
    if not window.any():
        return {}

    energy = segmentation.energy[window]
    finite_energy = energy[np.isfinite(energy)]
    all_energy = segmentation.energy[np.isfinite(segmentation.energy)]

    before = (grid >= seconds - half_width) & (grid < seconds)
    after = (grid > seconds) & (grid <= seconds + half_width)
    angles = segmentation.angles
    shift = float("nan")
    if angles.size and before.any() and after.any():
        left = np.nanmean(angles[before], axis=0)
        right = np.nanmean(angles[after], axis=0)
        if np.isfinite(left).any() and np.isfinite(right).any():
            shift = float(np.nanmax(np.abs(right - left)))

    return {
        "local_mean_motion_energy": (
            float(finite_energy.mean()) if finite_energy.size else float("nan")
        ),
        "local_minimum_motion_energy": (
            float(finite_energy.min()) if finite_energy.size else float("nan")
        ),
        "recording_median_motion_energy": (
            float(np.median(all_energy)) if all_energy.size else float("nan")
        ),
        "max_mean_angle_shift_degrees": shift,
    }


def review_candidates(
    segmentation: RecordingSegmentation,
    *,
    grouping_seconds: float = REVIEW_GROUPING_SECONDS,
    minimum_support: int = CONSENSUS_MINIMUM_SUPPORT,
    limit: int = REVIEW_CANDIDATE_LIMIT,
    context_seconds: float = REVIEW_CONTEXT_SECONDS,
) -> list[dict[str, object]]:
    """The reduced, deduplicated set a human is actually asked to look at.

    Ranked by how many independent methods support the boundary, then by how
    tightly they agree.  Ranking never uses the local evidence, so a boundary is
    not promoted for looking dramatic.
    """

    grouped = [
        item
        for item in consensus_boundaries(segmentation, tolerance=grouping_seconds)
        if int(item["support"]) >= minimum_support
    ]
    grouped.sort(key=lambda item: (-int(item["support"]), float(item["spread_seconds"])))

    frames = segmentation.grid_frames
    stamps = segmentation.grid_timestamps_ns
    grid = segmentation.grid_seconds

    candidates: list[dict[str, object]] = []
    for rank, item in enumerate(grouped[:limit], start=1):
        seconds = float(item["seconds"])
        index = int(np.abs(grid - seconds).argmin())
        candidates.append(
            {
                "rank": rank,
                "recording_id": segmentation.recording_id,
                "seconds": seconds,
                "source_frame": int(frames[index]),
                "bag_timestamp_ns": int(stamps[index]),
                "support": int(item["support"]),
                "methods": list(item["methods"]),
                "spread_seconds": float(item["spread_seconds"]),
                "context_start_seconds": max(seconds - context_seconds, 0.0),
                "context_end_seconds": min(
                    seconds + context_seconds, segmentation.duration_seconds
                ),
                "review_status": PENDING_REVIEW,
                "reviewer_note": "",
                **_local_evidence(segmentation, seconds, context_seconds),
            }
        )
    return candidates


# ---------------------------------------------------------------------------
# Published tables
# ---------------------------------------------------------------------------


def _cell(value: object) -> str:
    if value is None:
        return ""
    number = float(value)
    return f"{number:.9f}" if np.isfinite(number) else ""


def build_tables(
    segmentations: Sequence[RecordingSegmentation],
    sensitivity: Sequence[tuple[object, ...]] = (),
) -> tuple[TableSpec, ...]:
    """Build the seven canonical Experiment 5B tables."""

    configuration_rows: list[tuple[object, ...]] = [
        ("analysis_hz", f"{ANALYSIS_HZ}"),
        ("minimum_segment_seconds", f"{MINIMUM_SEGMENT_SECONDS}"),
        ("angle_scale_degrees", f"{ANGLE_SCALE_DEGREES}"),
        ("pelt_penalty_kappa", f"{PELT_PENALTY_KAPPA}"),
        ("kernel_penalty_weight", f"{KERNEL_PENALTY_WEIGHT}"),
        ("fixed_window_seconds", f"{FIXED_WINDOW_SECONDS}"),
        ("energy_smoothing_seconds", f"{ENERGY_SMOOTHING_SECONDS}"),
        ("energy_minimum_factor", f"{ENERGY_MINIMUM_FACTOR}"),
        ("energy_change_quantile", f"{ENERGY_CHANGE_QUANTILE}"),
        ("energy_refractory_seconds", f"{ENERGY_REFRACTORY_SECONDS}"),
        ("agreement_tolerances_seconds", "|".join(str(t) for t in AGREEMENT_TOLERANCES)),
        ("review_grouping_seconds", f"{REVIEW_GROUPING_SECONDS}"),
        ("consensus_methods", "|".join(CONSENSUS_METHODS)),
        ("consensus_minimum_support", str(CONSENSUS_MINIMUM_SUPPORT)),
        ("review_candidate_limit", str(REVIEW_CANDIDATE_LIMIT)),
        ("review_status_vocabulary", "|".join(REVIEW_STATUS_VOCABULARY)),
        ("semantic_boundary_validation", "pending_human_review"),
    ]
    for method_id, signal in sorted(METHOD_SIGNALS.items()):
        configuration_rows.append((f"signal:{method_id}", signal))

    boundary_rows: list[tuple[object, ...]] = []
    segment_rows: list[tuple[object, ...]] = []
    summary_rows: list[tuple[object, ...]] = []
    agreement_rows: list[tuple[object, ...]] = []
    consensus_rows: list[tuple[object, ...]] = []
    review_rows: list[tuple[object, ...]] = []

    for segmentation in segmentations:
        duration = segmentation.duration_seconds
        for item in segmentation.boundary_sets:
            for ordinal, second in enumerate(item.seconds):
                boundary_rows.append(
                    (
                        segmentation.recording_id,
                        item.method_id,
                        ordinal,
                        item.source_frames[ordinal],
                        item.timestamps_ns[ordinal],
                        f"{second:.6f}",
                        f"{second / duration:.6f}" if duration > 0 else "",
                        item.status,
                        "candidate_boundary_not_semantic",
                    )
                )

            spans = item.segments(duration)
            for ordinal, (start, stop) in enumerate(spans):
                segment_rows.append(
                    (
                        segmentation.recording_id,
                        item.method_id,
                        ordinal,
                        f"{start:.6f}",
                        f"{stop:.6f}",
                        f"{stop - start:.6f}",
                        "no_correspondence_claim",
                    )
                )

            durations = np.asarray([b - a for a, b in spans], dtype=np.float64)
            tiny = int((durations < MINIMUM_SEGMENT_SECONDS).sum())
            summary_rows.append(
                (
                    segmentation.recording_id,
                    item.method_id,
                    item.status,
                    len(item.seconds),
                    len(spans),
                    _cell(durations.min()) if durations.size else "",
                    _cell(np.median(durations)) if durations.size else "",
                    _cell(durations.max()) if durations.size else "",
                    tiny,
                    f"{duration:.6f}",
                    item.reason,
                )
            )

        method_ids = [item.method_id for item in segmentation.boundary_sets]
        for tolerance in AGREEMENT_TOLERANCES:
            matrix = agreement_matrix(segmentation, tolerance, methods=method_ids)
            for (first, second), (matched, total, fraction) in sorted(matrix.items()):
                if first == second:
                    continue
                agreement_rows.append(
                    (
                        segmentation.recording_id,
                        f"{tolerance:.2f}",
                        first,
                        second,
                        matched,
                        total,
                        _cell(fraction),
                        "inter_method_agreement_not_accuracy",
                    )
                )

        for item in consensus_boundaries(segmentation):
            consensus_rows.append(
                (
                    segmentation.recording_id,
                    f"{float(item['seconds']):.6f}",
                    int(item["support"]),
                    "|".join(item["methods"]),
                    f"{float(item['spread_seconds']):.6f}",
                    int(item["proposal_count"]),
                    "strong" if int(item["support"]) >= STRONG_CONSENSUS_SUPPORT else "partial",
                )
            )

        for candidate in review_candidates(segmentation):
            review_rows.append(
                (
                    candidate["recording_id"],
                    candidate["rank"],
                    f"{float(candidate['seconds']):.6f}",
                    candidate["source_frame"],
                    candidate["bag_timestamp_ns"],
                    candidate["support"],
                    "|".join(candidate["methods"]),
                    f"{float(candidate['spread_seconds']):.6f}",
                    f"{float(candidate['context_start_seconds']):.6f}",
                    f"{float(candidate['context_end_seconds']):.6f}",
                    _cell(candidate.get("local_mean_motion_energy")),
                    _cell(candidate.get("local_minimum_motion_energy")),
                    _cell(candidate.get("recording_median_motion_energy")),
                    _cell(candidate.get("max_mean_angle_shift_degrees")),
                    candidate["review_status"],
                    candidate["reviewer_note"],
                )
            )

    return (
        TableSpec(
            "configuration", "configuration.csv", ("setting_id", "value"), configuration_rows
        ),
        TableSpec(
            "boundary_proposals",
            "boundary_proposals.csv",
            (
                "recording_id",
                "method_id",
                "boundary_ordinal",
                "source_frame",
                "bag_timestamp_ns",
                "elapsed_seconds",
                "normalized_progress",
                "status",
                "claim",
            ),
            boundary_rows,
        ),
        TableSpec(
            "segment_proposals",
            "segment_proposals.csv",
            (
                "recording_id",
                "method_id",
                "segment_ordinal",
                "start_seconds",
                "end_seconds",
                "duration_seconds",
                "correspondence_claim",
            ),
            segment_rows,
        ),
        TableSpec(
            "method_summary",
            "method_summary.csv",
            (
                "recording_id",
                "method_id",
                "status",
                "boundary_count",
                "segment_count",
                "minimum_duration_seconds",
                "median_duration_seconds",
                "maximum_duration_seconds",
                "segments_below_minimum",
                "recording_duration_seconds",
                "reason_code",
            ),
            summary_rows,
        ),
        TableSpec(
            "inter_method_agreement",
            "inter_method_agreement.csv",
            (
                "recording_id",
                "tolerance_seconds",
                "method_a",
                "method_b",
                "matched_boundaries_of_a",
                "total_boundaries_of_a",
                "matched_fraction",
                "interpretation",
            ),
            agreement_rows,
        ),
        TableSpec(
            "consensus_boundaries",
            "consensus_boundaries.csv",
            (
                "recording_id",
                "elapsed_seconds",
                "supporting_method_count",
                "supporting_methods",
                "spread_seconds",
                "proposal_count",
                "consensus_strength",
            ),
            consensus_rows,
        ),
        TableSpec(
            "review_candidates",
            "review_candidates.csv",
            (
                "recording_id",
                "rank",
                "elapsed_seconds",
                "source_frame",
                "bag_timestamp_ns",
                "supporting_method_count",
                "supporting_methods",
                "spread_seconds",
                "context_start_seconds",
                "context_end_seconds",
                "local_mean_motion_energy",
                "local_minimum_motion_energy",
                "recording_median_motion_energy",
                "max_mean_angle_shift_degrees",
                "review_status",
                "reviewer_note",
            ),
            review_rows,
        ),
        TableSpec(
            "parameter_sensitivity",
            "parameter_sensitivity.csv",
            (
                "recording_id",
                "method_id",
                "parameter_id",
                "parameter_value",
                "boundary_count",
                "median_boundary_shift_seconds",
                "matched_fraction_against_primary",
                "role",
            ),
            list(sensitivity),
        ),
    )
