"""Experiment 5 -- reference scope and non-learned boundary proposals.

The question is not "does this recording repeat itself" -- Experiment 3 already
answered that, and accepted no repetition.  The question here is narrower and
practical: **what temporal units should a cross-recording comparison use?**

Five scope policies are proposed and measured side by side:

===========  ==================================================================
``A``        Whole sequence.  One interval per recording.  Mandatory, and the
             baseline every later alignment experiment must still support.
``B``        Fixed-duration windows.  A deliberately naive segmentation that
             uses no motion evidence at all, so that a motion-derived method
             has something honest to beat.
``C``        Deterministic motion-derived boundaries from Experiment 2's motion
             energy: quiet minima, and separately, strong energy change.
``D``        Experiment 3's self-similarity candidates, reused as boundary
             proposals.
``E``        A sparse human-reviewed key-event contract.  Empty until a human
             fills it in; never synthesised.
===========  ==================================================================

Two rules are enforced rather than merely documented.

First, **every parameter in this module is frozen as a module constant** and
recorded in the published tables.  None of them was chosen by looking at which
setting produced a nicer downstream alignment.

Second, and more important, **an interval carries no correspondence claim**.
Interval 3 of one recording has nothing to do with interval 3 of the other
merely because both are third.  Independent boundaries are not correspondence.
Deciding which parts of two performances correspond is Experiment 6 and
Experiment 7's job, and every row this module emits says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..analysis.generation import TableSpec
from .evidence import PublishedGeneration, read_table

__all__ = [
    "BOUNDARY_METHODS",
    "BoundarySet",
    "ENERGY_CHANGE_QUANTILE",
    "ENERGY_MINIMUM_FACTOR",
    "ENERGY_REFRACTORY_SECONDS",
    "ENERGY_SMOOTHING_SECONDS",
    "FIXED_WINDOW_SECONDS",
    "RecordingSignals",
    "ReviewedEvents",
    "build_tables",
    "detect_energy_change",
    "detect_energy_minima",
    "fixed_windows",
    "propose_boundaries",
    "read_experiment_three_candidates",
    "read_experiment_two_signals",
    "read_reviewed_events",
    "whole_sequence",
]

# ---------------------------------------------------------------------------
# Frozen parameters.  Chosen before any boundary set was inspected.
# ---------------------------------------------------------------------------

#: Fixed-window duration for method B.  A ~145 s performance splits into ten
#: windows: coarse enough to read on a timeline, fine enough to be a real
#: segmentation rather than a relabelled whole sequence.
FIXED_WINDOW_SECONDS = 15.0

#: A trailing window shorter than this fraction of the nominal width is merged
#: into its predecessor, so no method emits a degenerate one-frame interval.
FIXED_WINDOW_MERGE_FRACTION = 0.5

#: Centred moving average applied to motion energy before any peak or trough
#: search.  One second is long enough to suppress per-frame landmark jitter and
#: short enough to preserve a genuine postural pause.
ENERGY_SMOOTHING_SECONDS = 1.0

#: A local minimum counts as a quiet boundary only if it sits below this
#: fraction of the recording's own median supported motion energy.  The
#: threshold is relative to each recording, so a globally slower performance is
#: not segmented differently for being slower.
ENERGY_MINIMUM_FACTOR = 0.6

#: Minimum separation between accepted boundaries of the same method.  Below
#: this, one physical transition is reported several times.
ENERGY_REFRACTORY_SECONDS = 4.0

#: Absolute smoothed-energy rate of change above this within-recording quantile
#: is treated as a strong-change boundary candidate.
ENERGY_CHANGE_QUANTILE = 0.90

#: Frozen sensitivity sweeps.  Reported as diagnostics; they never redefine the
#: primary parameters above.
FIXED_WINDOW_SWEEP = (10.0, 15.0, 20.0)
ENERGY_MINIMUM_FACTOR_SWEEP = (0.5, 0.6, 0.7)
ENERGY_REFRACTORY_SWEEP = (3.0, 4.0, 5.0)

#: The human-reviewed key-event contract.  Read if present; never invented.
REVIEWED_EVENTS_RELATIVE = Path("config/reviewed_key_events.csv")
REVIEWED_EVENT_COLUMNS = (
    "recording_id",
    "event_id",
    "bag_timestamp_ns",
    "event_kind",
    "reviewer_id",
    "review_date",
    "note",
)

BOUNDARY_METHODS: tuple[tuple[str, str, str], ...] = (
    ("A_whole_sequence", "whole_sequence", "no segmentation; mandatory baseline"),
    ("B_fixed_duration", "fixed_duration_windows", "uniform windows over real elapsed time"),
    ("C1_energy_minima", "motion_energy_minima", "quiet troughs in smoothed motion energy"),
    ("C2_energy_change", "motion_energy_change", "strong change in smoothed motion energy"),
    ("D_self_similarity", "experiment_three_candidates", "Experiment 3 candidate endpoints"),
    ("E_reviewed_events", "human_reviewed_key_events", "sparse human contract; not synthesised"),
)

_NO_CORRESPONDENCE = "no_correspondence_claim"


@dataclass(frozen=True)
class RecordingSignals:
    """Experiment 2 evidence for one recording, on its native frame grid."""

    recording_id: str
    source_frames: np.ndarray
    timestamps_ns: np.ndarray
    motion_energy: np.ndarray

    @property
    def seconds(self) -> np.ndarray:
        if self.timestamps_ns.size == 0:
            return np.zeros(0, dtype=np.float64)
        return (self.timestamps_ns - self.timestamps_ns[0]).astype(np.float64) / 1e9

    @property
    def duration_seconds(self) -> float:
        seconds = self.seconds
        return float(seconds[-1]) if seconds.size else 0.0

    @property
    def median_energy(self) -> float:
        finite = self.motion_energy[np.isfinite(self.motion_energy)]
        return float(np.median(finite)) if finite.size else float("nan")


@dataclass(frozen=True)
class BoundarySet:
    """One method's boundary proposal for one recording."""

    recording_id: str
    method_id: str
    #: Indices into the recording's own frame arrays.  Always includes the
    #: first and last frame, so the intervals tile the recording exactly.
    indices: np.ndarray
    evidence: tuple[float, ...]
    status: str
    reason: str


@dataclass(frozen=True)
class ReviewedEvents:
    """The human key-event contract, present or pending."""

    status: str
    rows: tuple[Mapping[str, str], ...]
    path: Path


# ---------------------------------------------------------------------------
# Reading published upstream evidence
# ---------------------------------------------------------------------------


def read_experiment_two_signals(generation: PublishedGeneration) -> dict[str, RecordingSignals]:
    """Read per-recording motion energy from a published Experiment 2."""

    collected: dict[str, dict[int, tuple[int, float]]] = {}
    for row in generation.table("motion_energy.csv"):
        value = float(row["value"]) if row["status"] == "available" else float("nan")
        collected.setdefault(row["recording_id"], {})[int(row["source_frame"])] = (
            int(row["bag_timestamp_ns"]),
            value,
        )

    signals: dict[str, RecordingSignals] = {}
    for recording, entries in collected.items():
        frames = sorted(entries)
        signals[recording] = RecordingSignals(
            recording_id=recording,
            source_frames=np.asarray(frames, dtype=np.int64),
            timestamps_ns=np.asarray([entries[f][0] for f in frames], dtype=np.int64),
            motion_energy=np.asarray([entries[f][1] for f in frames], dtype=np.float64),
        )
    return signals


def read_experiment_three_candidates(
    generation: PublishedGeneration,
) -> dict[str, tuple[dict[str, str], ...]]:
    """Read Experiment 3's motif candidates, grouped per recording."""

    grouped: dict[str, list[dict[str, str]]] = {}
    for row in generation.table("motif_candidates.csv"):
        grouped.setdefault(row["recording_id"], []).append(row)
    return {key: tuple(value) for key, value in grouped.items()}


def read_reviewed_events(project_root: Path) -> ReviewedEvents:
    """Read the human key-event contract if a human has written one.

    An absent file is a legitimate, reportable state.  It is never filled in
    with plausible-looking events: an invented boundary would enter the record
    as evidence and could not later be told apart from a reviewed one.
    """

    path = Path(project_root) / REVIEWED_EVENTS_RELATIVE
    if not path.is_file():
        return ReviewedEvents(status="pending_human_review", rows=(), path=path)
    rows = read_table(path)
    if not rows:
        return ReviewedEvents(status="present_but_empty", rows=(), path=path)
    missing = [name for name in REVIEWED_EVENT_COLUMNS if name not in rows[0]]
    if missing:
        raise ValueError(f"reviewed key-event contract is missing columns: {missing}")
    return ReviewedEvents(status="present", rows=tuple(rows), path=path)


# ---------------------------------------------------------------------------
# Boundary methods
# ---------------------------------------------------------------------------


def _smooth(values: np.ndarray, seconds: np.ndarray, width_seconds: float) -> np.ndarray:
    """Centred moving average over a real-time window.

    The recordings are near-uniformly sampled but not exactly uniform, and each
    contains one true dropout.  Averaging over a *time* window rather than a
    fixed frame count keeps the smoothing width honest across that gap.
    """

    count = values.size
    out = np.full(count, np.nan, dtype=np.float64)
    if count == 0:
        return out
    half = width_seconds / 2.0
    finite = np.isfinite(values)
    filled = np.where(finite, values, 0.0)
    cumulative = np.concatenate([[0.0], np.cumsum(filled)])
    counts = np.concatenate([[0], np.cumsum(finite.astype(np.int64))])
    left = np.searchsorted(seconds, seconds - half, side="left")
    right = np.searchsorted(seconds, seconds + half, side="right")
    total = cumulative[right] - cumulative[left]
    support = counts[right] - counts[left]
    np.divide(total, support, out=out, where=support > 0)
    out[support == 0] = np.nan
    return out


def _apply_refractory(
    indices: Sequence[int],
    scores: Sequence[float],
    seconds: np.ndarray,
    refractory_seconds: float,
) -> list[int]:
    """Keep the strongest candidate within each refractory neighbourhood.

    Candidates are taken in ascending score order, so ``scores`` must already
    be oriented such that smaller is stronger.
    """

    order = sorted(range(len(indices)), key=lambda position: scores[position])
    kept: list[int] = []
    for position in order:
        index = indices[position]
        if all(abs(seconds[index] - seconds[other]) >= refractory_seconds for other in kept):
            kept.append(index)
    return sorted(kept)


def whole_sequence(signals: RecordingSignals) -> BoundarySet:
    """Method A: the recording is one interval."""

    count = signals.source_frames.size
    indices = np.asarray([0, max(count - 1, 0)], dtype=np.int64) if count else np.zeros(0, np.int64)
    return BoundarySet(
        recording_id=signals.recording_id,
        method_id="A_whole_sequence",
        indices=np.unique(indices),
        evidence=(),
        status="available" if count else "unavailable",
        reason="" if count else "no_frames",
    )


def fixed_windows(
    signals: RecordingSignals,
    *,
    window_seconds: float = FIXED_WINDOW_SECONDS,
    merge_fraction: float = FIXED_WINDOW_MERGE_FRACTION,
) -> BoundarySet:
    """Method B: uniform windows over real elapsed time."""

    seconds = signals.seconds
    count = seconds.size
    if count == 0 or window_seconds <= 0.0:
        return BoundarySet(
            signals.recording_id, "B_fixed_duration", np.zeros(0, np.int64), (), "unavailable", "no_frames"
        )

    edges = np.arange(window_seconds, seconds[-1], window_seconds)
    indices = [0]
    for edge in edges:
        indices.append(int(np.searchsorted(seconds, edge, side="left")))
    indices.append(count - 1)
    unique = sorted(set(int(value) for value in indices))

    # A trailing sliver is merged back rather than published as its own scope.
    if len(unique) >= 3:
        tail = seconds[unique[-1]] - seconds[unique[-2]]
        if tail < window_seconds * merge_fraction:
            unique.pop(-2)

    return BoundarySet(
        recording_id=signals.recording_id,
        method_id="B_fixed_duration",
        indices=np.asarray(unique, dtype=np.int64),
        evidence=tuple(float(seconds[index]) for index in unique),
        status="available",
        reason="",
    )


def detect_energy_minima(
    signals: RecordingSignals,
    *,
    smoothing_seconds: float = ENERGY_SMOOTHING_SECONDS,
    minimum_factor: float = ENERGY_MINIMUM_FACTOR,
    refractory_seconds: float = ENERGY_REFRACTORY_SECONDS,
) -> BoundarySet:
    """Method C1: quiet troughs in smoothed motion energy.

    Tai Chi transitions commonly pass through a low-velocity postural moment,
    so a trough is a defensible place to cut.  It is still only a proposal: a
    quiet moment is not evidence that a named movement ended there.
    """

    seconds = signals.seconds
    smoothed = _smooth(signals.motion_energy, seconds, smoothing_seconds)
    median = signals.median_energy
    if not np.isfinite(median) or seconds.size < 3:
        return BoundarySet(
            signals.recording_id, "C1_energy_minima", np.zeros(0, np.int64), (), "unavailable",
            "insufficient_supported_energy",
        )

    threshold = median * minimum_factor
    candidates: list[int] = []
    scores: list[float] = []
    for index in range(1, smoothed.size - 1):
        value = smoothed[index]
        if not np.isfinite(value) or value > threshold:
            continue
        left, right = smoothed[index - 1], smoothed[index + 1]
        if not (np.isfinite(left) and np.isfinite(right)):
            continue
        # A plateau's first sample wins; ties are broken by the strict test on
        # the right so one flat trough yields one candidate, not many.
        if value <= left and value < right:
            candidates.append(index)
            scores.append(float(value))

    kept = _apply_refractory(candidates, scores, seconds, refractory_seconds)
    indices = sorted({0, *kept, seconds.size - 1})
    return BoundarySet(
        recording_id=signals.recording_id,
        method_id="C1_energy_minima",
        indices=np.asarray(indices, dtype=np.int64),
        evidence=tuple(float(smoothed[index]) for index in indices),
        status="available",
        reason="",
    )


def detect_energy_change(
    signals: RecordingSignals,
    *,
    smoothing_seconds: float = ENERGY_SMOOTHING_SECONDS,
    quantile: float = ENERGY_CHANGE_QUANTILE,
    refractory_seconds: float = ENERGY_REFRACTORY_SECONDS,
) -> BoundarySet:
    """Method C2: local peaks in the absolute rate of change of motion energy."""

    seconds = signals.seconds
    smoothed = _smooth(signals.motion_energy, seconds, smoothing_seconds)
    if seconds.size < 5:
        return BoundarySet(
            signals.recording_id, "C2_energy_change", np.zeros(0, np.int64), (), "unavailable",
            "insufficient_supported_energy",
        )

    rate = np.full(smoothed.size, np.nan, dtype=np.float64)
    span = seconds[2:] - seconds[:-2]
    delta = smoothed[2:] - smoothed[:-2]
    with np.errstate(invalid="ignore", divide="ignore"):
        rate[1:-1] = np.where(span > 0.0, np.abs(delta / span), np.nan)

    finite = rate[np.isfinite(rate)]
    if finite.size == 0:
        return BoundarySet(
            signals.recording_id, "C2_energy_change", np.zeros(0, np.int64), (), "unavailable",
            "no_supported_rate",
        )
    threshold = float(np.quantile(finite, quantile))

    candidates: list[int] = []
    scores: list[float] = []
    for index in range(1, rate.size - 1):
        value = rate[index]
        if not np.isfinite(value) or value < threshold:
            continue
        left, right = rate[index - 1], rate[index + 1]
        if not (np.isfinite(left) and np.isfinite(right)):
            continue
        if value >= left and value > right:
            candidates.append(index)
            # Negated so that the shared refractory helper, which keeps the
            # smallest score, keeps the strongest change.
            scores.append(-float(value))

    kept = _apply_refractory(candidates, scores, seconds, refractory_seconds)
    indices = sorted({0, *kept, seconds.size - 1})
    return BoundarySet(
        recording_id=signals.recording_id,
        method_id="C2_energy_change",
        indices=np.asarray(indices, dtype=np.int64),
        evidence=tuple(float(rate[index]) if np.isfinite(rate[index]) else 0.0 for index in indices),
        status="available",
        reason="",
    )


def self_similarity_boundaries(
    signals: RecordingSignals,
    candidates: Sequence[Mapping[str, str]],
) -> BoundarySet:
    """Method D: Experiment 3's candidate interval endpoints, reused as cuts.

    Experiment 3 accepted no repetition, so these endpoints are proposals about
    where *something changes*, not phase labels and not motif instances.  They
    are carried forward at exactly that strength.
    """

    frames = signals.source_frames
    if frames.size == 0:
        return BoundarySet(
            signals.recording_id, "D_self_similarity", np.zeros(0, np.int64), (), "unavailable",
            "no_frames",
        )
    if not candidates:
        return BoundarySet(
            signals.recording_id,
            "D_self_similarity",
            np.asarray([0, frames.size - 1], dtype=np.int64),
            (),
            "available",
            "no_candidates_published",
        )

    wanted: set[int] = {0, frames.size - 1}
    for row in candidates:
        for column in (
            "first_start_frame",
            "first_end_frame",
            "second_start_frame",
            "second_end_frame",
        ):
            frame = int(row[column])
            position = int(np.searchsorted(frames, frame, side="left"))
            wanted.add(min(max(position, 0), frames.size - 1))

    indices = sorted(wanted)
    return BoundarySet(
        recording_id=signals.recording_id,
        method_id="D_self_similarity",
        indices=np.asarray(indices, dtype=np.int64),
        evidence=(),
        status="available",
        reason="candidate_endpoints_not_accepted_phases",
    )


def reviewed_boundaries(signals: RecordingSignals, reviewed: ReviewedEvents) -> BoundarySet:
    """Method E: boundaries from the human contract, or an empty pending set."""

    frames = signals.source_frames
    if reviewed.status != "present":
        return BoundarySet(
            recording_id=signals.recording_id,
            method_id="E_reviewed_events",
            indices=np.zeros(0, dtype=np.int64),
            evidence=(),
            status="pending_human_review",
            reason="no_reviewed_key_events_exist",
        )

    stamps = signals.timestamps_ns
    wanted: set[int] = {0, frames.size - 1}
    for row in reviewed.rows:
        if row["recording_id"] != signals.recording_id:
            continue
        position = int(np.searchsorted(stamps, int(row["bag_timestamp_ns"]), side="left"))
        wanted.add(min(max(position, 0), frames.size - 1))
    return BoundarySet(
        recording_id=signals.recording_id,
        method_id="E_reviewed_events",
        indices=np.asarray(sorted(wanted), dtype=np.int64),
        evidence=(),
        status="available",
        reason="human_reviewed",
    )


def propose_boundaries(
    signals: RecordingSignals,
    candidates: Sequence[Mapping[str, str]],
    reviewed: ReviewedEvents,
) -> tuple[BoundarySet, ...]:
    """Run every boundary method over one recording."""

    return (
        whole_sequence(signals),
        fixed_windows(signals),
        detect_energy_minima(signals),
        detect_energy_change(signals),
        self_similarity_boundaries(signals, candidates),
        reviewed_boundaries(signals, reviewed),
    )


# ---------------------------------------------------------------------------
# Interval derivation and published tables
# ---------------------------------------------------------------------------


def intervals_of(signals: RecordingSignals, boundaries: BoundarySet) -> list[tuple[int, int]]:
    """Consecutive index pairs tiling the recording, or nothing if pending."""

    indices = [int(value) for value in boundaries.indices.tolist()]
    if len(indices) < 2:
        return []
    return [(indices[i], indices[i + 1]) for i in range(len(indices) - 1)]


def _interval_energy(signals: RecordingSignals, start: int, stop: int) -> tuple[float, int]:
    window = signals.motion_energy[start : stop + 1]
    finite = window[np.isfinite(window)]
    return (float(finite.mean()) if finite.size else float("nan")), int(finite.size)


def _sensitivity_rows(signals: RecordingSignals) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for width in FIXED_WINDOW_SWEEP:
        result = fixed_windows(signals, window_seconds=width)
        rows.append(
            (
                signals.recording_id,
                "B_fixed_duration",
                "window_seconds",
                f"{width:.3f}",
                max(len(result.indices) - 2, 0),
                len(intervals_of(signals, result)),
                "primary" if width == FIXED_WINDOW_SECONDS else "sweep",
            )
        )
    for factor in ENERGY_MINIMUM_FACTOR_SWEEP:
        result = detect_energy_minima(signals, minimum_factor=factor)
        rows.append(
            (
                signals.recording_id,
                "C1_energy_minima",
                "minimum_factor",
                f"{factor:.3f}",
                max(len(result.indices) - 2, 0),
                len(intervals_of(signals, result)),
                "primary" if factor == ENERGY_MINIMUM_FACTOR else "sweep",
            )
        )
    for refractory in ENERGY_REFRACTORY_SWEEP:
        result = detect_energy_minima(signals, refractory_seconds=refractory)
        rows.append(
            (
                signals.recording_id,
                "C1_energy_minima",
                "refractory_seconds",
                f"{refractory:.3f}",
                max(len(result.indices) - 2, 0),
                len(intervals_of(signals, result)),
                "primary" if refractory == ENERGY_REFRACTORY_SECONDS else "sweep",
            )
        )
        change = detect_energy_change(signals, refractory_seconds=refractory)
        rows.append(
            (
                signals.recording_id,
                "C2_energy_change",
                "refractory_seconds",
                f"{refractory:.3f}",
                max(len(change.indices) - 2, 0),
                len(intervals_of(signals, change)),
                "primary" if refractory == ENERGY_REFRACTORY_SECONDS else "sweep",
            )
        )
    return rows


def build_tables(
    signals: Sequence[RecordingSignals],
    proposals: Mapping[str, Sequence[BoundarySet]],
    reviewed: ReviewedEvents,
) -> tuple[TableSpec, ...]:
    """Build the six canonical Experiment 5 tables."""

    method_rows: list[tuple[object, ...]] = []
    for method_id, family, description in BOUNDARY_METHODS:
        method_rows.append(
            (
                method_id,
                family,
                description,
                "deterministic",
                _method_parameters(method_id),
                _NO_CORRESPONDENCE,
            )
        )

    boundary_rows: list[tuple[object, ...]] = []
    interval_rows: list[tuple[object, ...]] = []
    summary_rows: list[tuple[object, ...]] = []
    sensitivity_rows: list[tuple[object, ...]] = []
    review_rows: list[tuple[object, ...]] = []

    lookup = {item.recording_id: item for item in signals}
    for recording_id in sorted(lookup):
        item = lookup[recording_id]
        seconds = item.seconds
        sensitivity_rows.extend(_sensitivity_rows(item))
        for boundaries in proposals[recording_id]:
            for position, index in enumerate(boundaries.indices.tolist()):
                index = int(index)
                evidence = (
                    boundaries.evidence[position]
                    if position < len(boundaries.evidence)
                    else float("nan")
                )
                boundary_rows.append(
                    (
                        recording_id,
                        boundaries.method_id,
                        position,
                        int(item.source_frames[index]),
                        int(item.timestamps_ns[index]),
                        f"{float(seconds[index]):.6f}",
                        f"{evidence:.9f}" if np.isfinite(evidence) else "",
                        boundaries.status,
                        boundaries.reason,
                    )
                )

            spans = intervals_of(item, boundaries)
            durations: list[float] = []
            for ordinal, (start, stop) in enumerate(spans):
                energy, support = _interval_energy(item, start, stop)
                duration = float(seconds[stop] - seconds[start])
                durations.append(duration)
                interval_rows.append(
                    (
                        recording_id,
                        boundaries.method_id,
                        ordinal,
                        int(item.source_frames[start]),
                        int(item.source_frames[stop]),
                        int(item.timestamps_ns[start]),
                        int(item.timestamps_ns[stop]),
                        f"{duration:.6f}",
                        stop - start + 1,
                        f"{energy:.9f}" if np.isfinite(energy) else "",
                        support,
                        _NO_CORRESPONDENCE,
                    )
                )

            array = np.asarray(durations, dtype=np.float64)
            summary_rows.append(
                (
                    recording_id,
                    boundaries.method_id,
                    boundaries.status,
                    max(len(boundaries.indices) - 2, 0),
                    len(spans),
                    f"{float(array.min()):.6f}" if array.size else "",
                    f"{float(np.median(array)):.6f}" if array.size else "",
                    f"{float(array.max()):.6f}" if array.size else "",
                    f"{float(array.sum()):.6f}" if array.size else "",
                    f"{item.duration_seconds:.6f}",
                    _NO_CORRESPONDENCE,
                )
            )

    review_rows.append(
        (
            "E_reviewed_events",
            reviewed.status,
            len(reviewed.rows),
            REVIEWED_EVENTS_RELATIVE.as_posix(),
            "|".join(REVIEWED_EVENT_COLUMNS),
            "events_are_never_synthesised",
        )
    )

    return (
        TableSpec(
            "boundary_methods",
            "boundary_methods.csv",
            (
                "method_id",
                "method_family",
                "description",
                "determinism",
                "parameters",
                "correspondence_claim",
            ),
            method_rows,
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
                "evidence_value",
                "status",
                "reason_code",
            ),
            boundary_rows,
        ),
        TableSpec(
            "interval_proposals",
            "interval_proposals.csv",
            (
                "recording_id",
                "method_id",
                "interval_ordinal",
                "start_source_frame",
                "end_source_frame",
                "start_bag_timestamp_ns",
                "end_bag_timestamp_ns",
                "duration_seconds",
                "frame_count",
                "mean_motion_energy",
                "energy_supported_frames",
                "correspondence_claim",
            ),
            interval_rows,
        ),
        TableSpec(
            "interval_summary",
            "interval_summary.csv",
            (
                "recording_id",
                "method_id",
                "status",
                "interior_boundary_count",
                "interval_count",
                "minimum_duration_seconds",
                "median_duration_seconds",
                "maximum_duration_seconds",
                "covered_seconds",
                "recording_duration_seconds",
                "correspondence_claim",
            ),
            summary_rows,
        ),
        TableSpec(
            "parameter_sensitivity",
            "parameter_sensitivity.csv",
            (
                "recording_id",
                "method_id",
                "parameter_id",
                "parameter_value",
                "interior_boundary_count",
                "interval_count",
                "role",
            ),
            sensitivity_rows,
        ),
        TableSpec(
            "review_status",
            "review_status.csv",
            (
                "method_id",
                "status",
                "event_count",
                "contract_path",
                "contract_columns",
                "policy",
            ),
            review_rows,
        ),
    )


def _method_parameters(method_id: str) -> str:
    if method_id == "B_fixed_duration":
        return (
            f"window_seconds={FIXED_WINDOW_SECONDS};"
            f"merge_fraction={FIXED_WINDOW_MERGE_FRACTION}"
        )
    if method_id == "C1_energy_minima":
        return (
            f"smoothing_seconds={ENERGY_SMOOTHING_SECONDS};"
            f"minimum_factor={ENERGY_MINIMUM_FACTOR};"
            f"refractory_seconds={ENERGY_REFRACTORY_SECONDS}"
        )
    if method_id == "C2_energy_change":
        return (
            f"smoothing_seconds={ENERGY_SMOOTHING_SECONDS};"
            f"quantile={ENERGY_CHANGE_QUANTILE};"
            f"refractory_seconds={ENERGY_REFRACTORY_SECONDS}"
        )
    if method_id == "D_self_similarity":
        return "source=experiment_three_motif_candidates"
    if method_id == "E_reviewed_events":
        return f"contract={REVIEWED_EVENTS_RELATIVE.as_posix()}"
    return "none"


def summarise(
    signals: Sequence[RecordingSignals],
    proposals: Mapping[str, Sequence[BoundarySet]],
) -> Mapping[str, object]:
    """Small numeric digest recorded in the semantic payload."""

    digest: dict[str, object] = {}
    for item in sorted(signals, key=lambda value: value.recording_id):
        per_method: dict[str, object] = {}
        for boundaries in proposals[item.recording_id]:
            spans = intervals_of(item, boundaries)
            per_method[boundaries.method_id] = {
                "status": boundaries.status,
                "interior_boundary_count": max(len(boundaries.indices) - 2, 0),
                "interval_count": len(spans),
            }
        digest[item.recording_id] = {
            "duration_seconds": round(item.duration_seconds, 6),
            "frames": int(item.source_frames.size),
            "median_motion_energy": (
                round(item.median_energy, 9) if np.isfinite(item.median_energy) else None
            ),
            "methods": per_method,
        }
    return digest
