"""Experiment 7B -- segmentation-conditioned temporal correspondence.

Experiment 7 asked whether a learned encoder can produce correspondence at all,
over the whole recording.  The professor's follow-up concern is narrower and
harder: *even after segmentation, one interval may still contain complicated
Tai Chi motion*.  So the question here is not "can TCC run" but "does
restricting correspondence to a motion-derived interval reduce how ambiguous
that correspondence is, and is the selected granularity the right one?"

Everything in this module exists to make exactly one variable move: **the
temporal search scope**.  The encoder is Experiment 7's, frozen, loaded from its
published embeddings and identity-checked against its published mapping.  The
explicit features are Experiment 6's frozen definition.  The step pattern is
Experiment 6's.  The grid is Experiment 7's.  Only the scope changes.

Three design decisions carry most of the weight, and each is stated where it is
made rather than left to be inferred:

**Segments are never paired by ordinal.**  S3 produces 22 intervals in each
recording, which is a descriptive resemblance and nothing more.  Association
goes through Experiment 6's published coarse mapping, which is treated as a
scope scaffold and never as ground truth.

**The declared scope is the corridor.**  A local DTW inside an already
scope-restricted problem does not also get a Sakoe-Chiba band, because the band
would tighten as the segments got shorter -- and segment length is the variable
under test, so that would confound it.  Query endpoints are open inside the
scope for the same reason: a margin-expanded hull is a search region, and
forcing a path to consume all of it would quietly turn the scaffold into a
correspondence claim.

**Raw entropy is not the ambiguity headline.**  A smaller scope offers fewer
candidates, so its entropy falls whether or not the encoder got any better at
telling moments apart.  The headline is the weight-weighted standard deviation of
candidate query *time*, in seconds, which does not depend on the candidate count.
It is still bounded above by the scope's own duration, so it is published beside
the same quantity divided by that duration: if the fraction is flat across
policies then a lower absolute ambiguity is only a smaller window, and if it
falls then the encoder really is more discriminating inside the window it got.
Reporting one without the other would be the difference between measuring the
encoder and measuring the window.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

from .baselines import STEP_PATTERN, AlignmentPath
from .evidence import PublishedGeneration
from .features import SequenceFeatures, masked_distance_matrix

__all__ = [
    "AMBIGUITY_TEMPERATURE",
    "CONDITION_ROLES",
    "EDGE_SECONDS",
    "LOCAL_DTW_POLICY",
    "METHOD_IDS",
    "PILOT_SEGMENT_RULE",
    "PRIMARY_SEED_RULE",
    "SCAFFOLD_METHOD_ID",
    "SCOPE_MARGIN_SECONDS",
    "SEGMENTATION_POLICY_DECISION",
    "TCC_SEEDS",
    "AmbiguityProfile",
    "CoarseScaffold",
    "LocalCorrespondence",
    "PublishedSegmentation",
    "ScopeAssociation",
    "SegmentInterval",
    "StitchDiagnostics",
    "ambiguity_profile",
    "associate_scopes",
    "cycle_back_error",
    "join_diagnostics",
    "local_constrained_dtw",
    "local_nearest_neighbour",
    "local_normalized_time",
    "read_published_segmentation",
    "read_scaffold",
    "stitch",
    "verify_explicit_baseline_identity",
    "verify_tcc_checkpoint_identity",
]


# ---------------------------------------------------------------------------
# Frozen constants.  Declared before any E7B outcome was inspected.
# ---------------------------------------------------------------------------

#: Tolerance added either side of the scaffold's mapped support before selecting
#: overlapping query intervals.  Two seconds is roughly 40 % of an S3 interval
#: and an order of magnitude above E6's published B2 round-trip error (0.0099 s
#: mean), so it absorbs scaffold error without becoming a second segmentation.
SCOPE_MARGIN_SECONDS = 2.0

#: Experiment 7's training temperature, reused unchanged.  The ambiguity
#: measure is the same soft-nearest-neighbour distribution the encoder was
#: fitted against, so it is the encoder's own notion of "which query moments
#: could this be", not a new one invented for the report.
AMBIGUITY_TEMPERATURE = 0.1

#: Frozen edge definition for the boundary-effect analysis.
EDGE_SECONDS = 0.5

#: Experiment 7's published seeds.
TCC_SEEDS: tuple[int, ...] = (0, 1, 2)

#: How a single TCC number is formed, declared so no seed is picked afterwards.
PRIMARY_SEED_RULE = "mean over seeds 0,1,2; per-seed values published separately"

#: Which published E6 mapping supplies the coarse scope scaffold.
SCAFFOLD_METHOD_ID = "B2_constrained_dtw"

PILOT_SEGMENT_RULE = (
    "reference intervals whose midpoint lies inside the published E5B example "
    "window; each included interval is processed in full"
)

LOCAL_DTW_POLICY = (
    "symmetric_p1_steps=(1,1),(1,2),(2,1);"
    "reference_endpoints=anchored;"
    "query_endpoints=open_within_declared_scope;"
    "corridor=declared_scope_only_no_additional_sakoe_chiba_band;"
    "unsupported_cells=declared_penalty"
)

#: The post-E5B operational decision this experiment tests.  Recorded here so
#: the E7B generation carries it; E5B's own publication is not rewritten.
SEGMENTATION_POLICY_DECISION: Mapping[str, str] = {
    "primary": "S3_energy_change",
    "supporting": "S5_kernel_angles",
    "diagnostic": "S2_energy_minima",
    "not_primary": "S4_pelt_angles",
    "decided_after": "20260910T082644.995117Z-segmentation-comparison",
    "scope": "operational segmentation of generic motion intervals",
    "not_a_claim": "intervals are not named Tai Chi phases",
}

CONDITION_ROLES: Mapping[str, str] = {
    "S0_whole_sequence": "control_whole_sequence",
    "S1_fixed_duration": "control_arbitrary_duration_reduction",
    "S2_energy_minima": "diagnostic_quiet_state_structure",
    "S3_energy_change": "primary_selected_policy",
    "S4_pelt_angles": "control_over_segmentation_stress",
    "S5_kernel_angles": "finer_granularity_comparison",
}

METHOD_IDS: tuple[str, ...] = (
    "B0_local_normalized_time",
    "B1_local_feature_nn",
    "B2_local_feature_dtw",
    "T0_local_tcc_nn",
    "T1_local_tcc_dtw",
)

_TCC_METHODS = ("T0_local_tcc_nn", "T1_local_tcc_dtw")


# ---------------------------------------------------------------------------
# Published segmentation, consumed exactly
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentInterval:
    """One published interval.  A scope proposal, not a named movement."""

    recording_id: str
    method_id: str
    ordinal: int
    start_seconds: float
    end_seconds: float

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def midpoint_seconds(self) -> float:
        return 0.5 * (self.start_seconds + self.end_seconds)

    def overlaps(self, low: float, high: float) -> bool:
        return self.start_seconds < high and self.end_seconds > low


@dataclass(frozen=True)
class PublishedSegmentation:
    """Every published interval of one E5B generation, keyed as published."""

    generation_token: str
    run_id: str
    intervals: Mapping[tuple[str, str], tuple[SegmentInterval, ...]]

    def method_ids(self) -> tuple[str, ...]:
        return tuple(sorted({method for _recording, method in self.intervals}))

    def recording_ids(self) -> tuple[str, ...]:
        return tuple(sorted({recording for recording, _method in self.intervals}))

    def for_recording(self, recording_id: str, method_id: str) -> tuple[SegmentInterval, ...]:
        try:
            return self.intervals[(recording_id, method_id)]
        except KeyError as error:
            raise ValueError(
                f"no published intervals for {recording_id!r} under {method_id!r}"
            ) from error


def read_published_segmentation(generation: PublishedGeneration) -> PublishedSegmentation:
    """Read E5B's ``segment_proposals.csv`` verbatim.

    Boundaries are taken from the published table, never recomputed.  A
    recomputation would drift with any later change to the segmentation code and
    would silently detach E7B from the evidence it claims to be conditioned on.
    """

    grouped: dict[tuple[str, str], list[SegmentInterval]] = {}
    for row in generation.table("segment_proposals.csv"):
        claim = row.get("correspondence_claim", "")
        if claim != "no_correspondence_claim":
            raise ValueError(
                "published interval carries an unexpected correspondence claim: " f"{claim!r}"
            )
        key = (row["recording_id"], row["method_id"])
        grouped.setdefault(key, []).append(
            SegmentInterval(
                recording_id=row["recording_id"],
                method_id=row["method_id"],
                ordinal=int(row["segment_ordinal"]),
                start_seconds=float(row["start_seconds"]),
                end_seconds=float(row["end_seconds"]),
            )
        )

    intervals: dict[tuple[str, str], tuple[SegmentInterval, ...]] = {}
    for key, values in grouped.items():
        ordered = tuple(sorted(values, key=lambda item: item.ordinal))
        expected = tuple(range(len(ordered)))
        if tuple(item.ordinal for item in ordered) != expected:
            raise ValueError(f"published interval ordinals are not contiguous for {key}")
        for earlier, later in zip(ordered, ordered[1:], strict=False):
            if later.start_seconds < earlier.end_seconds - 1e-9:
                raise ValueError(f"published intervals overlap for {key}")
        intervals[key] = ordered
    return PublishedSegmentation(
        generation_token=generation.generation_token,
        run_id=generation.run_id,
        intervals=intervals,
    )


# ---------------------------------------------------------------------------
# Coarse scope scaffold
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoarseScaffold:
    """A coarse reference-to-query time association.

    This is deliberately a weak object.  It answers "roughly which part of the
    query overlaps this part of the reference" and nothing else.  It is never
    read as a correspondence result, and E7B's conclusions are checked against a
    second, deliberately naive scaffold for exactly that reason.
    """

    scaffold_id: str
    reference_id: str
    query_id: str
    reference_seconds: np.ndarray
    mapped_seconds: np.ndarray
    source_generation_token: str = ""

    def map_times(self, times: np.ndarray) -> np.ndarray:
        usable = np.isfinite(self.mapped_seconds)
        if usable.sum() < 2:
            return np.full(np.shape(times), np.nan, dtype=np.float64)
        return np.interp(
            np.asarray(times, dtype=np.float64),
            self.reference_seconds[usable],
            self.mapped_seconds[usable],
        )


def read_scaffold(
    generation: PublishedGeneration,
    *,
    reference_id: str,
    query_id: str,
    method_id: str = SCAFFOLD_METHOD_ID,
) -> CoarseScaffold:
    """Read one published E6 mapping as a coarse scope scaffold."""

    direction = f"{reference_id}->{query_id}"
    reference: list[float] = []
    mapped: list[float] = []
    for row in generation.table("matched_times.csv"):
        if row.get("direction_id") != direction or row.get("method_id") != method_id:
            continue
        reference.append(float(row["reference_elapsed_seconds"]))
        value = row["mapped_query_elapsed_seconds"]
        mapped.append(float(value) if value else np.nan)
    if len(reference) < 2:
        raise ValueError(f"no published {method_id} mapping for direction {direction}")
    order = np.argsort(np.asarray(reference), kind="stable")
    return CoarseScaffold(
        scaffold_id=f"published_e6_{method_id}",
        reference_id=reference_id,
        query_id=query_id,
        reference_seconds=np.asarray(reference)[order],
        mapped_seconds=np.asarray(mapped)[order],
        source_generation_token=generation.generation_token,
    )


def normalized_time_scaffold(
    reference: SequenceFeatures, query: SequenceFeatures
) -> CoarseScaffold:
    """The deliberately naive alternative used for the sensitivity check."""

    reference_seconds = reference.seconds
    span = reference_seconds[-1] if reference_seconds.size else 0.0
    query_span = query.seconds[-1] if query.seconds.size else 0.0
    mapped = (
        reference_seconds / span * query_span
        if span > 0
        else np.zeros_like(reference_seconds)
    )
    return CoarseScaffold(
        scaffold_id="normalized_elapsed_time",
        reference_id=reference.recording_id,
        query_id=query.recording_id,
        reference_seconds=reference_seconds,
        mapped_seconds=mapped,
    )


# ---------------------------------------------------------------------------
# Scope association
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScopeAssociation:
    """One reference interval and the query region correspondence may use.

    ``query_ordinals`` is the association -- which published query intervals the
    scaffold says overlap this reference interval.  It may be one, or several.
    It is **not** a claim that those intervals are the same movement.
    """

    method_id: str
    reference_id: str
    query_id: str
    reference_ordinal: int
    reference_start_seconds: float
    reference_end_seconds: float
    reference_indices: np.ndarray
    mapped_low_seconds: float
    mapped_high_seconds: float
    query_ordinals: tuple[int, ...]
    query_start_seconds: float
    query_end_seconds: float
    query_indices: np.ndarray
    scaffold_id: str

    @property
    def reference_duration_seconds(self) -> float:
        return self.reference_end_seconds - self.reference_start_seconds

    @property
    def query_duration_seconds(self) -> float:
        return self.query_end_seconds - self.query_start_seconds

    @property
    def cardinality(self) -> str:
        return "one_to_one" if len(self.query_ordinals) == 1 else "one_to_many"

    @property
    def feasible(self) -> bool:
        """Whether the frozen step pattern can cross this scope at all."""

        n = int(self.reference_indices.size)
        m = int(self.query_indices.size)
        if n < 1 or m < 1:
            return False
        if n == 1:
            return True
        return m >= int(np.ceil((n - 1) / 2)) + 1


def _indices_within(seconds: np.ndarray, low: float, high: float) -> np.ndarray:
    """Grid indices whose time lies in ``[low, high]``, at least one returned."""

    chosen = np.flatnonzero((seconds >= low - 1e-9) & (seconds <= high + 1e-9))
    if chosen.size:
        return chosen
    nearest = int(np.argmin(np.abs(seconds - 0.5 * (low + high))))
    return np.asarray([nearest], dtype=np.int64)


def associate_scopes(
    segmentation: PublishedSegmentation,
    reference: SequenceFeatures,
    query: SequenceFeatures,
    scaffold: CoarseScaffold,
    method_id: str,
    *,
    margin_seconds: float = SCOPE_MARGIN_SECONDS,
    reference_ordinals: Sequence[int] | None = None,
) -> tuple[ScopeAssociation, ...]:
    """Associate each reference interval with a query search scope.

    The rule is the frozen one from the design note, and its two halves do
    different jobs.  *Which* query intervals are associated comes from the
    segmentation plus the scaffold, and is reported unclipped -- that is the
    scientifically interesting quantity.  *How long* the search scope is gets
    clipped to the scaffold's margin-expanded support, so a one-to-many
    association cannot inflate the searchable duration past what the scaffold
    actually supports.
    """

    reference_intervals = segmentation.for_recording(reference.recording_id, method_id)
    query_intervals = segmentation.for_recording(query.recording_id, method_id)
    reference_seconds = reference.seconds
    query_seconds = query.seconds
    query_limit = float(query_seconds[-1]) if query_seconds.size else 0.0

    wanted = set(reference_ordinals) if reference_ordinals is not None else None
    associations: list[ScopeAssociation] = []
    for interval in reference_intervals:
        if wanted is not None and interval.ordinal not in wanted:
            continue
        indices = _indices_within(
            reference_seconds, interval.start_seconds, interval.end_seconds
        )
        mapped = scaffold.map_times(reference_seconds[indices])
        finite = mapped[np.isfinite(mapped)]
        if finite.size == 0:
            mapped_low = mapped_high = float("nan")
            low = 0.0
            high = query_limit
        else:
            mapped_low = float(finite.min())
            mapped_high = float(finite.max())
            low = max(mapped_low - margin_seconds, 0.0)
            high = min(mapped_high + margin_seconds, query_limit)

        overlapping = tuple(
            item.ordinal for item in query_intervals if item.overlaps(low, high)
        )
        if overlapping:
            hull_low = min(
                item.start_seconds for item in query_intervals if item.ordinal in overlapping
            )
            hull_high = max(
                item.end_seconds for item in query_intervals if item.ordinal in overlapping
            )
            scope_low = max(hull_low, low)
            scope_high = min(hull_high, high)
        else:
            scope_low, scope_high = low, high
        if scope_high <= scope_low:
            scope_low, scope_high = low, high

        associations.append(
            ScopeAssociation(
                method_id=method_id,
                reference_id=reference.recording_id,
                query_id=query.recording_id,
                reference_ordinal=interval.ordinal,
                reference_start_seconds=interval.start_seconds,
                reference_end_seconds=interval.end_seconds,
                reference_indices=indices,
                mapped_low_seconds=mapped_low,
                mapped_high_seconds=mapped_high,
                query_ordinals=overlapping,
                query_start_seconds=float(scope_low),
                query_end_seconds=float(scope_high),
                query_indices=_indices_within(query_seconds, scope_low, scope_high),
                scaffold_id=scaffold.scaffold_id,
            )
        )
    return tuple(associations)


def association_cardinalities(
    associations: Sequence[ScopeAssociation],
) -> dict[str, int]:
    """Count one-to-one, one-to-many and many-to-one scope associations."""

    counts = {"one_to_one": 0, "one_to_many": 0, "many_to_one": 0}
    usage: dict[int, int] = {}
    for association in associations:
        if len(association.query_ordinals) == 1:
            counts["one_to_one"] += 1
        else:
            counts["one_to_many"] += 1
        for ordinal in association.query_ordinals:
            usage[ordinal] = usage.get(ordinal, 0) + 1
    counts["many_to_one"] = sum(1 for value in usage.values() if value > 1)
    return counts


# ---------------------------------------------------------------------------
# Local correspondence inside one declared scope
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalCorrespondence:
    """One local path, in **global** grid indices so stitching is trivial."""

    method_id: str
    reference_ordinal: int
    reference_indices: np.ndarray
    query_indices: np.ndarray
    notes: str = ""

    def escapes(self, association: ScopeAssociation) -> bool:
        """Whether any matched point left the declared scope."""

        allowed_reference = set(association.reference_indices.tolist())
        allowed_query = set(association.query_indices.tolist())
        return not (
            set(self.reference_indices.tolist()) <= allowed_reference
            and set(self.query_indices.tolist()) <= allowed_query
        )


def local_normalized_time(
    association: ScopeAssociation,
    reference: SequenceFeatures,
    query: SequenceFeatures,
) -> LocalCorrespondence:
    """B0: local progress maps linearly onto the query scope."""

    rows = association.reference_indices
    columns = association.query_indices
    reference_seconds = reference.seconds[rows]
    query_seconds = query.seconds[columns]
    span = reference_seconds[-1] - reference_seconds[0]
    fraction = (
        (reference_seconds - reference_seconds[0]) / span
        if span > 0
        else np.zeros_like(reference_seconds)
    )
    target = query_seconds[0] + fraction * (query_seconds[-1] - query_seconds[0])
    picked = np.abs(query_seconds[None, :] - target[:, None]).argmin(axis=1)
    return LocalCorrespondence(
        method_id="B0_local_normalized_time",
        reference_ordinal=association.reference_ordinal,
        reference_indices=rows,
        query_indices=columns[picked],
        notes="uses no motion evidence",
    )


def local_nearest_neighbour(
    association: ScopeAssociation,
    distance: np.ndarray,
    *,
    method_id: str,
) -> LocalCorrespondence:
    """B1/T0: each reference point independently takes its closest candidate."""

    rows = association.reference_indices
    columns = association.query_indices
    block = distance[np.ix_(rows, columns)]
    filled = np.where(np.isfinite(block), block, np.inf)
    picked = filled.argmin(axis=1)
    return LocalCorrespondence(
        method_id=method_id,
        reference_ordinal=association.reference_ordinal,
        reference_indices=rows,
        query_indices=columns[picked],
        notes="no monotonicity constraint; candidates restricted to declared scope",
    )


def _fill_block(block: np.ndarray, penalty: float) -> np.ndarray:
    return np.where(np.isfinite(block), block, penalty)


def local_constrained_dtw(
    association: ScopeAssociation,
    distance: np.ndarray,
    *,
    method_id: str,
    penalty: float,
) -> LocalCorrespondence:
    """B2/T1: monotonic, slope-bounded local alignment inside the scope.

    Reference endpoints are anchored, so every reference grid point in the
    interval is covered and the stitched map has no reference holes of its own
    making.  Query endpoints are open within the declared scope: the scope came
    from a margin-expanded hull, and requiring the path to consume all of it
    would treat that hull as a correspondence claim rather than a search region.

    The recurrence is Experiment 6's, vectorised over the query axis.  Tie
    breaking follows ``STEP_PATTERN`` order, matching Experiment 6's strict
    ``<`` comparison, so the two implementations agree cell for cell.
    """

    rows = association.reference_indices
    columns = association.query_indices
    block = _fill_block(distance[np.ix_(rows, columns)], penalty)
    n, m = block.shape
    if n == 1:
        picked = int(block[0].argmin())
        return LocalCorrespondence(
            method_id=method_id,
            reference_ordinal=association.reference_ordinal,
            reference_indices=rows,
            query_indices=columns[[picked]],
            notes=LOCAL_DTW_POLICY,
        )
    if not association.feasible:
        raise ValueError(
            "local scope cannot be crossed under the frozen step pattern: "
            f"{n} reference points against {m} query points"
        )

    infinity = np.inf
    accumulated = np.full((n, m), infinity, dtype=np.float64)
    choice = np.full((n, m), -1, dtype=np.int8)
    accumulated[0] = block[0]  # open start on the query axis

    def shifted(source: np.ndarray, offset: int) -> np.ndarray:
        out = np.full(m, infinity, dtype=np.float64)
        if offset < m:
            out[offset:] = source[: m - offset]
        return out

    for i in range(1, n):
        candidates = np.empty((len(STEP_PATTERN), m), dtype=np.float64)
        # (1, 1): from (i-1, j-1)
        candidates[0] = shifted(accumulated[i - 1], 1)
        # (1, 2): from (i-1, j-2), consuming (i, j-1)
        extra = shifted(block[i], 1)
        candidates[1] = shifted(accumulated[i - 1], 2) + extra
        # (2, 1): from (i-2, j-1), consuming (i-1, j)
        if i >= 2:
            candidates[2] = shifted(accumulated[i - 2], 1) + block[i - 1]
        else:
            candidates[2] = infinity
        with np.errstate(invalid="ignore"):
            taken = np.argmin(candidates, axis=0)
        best = candidates[taken, np.arange(m)]
        accumulated[i] = best + block[i]
        choice[i] = np.where(np.isfinite(best), taken.astype(np.int8), np.int8(-1))

    final = accumulated[n - 1]
    if not np.isfinite(final).any():
        raise ValueError("no admissible local path inside the declared scope")
    j = int(np.nanargmin(np.where(np.isfinite(final), final, np.nan)))

    reference_path: list[int] = []
    query_path: list[int] = []
    i = n - 1
    while True:
        reference_path.append(i)
        query_path.append(j)
        if i == 0:
            break
        taken = int(choice[i, j])
        if taken < 0:
            raise ValueError("local DTW backtrace reached an unreachable cell")
        di, dj, intermediate = STEP_PATTERN[taken]
        for oi, oj in intermediate:
            reference_path.append(i - oi)
            query_path.append(j - oj)
        i, j = i - di, j - dj

    reference_local = np.asarray(reference_path[::-1], dtype=np.int64)
    query_local = np.asarray(query_path[::-1], dtype=np.int64)
    return LocalCorrespondence(
        method_id=method_id,
        reference_ordinal=association.reference_ordinal,
        reference_indices=rows[reference_local],
        query_indices=columns[query_local],
        notes=LOCAL_DTW_POLICY,
    )


# ---------------------------------------------------------------------------
# Local match ambiguity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AmbiguityProfile:
    """Per-reference-point ambiguity inside one declared scope."""

    reference_indices: np.ndarray
    entropy_nats: np.ndarray
    normalized_entropy: np.ndarray
    effective_candidates: np.ndarray
    temporal_ambiguity_seconds: np.ndarray
    ambiguity_fraction_of_scope: np.ndarray
    candidate_count: int
    unsupported_reference_points: int

    def summary(self) -> dict[str, float]:
        def stats(name: str, values: np.ndarray) -> dict[str, float]:
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                return {f"{name}_{k}": float("nan") for k in ("mean", "median", "p90", "max")}
            return {
                f"{name}_mean": float(finite.mean()),
                f"{name}_median": float(np.median(finite)),
                f"{name}_p90": float(np.quantile(finite, 0.90)),
                f"{name}_max": float(finite.max()),
            }

        out: dict[str, float] = {
            "candidate_count": float(self.candidate_count),
            "unsupported_reference_points": float(self.unsupported_reference_points),
        }
        out |= stats("temporal_ambiguity_seconds", self.temporal_ambiguity_seconds)
        out |= stats("ambiguity_fraction_of_scope", self.ambiguity_fraction_of_scope)
        out |= stats("match_entropy_nats", self.entropy_nats)
        out |= stats("normalized_match_entropy", self.normalized_entropy)
        out |= stats("effective_candidates", self.effective_candidates)
        return out


def ambiguity_profile(
    association: ScopeAssociation,
    distance: np.ndarray,
    query_seconds: np.ndarray,
    *,
    temperature: float = AMBIGUITY_TEMPERATURE,
) -> AmbiguityProfile:
    """How ambiguous is each reference point's match inside this scope?

    Four quantities, because they fail in different ways and one alone would
    mislead:

    ``temporal_ambiguity_seconds``
        The headline.  How many seconds wide the encoder's uncertainty about the
        matching query moment is.  Unlike entropy it does not depend on how many
        candidates were offered -- but it *is* bounded above by the scope's own
        duration, so a shorter scope caps it.
    ``ambiguity_fraction_of_scope``
        The same quantity divided by the scope duration.  This is the control
        for that cap: if it stays flat across policies then a lower absolute
        ambiguity is only the smaller window, and if it falls then the encoder is
        genuinely more discriminating inside the window it was given.
    ``effective_candidates``
        ``exp(entropy)``, the number of query moments that cannot be told apart.
        Comparable across policies whenever it sits far below the candidate
        count, which is where the encoder actually operates.
    ``entropy_nats`` / ``normalized_entropy``
        Reported for completeness.  Raw entropy falls mechanically with the
        candidate count and is not used for any comparison.

    A reference point with no supported feature dimension against any candidate
    has no defined ambiguity.  Those points are counted, not quietly averaged in
    as zero.
    """

    rows = association.reference_indices
    columns = association.query_indices
    block = distance[np.ix_(rows, columns)]
    finite = np.isfinite(block)
    usable = finite.any(axis=1)
    squared = np.where(finite, block, 0.0) ** 2
    logits = np.where(finite, -squared / temperature, -np.inf)
    highest = np.where(
        usable[:, None], np.max(np.where(finite, logits, -np.inf), axis=1, keepdims=True), 0.0
    )
    weights = np.where(finite, np.exp(logits - highest), 0.0)
    totals = weights.sum(axis=1, keepdims=True)
    weights = np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)

    safe = np.clip(weights, 1e-300, None)
    entropy = np.where(usable, -(weights * np.log(safe)).sum(axis=1), np.nan)
    count = int(columns.size)
    normalizer = np.log(count) if count > 1 else np.nan
    normalized = entropy / normalizer if count > 1 else np.full(entropy.shape, np.nan)

    times = query_seconds[columns]
    mean_time = weights @ times
    variance = weights @ (times**2) - mean_time**2
    spread = np.where(usable, np.sqrt(np.clip(variance, 0.0, None)), np.nan)
    scope = association.query_duration_seconds
    fraction = spread / scope if scope > 0 else np.full(spread.shape, np.nan)

    return AmbiguityProfile(
        reference_indices=rows,
        entropy_nats=entropy,
        normalized_entropy=normalized,
        effective_candidates=np.where(usable, np.exp(entropy), np.nan),
        temporal_ambiguity_seconds=spread,
        ambiguity_fraction_of_scope=fraction,
        candidate_count=count,
        unsupported_reference_points=int((~usable).sum()),
    )


def cycle_back_error(
    association: ScopeAssociation,
    reference_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    reference_seconds: np.ndarray,
    *,
    temperature: float = AMBIGUITY_TEMPERATURE,
) -> dict[str, float]:
    """Experiment 7's cycle-back error, restricted to one declared scope.

    Reported in seconds as well as in normalised position.  Only the seconds
    figure is comparable across conditions: dividing by interval length would
    make the same physical error look small in a long interval and large in a
    short one, which is precisely the axis under test here.
    """

    rows = association.reference_indices
    columns = association.query_indices
    z_reference = reference_embeddings[rows]
    z_query = query_embeddings[columns]
    if z_reference.shape[0] == 0 or z_query.shape[0] == 0:
        return {}

    def soft(source: np.ndarray, target: np.ndarray) -> np.ndarray:
        squared = ((source[:, None, :] - target[None, :, :]) ** 2).sum(axis=2)
        logits = -squared / temperature
        logits = logits - logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        return weights / weights.sum(axis=1, keepdims=True)

    forward = soft(z_reference, z_query)
    soft_target = forward @ z_query
    backward = soft(soft_target, z_reference)

    count = z_reference.shape[0]
    positions = (
        np.linspace(0.0, 1.0, count) if count > 1 else np.zeros(1, dtype=np.float64)
    )
    predicted = backward @ positions
    normalised_error = float(np.sqrt(np.mean((positions - predicted) ** 2)))

    times = reference_seconds[rows]
    predicted_time = backward @ times
    seconds_error = float(np.sqrt(np.mean((times - predicted_time) ** 2)))

    spread = backward @ (times**2) - (backward @ times) ** 2
    return {
        "cycle_back_error_seconds": seconds_error,
        "cycle_back_error_normalized_position": normalised_error,
        "cycle_back_return_spread_seconds": float(
            np.mean(np.sqrt(np.clip(spread, 0.0, None)))
        ),
    }


# ---------------------------------------------------------------------------
# Stitching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StitchDiagnostics:
    """Everything that can go wrong when local paths are concatenated."""

    join_count: int
    join_jump_seconds: np.ndarray
    join_excess_seconds: np.ndarray
    join_slope_change: np.ndarray
    backward_joins: int
    overlap_conflicts: int
    duplicated_query_points: int
    duplicated_query_seconds: float
    uncovered_query_points: int
    uncovered_query_seconds: float
    reference_coverage_fraction: float
    query_coverage_fraction: float

    def summary(self) -> dict[str, float]:
        def stats(name: str, values: np.ndarray) -> dict[str, float]:
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                return {
                    f"{name}_mean_abs": float("nan"),
                    f"{name}_median_abs": float("nan"),
                    f"{name}_p90_abs": float("nan"),
                    f"{name}_max_abs": float("nan"),
                }
            magnitude = np.abs(finite)
            return {
                f"{name}_mean_abs": float(magnitude.mean()),
                f"{name}_median_abs": float(np.median(magnitude)),
                f"{name}_p90_abs": float(np.quantile(magnitude, 0.90)),
                f"{name}_max_abs": float(magnitude.max()),
            }

        out: dict[str, float] = {
            "join_count": float(self.join_count),
            "backward_joins": float(self.backward_joins),
            "overlap_conflicts": float(self.overlap_conflicts),
            "duplicated_query_points": float(self.duplicated_query_points),
            "duplicated_query_seconds": self.duplicated_query_seconds,
            "uncovered_query_points": float(self.uncovered_query_points),
            "uncovered_query_seconds": self.uncovered_query_seconds,
            "reference_coverage_fraction": self.reference_coverage_fraction,
            "query_coverage_fraction": self.query_coverage_fraction,
        }
        out |= stats("join_jump_seconds", self.join_jump_seconds)
        out |= stats("join_excess_seconds", self.join_excess_seconds)
        out |= stats("join_slope_change", self.join_slope_change)
        return out


def stitch(
    locals_: Sequence[LocalCorrespondence],
    reference: SequenceFeatures,
    query: SequenceFeatures,
    *,
    method_id: str,
) -> AlignmentPath:
    """Concatenate local paths in reference order into one global map.

    Nothing is smoothed and no join is repaired.  A policy that produces clean
    local paths and a discontinuous global map has a real problem, and hiding it
    here would make the comparison meaningless.
    """

    ordered = sorted(locals_, key=lambda item: item.reference_ordinal)
    reference_indices = np.concatenate([item.reference_indices for item in ordered])
    query_indices = np.concatenate([item.query_indices for item in ordered])
    return AlignmentPath(
        method_id=method_id,
        reference_id=reference.recording_id,
        query_id=query.recording_id,
        reference_indices=reference_indices,
        query_indices=query_indices,
        cost_along_path=np.full(reference_indices.size, np.nan),
        total_cost=float("nan"),
        notes="stitched from segmentation-conditioned local paths",
    )


def _local_slope(times: np.ndarray, values: np.ndarray) -> float:
    usable = np.isfinite(values)
    if usable.sum() < 2:
        return float("nan")
    span = times[usable][-1] - times[usable][0]
    if span <= 0:
        return float("nan")
    return float((values[usable][-1] - values[usable][0]) / span)


def join_diagnostics(
    locals_: Sequence[LocalCorrespondence],
    reference: SequenceFeatures,
    query: SequenceFeatures,
) -> StitchDiagnostics:
    """Measure the seams a segmentation-conditioned map necessarily has."""

    ordered = sorted(locals_, key=lambda item: item.reference_ordinal)
    reference_seconds = reference.seconds
    query_seconds = query.seconds

    jumps: list[float] = []
    excess: list[float] = []
    slope_change: list[float] = []
    backward = 0
    conflicts = 0

    per_segment: list[tuple[float, float, float, float, float]] = []
    for item in ordered:
        r_times = reference_seconds[item.reference_indices]
        q_times = query_seconds[item.query_indices]
        per_segment.append(
            (
                float(r_times[0]),
                float(r_times[-1]),
                float(q_times[0]),
                float(q_times[-1]),
                _local_slope(r_times, q_times),
            )
        )

    for (_r0, r1, _q0, q1, slope_a), (r0_next, _r1n, q0_next, _q1n, slope_b) in zip(
        per_segment, per_segment[1:], strict=False
    ):
        jump = q0_next - q1
        reference_gap = r0_next - r1
        jumps.append(jump)
        excess.append(jump - reference_gap)
        slope_change.append(slope_b - slope_a)
        if jump < 0:
            backward += 1
            conflicts += 1

    all_query = np.concatenate([item.query_indices for item in ordered])
    all_reference = np.concatenate([item.reference_indices for item in ordered])
    unique_query = np.unique(all_query)
    unique_reference = np.unique(all_reference)
    step = float(np.median(np.diff(query_seconds))) if query_seconds.size > 1 else 0.0

    if unique_query.size:
        span = np.arange(int(unique_query.min()), int(unique_query.max()) + 1)
        uncovered = int(np.setdiff1d(span, unique_query).size)
    else:
        uncovered = 0
    duplicated = int(all_query.size - unique_query.size)

    return StitchDiagnostics(
        join_count=len(jumps),
        join_jump_seconds=np.asarray(jumps, dtype=np.float64),
        join_excess_seconds=np.asarray(excess, dtype=np.float64),
        join_slope_change=np.asarray(slope_change, dtype=np.float64),
        backward_joins=backward,
        overlap_conflicts=conflicts,
        duplicated_query_points=duplicated,
        duplicated_query_seconds=duplicated * step,
        uncovered_query_points=uncovered,
        uncovered_query_seconds=uncovered * step,
        reference_coverage_fraction=(
            float(unique_reference.size / reference_seconds.size)
            if reference_seconds.size
            else float("nan")
        ),
        query_coverage_fraction=(
            float(unique_query.size / query_seconds.size) if query_seconds.size else float("nan")
        ),
    )


# ---------------------------------------------------------------------------
# Frozen E7 checkpoint identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CheckpointIdentity:
    """Evidence that the local embeddings really are Experiment 7's."""

    seed: int
    path: Path
    sha256: str
    max_deviation_seconds: float
    compared_points: int
    embeddings: Mapping[str, np.ndarray] = field(default_factory=dict)


def verify_tcc_checkpoint_identity(
    checkpoint_root: Path,
    tcc_generation: PublishedGeneration,
    reference: SequenceFeatures,
    query: SequenceFeatures,
    *,
    seeds: Sequence[int] = TCC_SEEDS,
    tolerance_seconds: float = 1e-6,
) -> tuple[CheckpointIdentity, ...]:
    """Accept local E7 embeddings only if they reproduce E7's published mapping.

    The alternative -- assuming a local ``.npz`` is the published encoder because
    of its filename -- would attach this whole experiment to an unverifiable
    input.  Recomputing T0 and T1 and checking them against the published table
    is cheap and settles it.
    """

    from ..analysis.generation import file_sha256
    from .baselines import constrained_dtw, nearest_neighbour_path

    published: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for row in tcc_generation.table("matched_times.csv"):
        key = (row["method_id"], str(row["seed"]))
        value = row["mapped_query_elapsed_seconds"]
        published.setdefault(key, []).append(
            (
                float(row["reference_elapsed_seconds"]),
                float(value) if value else float("nan"),
            )
        )

    identities: list[CheckpointIdentity] = []
    for seed in seeds:
        path = Path(checkpoint_root) / f"tcc_embeddings_seed{seed}.npz"
        if not path.is_file():
            raise ValueError(f"E7 embedding checkpoint is missing: {path}")
        with np.load(path) as payload:
            embeddings = {name: np.asarray(payload[name], dtype=np.float64) for name in payload}
        for item in (reference, query):
            if item.recording_id not in embeddings:
                raise ValueError(f"checkpoint {path.name} lacks {item.recording_id}")
            if embeddings[item.recording_id].shape[0] != len(item):
                raise ValueError(
                    f"checkpoint {path.name} has "
                    f"{embeddings[item.recording_id].shape[0]} points for "
                    f"{item.recording_id}, grid has {len(item)}"
                )

        left = embedded_sequence(reference, embeddings[reference.recording_id])
        right = embedded_sequence(query, embeddings[query.recording_id])
        distance, _counts = masked_distance_matrix(left, right)
        recomputed = {
            "T0_tcc_nearest_neighbour": nearest_neighbour_path(left, right, distance),
            "T1_tcc_dtw": constrained_dtw(left, right, distance, method_id="T1_tcc_dtw"),
        }

        worst = 0.0
        compared = 0
        for method_id, recomputed_path in recomputed.items():
            rows = published.get((method_id, str(seed)))
            if not rows:
                raise ValueError(f"E7 published no {method_id} mapping for seed {seed}")
            _times, mapped = recomputed_path.mapped_query_time(reference, query)
            expected = np.asarray([value for _reference, value in rows], dtype=np.float64)
            if expected.size != mapped.size:
                raise ValueError(
                    f"E7 {method_id} seed {seed} published {expected.size} points, "
                    f"recomputed {mapped.size}"
                )
            both = np.isfinite(expected) & np.isfinite(mapped)
            if int(both.sum()) != int(np.isfinite(expected).sum()):
                raise ValueError(f"E7 {method_id} seed {seed} support disagrees")
            deviation = np.abs(expected[both] - mapped[both])
            worst = max(worst, float(deviation.max()) if deviation.size else 0.0)
            compared += int(both.sum())
        if worst > tolerance_seconds:
            raise ValueError(
                f"local checkpoint for seed {seed} does not reproduce E7's published "
                f"mapping: max deviation {worst:.9f} s exceeds {tolerance_seconds:g} s"
            )
        identities.append(
            CheckpointIdentity(
                seed=seed,
                path=path,
                sha256=file_sha256(path),
                max_deviation_seconds=worst,
                compared_points=compared,
                embeddings=embeddings,
            )
        )
    return tuple(identities)


def verify_explicit_baseline_identity(
    tcc_generation: PublishedGeneration,
    reference: SequenceFeatures,
    query: SequenceFeatures,
    distance: np.ndarray,
    *,
    tolerance_seconds: float = 1e-6,
) -> dict[str, float]:
    """Check the explicit-feature path against Experiment 7's published B2.

    Experiment 7 republished the transparent baselines on its own 5 Hz grid, so
    the whole-sequence explicit path can be recomputed here and compared.  It is
    the technical-integrity counterpart to the checkpoint identity check: it
    confirms the feature and distance code E7B uses is the same code E7
    published with, before any segmentation is applied to it.

    It also stands in for the S0-under-E7-policy check named in the design note,
    because it recomputes exactly E7's anchored, banded whole-sequence DTW.
    """

    from .baselines import constrained_dtw

    published: list[tuple[float, float]] = []
    for row in tcc_generation.table("matched_times.csv"):
        if row.get("method_id") != "B2_constrained_dtw" or str(row.get("seed", "")):
            continue
        value = row["mapped_query_elapsed_seconds"]
        published.append(
            (
                float(row["reference_elapsed_seconds"]),
                float(value) if value else float("nan"),
            )
        )
    if not published:
        raise ValueError("E7 published no whole-sequence B2 mapping to check against")

    path = constrained_dtw(reference, query, distance)
    _times, mapped = path.mapped_query_time(reference, query)
    expected = np.asarray([value for _reference, value in published], dtype=np.float64)
    if expected.size != mapped.size:
        raise ValueError(
            f"E7 published {expected.size} B2 points, recomputed {mapped.size}"
        )
    both = np.isfinite(expected) & np.isfinite(mapped)
    deviation = np.abs(expected[both] - mapped[both])
    worst = float(deviation.max()) if deviation.size else 0.0
    if worst > tolerance_seconds:
        raise ValueError(
            "the explicit-feature path does not reproduce E7's published B2 mapping: "
            f"max deviation {worst:.9f} s exceeds {tolerance_seconds:g} s"
        )
    return {"max_deviation_seconds": worst, "compared_points": float(int(both.sum()))}


def embedded_sequence(source: SequenceFeatures, embeddings: np.ndarray) -> SequenceFeatures:
    """Wrap embeddings so the frozen distance definition applies unchanged."""

    return SequenceFeatures(
        recording_id=source.recording_id,
        feature_version="tcc_embedding",
        grid_positions=source.grid_positions,
        source_frames=source.source_frames,
        timestamps_ns=source.timestamps_ns,
        values=embeddings,
        support=np.ones_like(embeddings, dtype=bool),
        labels=tuple(f"z{index}" for index in range(embeddings.shape[1])),
        coordinate_space="tcc_embedding",
    )


def is_tcc_method(method_id: str) -> bool:
    return method_id in _TCC_METHODS
