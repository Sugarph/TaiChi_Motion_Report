"""Experiment 6 -- transparent cross-recording temporal correspondence.

Three baselines, all reading the one frozen feature representation:

====  ==========================================================================
B0    Equal-percentage time.  Reference progress maps straight to query
      progress.  It uses no motion evidence at all, which is the point: any
      method that cannot beat it is not earning its complexity.
B1    Explicit-feature nearest neighbour.  Each reference point takes its
      closest query point independently, with no ordering constraint.
B2    Constrained dynamic time warping over the same features.
====  ==========================================================================

B1 and B2 differ only in the matching algorithm.  The representation is held
fixed across all three, so a difference between them is attributable to the
constraint structure rather than to a quietly swapped feature set.

**The DTW policy below was frozen before any alignment was scored, and no
constraint was selected by looking at a downstream deviation result.** The step
pattern is Sakoe and Chiba's symmetric P=1, which bounds the local slope to the
range [1/2, 2]; without a bound, DTW is free to park one reference frame
against a long stretch of query frames and call it a match.

One thing this module deliberately does not do is name a winner. A lower DTW
cost means the sequences are closer under this feature, not that either
performance is better Tai Chi.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .features import SequenceFeatures, fill_unsupported

__all__ = [
    "AlignmentPath",
    "BAND_FRACTION",
    "DTW_POLICY",
    "STEP_PATTERN",
    "constrained_dtw",
    "equal_percentage_path",
    "nearest_neighbour_path",
    "path_diagnostics",
]

#: Sakoe-Chiba band width as a fraction of the longer sequence, applied in
#: normalized time.  Ten per cent of ~146 s is about 15 s of slack, which is
#: far more speed variation than two performances of the same form plausibly
#: show, and still a real constraint.
BAND_FRACTION = 0.10

#: (reference step, query step) with the intermediate cells each transition
#: consumes.  Symmetric P=1: every move advances the reference by at least one
#: point, so no reference frame can absorb an unbounded run of query frames.
STEP_PATTERN: tuple[tuple[int, int, tuple[tuple[int, int], ...]], ...] = (
    (1, 1, ()),
    (1, 2, ((0, 1),)),
    (2, 1, ((1, 0),)),
)

DTW_POLICY = (
    "symmetric_p1_steps=(1,1),(1,2),(2,1);"
    f"sakoe_chiba_band_fraction={BAND_FRACTION};"
    "endpoints_anchored=both;"
    "cost=masked_euclidean_alignment_feature_v1;"
    "unsupported_cells=declared_penalty"
)


@dataclass(frozen=True)
class AlignmentPath:
    """One reference-to-query correspondence."""

    method_id: str
    reference_id: str
    query_id: str
    #: Parallel index arrays into the two alignment grids.
    reference_indices: np.ndarray
    query_indices: np.ndarray
    cost_along_path: np.ndarray
    total_cost: float
    notes: str = ""

    def mapped_query_time(
        self, reference: SequenceFeatures, query: SequenceFeatures
    ) -> tuple[np.ndarray, np.ndarray]:
        """One query time per reference grid point, averaging any many-to-one.

        DTW may map one reference point to several query points. Experiment 8
        needs a single mapped time per reference point, and the mean of the
        matched interval is the neutral choice: it neither favours the earlier
        nor the later end of an expansion.
        """

        reference_seconds = reference.seconds
        query_seconds = query.seconds
        mapped = np.full(reference_seconds.size, np.nan, dtype=np.float64)
        totals = np.zeros(reference_seconds.size, dtype=np.float64)
        counts = np.zeros(reference_seconds.size, dtype=np.int64)
        for r, q in zip(
            self.reference_indices.tolist(), self.query_indices.tolist(), strict=True
        ):
            totals[r] += query_seconds[q]
            counts[r] += 1
        supported = counts > 0
        mapped[supported] = totals[supported] / counts[supported]
        return reference_seconds, mapped


def equal_percentage_path(
    reference: SequenceFeatures,
    query: SequenceFeatures,
    distance: np.ndarray,
) -> AlignmentPath:
    """B0: map elapsed reference fraction onto elapsed query fraction."""

    reference_seconds = reference.seconds
    query_seconds = query.seconds
    if reference_seconds.size == 0 or query_seconds.size == 0:
        raise ValueError("equal-percentage alignment needs two non-empty sequences")

    span = reference_seconds[-1]
    fraction = reference_seconds / span if span > 0 else np.zeros_like(reference_seconds)
    target = fraction * query_seconds[-1]
    matched = np.searchsorted(query_seconds, target).clip(0, query_seconds.size - 1)
    lower = (matched - 1).clip(0, query_seconds.size - 1)
    take_lower = np.abs(query_seconds[lower] - target) < np.abs(query_seconds[matched] - target)
    matched = np.where(take_lower, lower, matched)

    rows = np.arange(reference_seconds.size, dtype=np.int64)
    costs = distance[rows, matched]
    return AlignmentPath(
        method_id="B0_equal_percentage",
        reference_id=reference.recording_id,
        query_id=query.recording_id,
        reference_indices=rows,
        query_indices=matched.astype(np.int64),
        cost_along_path=costs,
        total_cost=float(np.nansum(costs)),
        notes="uses no motion evidence",
    )


def nearest_neighbour_path(
    reference: SequenceFeatures,
    query: SequenceFeatures,
    distance: np.ndarray,
) -> AlignmentPath:
    """B1: each reference point independently takes its closest query point."""

    rows = np.arange(distance.shape[0], dtype=np.int64)
    matched = np.nanargmin(np.where(np.isfinite(distance), distance, np.inf), axis=1)
    costs = distance[rows, matched]
    return AlignmentPath(
        method_id="B1_feature_nearest_neighbour",
        reference_id=reference.recording_id,
        query_id=query.recording_id,
        reference_indices=rows,
        query_indices=matched.astype(np.int64),
        cost_along_path=costs,
        total_cost=float(np.nansum(costs)),
        notes="no monotonicity constraint",
    )


def _band_mask(rows: int, columns: int, fraction: float) -> np.ndarray:
    """Sakoe-Chiba band expressed in normalized time, not raw index offset."""

    if fraction <= 0.0:
        return np.ones((rows, columns), dtype=bool)
    reference = np.arange(rows, dtype=np.float64) / max(rows - 1, 1)
    query = np.arange(columns, dtype=np.float64) / max(columns - 1, 1)
    return np.abs(reference[:, None] - query[None, :]) <= fraction


def constrained_dtw(
    reference: SequenceFeatures,
    query: SequenceFeatures,
    distance: np.ndarray,
    *,
    band_fraction: float = BAND_FRACTION,
    method_id: str = "B2_constrained_dtw",
) -> AlignmentPath:
    """B2: monotonic, slope-bounded, band-constrained alignment."""

    filled, _penalty = fill_unsupported(distance)
    rows, columns = filled.shape
    if rows < 2 or columns < 2:
        raise ValueError("constrained DTW needs at least two points per sequence")

    band = _band_mask(rows, columns, band_fraction)
    infinity = np.inf
    accumulated = np.full((rows, columns), infinity, dtype=np.float64)
    # Which step produced each cell, so the path can be traced without
    # recomputing comparisons that floating point might resolve differently.
    choice = np.full((rows, columns), -1, dtype=np.int8)
    accumulated[0, 0] = filled[0, 0]

    for i in range(rows):
        allowed = np.flatnonzero(band[i])
        for j in allowed:
            if i == 0 and j == 0:
                continue
            best = infinity
            taken = -1
            for index, (di, dj, intermediate) in enumerate(STEP_PATTERN):
                pi, pj = i - di, j - dj
                if pi < 0 or pj < 0:
                    continue
                previous = accumulated[pi, pj]
                if not np.isfinite(previous):
                    continue
                total = previous + filled[i, j]
                for oi, oj in intermediate:
                    total += filled[i - oi, j - oj]
                if total < best:
                    best = total
                    taken = index
            accumulated[i, j] = best
            choice[i, j] = taken

    if not np.isfinite(accumulated[rows - 1, columns - 1]):
        raise ValueError(
            "no admissible DTW path: the band and step pattern are incompatible "
            "with this length ratio"
        )

    reference_path: list[int] = []
    query_path: list[int] = []
    i, j = rows - 1, columns - 1
    while True:
        reference_path.append(i)
        query_path.append(j)
        if i == 0 and j == 0:
            break
        taken = int(choice[i, j])
        if taken < 0:
            raise ValueError("DTW backtrace reached an unreachable cell")
        di, dj, intermediate = STEP_PATTERN[taken]
        for oi, oj in intermediate:
            reference_path.append(i - oi)
            query_path.append(j - oj)
        i, j = i - di, j - dj

    reference_indices = np.asarray(reference_path[::-1], dtype=np.int64)
    query_indices = np.asarray(query_path[::-1], dtype=np.int64)
    costs = distance[reference_indices, query_indices]
    return AlignmentPath(
        method_id=method_id,
        reference_id=reference.recording_id,
        query_id=query.recording_id,
        reference_indices=reference_indices,
        query_indices=query_indices,
        cost_along_path=costs,
        total_cost=float(accumulated[rows - 1, columns - 1]),
        notes=DTW_POLICY,
    )


def path_diagnostics(
    path: AlignmentPath,
    reference: SequenceFeatures,
    query: SequenceFeatures,
) -> dict[str, float]:
    """Structural diagnostics that do not require any human anchor.

    None of these says the alignment is semantically right. They describe how
    the path behaves: how far it strays from uniform time, how much it stretches
    locally, and how concentrated the matching is.
    """

    reference_seconds = reference.seconds
    query_seconds = query.seconds
    costs = path.cost_along_path
    finite = costs[np.isfinite(costs)]

    fan_in = np.bincount(path.reference_indices, minlength=reference_seconds.size)
    fan_out = np.bincount(path.query_indices, minlength=query_seconds.size)
    matched_query = np.unique(path.query_indices).size

    mapped_reference, mapped_query = path.mapped_query_time(reference, query)
    span = mapped_reference[-1] if mapped_reference.size else 0.0
    uniform = (
        mapped_reference / span * query_seconds[-1]
        if span > 0 and query_seconds.size
        else np.zeros_like(mapped_reference)
    )
    supported = np.isfinite(mapped_query)
    departure = np.abs(mapped_query[supported] - uniform[supported])

    # Local slope over a one-second reference window: how much query time the
    # path spends per unit of reference time.
    slope = np.array([], dtype=np.float64)
    if supported.sum() > 11:
        times = mapped_reference[supported]
        values = mapped_query[supported]
        window = max(int(round(1.0 / max(np.median(np.diff(times)), 1e-9))), 2)
        if values.size > window:
            slope = (values[window:] - values[:-window]) / np.maximum(
                times[window:] - times[:-window], 1e-9
            )

    monotonic = int(np.all(np.diff(path.query_indices) >= 0))
    non_monotonic_fraction = (
        float(np.mean(np.diff(path.query_indices) < 0)) if path.query_indices.size > 1 else 0.0
    )

    return {
        "path_length": float(path.reference_indices.size),
        "total_cost": float(path.total_cost),
        "mean_cost": float(finite.mean()) if finite.size else float("nan"),
        "median_cost": float(np.median(finite)) if finite.size else float("nan"),
        "p95_cost": float(np.quantile(finite, 0.95)) if finite.size else float("nan"),
        "unsupported_cells_on_path": float(costs.size - finite.size),
        "is_monotonic": float(monotonic),
        "non_monotonic_step_fraction": non_monotonic_fraction,
        "max_reference_fan_in": float(fan_in.max()) if fan_in.size else float("nan"),
        "max_query_fan_in": float(fan_out.max()) if fan_out.size else float("nan"),
        "matched_query_points": float(matched_query),
        "query_coverage_fraction": (
            float(matched_query / query_seconds.size) if query_seconds.size else float("nan")
        ),
        "mean_absolute_departure_from_uniform_seconds": (
            float(departure.mean()) if departure.size else float("nan")
        ),
        "max_absolute_departure_from_uniform_seconds": (
            float(departure.max()) if departure.size else float("nan")
        ),
        "median_local_slope": float(np.median(slope)) if slope.size else float("nan"),
        "min_local_slope": float(slope.min()) if slope.size else float("nan"),
        "max_local_slope": float(slope.max()) if slope.size else float("nan"),
        "local_slope_iqr": (
            float(np.quantile(slope, 0.75) - np.quantile(slope, 0.25))
            if slope.size
            else float("nan")
        ),
    }


def method_agreement(
    paths: Sequence[AlignmentPath],
    reference: SequenceFeatures,
    query: SequenceFeatures,
) -> list[tuple[str, str, float, float]]:
    """Pairwise agreement between methods, in seconds of mapped query time."""

    mapped: dict[str, np.ndarray] = {}
    for path in paths:
        _times, values = path.mapped_query_time(reference, query)
        mapped[path.method_id] = values

    rows: list[tuple[str, str, float, float]] = []
    names = sorted(mapped)
    for index, first in enumerate(names):
        for second in names[index + 1 :]:
            difference = np.abs(mapped[first] - mapped[second])
            finite = difference[np.isfinite(difference)]
            rows.append(
                (
                    first,
                    second,
                    float(finite.mean()) if finite.size else float("nan"),
                    float(finite.max()) if finite.size else float("nan"),
                )
            )
    return rows
