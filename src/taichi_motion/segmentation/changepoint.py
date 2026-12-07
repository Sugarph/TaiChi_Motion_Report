"""Two change-point algorithm families, adapted from the reviewed literature.

Both are unsupervised, deterministic, and need no labels -- which is what makes
them usable here, since this project has no ground-truth segmentation and no
intention of inventing one.

``pelt``
    Killick, Fearnhead and Eckley (2012), "Optimal detection of changepoints
    with a linear computational cost", *Journal of the American Statistical
    Association* 107(500):1590-1598.  Exact minimisation of a penalised
    segment-cost objective, with a pruning rule that discards candidate change
    points which can never again be optimal.  Adapted here with a
    change-in-mean (L2) cost over a multivariate signal.

``kernel_segmentation``
    Harchaoui and Cappe (2007), "Retrospective multiple change-point estimation
    with kernels", *IEEE Workshop on Statistical Signal Processing*, applied to
    video as Kernel Temporal Segmentation by Potapov, Douze, Harchaoui and
    Schmid (2014), "Category-Specific Video Summarization", *ECCV 2014*.
    Dynamic programming over within-segment kernel scatter, so a boundary can
    be found where the *distribution* of the signal changes even though its
    mean does not.

The two differ in what they can see, which is the reason for running both. PELT
with an L2 cost finds shifts in the mean vector. The kernel method finds
changes in the whole distribution -- a limb that starts oscillating around the
same average position registers for the kernel method and not for PELT.

Both accept a minimum segment length in samples and never place a boundary at
the sequence endpoints, so a returned boundary is always interior and every
segment is at least the declared length.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "KERNEL_CITATION",
    "KERNEL_PENALTY_WEIGHT",
    "PELT_CITATION",
    "PELT_PENALTY_KAPPA",
    "kernel_segmentation",
    "median_heuristic_bandwidth",
    "pelt",
    "robust_variance",
    "rbf_gram",
]

#: Frozen penalty multiplier for PELT: beta = kappa * d * log(n) * sigma^2.
#: kappa = 1 is the BIC/SIC-standard choice, and on a synthetic 8-dimensional
#: signal with eleven planted mean steps every value in [0.5, 8] recovers all
#: eleven exactly -- so the frozen value sits mid-plateau, not on a cliff.
#: Calibrated on synthetic ground truth before either recording was segmented.
PELT_PENALTY_KAPPA = 1.0

#: Frozen penalty weight for the kernel method.  The same synthetic mean-step
#: signal is recovered exactly for every weight in [0.5, 10].  The value 2.0 is
#: taken rather than 1.0 because of a second synthetic case: on a pure variance
#: change with no mean shift, weight 1.0 fragments the noisy half into twelve
#: segments while every weight in [2, 20] returns the single correct boundary.
KERNEL_PENALTY_WEIGHT = 2.0

PELT_CITATION = (
    "Killick, R., Fearnhead, P. and Eckley, I.A. (2012). Optimal detection of "
    "changepoints with a linear computational cost. Journal of the American "
    "Statistical Association 107(500):1590-1598."
)
KERNEL_CITATION = (
    "Harchaoui, Z. and Cappe, O. (2007). Retrospective multiple change-point "
    "estimation with kernels. IEEE Workshop on Statistical Signal Processing; "
    "applied as Kernel Temporal Segmentation in Potapov, D., Douze, M., "
    "Harchaoui, Z. and Schmid, C. (2014). Category-Specific Video "
    "Summarization. ECCV 2014."
)


def robust_variance(signal: np.ndarray) -> float:
    """Noise variance estimated from successive differences.

    A plain variance over the whole signal would be dominated by the very
    changes the segmentation is meant to find, which would inflate the penalty
    and suppress real boundaries.  Successive differences see mostly noise, and
    the median absolute difference resists the occasional genuine jump.
    """

    values = np.atleast_2d(np.asarray(signal, dtype=np.float64))
    if values.ndim == 1:  # pragma: no cover - atleast_2d makes this unreachable
        values = values[:, None]
    if values.shape[0] < 2:
        return 1.0
    differences = np.abs(np.diff(values, axis=0))
    finite = differences[np.isfinite(differences)]
    if finite.size == 0:
        return 1.0
    # 1.4826 rescales a median absolute deviation to a Gaussian sigma; the
    # factor of two accounts for differencing two independent samples.
    sigma = 1.4826 * float(np.median(finite)) / np.sqrt(2.0)
    return max(sigma**2, 1e-12)


def _l2_cost_tables(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    total = np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    square = np.concatenate([[0.0], np.cumsum((values**2).sum(axis=1))])
    return total, square


def _segment_cost(
    total: np.ndarray, square: np.ndarray, start: int, stop: int
) -> float:
    """Sum of squared deviations from the segment mean, over all dimensions."""

    length = stop - start
    if length <= 0:
        return 0.0
    sums = total[stop] - total[start]
    return float(square[stop] - square[start] - (sums**2).sum() / length)


def pelt(
    signal: np.ndarray,
    *,
    penalty: float,
    minimum_size: int = 2,
) -> list[int]:
    """Exact penalised segmentation with pruning; returns interior boundaries.

    ``penalty`` is the fixed cost of adding one change point.  Larger values
    buy fewer boundaries; the caller owns that choice and must freeze it.

    The pruning rule uses ``K = 0``, which is valid because the L2 cost here is
    subadditive: splitting a segment never increases the total cost.
    """

    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    count = values.shape[0]
    minimum_size = max(int(minimum_size), 1)
    if count < 2 * minimum_size:
        return []

    total, square = _l2_cost_tables(values)
    best = np.full(count + 1, np.inf)
    best[0] = -penalty
    previous = np.zeros(count + 1, dtype=np.int64)
    candidates: list[int] = [0]

    for stop in range(minimum_size, count + 1):
        surviving: list[int] = []
        best_cost = np.inf
        best_start = 0
        for start in candidates:
            if stop - start < minimum_size:
                # Too short to close here, but it may still be optimal later,
                # so it must survive pruning rather than being discarded.
                surviving.append(start)
                continue
            cost = best[start] + _segment_cost(total, square, start, stop) + penalty
            if cost < best_cost:
                best_cost, best_start = cost, start
            surviving.append(start)
        if not np.isfinite(best_cost):
            continue
        best[stop] = best_cost
        previous[stop] = best_start

        # Killick et al.'s pruning: a start that already costs more than the
        # optimum here can never be the optimal last change point again.
        candidates = [
            start
            for start in surviving
            if stop - start < minimum_size
            or best[start] + _segment_cost(total, square, start, stop) <= best[stop]
        ]
        if stop - minimum_size >= 0 and (stop not in candidates):
            candidates.append(stop)

    boundaries: list[int] = []
    position = count
    while position > 0:
        start = int(previous[position])
        if start > 0:
            boundaries.append(start)
        if start == position:  # pragma: no cover - defensive
            break
        position = start
    return sorted(boundaries)


def median_heuristic_bandwidth(signal: np.ndarray, *, sample_limit: int = 400) -> float:
    """RBF bandwidth from the median pairwise distance.

    The median heuristic is a declared convention, not a fitted parameter: it
    puts the kernel on the scale of the data so that a bandwidth chosen for one
    recording means the same thing in another.  It is computed per recording
    and reported, so the choice stays visible.
    """

    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    count = values.shape[0]
    if count < 2:
        return 1.0
    step = max(count // sample_limit, 1)
    sample = values[::step]
    differences = sample[:, None, :] - sample[None, :, :]
    distances = np.sqrt((differences**2).sum(axis=2))
    upper = distances[np.triu_indices(sample.shape[0], k=1)]
    finite = upper[np.isfinite(upper) & (upper > 0)]
    return float(np.median(finite)) if finite.size else 1.0


def rbf_gram(signal: np.ndarray, bandwidth: float) -> np.ndarray:
    """Gaussian Gram matrix of one signal against itself."""

    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    squared = (
        (values**2).sum(axis=1)[:, None]
        + (values**2).sum(axis=1)[None, :]
        - 2.0 * values @ values.T
    )
    scale = max(float(bandwidth), 1e-12)
    return np.exp(-np.maximum(squared, 0.0) / (2.0 * scale**2))


def _scatter_table(gram: np.ndarray) -> np.ndarray:
    """``scatter[a, b]`` = within-segment kernel scatter of ``[a, b)``."""

    count = gram.shape[0]
    cumulative = np.zeros((count + 1, count + 1), dtype=np.float64)
    cumulative[1:, 1:] = gram.cumsum(axis=0).cumsum(axis=1)
    diagonal = np.concatenate([[0.0], np.cumsum(np.diag(gram))])

    starts = np.arange(count + 1)
    a = starts[:, None]
    b = starts[None, :]
    # Sum of the Gram sub-block [a, b) x [a, b), by inclusion-exclusion on the
    # 2-D cumulative sum.
    block = cumulative[b, b] - cumulative[a, b] - cumulative[b, a] + cumulative[a, a]

    lengths = (b - a).astype(np.float64)
    diagonal_sum = diagonal[b] - diagonal[a]
    with np.errstate(invalid="ignore", divide="ignore"):
        scatter = diagonal_sum - np.where(lengths > 0, block / np.maximum(lengths, 1.0), 0.0)
    scatter = np.where(lengths > 0, scatter, 0.0)
    return np.maximum(scatter, 0.0)


def kernel_segmentation(
    signal: np.ndarray,
    *,
    penalty_weight: float = 1.0,
    minimum_size: int = 2,
    maximum_changepoints: int | None = None,
    bandwidth: float | None = None,
) -> tuple[list[int], dict[str, float]]:
    """Kernel change-point segmentation with a penalised model order.

    Returns the interior boundaries and a diagnostic mapping.  The number of
    change points is selected, not supplied: for each candidate count the
    dynamic program finds the optimal placement, and the count minimising

        J(m) / J(0)  +  weight * (m / 2n) * (log(n / m) + 1)

    is taken.  That penalty form follows the Kernel Temporal Segmentation
    implementation accompanying Potapov et al. (2014); ``weight`` is the one
    free knob and the caller must freeze it.
    """

    values = np.asarray(signal, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    count = values.shape[0]
    minimum_size = max(int(minimum_size), 1)
    if count < 2 * minimum_size:
        return [], {"selected_changepoints": 0.0, "bandwidth": float("nan")}

    scale = median_heuristic_bandwidth(values) if bandwidth is None else float(bandwidth)
    gram = rbf_gram(values, scale)
    scatter = _scatter_table(gram)

    ceiling = count // minimum_size - 1
    if maximum_changepoints is not None:
        ceiling = min(ceiling, int(maximum_changepoints))
    ceiling = max(ceiling, 0)

    baseline = float(scatter[0, count])
    if baseline <= 0.0:
        return [], {"selected_changepoints": 0.0, "bandwidth": scale, "baseline_scatter": 0.0}

    # ``table[m][t]`` is the best total scatter of [0, t) split by m boundaries.
    infinity = np.inf
    table = [np.full(count + 1, infinity)]
    table[0][:] = scatter[0, : count + 1]
    table[0][:minimum_size] = infinity
    choice: list[np.ndarray] = [np.zeros(count + 1, dtype=np.int64)]

    for order in range(1, ceiling + 1):
        previous = table[order - 1]
        current = np.full(count + 1, infinity)
        taken = np.zeros(count + 1, dtype=np.int64)
        for stop in range(minimum_size * (order + 1), count + 1):
            highest = stop - minimum_size
            lowest = minimum_size * order
            if highest < lowest:
                continue
            starts = np.arange(lowest, highest + 1)
            totals = previous[starts] + scatter[starts, stop]
            best = int(np.argmin(totals))
            if np.isfinite(totals[best]):
                current[stop] = totals[best]
                taken[stop] = starts[best]
        table.append(current)
        choice.append(taken)

    best_order = 0
    best_score = 1.0  # J(0)/J(0) with a zero penalty
    scores: dict[int, float] = {0: best_score}
    for order in range(1, ceiling + 1):
        value = table[order][count]
        if not np.isfinite(value):
            continue
        penalty = penalty_weight * (order / (2.0 * count)) * (np.log(count / order) + 1.0)
        score = value / baseline + penalty
        scores[order] = float(score)
        if score < best_score:
            best_score, best_order = score, order

    boundaries: list[int] = []
    position = count
    for order in range(best_order, 0, -1):
        start = int(choice[order][position])
        boundaries.append(start)
        position = start
    boundaries = sorted(b for b in boundaries if 0 < b < count)

    return boundaries, {
        "selected_changepoints": float(best_order),
        "bandwidth": float(scale),
        "baseline_scatter": baseline,
        "selected_score": float(best_score),
        "maximum_changepoints_considered": float(ceiling),
    }
