"""E8B support-aware aggregation of unchanged E8 projected measurements.

No correspondence is inferred here. Supplied mappings are never modified.
"""
from dataclasses import dataclass

import numpy as np

from .deviation import (
    GAP_TOLERANCE_MULTIPLE, DeviationInputs, _sample_at, compare_under_alignment,
)

TIME_ROUNDING = 0.5e-6


@dataclass(frozen=True)
class Measurement:
    mapped: np.ndarray
    reference: np.ndarray  # n,16,2; angle occupies axis 0
    query: np.ndarray
    residual: np.ndarray
    difference: np.ndarray
    valid: np.ndarray
    edges: np.ndarray
    reason: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alpha: np.ndarray


def feature_values(inputs):
    out = np.zeros((len(inputs.seconds), 16, 2))
    out[:, :8, 0] = inputs.angles_deg
    out[:, 8:] = inputs.trajectories
    return out


def native_continuity(inputs, times):
    """Check all native observations traversed by every grid edge, per feature."""
    native = inputs.seconds
    finite = np.isfinite(feature_values(inputs)).all(axis=2)
    out = np.zeros((max(len(times)-1, 0), 16), bool)
    gap = GAP_TOLERANCE_MULTIPLE * inputs.median_interval
    for i, (a, b) in enumerate(zip(times[:-1], times[1:])):
        if not np.isfinite(a+b) or b < a or a < native[0] or b > native[-1]:
            continue
        lo = max(0, np.searchsorted(native, a, side='right')-1)
        hi = min(len(native)-1, np.searchsorted(native, b, side='left'))
        if np.any(np.diff(native[lo:hi+1]) > gap):
            continue
        out[i] = finite[lo:hi+1].all(axis=0)
    return out


def measure(reference: DeviationInputs, query: DeviationInputs, times, mapped, scopes):
    """Reuse E8 geometry/sampling; add per-feature continuity and trace values."""
    times, mapped = np.asarray(times), np.asarray(mapped)
    d = compare_under_alignment('E8B', reference, query, times, mapped)
    ra, rp, rok = _sample_at(reference, times)
    qa, qp, qok = _sample_at(query, mapped)
    rv, qv = np.zeros((len(times), 16, 2)), np.zeros((len(times), 16, 2))
    rv[:, :8, 0], rv[:, 8:] = ra, rp
    qv[:, :8, 0], qv[:, 8:] = qa, qp
    residual = rv-qv
    difference = np.column_stack((np.abs(d.angle_residual), d.trajectory_magnitude))
    valid = np.isfinite(difference)
    reason = np.full(valid.shape, 'available', dtype='U80')
    reason[~valid] = 'missing_feature'
    reason[~rok, :] = 'reference_gap_or_outside'
    reason[~qok, :] = 'query_gap_or_outside'
    reason[~np.isfinite(mapped), :] = 'mapping_unavailable'
    edges = native_continuity(reference, times) & native_continuity(query, mapped)
    edges &= valid[:-1] & valid[1:]
    edges &= (np.diff(np.asarray(scopes)) == 0)[:, None]
    upper = np.searchsorted(query.seconds, mapped, side='left').clip(1, len(query.seconds)-1)
    lower = upper-1
    alpha = (mapped-query.seconds[lower])/(query.seconds[upper]-query.seconds[lower])
    return Measurement(mapped.copy(), rv, qv, residual, difference, valid, edges,
                       reason, lower, upper, alpha)


def common_support(validities, edges):
    valid = np.logical_and.reduce(validities)
    edge = np.logical_and.reduce(edges) & valid[:-1] & valid[1:]
    return valid, edge


def interval_mask(times, start, end, *, final=False):
    # Published boundaries and elapsed CSV times have six decimal places.
    rounded = np.round(times, 6)
    return (rounded >= start) & (rounded <= end if final else rounded < end)


def duration_weights(times, valid, edges, start, end, *, final=False):
    times = np.asarray(times, float)
    inside = interval_mask(times, start, end, final=final) & valid
    allowed = edges & inside[:-1] & inside[1:]
    # Clip nanosecond times to six-decimal interval limits only for integration.
    # This resolves rounding, not mapping repair; source times stay unchanged.
    lengths = np.maximum(0, np.minimum(times[1:], end)-np.maximum(times[:-1], start))
    lengths = np.where(allowed, lengths, 0.)
    weights = np.zeros(len(times))
    weights[:-1] += lengths/2
    weights[1:] += lengths/2
    return weights


def summarize(times, values, weights, duration):
    selected = (weights > 0) & np.isfinite(values)
    v, w = np.asarray(values)[selected], weights[selected]
    total = float(w.sum())
    numerator = float(np.dot(v, w)) if total else 0.
    return dict(weighted_numerator=numerator, supported_seconds=total,
                coverage=total/duration if duration else 0.,
                mean_absolute=numerator/total if total else None,
                median=float(np.median(v)) if total else None,
                p95=float(np.quantile(v, .95)) if total else None,
                maximum=float(v.max()) if total else None,
                maximum_at_seconds=float(np.asarray(times)[selected][np.argmax(v)]) if total else None,
                sample_count=int(selected.sum()), eligible=bool(total/duration >= .8) if duration else False)


def validate_mapping(rows, direction, condition, seed):
    expected = ('full_sequence', direction, condition, 'T1_local_tcc_dtw', str(seed))
    keys = ('stage', 'direction_id', 'condition_id', 'method_id', 'seed')
    if not rows or any(tuple(row[k] for k in keys) != expected for row in rows):
        raise ValueError('mapping identity mismatch')
    frames = [int(row['reference_source_frame']) for row in rows]
    stamps = [int(row['reference_bag_timestamp_ns']) for row in rows]
    if len(set(frames)) != len(frames) or np.any(np.diff(stamps) <= 0):
        raise ValueError('duplicate or unordered mapping reference identity')
    return np.asarray(frames), np.asarray(stamps)
