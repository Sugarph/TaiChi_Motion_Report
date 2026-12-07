"""Opt-in research feedback: reference-relative, never a technique grade.

Old W2 residuals are reference-query. This adapter reports query-reference.
Thresholds are engineering reporting conventions, not validated technique norms.
"""
from dataclasses import replace
import numpy as np

MIN_COVERAGE = .8
MIN_DIRECTION_FRACTION = .8
ANGLE_THRESHOLD = 5.
POSITION_THRESHOLD = .05


def right_arm_excluded(sequence):
    # Right elbow, right shoulder angles; right elbow/wrist x,y positions.
    # Hip uses shoulder/hip/knee and is unaffected by elbow/wrist perturbations.
    keep = np.array([i for i in range(24) if i not in (1, 3, 10, 11, 14, 15)])
    if sequence.values.shape[1] != 24:
        raise ValueError('expected the frozen 24 explicit features')
    return replace(sequence, values=sequence.values[:, keep],
                   support=sequence.support[:, keep],
                   labels=tuple(sequence.labels[i] for i in keep))


def rotate_forearm(coordinates, delta_degrees):
    """Change projected right elbow interior angle, preserve forearm length.

    Clamp to 5..175 degrees; evaluation truth is recomputed geometry, not the
    requested delta when clamping occurs. Missing coordinates stay missing.
    """
    out = coordinates.copy()
    u = coordinates[:, 12] - coordinates[:, 14]
    v = coordinates[:, 16] - coordinates[:, 14]
    lengths = np.linalg.norm(v, axis=1)
    ulength = np.linalg.norm(u, axis=1)
    valid = np.isfinite(u).all(axis=1) & np.isfinite(v).all(axis=1) & (lengths > 1e-9) & (ulength > 1e-9)
    cross = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
    angle = np.arctan2(np.abs(cross), np.sum(u*v, axis=1))
    desired = np.clip(angle + np.deg2rad(delta_degrees), np.deg2rad(5), np.deg2rad(175))
    direction = np.arctan2(u[:, 1], u[:, 0]) + np.where(cross < 0, -1, 1)*desired
    out[valid, 16] = coordinates[valid, 14] + lengths[valid, None]*np.column_stack([np.cos(direction[valid]), np.sin(direction[valid])])
    return out


def make_control(source, family, amount=0., seed=20261028):
    """Pose-space interventions with source-index truth kept outside matching."""
    t = source.seconds
    qt = t.copy()
    xy = source.coordinates.copy()
    if family in ('slower', 'combined'):
        qt = t*1.2
    elif family == 'faster':
        qt = t*.8
    elif family == 'nonuniform':
        qt = t + .08*t[-1]*np.sin(2*np.pi*t/t[-1])
    if family in ('elbow', 'combined'):
        xy = rotate_forearm(xy, amount)
    elif family == 'wrist_y':
        xy[:, 16, 1] += amount
    elif family == 'range':
        center = np.nanmedian(xy[:, 16, 1])
        xy[:, 16, 1] = center + amount*(xy[:, 16, 1]-center)
    elif family == 'missing':
        xy[(t >= .35*t[-1]) & (t <= .65*t[-1]), 16] = np.nan
    elif family == 'jitter':
        xy[:, 16] += np.random.default_rng(seed).normal(0, amount, (len(t), 2))
    elif family == 'outlier':
        xy[np.abs(t-.5*t[-1]) < .15, 16, 1] += amount
    elif family not in ('identity', 'slower', 'faster', 'nonuniform', 'elbow', 'combined'):
        raise ValueError('unknown control family')
    stamps = np.rint(qt*1e9).astype('int64')
    if np.any(np.diff(stamps) <= 0):
        raise ValueError('control clock must increase')
    return replace(source, recording_id=source.recording_id+'_query',
                   timestamps_ns=stamps, coordinates=xy), qt


def signed_summary(values, weights, duration, threshold):
    values, weights = np.asarray(values), np.asarray(weights)
    keep = (weights > 0) & np.isfinite(values)
    total = float(weights[keep].sum())
    out = dict(signed_mean=None, absolute_mean=None, positive_fraction=None,
               negative_fraction=None, direction='unavailable', supported_seconds=total,
               coverage=total/duration if duration > 0 else 0., threshold=threshold)
    if total:
        v, w = values[keep], weights[keep]
        positive = float(w[v > threshold].sum()/total)
        negative = float(w[v < -threshold].sum()/total)
        out.update(signed_mean=float(np.dot(v, w)/total), absolute_mean=float(np.dot(np.abs(v), w)/total),
                   positive_fraction=positive, negative_fraction=negative,
                   direction='positive' if positive >= MIN_DIRECTION_FRACTION else
                   'negative' if negative >= MIN_DIRECTION_FRACTION else 'mixed_or_small')
    return out


def feedback_status(summaries):
    if any(s.get('backwards_steps', 0) or s.get('raw_backward_joins', 0) for s in summaries):
        return 'invalid_correspondence'
    if not summaries or any(s['coverage'] < MIN_COVERAGE or s['signed_mean'] is None for s in summaries):
        return 'insufficient_observations'
    means = [s['signed_mean'] for s in summaries]
    if len({s['direction'] for s in summaries}) != 1 or max(means)-min(means) > summaries[0]['threshold']:
        return 'alignment_sensitive'
    if summaries[0]['direction'] == 'mixed_or_small':
        return 'no_persistent_direction'
    return 'stable_under_tested_maps' if len(summaries) > 1 else 'persistent_under_this_map'


def interval_timing(times, mapped, valid, continuous_edges=None):
    times, mapped, valid = np.asarray(times), np.asarray(mapped), np.asarray(valid, bool)
    out = dict(duration_ratio=None, reference_duration=None, query_duration=None, timing_status='unsupported')
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        return out
    dt = np.diff(times)
    edges = valid[:-1] & valid[1:] & np.isfinite(mapped[:-1]) & np.isfinite(mapped[1:])
    if continuous_edges is not None:
        edges &= np.asarray(continuous_edges, bool)
    coverage = float(dt[edges].sum()/(times[-1]-times[0]))
    if not valid[[0, -1]].all() or not np.isfinite(mapped[[0, -1]]).all() or coverage < MIN_COVERAGE:
        return out
    finite_mapped = mapped[np.isfinite(mapped)]
    if np.any(np.diff(finite_mapped) < -1e-9) or mapped[-1] <= mapped[0]:
        out['timing_status'] = 'nonforward_mapping'
        return out
    rd, qd = float(times[-1]-times[0]), float(mapped[-1]-mapped[0])
    out.update(duration_ratio=qd/rd, reference_duration=rd, query_duration=qd,
               timing_status='descriptive_endpoint_ratio')
    return out
