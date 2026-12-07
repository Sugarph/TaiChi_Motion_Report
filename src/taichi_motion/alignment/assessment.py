"""Interpretable component measurements, never a technique grade.

Correspondence is supplied, not inferred or declared correct here. The mapped
query span is a descriptive mapping span, not a reviewed movement duration.
"""
from __future__ import annotations
import numpy as np
from . import segment_motion as sm
from .deviation import ASSESSMENT_FEATURES


def assess_mapping(reference, query, times, mapped, scopes, start, end, *, final=False):
    """Measure one interval under one mapping, retaining feature-specific support."""
    t = np.asarray(times, dtype=float)
    mapped = np.asarray(mapped, dtype=float)
    scopes = np.asarray(scopes)
    if (t.ndim != 1 or len(t) < 2 or mapped.shape != t.shape or scopes.shape != t.shape
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not np.isfinite([start, end]).all() or end <= start):
        raise ValueError('invalid assessment grid or interval')
    m = sm.measure(reference, query, t, mapped, scopes)
    components = []
    for j, feature in enumerate(ASSESSMENT_FEATURES):
        w = sm.duration_weights(t, m.valid[:, j], m.edges[:, j], start, end, final=final)
        row = sm.summarize(t, m.difference[:, j], w, end-start)
        keep = (w > 0) & m.valid[:, j]
        for axis, name in enumerate(['x', 'y']):
            row['mean_signed_'+name] = (float(np.dot(w[keep], m.residual[keep, j, axis])/w[keep].sum())
                if keep.any() and (j >= 8 or axis == 0) else None)
        row.update(feature=feature, unit='degrees' if j < 8 else reference.coordinate_space,
            assessment_status='descriptive_only' if row['eligible'] else 'insufficient_observation_support')
        components.append(row)
    in_interval = sm.interval_mask(t, start, end, final=final) & np.isfinite(mapped)
    mapped_values = mapped[in_interval]
    return dict(reference_duration_seconds=float(end-start),
        mapped_query_span_seconds=float(np.ptp(mapped_values)) if len(mapped_values) >= 2 else None,
        correspondence_status='unreviewed', technique_quality='not_scored', components=components)
