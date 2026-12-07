"""Conservative, move-only refinement of frozen S3 cuts; no semantic claims."""
from __future__ import annotations

import numpy as np


def refine_cuts(seconds, boundaries, evidence, *, window=.75, quantile=.8,
                minimum_spacing=2., gap_multiple=3., short_edge_policy="reject"):
    """Return same-count cut indices and decisions for interior cuts.

    Evidence is finite only where all required arm derivatives are supported.
    Equal peaks prefer the nearest native sample, then the earlier one. Reject
    all moved members of a spacing conflict simultaneously, then recheck; never
    prune a baseline cut to accommodate a proposal. The default rejects any
    short baseline interval. Opt-in ``short_edge_policy="lock"`` preserves short
    opening/ending intervals exactly by locking their adjacent cuts; short
    interior intervals still fail. No cropping or minimum-spacing relaxation.
    """
    if short_edge_policy not in ('reject', 'lock'):
        raise ValueError('unknown short edge policy')
    t = np.asarray(seconds, dtype=float)
    raw = np.asarray(boundaries)
    s = np.asarray(evidence, dtype=float)
    if (t.ndim != 1 or len(t) < 2 or s.shape != t.shape
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or raw.ndim != 1 or len(raw) < 2
            or not np.issubdtype(raw.dtype, np.integer)
            or raw[0] != 0 or raw[-1] != len(t)-1 or np.any(np.diff(raw) <= 0)
            or not np.isfinite([window, quantile, minimum_spacing, gap_multiple]).all()
            or window < 0 or not 0 <= quantile <= 1 or minimum_spacing <= 0
            or gap_multiple <= 0):
        raise ValueError('invalid refinement input or settings')
    b = raw.astype(int, copy=True)
    short = np.diff(t[b]) < minimum_spacing-1e-9
    if np.any(short) and short_edge_policy == 'reject':
        raise ValueError('baseline violates minimum spacing')
    if short_edge_policy == 'lock' and np.any(short[1:-1]):
        raise ValueError('baseline has short interior interval')
    locked = {}
    if short_edge_policy == 'lock' and len(b) > 2:
        if short[0]: locked[1] = 'locked_short_opening'
        if short[-1]:
            k = len(b)-2
            locked[k] = ('locked_short_opening_and_ending' if k in locked
                         else 'locked_short_ending')
    finite = s[np.isfinite(s)]
    threshold = float(np.quantile(finite, quantile)) if finite.size else np.nan
    gap_limit = gap_multiple * np.median(np.diff(t))
    result, decisions = b.copy(), []
    for k, anchor in enumerate(b[1:-1], 1):
        candidates = np.flatnonzero((np.abs(t-t[anchor]) <= window+1e-12) & np.isfinite(s))
        proposed = int(anchor)
        reason = 'weak_or_flat'
        if k in locked:
            reason = locked[k]
        elif candidates.size and np.ptp(s[candidates]) > 1e-12:
            best = sorted(candidates, key=lambda i: (-s[i], round(abs(t[i]-t[anchor]), 12), i))[0]
            if s[best] > 0 and s[best] >= threshold:
                proposed = int(best)
                lo, hi = sorted([int(anchor), proposed])
                supported = np.isfinite(s[lo:hi+1]).all() and np.all(np.diff(t[lo:hi+1]) <= gap_limit)
                reason = 'moved' if proposed != anchor else 'already_supported'
                if not supported:
                    reason = 'unsupported_path'
                else:
                    result[k] = proposed
        decisions.append(dict(boundary_number=k, original_index=int(anchor),
            proposed_index=proposed, final_index=int(result[k]), reason=reason,
            threshold=threshold))
    while True:
        conflicts = np.flatnonzero((np.diff(t[result]) < minimum_spacing-1e-9) & ~short)
        rejected = {k for j in conflicts for k in (j, j+1)
                    if 0 < k < len(b)-1 and result[k] != b[k]}
        if not rejected:
            break
        for k in rejected:
            result[k] = b[k]
            decisions[k-1].update(final_index=int(b[k]), reason='spacing_conflict')
    return result, decisions
