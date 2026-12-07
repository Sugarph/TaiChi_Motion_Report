"""Reporting-only coverage: intersect mapped forward spans with query support."""

import numpy as np


def supported_query_coverage(mapped, observed, query_seconds, query_usable):
    g = np.asarray(mapped, float)
    obs = np.asarray(observed, bool)
    q = np.asarray(query_seconds, float)
    usable = np.asarray(query_usable, bool)
    valid = (
        obs[:-1]
        & obs[1:]
        & np.isfinite(g[:-1])
        & np.isfinite(g[1:])
        & (np.diff(g) >= 0)
    )
    spans = sorted(zip(g[:-1][valid], g[1:][valid]))
    merged = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    supported = usable[:-1] & usable[1:]
    query_spans = list(zip(q[:-1][supported], q[1:][supported]))
    denominator = float(np.diff(q)[supported].sum())
    numerator = sum(
        max(0.0, min(hi, b) - max(lo, a)) for lo, hi in merged for a, b in query_spans
    )
    assert numerator <= denominator + 1e-8
    return dict(
        query_observed_forward_union_seconds=float(numerator),
        query_observed_support_seconds=denominator,
        query_observed_support_coverage=float(numerator / denominator)
        if denominator
        else np.nan,
    )
