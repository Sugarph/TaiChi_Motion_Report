"""Timing evaluation with explicit truth and prediction availability.

These metrics measure correspondence, never technique quality. Missing values
stay missing. Interpolation requires two adjacent supported samples and never
extrapolates; holes must be represented on the complete input grid.
"""

from dataclasses import dataclass
import numpy as np

CHANGE_TOLERANCE_SECONDS = 1e-6
WITHIN_SECONDS = (0.2, 0.5, 1.0)


@dataclass(frozen=True)
class TimingTruth:
    lower: np.ndarray
    upper: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        lo, hi, valid = (
            np.asarray(self.lower, float),
            np.asarray(self.upper, float),
            np.asarray(self.valid, bool),
        )
        if lo.ndim != 1 or hi.shape != lo.shape or valid.shape != lo.shape:
            raise ValueError("truth arrays must share a one-dimensional grid")
        if np.any(valid & (~np.isfinite(lo) | ~np.isfinite(hi) | (lo > hi))):
            raise ValueError("valid truth must have finite ordered interval bounds")
        object.__setattr__(self, "lower", lo.copy())
        object.__setattr__(self, "upper", hi.copy())
        object.__setattr__(self, "valid", valid.copy())

    @classmethod
    def point(cls, values):
        values = np.asarray(values, float)
        return cls(values, values, np.isfinite(values))


def interpolate_supported(times, values, targets, valid=None):
    times, values, targets = (np.asarray(x, float) for x in (times, values, targets))
    if (
        times.ndim != 1
        or values.shape != times.shape
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("map grid must be finite and strictly increasing")
    supported = np.isfinite(values)
    if valid is not None:
        valid = np.asarray(valid, bool)
        if valid.shape != times.shape:
            raise ValueError("support mask must match grid")
        supported &= valid
    out = np.full(targets.shape, np.nan)
    for idx in np.ndindex(targets.shape):
        t = targets[idx]
        if not np.isfinite(t) or not len(times) or t < times[0] or t > times[-1]:
            continue
        right = int(np.searchsorted(times, t))
        if right < len(times) and times[right] == t:
            if supported[right]:
                out[idx] = values[right]
        elif 0 < right < len(times) and supported[right - 1] and supported[right]:
            fraction = (t - times[right - 1]) / (times[right] - times[right - 1])
            out[idx] = values[right - 1] + fraction * (
                values[right] - values[right - 1]
            )
    return out


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else float("nan")


def error_statistics(errors, prefix):
    values = np.asarray(errors, float)
    values = values[np.isfinite(values)]
    return {
        prefix + "_mae_seconds": float(values.mean()) if values.size else float("nan"),
        prefix + "_p95_seconds": float(np.quantile(values, 0.95))
        if values.size
        else float("nan"),
        prefix + "_max_seconds": float(values.max()) if values.size else float("nan"),
    }


def timing_metrics(mapped, truth, observed=None):
    mapped = np.asarray(mapped, float)
    if mapped.shape != truth.lower.shape:
        raise ValueError("truth must match the full reference grid")
    observed = (
        np.ones(mapped.shape, bool) if observed is None else np.asarray(observed, bool)
    )
    if observed.shape != mapped.shape:
        raise ValueError("observation mask must match reference grid")
    available = truth.valid & np.isfinite(mapped)
    errors = np.maximum(np.maximum(truth.lower - mapped, mapped - truth.upper), 0.0)
    n, k = int(truth.valid.sum()), int(available.sum())
    out = {
        "truth_points": n,
        "available_truth_points": k,
        "observed_truth_points": int((available & observed).sum()),
        "truth_prediction_availability": _ratio(k, n),
    }
    out.update(error_statistics(errors[available], "timing"))
    out.update(error_statistics(errors[available & observed], "observed_timing"))
    for threshold in WITHIN_SECONDS:
        successes = int((available & (errors <= threshold + 1e-12)).sum())
        out[f"within_{threshold:.1f}_all_truth"] = _ratio(successes, n)
        out[f"within_{threshold:.1f}_available"] = _ratio(successes, k)
    return out


def mapping_change(mapped, baseline):
    mapped, baseline = np.asarray(mapped, float), np.asarray(baseline, float)
    if mapped.shape != baseline.shape:
        raise ValueError("map contrast requires the same full reference grid")
    common = np.isfinite(mapped) & np.isfinite(baseline)
    delta = np.abs(mapped[common] - baseline[common])
    return {
        "change_compared_points": int(common.sum()),
        "change_fraction": _ratio(
            int((delta > CHANGE_TOLERANCE_SECONDS).sum()), len(delta)
        ),
        "change_at_least_0.2_seconds_fraction": _ratio(
            int((delta >= 0.2 - 1e-12).sum()), len(delta)
        ),
        **error_statistics(delta, "change"),
    }


def paired_timing_metrics(maps, truth):
    """Declared alternatives on shared available truth; retain own denominators."""
    if not maps:
        raise ValueError("paired comparison requires at least one declared map")
    for mapped in maps.values():
        if np.asarray(mapped).shape != truth.lower.shape:
            raise ValueError("paired maps must share the truth grid")
    common = truth.valid.copy()
    for mapped in maps.values():
        common &= np.isfinite(mapped)
    paired_truth = TimingTruth(truth.lower, truth.upper, common)
    out = {}
    for name, mapped in maps.items():
        own = timing_metrics(mapped, truth)
        paired = timing_metrics(mapped, paired_truth)
        out[name] = own | {
            "paired_common_points": int(common.sum()),
            "paired_timing_mae_seconds": paired["timing_mae_seconds"],
            "paired_timing_p95_seconds": paired["timing_p95_seconds"],
            "paired_timing_max_seconds": paired["timing_max_seconds"],
        }
    return out


def supported_duration(seconds, mask):
    seconds, mask = np.asarray(seconds, float), np.asarray(mask, bool)
    if seconds.shape != mask.shape:
        raise ValueError("duration mask must match grid")
    return float(np.diff(seconds)[mask[:-1] & mask[1:]].sum())
