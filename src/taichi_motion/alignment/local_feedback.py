"""Opt-in local reference-relative reporting on a frozen 5 Hz map family.

Bins use actual neighboring-time midpoints clipped to the parent S3 interval.
The native terminal partial step is retained; outer bin edges extend by 0.1 s. Episode means are
ranges of constituent window means, not an independent episode remeasurement.
No correspondence or supplied arrays are repaired or modified.
"""
import numpy as np

from . import segment_motion as sm
from .reference_feedback import (
    signed_summary, feedback_status, MIN_COVERAGE, MIN_DIRECTION_FRACTION,
)

_ACCEPTED = {'stable_under_tested_maps', 'persistent_under_this_map'}
_TOL = 1e-9
# Absolute fraction tolerance only for local numerical equality at 80%.
# Raw fractions remain reported; whole-baseline classification is unchanged.
_LOCAL_FRACTION_TOL = 1e-9


def report_local(times, differences, valid, edges, mapped, hazards, start, end,
                 threshold, *, window=2., min_duration=.6):
    """Return every parent grid center, retained episodes, and whole baseline.

    Coverage uses trapezoidal endpoint weights on common supported edges. Raw
    hazards intersecting even a window endpoint invalidate that window. A missing
    center or unsupported incident edge cannot emit a bin even if its window has
    adequate coverage: midpoint cells otherwise conceal half of a native gap.
    """
    t = np.asarray(times, float)
    names = sorted(differences)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
            or not np.allclose(np.diff(t)[:-1], .2, atol=1e-6, rtol=0)
            or not 0 < t[-1]-t[-2] <= .2+1e-6):
        raise ValueError('times must be increasing 5 Hz with an optional final partial step')
    if not names or any(set(d) != set(names) for d in (valid, edges, mapped, hazards)):
        raise ValueError('all inputs must declare the same nonempty map family')
    if not np.isfinite([start, end, threshold, window, min_duration]).all() or not (
            end > start and threshold > 0 and window > 0 and min_duration >= 0):
        raise ValueError('invalid interval or reporting parameters')
    ds, vs, es, ms, hs = {}, {}, {}, {}, {}
    for name in names:
        ds[name] = np.asarray(differences[name], float)
        vs[name] = np.asarray(valid[name], bool)
        es[name] = np.asarray(edges[name], bool)
        ms[name] = np.asarray(mapped[name], float)
        if any(a.shape != (len(t),) for a in (ds[name], vs[name], ms[name])) or es[name].shape != (len(t)-1,):
            raise ValueError('map array shape mismatch')
        hs[name] = [tuple(h) for h in hazards[name]]
        if any(len(h) != 2 or not np.isfinite(h).all() or h[1] < h[0] for h in hs[name]):
            raise ValueError('hazards must be finite ordered intervals')
    common, continuous = sm.common_support(
        [vs[k] & np.isfinite(ds[k]) & np.isfinite(ms[k]) for k in names],
        [es[k] for k in names])
    # Retain reversal spans even when their endpoints surround missing samples.
    reversals = {}
    for k in names:
        idx = np.flatnonzero(np.isfinite(ms[k]))
        reversals[k] = [(t[a], t[b]) for a, b in zip(idx[:-1], idx[1:])
                        if ms[k][b] < ms[k][a]-_TOL]

    def touches(spans, a, b):
        return sum(lo <= b+_TOL and hi >= a-_TOL for lo, hi in spans)

    def summarize(a, b, *, whole=False):
        weights = sm.duration_weights(t, common, continuous, a, b, final=True)
        summaries = []
        for k in names:
            s = signed_summary(ds[k], weights, b-a, threshold)
            if not whole and s['positive_fraction'] is not None:
                s['direction'] = (
                    'positive' if s['positive_fraction'] >= MIN_DIRECTION_FRACTION-_LOCAL_FRACTION_TOL
                    else 'negative' if s['negative_fraction'] >= MIN_DIRECTION_FRACTION-_LOCAL_FRACTION_TOL
                    else 'mixed_or_small')
            own_valid = vs[k] & np.isfinite(ds[k]) & np.isfinite(ms[k])
            own_edges = es[k] & own_valid[:-1] & own_valid[1:]
            own_weights = sm.duration_weights(t, own_valid, own_edges, a, b, final=True)
            backwards = touches(reversals[k], a, b)
            if whole:
                selected = (t >= a-1e-8) & (t <= b+1e-8) & np.isfinite(ms[k])
                backwards = int(np.sum(np.diff(ms[k][selected]) < -_TOL))
            s.update(map_name=k, own_coverage=float(own_weights.sum()/(b-a)),
                     backwards_steps=backwards, raw_backward_joins=touches(hs[k], a, b))
            summaries.append(s)
        means = [s['signed_mean'] for s in summaries if s['signed_mean'] is not None]
        directions = {s['direction'] for s in summaries}
        status_summaries = summaries if whole else [
            dict(s, coverage=MIN_COVERAGE if abs(s['coverage']-MIN_COVERAGE) <= _LOCAL_FRACTION_TOL
                 else s['coverage']) for s in summaries]
        return dict(status=feedback_status(status_summaries), per_map=summaries,
                    coverage=float(weights.sum()/(b-a)),
                    direction=next(iter(directions)) if len(directions) == 1 and directions <= {'positive', 'negative'} else 'mixed',
                    signed_mean_min=min(means) if means else None,
                    signed_mean_max=max(means) if means else None)

    centers, indices = [], []
    for i in np.flatnonzero((t >= start-_TOL) & (t <= end+_TOL)):
        a, b = float(t[i]-window/2), float(t[i]+window/2)
        left = (t[i-1]+t[i])/2 if i else t[i]-.1
        right = (t[i]+t[i+1])/2 if i+1 < len(t) else t[i]+.1
        row = dict(time=float(t[i]), bin_start=float(max(start, left)),
                   bin_end=float(min(end, right)), status='boundary_excluded',
                   direction='mixed', coverage=0., per_map=[],
                   signed_mean_min=None, signed_mean_max=None)
        if a >= start-_TOL and b <= end+_TOL:
            row.update(summarize(max(a, start), min(b, end)))
            incident_supported = ((i == 0 or continuous[i-1])
                                  and (i == len(t)-1 or continuous[i]))
            if row['status'] in _ACCEPTED and (not common[i] or not incident_supported):
                row['status'] = 'missing_center'
                row['withheld_reason'] = ('missing_observation' if not common[i]
                                          else 'unsupported_incident_edge')
        row['episode_status'] = 'not_candidate'
        centers.append(row)
        indices.append(i)
    episodes, run = [], []

    def flush():
        if not run:
            return
        a, b = run[0]['bin_start'], run[-1]['bin_end']
        emitted = b-a >= min_duration-_TOL
        for row in run:
            row['episode_status'] = 'emitted' if emitted else 'short_candidate'
        if emitted:
            episodes.append(dict(start=a, end=b, duration=b-a,
                                 direction=run[0]['direction'],
                                 signed_mean_min=min(r['signed_mean_min'] for r in run),
                                 signed_mean_max=max(r['signed_mean_max'] for r in run),
                                 magnitude_description='range_of_constituent_window_signed_means',
                                 parent_start=float(start), parent_end=float(end)))
        run.clear()

    for j, row in enumerate(centers):
        if row['status'] not in _ACCEPTED:
            flush()
            continue
        if run and (row['direction'] != run[-1]['direction'] or j == 0
                    or indices[j] != indices[j-1]+1 or not continuous[indices[j]-1]):
            flush()
        run.append(row)
    flush()
    return dict(centers=centers, episodes=episodes, whole=summarize(start, end, whole=True))


def event_metrics(predicted, truth, eligible_start, eligible_end, *, iou_threshold=.3):
    """Same-sign maximum-cardinality matching and sign-aware time-union errors.

    Eligible bounds clip events before scoring. Augmenting paths process pairs
    in descending IoU order (then original index), deterministically preserving
    cardinality before overlap preference. Duration totals are sign-time unions:
    opposite-sign overlap is both missed truth and false predicted time.
    """
    if not np.isfinite([eligible_start, eligible_end, iou_threshold]).all() or eligible_end <= eligible_start or not 0 < iou_threshold <= 1:
        raise ValueError('invalid eligible interval or IoU threshold')

    def clip(events):
        out = []
        for e in events:
            a, b, sign = float(e['start']), float(e['end']), e['direction']
            if not np.isfinite([a, b]).all() or b <= a or sign not in ('positive', 'negative'):
                raise ValueError('events need finite increasing bounds and signed direction')
            a, b = max(a, eligible_start), min(b, eligible_end)
            if b > a:
                out.append(dict(start=a, end=b, direction=sign))
        return out

    p, q = clip(predicted), clip(truth)
    candidates, overlaps = [], {}
    for i, a in enumerate(p):
        choices = []
        for j, b in enumerate(q):
            intersection = max(0., min(a['end'], b['end'])-max(a['start'], b['start']))
            iou = intersection/(a['end']-a['start']+b['end']-b['start']-intersection)
            if a['direction'] == b['direction'] and iou >= iou_threshold-_TOL:
                choices.append(j)
                overlaps[i, j] = iou
        candidates.append(sorted(choices, key=lambda j: (-overlaps[i, j], j)))
    owner = {}

    def augment(i, seen):
        for j in candidates[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or augment(owner[j], seen):
                owner[j] = i
                return True
        return False

    order = sorted(range(len(p)), key=lambda i: (-max((overlaps[i, j] for j in candidates[i]), default=0.), i))
    for i in order:
        augment(i, set())
    matches = [dict(predicted_index=i, true_index=j, iou=overlaps[i, j]) for j, i in sorted(owner.items())]

    def union(events, sign):
        spans = sorted((e['start'], e['end']) for e in events if e['direction'] == sign)
        result = []
        for a, b in spans:
            if result and a <= result[-1][1]:
                result[-1][1] = max(result[-1][1], b)
            else:
                result.append([a, b])
        return result

    pd = td = intersection = 0.
    for sign in ('positive', 'negative'):
        pu, tu = union(p, sign), union(q, sign)
        pd += sum(b-a for a, b in pu)
        td += sum(b-a for a, b in tu)
        intersection += sum(max(0., min(b, d)-max(a, c)) for a, b in pu for c, d in tu)
    count = len(matches)
    return dict(predicted_count=len(p), true_count=len(q), matched=count,
                missed=len(q)-count, extra=len(p)-count,
                precision=count/len(p) if p else None, recall=count/len(q) if q else None,
                predicted_seconds=pd, true_seconds=td, intersection_seconds=intersection,
                missed_true_seconds=max(0., td-intersection), false_seconds=max(0., pd-intersection),
                onset_mae=float(np.mean([abs(p[m['predicted_index']]['start']-q[m['true_index']]['start']) for m in matches])) if count else None,
                end_mae=float(np.mean([abs(p[m['predicted_index']]['end']-q[m['true_index']]['end']) for m in matches])) if count else None,
                matches=matches, eligible_seconds=eligible_end-eligible_start)
