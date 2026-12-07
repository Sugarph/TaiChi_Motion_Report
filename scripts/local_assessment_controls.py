"""Localized pose-space controls; no data loading or correspondence estimation.

Physical spans describe requested interventions on the source clock, not realized
above-threshold truth. Compute truth from ``truth_query`` geometry, including
clamps and collateral components, before applying query observation masking.
"""
from dataclasses import replace
import numpy as np
from taichi_motion.alignment.reference_feedback import rotate_forearm


def specs(stage):
    """Return the declared development or reserved transformation matrix."""
    if stage not in ('development', 'reserved'):
        raise ValueError('stage must be development or reserved')
    angle, position = (20., .2) if stage == 'development' else (15., .15)
    rows = []
    for family, magnitude in (('elbow', angle), ('wrist_y', position)):
        for duration in (2., 4., 6.):
            for sign in (-1, 1):
                rows.append(dict(id=f'{family}_{duration:g}_{"positive" if sign > 0 else "negative"}',
                                 family=family, duration=duration, amount=sign*magnitude))
    for family in ('opposing_elbow', 'missing_before', 'missing_during', 'missing_after',
                   'boundary_elbow', 'backward_join'):
        rows.append(dict(id=family, family=family, duration=4., amount=angle))
    for family in ('identity', 'timing_only', 'wrong_map'):
        rows.append(dict(id=family, family=family, duration=0., amount=0.))
    for duration in (.2, .5):
        rows.append(dict(id=f'outlier_{duration:g}', family='outlier', duration=duration, amount=.5))
    return rows


def make_case(source, spec):
    """Return independent query/truth clips and source-time intervention metadata.

    Effects >=2 seconds use 0.2-second linear ramps at both ends. Opposing
    effects have separate ramps for each half; outliers are half-open rectangles.
    Native missingness occupies [anchor+.05, anchor+.15), between 5 Hz samples
    when the anchor is on that grid. No interpolation or renormalization occurs.
    """
    family = spec['family']
    allowed = {'elbow', 'wrist_y', 'opposing_elbow', 'identity', 'timing_only',
               'outlier', 'missing_before', 'missing_during', 'missing_after',
               'boundary_elbow', 'backward_join', 'wrong_map'}
    if family not in allowed:
        raise ValueError(f'unknown localized control family: {family}')
    t = source.seconds
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError('source clock must strictly increase')
    end = float(t[-1])
    duration, amount = float(spec['duration']), float(spec['amount'])
    center = 12. if family == 'boundary_elbow' else end/2
    spans = []
    delta = np.zeros(len(t))
    if family not in ('identity', 'timing_only', 'wrong_map'):
        start, stop = center-duration/2, center+duration/2
        if not (0 <= start < stop <= end) or not np.isfinite(amount):
            raise ValueError('effect must have finite amount and fit inside source')
        intervals = [(start, stop, amount)]
        if family == 'opposing_elbow':
            intervals = [(start, center, amount), (center, stop, -amount)]
        for left, right, signed in intervals:
            spans.append(dict(start=left, end=right,
                              direction='positive' if signed > 0 else 'negative'))
            if right-left >= 2 and family != 'outlier':
                weight = np.clip(np.minimum((t-left)/.2, (right-t)/.2), 0, 1)
            else:
                weight = ((t >= left) & (t < right)).astype(float)
            delta += signed*weight
    xy = source.coordinates.copy()
    target = 'right_wrist_y' if family in ('wrist_y', 'outlier') else 'right_elbow'
    if target == 'right_wrist_y':
        xy[:,16,1] += delta
    elif spans:
        # rotate_forearm clamps even at zero delta: restrict application to the
        # actual effect so an already nearly straight source stays unchanged outside.
        affected = delta != 0
        xy[affected] = rotate_forearm(xy[affected], delta[affected])
    qt = t * (1.2 if family == 'timing_only' else 1.)
    stamps = np.rint(qt*1e9).astype('int64')
    if np.any(np.diff(stamps) <= 0):
        raise ValueError('query clock must strictly increase after rounding')
    truth = replace(source, recording_id=source.recording_id+'_'+spec['id'],
                    frames=source.frames.copy(), timestamps_ns=stamps,
                    coordinates=xy)
    observed = xy.copy()
    if family.startswith('missing_'):
        anchor = {'missing_before': center-duration/2-1,
                  'missing_during': center,
                  'missing_after': center+duration/2+1}[family]
        # Compare integer timestamps to make half-open boundary membership exact.
        gap_start, gap_stop = np.rint(np.array([anchor+.05, anchor+.15])*1e9).astype('int64')
        native = source.timestamps_ns-source.timestamps_ns[0]
        observed[(native >= gap_start) & (native < gap_stop),16] = np.nan
    query = replace(truth, frames=truth.frames.copy(), timestamps_ns=stamps.copy(), coordinates=observed)
    note = 'Physical spans are requested interventions; truth requires realized geometry.'
    hazards = []
    if family == 'backward_join':
        hazards = [(12.,12.)]
        note += ' Synthetic raw-join metadata hazard; not a native matcher-produced join.'
    if family == 'wrong_map':
        note += ' Query is unchanged; caller supplies the deliberately incorrect map.'
    return dict(query=query, truth_query=truth, known_query_times=qt.copy(),
                physical_spans=spans, hazards=hazards,
                cuts=[0.,12.,end] if family == 'boundary_elbow' else [0.,end],
                target_component=target, note=note)
