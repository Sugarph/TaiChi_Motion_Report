import importlib.util
from pathlib import Path
import numpy as np
import pytest
from taichi_motion.alignment.study_controls import PoseClip
from taichi_motion.analysis.motion_features import compute_joint_angles


def controls():
    path = Path(__file__).resolve().parents[1] / 'scripts/local_assessment_controls.py'
    assert path.exists(), 'localized pose-control implementation is missing'
    spec = importlib.util.spec_from_file_location('local_assessment_controls', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clip(angle=90):
    t = np.arange(481) / 20
    xy = np.zeros((len(t), 33, 2))
    xy[:, 12] = [0, -1]
    xy[:, 16] = [np.sin(np.deg2rad(angle)), -np.cos(np.deg2rad(angle))]
    return PoseClip('fixture', np.arange(len(t)), np.rint(t*1e9).astype('int64'), xy, 'pelvis_scale')


def case(family, amount=20., duration=4., source=None):
    return controls().make_case(clip() if source is None else source,
        dict(id=family, family=family, duration=duration, amount=amount))


def test_matrix_covers_both_signs_and_reserved_magnitudes():
    for stage, angle, position in [('development', 20, .2), ('reserved', 15, .15)]:
        rows = controls().specs(stage)
        assert len({r['id'] for r in rows}) == len(rows)
        basic = {(r['family'], r['duration'], r['amount']) for r in rows if r['family'] in ('elbow', 'wrist_y')}
        assert basic == {(f, d, a*s) for f,a in [('elbow',angle),('wrist_y',position)] for d in (2,4,6) for s in (-1,1)}
        assert {r['family'] for r in rows} >= {'identity','timing_only','opposing_elbow','outlier','missing_before','missing_during','missing_after','boundary_elbow','backward_join','wrong_map'}
    with pytest.raises(ValueError):
        controls().specs('typo')


def test_ramp_physical_span_differs_from_threshold_span_and_preserves_length():
    result = case('elbow')
    q = result['truth_query']; t = q.seconds
    delta = compute_joint_angles(q.coordinates)[:, 1] - 90
    assert result['physical_spans'] == [dict(start=10., end=14., direction='positive')]
    assert delta[np.argmin(abs(t-10.05))] == pytest.approx(5)
    assert delta[np.argmin(abs(t-10.1))] == pytest.approx(10)
    assert delta[np.argmin(abs(t-12))] == pytest.approx(20)
    np.testing.assert_allclose(np.linalg.norm(q.coordinates[:,16]-q.coordinates[:,14],axis=1), 1)
    assert result['target_component'] == 'right_elbow'


def test_clamped_truth_is_realized_and_exterior_unmodified():
    source = clip(179); old = source.coordinates.copy()
    result = case('elbow', source=source)
    angles = compute_joint_angles(result['truth_query'].coordinates)[:,1]
    assert angles[240] == pytest.approx(175)
    assert angles[0] == pytest.approx(179)
    np.testing.assert_array_equal(source.coordinates, old)
    result['query'].coordinates[:] = 0
    np.testing.assert_array_equal(source.coordinates, old)
    assert np.any(result['truth_query'].coordinates)


def test_opposing_and_short_outliers_retain_signed_local_effects():
    q = case('opposing_elbow')['truth_query']
    angles = compute_joint_angles(q.coordinates)[:,1]
    assert angles[220] == pytest.approx(110)
    assert angles[260] == pytest.approx(70)
    for duration in (.2,.5):
        result = case('outlier', .5, duration)
        t = result['query'].seconds
        changed = result['query'].coordinates[:,16,1]
        assert changed[240] == pytest.approx(.5)
        assert changed[np.argmin(abs(t-(12-duration/2)))] == pytest.approx(.5)
        assert changed[np.argmin(abs(t-(12+duration/2)))] == pytest.approx(0)


@pytest.mark.parametrize('family,anchor', [('missing_before',9), ('missing_during',12), ('missing_after',15)])
def test_native_missingness_is_between_grid_and_keeps_unoccluded_truth(family, anchor):
    result = case(family)
    q = result['query']; missing = np.isnan(q.coordinates[:,16,0])
    assert missing.sum() == 2
    assert np.all(q.seconds[missing] > anchor)
    assert np.all(q.seconds[missing] < anchor+.2)
    assert not missing[::4].any()
    assert np.isfinite(result['truth_query'].coordinates).all()


def test_clocks_are_monotonic_and_negative_controls_are_unchanged():
    source = clip()
    for family in ('identity','timing_only','wrong_map'):
        result = case(family, 0, 0, source)
        np.testing.assert_array_equal(result['query'].coordinates, source.coordinates)
        scale = 1.2 if family == 'timing_only' else 1
        np.testing.assert_allclose(result['known_query_times'], source.seconds*scale)
        np.testing.assert_allclose(result['query'].seconds, source.seconds*scale)
        assert np.all(np.diff(result['query'].timestamps_ns)>0)
        assert result['physical_spans'] == []


def test_boundary_and_synthetic_hazard_are_explicit():
    boundary = case('boundary_elbow')
    assert boundary['cuts'] == [0.,12.,24.]
    assert boundary['physical_spans'][0]['start'] < 12 < boundary['physical_spans'][0]['end']
    hazard = case('backward_join')
    assert hazard['hazards'] == [(12.,12.)]
    assert 'synthetic' in hazard['note'].lower()
    assert np.all(np.diff(hazard['query'].seconds)>0)
