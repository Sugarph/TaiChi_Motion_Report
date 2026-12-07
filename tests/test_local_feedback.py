import numpy as np
import pytest
from taichi_motion.alignment.local_feedback import report_local, event_metrics


def fixture(value=10., end=10.):
    t = np.arange(round(end*5)+1)/5
    return [t, {'a': np.full(len(t), value), 'b': np.full(len(t), value)},
            {k: np.ones(len(t), bool) for k in ('a', 'b')},
            {k: np.ones(len(t)-1, bool) for k in ('a', 'b')},
            {k: t.copy() for k in ('a', 'b')}, {k: [] for k in ('a', 'b')}]


def report(x, **kw):
    return report_local(*x, 0., x[0][-1], 5., **kw)


def test_localized_signal_and_visible_boundary_cells():
    x = fixture(0.)
    for v in x[1].values():
        v[(x[0] >= 3) & (x[0] <= 7)] = 10
    r = report(x)
    assert r['whole']['status'] == 'no_persistent_direction'
    assert len(r['episodes']) == 1
    assert r['episodes'][0]['direction'] == 'positive'
    assert len(r['centers']) == len(x[0])
    assert r['centers'][0]['status'] == 'boundary_excluded'
    assert sum(c['bin_end']-c['bin_start'] for c in r['centers']) == pytest.approx(10)


def test_common_support_duration_and_ramp_mean():
    x = fixture()
    for v in x[1].values():
        v[:] = 10+x[0]
    x[3]['b'][24] = False
    r = report(x)
    c = next(c for c in r['centers'] if c['time'] == 5)
    assert c['coverage'] == pytest.approx(.9)
    assert c['per_map'][0]['signed_mean'] == pytest.approx((30-2.98)/1.8)
    assert r['whole']['coverage'] == pytest.approx(.98)
    assert len(r['episodes']) == 2  # unavailable edge cannot merge accepted centers


@pytest.mark.parametrize('hazard', [(4.5, 4.5), (4.4, 4.6)])
def test_raw_hazard_including_invalid_point(hazard):
    x = fixture()
    x[5]['a'] = [hazard]
    x[2]['a'][22] = False
    r = report(x)
    assert r['whole']['status'] == 'invalid_correspondence'
    assert next(c for c in r['centers'] if c['time'] == 4)['status'] == 'invalid_correspondence'
    assert all(not e['start'] < 4.5 < e['end'] for e in r['episodes'])


def test_reversal_across_missing_mapping_is_rejected():
    x = fixture()
    x[4]['a'][24] = np.nan
    x[4]['a'][25] = 4.4
    r = report(x)
    assert r['whole']['status'] == 'invalid_correspondence'
    assert next(c for c in r['centers'] if c['time'] == 5)['status'] == 'invalid_correspondence'


def test_missing_center_and_parent_boundary_never_bridged():
    x = fixture()
    x[2]['a'][25] = False
    r = report(x)
    assert len(r['episodes']) == 2
    assert all(not e['start'] < 5 < e['end'] for e in r['episodes'])
    left = report_local(*x, 0, 5, 5)
    right = report_local(*x, 5, 10, 5)
    assert left['episodes'][-1]['end'] < right['episodes'][0]['start']


def test_small_short_outlier_and_magnitude_disagreement():
    x = fixture(1.)
    assert report(x)['episodes'] == []
    for v in x[1].values():
        v[25:27] = 100
    assert report(x)['episodes'] == []
    x = fixture()
    x[1]['b'][:] = 20
    r = report(x)
    assert r['episodes'] == []
    assert r['whole']['status'] == 'alignment_sensitive'
    assert len(r['whole']['per_map']) == 2


def test_short_candidates_retained_and_input_immutable():
    x = fixture(end=2.4)
    before = x[3]['a'].copy()
    r = report(x, min_duration=.8)
    assert r['episodes'] == []
    assert any(c.get('episode_status') == 'short_candidate' for c in r['centers'])
    np.testing.assert_array_equal(before, x[3]['a'])


def test_grid_and_family_validation():
    x = fixture()
    x[0][3] += .01
    with pytest.raises(ValueError): report(x)
    x = fixture()
    del x[3]['b']
    with pytest.raises(ValueError): report(x)


def event(a, b, direction='positive'):
    return dict(start=a, end=b, direction=direction)


def test_fragmentation_counts_and_time_unions():
    r = event_metrics([event(0, 4), event(5, 10)], [event(0, 10)], 0, 10)
    assert (r['predicted_count'], r['true_count'], r['matched'], r['extra']) == (2, 1, 1, 1)
    assert r['recall'] == 1
    assert r['precision'] == .5
    assert r['missed_true_seconds'] == 1
    assert r['false_seconds'] == 0
    assert r['onset_mae'] == 5  # better IoU fragment


def test_matching_maximizes_count_before_overlap_and_sign_matters():
    # Greedy best overlap takes P0/T0 and strands P1; augmentation must recover 2.
    r = event_metrics([event(0, 7), event(0, 3)], [event(0, 5), event(4, 9)], 0, 9)
    assert r['matched'] == 2
    r = event_metrics([event(0, 3, 'negative')], [event(0, 3)], 0, 3)
    assert r['matched'] == 0
    assert r['false_seconds'] == 3
    assert r['missed_true_seconds'] == 3
    r = event_metrics([], [], 0, 3)
    assert r['precision'] is None and r['recall'] is None


def test_whole_reversal_rule_uses_only_parent_samples_and_own_support_retained():
    x = fixture()
    x[4]['a'][4] = 2.0  # reversal 0.8 -> 1.0 crosses selected parent start
    x[3]['b'][25] = False
    r = report_local(*x, 1., 9., 5.)
    assert r['whole']['status'] == 'stable_under_tested_maps'
    assert r['whole']['per_map'][0]['own_coverage'] == 1
    assert r['whole']['per_map'][1]['own_coverage'] == pytest.approx(.975)


def test_opposing_changes_form_separate_signed_episodes():
    x = fixture()
    for v in x[1].values():
        v[x[0] >= 5] = -10
    r = report(x)
    assert [e['direction'] for e in r['episodes']] == ['positive', 'negative']
    assert r['episodes'][0]['end'] < r['episodes'][1]['start']
    assert r['whole']['status'] == 'no_persistent_direction'


def test_default_minimum_includes_three_bins_with_float_rounding():
    r = report(fixture(end=2.4))
    assert len(r['episodes']) == 1
    assert r['episodes'][0]['duration'] == pytest.approx(.6)


def test_overlapping_predictions_use_union_duration_and_unique_counts():
    r = event_metrics([event(-1, 4), event(2, 6)], [event(0, 6)], 0, 6)
    assert r['predicted_seconds'] == 6
    assert r['intersection_seconds'] == 6
    assert r['matched'] == 1
    assert r['extra'] == 1
    assert len({m['true_index'] for m in r['matches']}) == r['matched']


@pytest.mark.parametrize('tail', [.05, .1, .15])
def test_native_final_partial_step_preserves_endpoint_and_midpoint_bins(tail):
    x = fixture(end=4.)
    x[0][-1] = round(x[0][-2]+tail, 6)  # published six-decimal clock
    for k in x[4]:
        x[4][k] = x[0].copy()
    r = report(x)
    assert len(r['centers']) == len(x[0])
    assert r['centers'][-1]['time'] == x[0][-1]
    midpoint = (x[0][-2]+x[0][-1])/2
    assert r['centers'][-2]['bin_end'] == pytest.approx(midpoint)
    assert r['centers'][-1]['bin_start'] == pytest.approx(midpoint)
    assert r['whole']['coverage'] == pytest.approx(1.)
    assert sum(c['bin_end']-c['bin_start'] for c in r['centers']) == pytest.approx(x[0][-1])


def test_unsupported_native_edge_leaves_visible_hole_between_episode_spans():
    x = fixture()
    x[3]['b'][24] = False  # native support missing somewhere in [4.8, 5.0]
    r = report(x)
    adjacent = [c for c in r['centers'] if c['time'] in (4.8, 5.)]
    assert all(c['status'] == 'missing_center' for c in adjacent)
    assert all(c['withheld_reason'] == 'unsupported_incident_edge' for c in adjacent)
    assert len(r['episodes']) == 2
    assert r['episodes'][0]['end'] < 4.8
    assert r['episodes'][1]['start'] > 5.
    assert not any(max(e['start'], 4.8) < min(e['end'], 5.) for e in r['episodes'])


def test_local_exact_eighty_percent_coverage_is_translation_invariant():
    counts = []
    for offset in (0., 10., 100., 1000.):
        x = fixture()
        x[0] += offset
        for k in x[4]:
            x[4][k] += offset
        r = report_local(*x, offset, offset+10, 5., window=1.)
        interior = [c for c in r['centers'] if offset+.6 <= c['time'] <= offset+9.4]
        assert all(c['status'] == 'stable_under_tested_maps' for c in interior)
        counts.append(len(r['episodes']))
    assert counts == [1, 1, 1, 1]


def test_local_coverage_point_seven_nine_stays_insufficient():
    x = fixture()
    r = report(x, window=.8/.79)
    c = next(c for c in r['centers'] if c['time'] == 5.)
    assert c['coverage'] == pytest.approx(.79)
    assert c['status'] == 'insufficient_observations'


def test_local_exact_eighty_percent_direction_is_translation_invariant():
    for offset in (0., 10., 100., 1000.):
        x = fixture()
        for v in x[1].values():
            v[21:23] = 0.  # two interior .2 s weights of a two-second window
        x[0] += offset
        for k in x[4]:
            x[4][k] += offset
        r = report_local(*x, offset, offset+10, 5.)
        c = next(c for c in r['centers'] if c['time'] == offset+5.)
        assert c['per_map'][0]['positive_fraction'] == pytest.approx(.8)
        assert c['status'] == 'stable_under_tested_maps'


def test_local_direction_point_seven_nine_stays_mixed_and_whole_is_unchanged():
    from taichi_motion.alignment import segment_motion as sm
    from taichi_motion.alignment.reference_feedback import signed_summary, feedback_status
    x = fixture(end=2.)
    x[0][-1] = round(.4/.21, 6)
    for k in x[4]:
        x[4][k] = x[0].copy()
        x[1][k][2:4] = 0.
    r = report_local(*x, 0., 2., 5.)
    c = next(c for c in r['centers'] if c['time'] == 1.)
    assert c['per_map'][0]['positive_fraction'] == pytest.approx(.79, abs=1e-7)
    assert c['status'] == 'no_persistent_direction'
    weights = sm.duration_weights(x[0], x[2]['a'], x[3]['a'], 0., 2., final=True)
    expected = [signed_summary(v, weights, 2., 5.) for v in x[1].values()]
    assert r['whole']['status'] == feedback_status(expected)
    assert r['whole']['per_map'][0]['direction'] == expected[0]['direction']
