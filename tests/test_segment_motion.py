import numpy as np
import pytest

from taichi_motion.alignment.deviation import DeviationInputs
from taichi_motion.alignment import segment_motion as sm


def inputs(t, values, recording='A'):
    values = np.asarray(values, dtype=float)
    return DeviationInputs(recording, (np.asarray(t)*1e9).astype(np.int64),
                           np.tile(values[:, None], (1, 8)),
                           np.tile(values[:, None, None], (1, 8, 2)),
                           np.zeros((len(t), 2)), 'pelvis_scale')


def test_identity_and_known_warp():
    r = inputs(np.arange(11)*.1, np.arange(11)*.1)
    q = inputs(np.arange(21)*.1, np.arange(21)*.05, 'B')
    for other, mapping in [(r, r.seconds), (q, 2*r.seconds)]:
        m = sm.measure(r, other, r.seconds, mapping, np.zeros(11, int))
        assert np.nanmax(m.difference) < 1e-9


def test_average_pose_does_not_erase_order():
    r = inputs(np.arange(5)*.1, [0, 1, 2, 1, 0])
    q = inputs(np.arange(5)*.1, [2, 1, 0, 1, 0], 'B')
    assert r.angles_deg.mean() == q.angles_deg.mean()
    m = sm.measure(r, q, r.seconds, r.seconds, np.zeros(5, int))
    assert np.nanmean(m.difference) > 0


def test_hand_calculation_and_half_open_intervals():
    t = np.array([0., 1., 2., 3.])
    w = sm.duration_weights(t, np.ones(4, bool), np.ones(3, bool), 0, 3, final=True)
    np.testing.assert_allclose(w, [.5, 1, 1, .5])
    s = sm.summarize(t, np.array([0., 2., 4., 6.]), w, 3)
    assert s['weighted_numerator'] == 9
    assert s['supported_seconds'] == 3
    assert s['mean_absolute'] == 3
    first = sm.duration_weights(t, np.ones(4, bool), np.ones(3, bool), 0, 2)
    second = sm.duration_weights(t, np.ones(4, bool), np.ones(3, bool), 2, 3, final=True)
    np.testing.assert_allclose(first, [.5, .5, 0, 0])
    np.testing.assert_allclose(second, [0, 0, .5, .5])


def test_missing_and_gap_are_not_zero_filled():
    t = np.array([0., .1, .2, 2., 2.1])
    r = inputs(t, [0, 1, np.nan, 2, 3])
    m = sm.measure(r, r, t, t, np.zeros(5, int))
    assert not m.valid[2].any()
    assert not m.edges[2].any()
    assert np.isnan(m.difference[2]).all()


def test_hidden_native_missing_run_blocks_grid_edge():
    r = inputs(np.arange(7)*.1, [0, 1, 2, np.nan, 4, 5, 6])
    t = np.array([.1, .5])
    m = sm.measure(r, r, t, t, np.zeros(2, int))
    assert m.valid.all()
    assert not m.edges.any()


def test_join_and_backward_map_are_preserved_but_not_integrated():
    r = inputs(np.arange(11)*.1, np.arange(11))
    mapped = np.array([.1, .3, .2, .5])
    m = sm.measure(r, r, np.array([.1, .2, .3, .4]), mapped, np.array([0, 0, 1, 1]))
    np.testing.assert_array_equal(m.mapped, mapped)
    assert not m.edges[1].any()


def test_common_support_does_not_reward_dropped_difficulty():
    t = np.arange(4, dtype=float)
    valid, edge = sm.common_support([np.ones((4, 1), bool), np.array([[1], [1], [0], [1]], bool)],
                                    [np.ones((3, 1), bool)]*2)
    w = sm.duration_weights(t, valid[:, 0], edge[:, 0], 0, 3, final=True)
    a = sm.summarize(t, np.array([1., 1., 100., 1.]), w, 3)
    b = sm.summarize(t, np.array([1., 1., np.nan, 1.]), w, 3)
    assert a['mean_absolute'] == b['mean_absolute'] == 1
    assert a['coverage'] == pytest.approx(1/3)


def test_mapping_identity_cannot_mix_seed_direction_or_duplicate():
    row = dict(stage='full_sequence', direction_id='A->B', condition_id='S0_whole_sequence',
               method_id='T1_local_tcc_dtw', seed='0', reference_source_frame='0',
               reference_bag_timestamp_ns='0', reference_elapsed_seconds='0',
               mapped_query_elapsed_seconds='0')
    sm.validate_mapping([row], 'A->B', 'S0_whole_sequence', 0)
    for bad in [dict(row, seed='1'), dict(row, direction_id='B->A')]:
        with pytest.raises(ValueError, match='identity'):
            sm.validate_mapping([bad], 'A->B', 'S0_whole_sequence', 0)
    with pytest.raises(ValueError, match='duplicate'):
        sm.validate_mapping([row, row], 'A->B', 'S0_whole_sequence', 0)


def test_no_input_mutation_and_feature_support_is_separate():
    r = inputs(np.arange(11)*.1, np.arange(11))
    before = r.trajectories.copy()
    r.angles_deg[5, 0] = np.nan
    m = sm.measure(r, r, r.seconds, r.seconds, np.zeros(11, int))
    assert not m.valid[5, 0]
    assert m.valid[5, 8]
    np.testing.assert_array_equal(r.trajectories, before)
