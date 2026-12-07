import numpy as np
import pytest
from taichi_motion.segmentation import refinement as rf


def fixture():
    t = np.arange(101) / 10
    s = np.zeros(101)
    s[36] = 10
    return t, np.array([0, 30, 60, 100]), s


def test_moves_supported_cut_without_changing_count_or_endpoints():
    t, b, s = fixture()
    original = b.copy()
    result, decisions = rf.refine_cuts(t, b, s)
    np.testing.assert_array_equal(result, [0, 36, 60, 100])
    np.testing.assert_array_equal(b, original)
    assert decisions[0]['reason'] == 'moved'
    assert decisions[1]['reason'] == 'weak_or_flat'


@pytest.mark.parametrize('value', [0., np.nan])
def test_missing_or_flat_retains_every_cut(value):
    t, b, s = fixture()
    result, _ = rf.refine_cuts(t, b, np.full_like(s, value))
    np.testing.assert_array_equal(result, b)


def test_cannot_cross_missing_evidence():
    t, b, s = fixture()
    s[33] = np.nan
    result, decisions = rf.refine_cuts(t, b, s)
    assert result[1] == b[1]
    assert decisions[0]['reason'] == 'unsupported_path'


def test_cannot_cross_timestamp_gap():
    t, b, s = fixture()
    t[33:] += .3
    result, decisions = rf.refine_cuts(t, b, s, window=1.2)
    assert result[1] == b[1]
    assert decisions[0]['reason'] == 'unsupported_path'


def test_conflicting_proposals_retain_original_cuts():
    t, b, s = fixture()
    b = np.array([0, 30, 50, 100])
    s[44] = 20
    result, decisions = rf.refine_cuts(t, b, s)
    np.testing.assert_array_equal(result, b)
    assert all(d['reason'] == 'spacing_conflict' for d in decisions)


def test_equal_peak_prefers_nearest_then_earliest():
    t, b, s = fixture()
    s[36] = 0
    s[28] = s[32] = 10
    result, _ = rf.refine_cuts(t, b, s)
    assert result[1] == 28


@pytest.mark.parametrize('kind', ['unordered', 'endpoint', 'shape', 'window'])
def test_invalid_contract_rejected(kind):
    t, b, s = fixture()
    kw = {}
    if kind == 'unordered': t[3] = t[2]
    if kind == 'endpoint': b[0] = 1
    if kind == 'shape': s = s[:-1]
    if kind == 'window': kw['window'] = -1
    with pytest.raises(ValueError): rf.refine_cuts(t, b, s, **kw)


def test_short_edges_lock_borders_but_allow_interior_refinement():
    t = np.arange(101)/10
    b = np.array([0,10,40,70,90,100]); s = np.zeros(101)
    s[[15,46,85]] = [30,20,40]
    before = b.copy()
    result, decisions = rf.refine_cuts(t,b,s,short_edge_policy='lock')
    np.testing.assert_array_equal(result,[0,10,46,70,90,100])
    np.testing.assert_array_equal(b,before)
    assert decisions[0]['reason'] == 'locked_short_opening'
    assert decisions[-1]['reason'] == 'locked_short_ending'
    assert decisions[1]['reason'] == 'moved'
    with pytest.raises(ValueError,match='baseline violates'):
        rf.refine_cuts(t,b,s)


def test_short_interior_still_rejected_in_lock_mode():
    t = np.arange(101)/10
    with pytest.raises(ValueError,match='interior'):
        rf.refine_cuts(t,np.array([0,30,40,100]),np.zeros(101),short_edge_policy='lock')


def test_move_toward_locked_border_cannot_create_new_short_interval():
    t = np.arange(101)/10; s=np.zeros(101); s[25]=100
    result, ds = rf.refine_cuts(t,np.array([0,10,30,100]),s,short_edge_policy='lock')
    np.testing.assert_array_equal(result,[0,10,30,100])
    assert ds[1]['reason']=='spacing_conflict'


@pytest.mark.parametrize('cuts,reason', [([0,10,20],'locked_short_opening_and_ending'),([0,20],None)])
def test_all_short_clip_is_preserved(cuts,reason):
    t=np.arange(21)/10
    result,ds=rf.refine_cuts(t,np.array(cuts),np.full(21,np.nan),
        minimum_spacing=3,short_edge_policy='lock')
    np.testing.assert_array_equal(result,cuts)
    if reason: assert ds[0]['reason']==reason
    else: assert ds==[]


def test_lock_mode_is_identical_when_no_short_edge_exists():
    t,b,s=fixture()
    strict,ds=rf.refine_cuts(t,b,s)
    locked,dl=rf.refine_cuts(t,b,s,short_edge_policy='lock')
    np.testing.assert_array_equal(strict,locked)
    assert ds==dl


def test_unknown_short_edge_policy_rejected():
    t,b,s=fixture()
    with pytest.raises(ValueError,match='policy'):
        rf.refine_cuts(t,b,s,short_edge_policy='trim')


def test_locked_edges_preserve_spacing_under_adversarial_proposals():
    rng=np.random.default_rng(42); t=np.arange(141)/10
    for _ in range(100):
        b=np.array([0,int(rng.integers(1,20)),40,60,80,100,120,140])
        # A short ending too, separated from all middle cuts by >=2 s.
        b[-2]=int(rng.integers(121,140))
        evidence=rng.uniform(0,10,len(t))
        result,ds=rf.refine_cuts(t,b,evidence,window=3,short_edge_policy='lock')
        np.testing.assert_array_equal(result[[0,1,-2,-1]],b[[0,1,-2,-1]])
        assert np.all(np.diff(t[result])[1:-1]>=2-1e-9)
        again,_=rf.refine_cuts(t,b,evidence,window=3,short_edge_policy='lock')
        np.testing.assert_array_equal(result,again)
