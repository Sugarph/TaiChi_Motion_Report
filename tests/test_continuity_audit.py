import numpy as np
import pytest
from scripts.continuity_audit import candidates, exposed, retained_runs


def test_candidates_keep_spike_and_group_nearby_steps():
    x=np.ones(80);x[20]=6;x[22]=4;x[50]=3
    assert candidates(x,20)==[20,50]


def test_mapped_exposure_uses_edge_brackets_and_both_clocks():
    t=np.arange(0,2.01,.2);m=t+4
    assert exposed(t,m,.25,.75,[],[4.8])==(False,True)
    assert exposed(t,m,.25,.75,[.4],[])==(True,False)
    assert exposed(t,m,.25,.75,[],[6])==(False,False)
    assert exposed(t,np.full_like(t,np.nan),.25,.75,[],[4.5])==(False,False)


def test_removal_splits_episode_and_never_introduces_output():
    cs=[dict(time=i*.2,bin_start=i*.2,bin_end=(i+1)*.2,direction='positive',episode_status='emitted') for i in range(6)]
    result=retained_runs(cs,[False,False,True,False,False,False])
    assert len(result)==1 and result[0]['start']==pytest.approx(.6)
    assert result[0]['end']==pytest.approx(1.2)
    assert retained_runs(cs,[True]*6)==[]


def test_unemitted_and_direction_changes_cannot_be_bridged():
    cs=[dict(time=i*.2,bin_start=i*.2,bin_end=(i+1)*.2,direction='positive',episode_status='emitted') for i in range(5)]
    cs[2]['episode_status']='short_candidate'
    assert retained_runs(cs,[False]*5)==[]
