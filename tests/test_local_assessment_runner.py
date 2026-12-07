import numpy as np
import pytest
from scripts.local_assessment_experiment import truth_events, score_known_support


def test_native_truth_retains_threshold_and_unknown_gap():
    t=np.arange(9)/20
    v=np.array([0.,5.,6.,6.,np.nan,6.,6.,5.,0.])
    events=truth_events(t,v,5,0,.4)
    assert len(events)==2
    assert events[0]['start']==pytest.approx(.075)
    assert events[0]['end']==pytest.approx(.175)
    assert events[1]['start']==pytest.approx(.225)


def test_unknown_truth_does_not_become_false_positive_time():
    pred=[dict(start=0.,end=3.,direction='positive')]
    truth=[dict(start=0.,end=1.,direction='positive')]
    known=[dict(start=0.,end=1.),dict(start=2.,end=3.)]
    result=score_known_support(pred,truth,known,0.,3.)
    assert result['false_seconds']==1.
    assert result['prediction_unknown_seconds']==1.
    assert result['truth_known_seconds']==2.
    assert result['original_predicted_count']==1


def test_periodic_wrong_clock_can_be_geometrically_indistinguishable():
    # Analytic ambiguity probe: a full-period time error yields zero pose residual.
    t=np.arange(0.,12.01,.2)
    observed=np.sin(np.pi*t)
    wrong=np.sin(np.pi*(t+2))
    np.testing.assert_allclose(wrong,observed,atol=1e-13)
    assert truth_events(t,wrong-observed,.05,0,12)==[]
