import numpy as np
import pytest

from scripts.probe_local_assessment import (
    eligible_seconds, diagnose_events, controlled_clock, clock_sanity,
)


def test_denominator_uses_admitted_bins_and_known_support():
    centers = [dict(bin_start=0, bin_end=.1, status='boundary_excluded'),
               dict(bin_start=.1, bin_end=.3, status='no_persistent_direction'),
               dict(bin_start=.3, bin_end=.5, status='invalid_correspondence')]
    assert eligible_seconds(centers, [dict(start=.2, end=.45)]) == pytest.approx(.25)


def test_diagnosis_preserves_one_to_one_misses_and_overlap_evidence():
    truth = [dict(start=1, end=1.2, direction='positive'),
             dict(start=1.3, end=2, direction='positive')]
    report = dict(episodes=[dict(start=1, end=2, direction='positive')],
                  centers=[dict(time=1.1, bin_start=1, bin_end=1.2,
                                status='no_persistent_direction', episode_status='not_candidate')])
    rows = diagnose_events(report, truth, 0, 3, 2)
    assert [r['matched'] for r in rows] == [False, True]
    assert rows[0]['has_same_sign_prediction_overlap']
    assert rows[0]['shorter_than_minimum_episode']
    assert rows[0]['no_persistent_direction_seconds'] == pytest.approx(.2)


def test_clock_probe_preserves_domain_failure_instead_of_clipping():
    t = np.arange(0, 4.01, .2)
    out = controlled_clock(t, 4, 'offset', .5)
    assert out[-1] == pytest.approx(4.5)
    assert out[0] == pytest.approx(.5)
    assert clock_sanity(t, out)['positive_step_fraction'] == 1
    assert clock_sanity(t, out)['median_speed_ratio'] == pytest.approx(1)


def test_drift_is_distinct_from_constant_offset_and_unknown_is_rejected():
    t = np.arange(0, 4.01, .2)
    out = controlled_clock(t, 4, 'drift', 1)
    assert out[0] == 0 and out[-1] == 5
    assert clock_sanity(t, out)['median_speed_ratio'] == pytest.approx(1.25)
    with pytest.raises(ValueError):
        controlled_clock(t, 4, 'unknown', 1)
