import numpy as np
import pytest

from taichi_motion.alignment.reference_feedback import (
    rotate_forearm, right_arm_excluded, signed_summary, interval_timing,
    feedback_status, make_control,
)
from taichi_motion.alignment.study_controls import PoseClip, prepare_clip
from taichi_motion.analysis.motion_features import compute_joint_angles


def clip():
    t = np.arange(481) / 20
    xy = np.zeros((len(t), 33, 2))
    xy[:, 12] = [0, -1]
    xy[:, 14] = [0, 0]
    xy[:, 16] = [1, 0]
    xy[:, 11] = [-1, -1]
    xy[:, 13] = [-1, 0]
    xy[:, 15] = [-2, 0]
    xy[:, 23] = [-1, 1]
    xy[:, 24] = [0, 1]
    xy[:, 25] = [-1, 2]
    xy[:, 26] = [0, 2]
    xy[:, 27] = [-1.1, 3]
    xy[:, 28] = [.1, 3]
    return PoseClip('test', np.arange(len(t)), (t*1e9).astype('int64'), xy, 'pelvis_scale')


def test_forearm_rotation_has_correct_sign_length_and_missingness():
    c = clip(); xy = c.coordinates.copy(); xy[5, 16] = np.nan
    q = rotate_forearm(xy, -20)
    np.testing.assert_allclose(compute_joint_angles(q)[[0, 10], 1], 70, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(q[[0, 10], 16]-q[[0, 10], 14], axis=1), 1)
    assert np.isnan(q[5, 16]).all()
    np.testing.assert_array_equal(q[:, 12], xy[:, 12])


def test_exclusion_removes_arm_angles_and_coordinates_but_retains_hip():
    seq, _, _ = prepare_clip(clip())
    excluded = right_arm_excluded(seq)
    assert excluded.values.shape[1] == 18
    changed = clip(); changed.coordinates[:, [14, 16]] += [2, 3]
    other, _, _ = prepare_clip(changed)
    np.testing.assert_allclose(right_arm_excluded(other).values, excluded.values, equal_nan=True)


def test_sign_cancellation_is_not_a_persistent_direction():
    result = signed_summary(np.array([-10., -10, 10, 10]), np.ones(4), 4, 5)
    assert result['signed_mean'] == 0
    assert result['absolute_mean'] == 10
    assert result['direction'] == 'mixed_or_small'
    assert result['positive_fraction'] == .5


def test_missing_support_is_not_zero_or_confident():
    result = signed_summary(np.array([np.nan, 10]), np.array([0., .2]), 2, 5)
    assert result['signed_mean'] == 10
    assert result['coverage'] == .1
    assert feedback_status([result]) == 'insufficient_observations'
    empty = signed_summary(np.array([np.nan]), np.zeros(1), 2, 5)
    assert empty['signed_mean'] is None


def test_timing_uses_original_time_and_rejects_reversal_or_gap():
    t = np.arange(11, dtype=float)
    assert interval_timing(t, t*.8, np.ones(11, bool))['duration_ratio'] == pytest.approx(.8)
    bad = t.copy(); bad[5] = 3
    assert interval_timing(t, bad, np.ones(11, bool))['duration_ratio'] is None
    valid = np.ones(11, bool); valid[0] = False
    assert interval_timing(t, t, valid)['duration_ratio'] is None
    valid[:] = True; valid[4:7] = False
    assert interval_timing(t, t, valid)['duration_ratio'] is None


def test_controls_have_monotonic_known_clock_and_leave_source_unchanged():
    c = clip(); original = c.coordinates.copy()
    q, truth = make_control(c, 'combined', -20, 123)
    assert np.all(np.diff(q.seconds) > 0)
    np.testing.assert_allclose(truth, c.seconds*1.2)
    np.testing.assert_allclose(compute_joint_angles(q.coordinates)[:, 1], 70)
    np.testing.assert_array_equal(c.coordinates, original)


def test_disagreement_withholds_direction():
    a = signed_summary(np.ones(10)*10, np.ones(10), 10, 5)
    b = signed_summary(np.ones(10)*-10, np.ones(10), 10, 5)
    assert feedback_status([a, b]) == 'alignment_sensitive'


def test_known_measurement_and_identity_local_match():
    from taichi_motion.alignment.reference_feedback_study import align_pair, assess_maps
    c = clip()
    # Nonconstant left-arm motion makes a repeatable independent clock cue.
    c.coordinates[:, 15, 0] += .2*np.sin(c.seconds)
    q, truth = make_control(c, 'wrist_y', .2)
    rseq, maps, diagnostics = align_pair(c, q)
    rows, traces = assess_maps(c, q, rseq.seconds, {'known': np.interp(rseq.seconds, c.seconds, truth)}, 2, 20)
    wrist = next(r for r in rows if r['component'] == 'right_wrist_y')
    assert wrist['signed_mean'] == pytest.approx(.2, abs=1e-9)
    assert wrist['direction'] == 'positive'
    np.testing.assert_allclose(maps['arm_excluded'], rseq.seconds, atol=.11)
    assert diagnostics['arm_excluded']['excluded_dimensions'] == [1, 3, 10, 11, 14, 15]


def test_unavailable_and_backward_maps_do_not_produce_timing_claims():
    from taichi_motion.alignment.reference_feedback_study import assess_maps
    c = clip(); t = c.seconds[::4]; bad = t.copy(); bad[t >= 10] -= 1
    rows, _ = assess_maps(c, c, t, {'bad': bad, 'none': np.full(len(t), np.nan)}, 2, 20)
    assert all(r['duration_ratio'] is None for r in rows)


def test_pairwise_support_is_equal_and_truth_is_not_an_aligner_input():
    from taichi_motion.alignment.reference_feedback_study import assess_maps
    c = clip(); q, truth = make_control(c, 'missing'); t = c.seconds[::4]
    rows, _ = assess_maps(c, q, t, {'known': t, 'shifted': t+.4}, 2, 20)
    for feature in ('right_elbow', 'right_wrist_y'):
        selected = [r for r in rows if r['component'] == feature]
        assert selected[0]['supported_seconds'] == selected[1]['supported_seconds']
        assert selected[0]['coverage'] < .8


def test_reversed_correspondence_never_gets_stable_feedback():
    from taichi_motion.alignment.reference_feedback_study import assess_maps
    c = clip(); q, _ = make_control(c, 'wrist_y', .2)
    t = c.seconds[::4]; bad = t.copy(); bad[t >= 10] -= 1
    rows, _ = assess_maps(c, q, t, {'bad': bad}, 2, 20)
    wrist = next(r for r in rows if r['component'] == 'right_wrist_y')
    assert wrist['coverage'] > .8
    assert feedback_status([wrist]) == 'invalid_correspondence'


def test_between_grid_native_dropout_withholds_timing():
    from taichi_motion.alignment.reference_feedback_study import assess_maps
    c = clip(); q, _ = make_control(c, 'identity')
    q.coordinates[2::4, 16] = np.nan
    t = c.seconds[::4]
    rows, _ = assess_maps(c, q, t, {'known': t}, 2, 20)
    wrist = next(r for r in rows if r['component'] == 'right_wrist_y')
    assert wrist['coverage'] == 0
    assert wrist['duration_ratio'] is None


def test_timing_reversal_across_invalid_point_is_still_rejected():
    t = np.arange(20, dtype=float); mapped = t.copy(); mapped[10:] -= 2
    valid = np.ones(20, bool); valid[10] = False
    assert interval_timing(t, mapped, valid)['duration_ratio'] is None


def test_assessment_reversal_hidden_by_nan_is_invalid():
    from taichi_motion.alignment.reference_feedback_study import assess_maps
    c = clip(); q, _ = make_control(c, 'wrist_y', .2)
    t = c.seconds[::4]; bad = t.copy(); bad[t >= 10] -= 1
    bad[np.isclose(t, 10)] = np.nan
    rows, _ = assess_maps(c, q, t, {'bad': bad}, 2, 20)
    wrist = next(r for r in rows if r['component'] == 'right_wrist_y')
    assert wrist['backwards_steps'] > 0
    assert feedback_status([wrist]) == 'invalid_correspondence'


def test_single_map_direction_does_not_claim_cross_map_stability():
    row = signed_summary(np.ones(10)*10, np.ones(10), 10, 5)
    assert feedback_status([row]) == 'persistent_under_this_map'


def test_repeated_pose_phase_cannot_establish_unique_source_clock():
    from taichi_motion.alignment.reference_feedback_study import assess_maps
    c = clip(); t = c.seconds
    c.coordinates[:, 16, 0] = .6*np.cos(np.pi*t)
    c.coordinates[:, 16, 1] = .6*np.sin(np.pi*t)
    grid = t[::4]
    rows, _ = assess_maps(c, c, grid, {'source_index': grid, 'one_cycle_later': grid+2}, 2, 20)
    selected = [r for r in rows if r['mapping']=='one_cycle_later' and r['component']=='right_wrist_y']
    assert selected[0]['absolute_mean'] < 1e-10
    assert np.mean(abs((grid+2)-grid)) == 2
