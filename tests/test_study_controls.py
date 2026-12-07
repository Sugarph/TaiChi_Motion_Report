import numpy as np
import pytest
from taichi_motion.alignment.study_controls import (
    PoseClip,
    prepare_clip,
    transform_clip,
    clock_truth,
)


def clip():
    rng = np.random.default_rng(42)
    t = np.arange(0, 20.05, 0.05)
    xyz = rng.normal(size=(len(t), 33, 2))
    return PoseClip(
        "fixture",
        np.arange(len(t)),
        np.rint(t * 1e9).astype("int64"),
        xyz,
        "pelvis_scale",
    )


def test_recompute_feature_schema_and_native_grid():
    seq, signal, angles = prepare_clip(clip())
    assert seq.values.shape == (101, 24)
    assert len(signal.motion_energy) == 401
    assert len(angles) == 401
    np.testing.assert_allclose(
        seq.values[:, 8:],
        clip()
        .coordinates[seq.grid_positions][:, [13, 14, 15, 16, 25, 26, 27, 28]]
        .reshape(-1, 16)
        / 2,
    )


@pytest.mark.parametrize(
    "family", ["identity", "slower", "nonuniform", "padding", "noise", "missing"]
)
def test_truth_clock_and_no_oracle_cut_inputs(family):
    source = clip()
    target = transform_clip(source, family)
    a, _, _ = prepare_clip(source)
    b, _, _ = prepare_clip(target)
    forward, reverse = clock_truth(source, target, a, b, family)
    assert np.all(np.diff(target.timestamps_ns) > 0)
    assert forward.valid.any() and reverse.valid.any()
    if family == "padding":
        assert not reverse.valid[b.seconds < 3].any()
        assert not forward.valid[a.seconds < 5].any()
    elif family == "missing":
        assert forward.valid.all()
        assert not np.isfinite(target.coordinates[len(target.coordinates) // 2]).any()
    elif family == "identity":
        np.testing.assert_array_equal(forward.lower, a.seconds)
    elif family == "slower":
        np.testing.assert_allclose(forward.lower, a.seconds * 1.2)


def test_noise_reproducible_and_missing_preserved():
    source = clip()
    source.coordinates[30] = np.nan
    a = transform_clip(source, "noise", noise_seed=20261016)
    b = transform_clip(source, "noise", noise_seed=20261016)
    c = transform_clip(source, "noise", noise_seed=20261017)
    np.testing.assert_array_equal(a.coordinates, b.coordinates)
    assert not np.array_equal(a.coordinates[0], c.coordinates[0])
    assert np.isnan(a.coordinates[30]).all()
