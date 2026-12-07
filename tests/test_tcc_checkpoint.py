"""Frozen encoder persistence, schema validation and no-refit inference."""

from dataclasses import replace
import numpy as np
import pytest

from taichi_motion.alignment.features import SequenceFeatures
from taichi_motion.alignment.tcc import TccConfig, encoder_input, train_tcc


def seq(name, n=20):
    t = np.arange(n) / 5
    values = np.column_stack([np.sin(t), np.cos(t)])
    return SequenceFeatures(
        name,
        "fixture-v1",
        np.arange(n),
        np.arange(n),
        np.rint(t * 1e9).astype("int64"),
        values,
        np.ones_like(values, bool),
        ("x", "y"),
        "fixture",
    )


@pytest.fixture
def fitted():
    import torch

    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a, b = seq("a"), seq("b", 24)
        config = TccConfig(steps=2, frames_per_step=12)
        run = train_tcc(
            [(s.recording_id, encoder_input(s.values, s.support)) for s in (a, b)],
            seed=1,
            config=config,
            device="cpu",
        )
        yield a, b, config, run
    finally:
        torch.set_num_threads(old)


def test_training_retains_final_encoder_parameters(fitted):
    a, b, config, run = fitted
    assert run.encoder_state
    assert run.input_dimension == 4
    assert all(np.isfinite(v).all() for v in run.encoder_state.values())


def test_save_load_exact_training_inference_and_new_sequence(fitted, tmp_path):
    from taichi_motion.alignment.tcc_checkpoint import (
        save_frozen_encoder,
        load_frozen_encoder,
    )

    a, b, config, run = fitted
    save_frozen_encoder(
        run, config, a, tmp_path / "model", metadata={"training_ids": ["a", "b"]}
    )
    model = load_frozen_encoder(tmp_path / "model")
    np.testing.assert_array_equal(model.encode(a), run.embeddings["a"])
    np.testing.assert_array_equal(model.encode(b), run.embeddings["b"])
    before = {k: v.copy() for k, v in model.state_arrays().items()}
    result = model.encode(seq("unseen", 31))
    assert result.shape == (31, 32)
    assert np.isfinite(result).all()
    for key, value in before.items():
        np.testing.assert_array_equal(value, model.state_arrays()[key])
    assert not model.encoder.module.training
    assert not any(p.requires_grad for p in model.encoder.module.parameters())


def test_checkpoint_rejects_changed_feature_order(fitted, tmp_path):
    from taichi_motion.alignment.tcc_checkpoint import (
        save_frozen_encoder,
        load_frozen_encoder,
    )

    a, b, config, run = fitted
    save_frozen_encoder(run, config, a, tmp_path / "model", metadata={})
    model = load_frozen_encoder(tmp_path / "model")
    with pytest.raises(ValueError):
        model.encode(replace(a, labels=("y", "x")))
    with pytest.raises(ValueError):
        model.encode(replace(a, feature_version="other"))


def test_checkpoint_rejects_corrupt_weights(fitted, tmp_path):
    from taichi_motion.alignment.tcc_checkpoint import (
        save_frozen_encoder,
        load_frozen_encoder,
    )

    a, b, config, run = fitted
    save_frozen_encoder(run, config, a, tmp_path / "model", metadata={})
    path = tmp_path / "model" / "weights.npz"
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError):
        load_frozen_encoder(tmp_path / "model")


def test_checkpoint_does_not_replace_existing_model(fitted, tmp_path):
    from taichi_motion.alignment.tcc_checkpoint import save_frozen_encoder

    a, b, config, run = fitted
    save_frozen_encoder(run, config, a, tmp_path / "model", metadata={})
    with pytest.raises(FileExistsError):
        save_frozen_encoder(run, config, a, tmp_path / "model", metadata={})
