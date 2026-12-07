"""Experiment 7 cycle-consistency behaviour on synthetic sequences.

These tests exist so that a negative Experiment 7 result can be trusted.  If
the loss, the gradients, or the collapse diagnostics were themselves broken,
"TCC did not help" would be uninterpretable.  Each test therefore checks a
property that must hold before any real-data conclusion is worth reading.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="Experiment 7 needs the optional 'tcc' extra")

from taichi_motion.alignment.tcc import (  # noqa: E402
    TCC_CONFIG,
    TccConfig,
    PoseEncoder,
    collapse_diagnostics,
    cycle_back_regression_loss,
    encoder_input,
    soft_nearest_neighbour,
    train_tcc,
)


def _trajectory(count: int, dims: int = 6, *, speed: float = 1.0, seed: int = 0) -> np.ndarray:
    """A smooth, non-repeating multi-dimensional path."""

    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 0.9, count) * speed
    phases = rng.uniform(0.0, 0.5, size=dims)
    return np.stack([np.sin(2 * np.pi * (t + phase)) + 0.35 * t for phase in phases], axis=1)


def _embed_as_time(count: int, dims: int = 4) -> torch.Tensor:
    """Embeddings that encode position perfectly: the ideal TCC solution."""

    positions = np.linspace(0.0, 1.0, count)
    values = np.stack([positions * (k + 1) for k in range(dims)], axis=1)
    return torch.tensor(values, dtype=torch.float32)


class TestEncoderInput:
    def test_mask_is_carried_as_its_own_channel(self) -> None:
        values = np.array([[1.0, np.nan], [2.0, 3.0]])
        support = np.array([[True, False], [True, True]])
        stacked = encoder_input(values, support)
        assert stacked.shape == (2, 4)
        # An unobserved joint is zero-filled, but flagged, so the encoder can
        # tell it apart from a joint genuinely at the origin.
        assert stacked[0, 1] == 0.0
        assert stacked[0, 3] == 0.0
        assert stacked[1, 3] == 1.0
        assert np.isfinite(stacked).all()


class TestSoftNearestNeighbour:
    def test_a_low_temperature_approaches_a_hard_match(self) -> None:
        source = torch.tensor([[0.0, 0.0]])
        target = torch.tensor([[0.0, 0.0], [5.0, 5.0], [9.0, 9.0]])
        matched, weights = soft_nearest_neighbour(source, target, 0.01)
        assert weights[0, 0] > 0.99
        assert torch.allclose(matched, target[:1], atol=1e-3)

    def test_weights_are_a_distribution(self) -> None:
        source = torch.randn(5, 3)
        target = torch.randn(7, 3)
        _matched, weights = soft_nearest_neighbour(source, target, 0.1)
        assert torch.allclose(weights.sum(dim=1), torch.ones(5), atol=1e-5)
        assert (weights >= 0).all()


class TestCycleBackLoss:
    def test_perfectly_aligned_sequences_give_a_small_cycle_error(self) -> None:
        u = _embed_as_time(40)
        _loss, stats = cycle_back_regression_loss(u, u.clone(), temperature=0.001)
        assert stats["cycle_error"] < 0.02

    def test_a_linear_speed_warp_is_recovered(self) -> None:
        # V walks the same path at half speed.  Cycling U -> V -> U should still
        # return each frame to roughly its own position.
        u = _embed_as_time(40)
        v = _embed_as_time(80)
        _loss, stats = cycle_back_regression_loss(u, v, temperature=0.001)
        assert stats["cycle_error"] < 0.05

    def test_a_shuffled_target_gives_a_larger_error_than_an_aligned_one(self) -> None:
        u = _embed_as_time(60)
        aligned = cycle_back_regression_loss(u, u.clone(), temperature=0.01)[1]["cycle_error"]
        generator = torch.Generator().manual_seed(0)
        shuffled = u[torch.randperm(60, generator=generator)]
        scrambled = cycle_back_regression_loss(u, shuffled, temperature=0.01)[1]["cycle_error"]
        assert scrambled > aligned

    def test_collapsed_embeddings_produce_a_large_error_not_a_free_win(self) -> None:
        # The trivial solution: every frame at the same point.  Cycling back
        # gives a uniform distribution, so the predicted position is the middle
        # of the sequence for every frame, and the error must be substantial.
        u = _embed_as_time(60)
        collapsed = torch.zeros_like(u)
        _loss, stats = cycle_back_regression_loss(collapsed, collapsed, temperature=0.1)
        assert stats["cycle_error"] > 0.2
        assert stats["forward_entropy"] > 3.0

    def test_loss_is_finite_and_differentiable(self) -> None:
        u = _embed_as_time(30).clone().requires_grad_(True)
        v = _embed_as_time(35)
        loss, _stats = cycle_back_regression_loss(u, v)
        assert torch.isfinite(loss)
        loss.backward()
        assert u.grad is not None
        assert torch.isfinite(u.grad).all()
        assert float(u.grad.abs().sum()) > 0.0

    def test_variance_floor_prevents_a_division_blow_up(self) -> None:
        # Identical embeddings at a very low temperature drive the cycle-back
        # distribution towards a spike, and its variance towards zero.
        u = _embed_as_time(25)
        loss, stats = cycle_back_regression_loss(u, u.clone(), temperature=1e-4)
        assert torch.isfinite(loss)
        # float32 rounds the clamp very slightly below the floor.
        assert stats["mean_variance"] >= TCC_CONFIG.variance_floor * 0.99


class TestCollapseDiagnostics:
    def test_a_collapsed_embedding_is_caught_by_normalised_spread(self) -> None:
        embeddings = np.tile(np.array([[1.0, 2.0, 3.0, 4.0]]), (200, 1))
        embeddings += np.random.default_rng(0).normal(0.0, 1e-6, embeddings.shape)
        diagnostics = collapse_diagnostics(embeddings)
        assert diagnostics["normalised_spread"] < 1e-9

    def test_participation_ratio_alone_does_not_detect_collapse(self) -> None:
        """The reason two diagnostics are reported instead of one.

        A collapsed encoder whose only residue is isotropic numerical noise
        scores a *full-rank* participation ratio, because isotropic noise
        spans every dimension equally.  Reading that number on its own would
        report a dead encoder as healthy.
        """

        embeddings = np.tile(np.array([[1.0, 2.0, 3.0, 4.0]]), (200, 1))
        embeddings += np.random.default_rng(0).normal(0.0, 1e-6, embeddings.shape)
        diagnostics = collapse_diagnostics(embeddings)
        assert diagnostics["participation_ratio"] > 3.0
        assert diagnostics["normalised_spread"] < 1e-9

    def test_a_spread_embedding_has_a_higher_participation_ratio(self) -> None:
        embeddings = np.random.default_rng(0).normal(size=(200, 8))
        diagnostics = collapse_diagnostics(embeddings)
        assert diagnostics["participation_ratio"] > 5.0
        assert diagnostics["normalised_spread"] > 0.5

    def test_a_one_dimensional_ramp_is_reported_as_low_rank(self) -> None:
        positions = np.linspace(0.0, 1.0, 200)[:, None]
        embeddings = positions * np.arange(1, 9)[None, :]
        diagnostics = collapse_diagnostics(embeddings)
        assert diagnostics["participation_ratio"] < 1.5
        assert diagnostics["top_singular_fraction"] > 0.99


class TestEncoderShape:
    def test_receptive_field_matches_the_declared_context(self) -> None:
        assert TCC_CONFIG.receptive_field_frames == 29
        assert TCC_CONFIG.receptive_field_seconds == pytest.approx(5.8)

    def test_encoder_preserves_sequence_length(self) -> None:
        encoder = PoseEncoder(input_dimension=12)
        sequence = torch.randn(97, 12)
        output = encoder(sequence)
        assert output.shape == (97, TCC_CONFIG.embedding_dimension)


class TestTraining:
    def test_a_short_run_reduces_the_loss_on_a_known_warp(self) -> None:
        # Two views of one trajectory at different speeds.  If training cannot
        # improve on this, no conclusion drawn from the real pair is safe.
        config = TccConfig(steps=120, frames_per_step=60, sample_hz=5.0)
        left = _trajectory(150, seed=1)
        right = _trajectory(110, speed=1.0, seed=1)
        sequences = [
            ("left", encoder_input(left, np.ones_like(left, dtype=bool))),
            ("right", encoder_input(right, np.ones_like(right, dtype=bool))),
        ]
        run = train_tcc(sequences, seed=0, config=config)
        early = float(np.mean(run.losses[:20]))
        late = float(np.mean(run.losses[-20:]))
        assert late < early
        assert np.isfinite(run.losses).all()

    def test_training_is_deterministic_for_one_seed(self) -> None:
        config = TccConfig(steps=25, frames_per_step=40)
        values = _trajectory(80, seed=3)
        sequences = [
            ("a", encoder_input(values, np.ones_like(values, dtype=bool))),
            ("b", encoder_input(values[::-1].copy(), np.ones_like(values, dtype=bool))),
        ]
        first = train_tcc(sequences, seed=7, config=config)
        second = train_tcc(sequences, seed=7, config=config)
        assert first.losses == pytest.approx(second.losses, rel=1e-9, abs=1e-9)

    def test_embeddings_are_returned_for_both_sequences(self) -> None:
        config = TccConfig(steps=15, frames_per_step=30)
        values = _trajectory(70, seed=4)
        sequences = [
            ("a", encoder_input(values, np.ones_like(values, dtype=bool))),
            ("b", encoder_input(values, np.ones_like(values, dtype=bool))),
        ]
        run = train_tcc(sequences, seed=1, config=config)
        assert set(run.embeddings) == {"a", "b"}
        assert run.embeddings["a"].shape == (70, TCC_CONFIG.embedding_dimension)
        assert np.isfinite(run.embeddings["a"]).all()

    def test_rejects_anything_other_than_a_sequence_pair(self) -> None:
        values = _trajectory(30)
        one = [("a", encoder_input(values, np.ones_like(values, dtype=bool)))]
        with pytest.raises(ValueError, match="exactly two sequences"):
            train_tcc(one, seed=0, config=TccConfig(steps=1))
