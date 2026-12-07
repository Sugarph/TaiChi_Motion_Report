"""Experiment 5B change-point algorithm behaviour on synthetic signals.

These tests exist so a segmentation result can be trusted before it is read as
evidence.  Each one plants a known structure and checks the algorithm recovers
it, or plants no structure and checks the algorithm says so.
"""

from __future__ import annotations

import numpy as np
import pytest

from taichi_motion.segmentation.changepoint import (
    KERNEL_PENALTY_WEIGHT,
    PELT_PENALTY_KAPPA,
    kernel_segmentation,
    median_heuristic_bandwidth,
    pelt,
    rbf_gram,
    robust_variance,
)


def _steps(lengths, levels, *, dims: int = 1, noise: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    pieces = [
        np.full((length, dims), level) + rng.normal(0.0, noise, (length, dims))
        for length, level in zip(lengths, levels, strict=True)
    ]
    return np.concatenate(pieces)


class TestRobustVariance:
    def test_estimates_noise_not_signal_range(self) -> None:
        # A large step with small noise: a plain variance would be dominated by
        # the step, which is exactly the failure this estimator avoids.
        signal = _steps([200, 200], [0.0, 10.0], noise=0.1)
        estimate = robust_variance(signal)
        assert estimate < 0.05
        assert estimate > 1e-6
        assert float(np.var(signal)) > 20.0

    def test_is_positive_on_a_constant_signal(self) -> None:
        assert robust_variance(np.ones((50, 2))) > 0.0


class TestPelt:
    def test_finds_a_single_planted_step(self) -> None:
        signal = _steps([150, 150], [0.0, 1.0], noise=0.05)
        found = pelt(signal, penalty=5.0, minimum_size=10)
        assert len(found) == 1
        assert abs(found[0] - 150) <= 3

    def test_finds_three_planted_steps(self) -> None:
        signal = _steps([100, 100, 100, 100], [0.0, 1.0, 0.2, 1.5], noise=0.05)
        found = pelt(signal, penalty=5.0, minimum_size=10)
        assert len(found) == 3
        for expected, actual in zip([100, 200, 300], found, strict=True):
            assert abs(actual - expected) <= 4

    def test_reports_no_boundary_on_pure_noise(self) -> None:
        rng = np.random.default_rng(3)
        signal = rng.normal(0.0, 1.0, (400, 2))
        # A penalty scaled to the noise must not manufacture structure.
        penalty = 2.0 * signal.shape[1] * np.log(signal.shape[0]) * robust_variance(signal)
        assert pelt(signal, penalty=penalty, minimum_size=20) == []

    def test_a_larger_penalty_never_gives_more_boundaries(self) -> None:
        signal = _steps([80] * 6, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], noise=0.1)
        counts = [
            len(pelt(signal, penalty=penalty, minimum_size=10))
            for penalty in (1.0, 5.0, 20.0, 100.0, 500.0)
        ]
        assert counts == sorted(counts, reverse=True)

    def test_respects_the_minimum_segment_length(self) -> None:
        signal = _steps([20] * 20, list(range(20)), noise=0.02)
        found = pelt(signal, penalty=1.0, minimum_size=50)
        edges = [0, *found, signal.shape[0]]
        assert all(b - a >= 50 for a, b in zip(edges[:-1], edges[1:], strict=True))

    def test_never_returns_an_endpoint(self) -> None:
        signal = _steps([100, 100], [0.0, 3.0], noise=0.05)
        found = pelt(signal, penalty=2.0, minimum_size=10)
        assert all(0 < value < signal.shape[0] for value in found)

    def test_is_deterministic(self) -> None:
        signal = _steps([90, 90, 90], [0.0, 1.0, 0.4], noise=0.08, seed=5)
        first = pelt(signal, penalty=4.0, minimum_size=10)
        second = pelt(signal, penalty=4.0, minimum_size=10)
        assert first == second

    def test_handles_a_multivariate_step(self) -> None:
        signal = _steps([120, 120], [0.0, 0.6], dims=8, noise=0.05)
        found = pelt(signal, penalty=10.0, minimum_size=10)
        assert len(found) == 1
        assert abs(found[0] - 120) <= 4

    def test_returns_nothing_for_a_sequence_shorter_than_two_segments(self) -> None:
        assert pelt(np.zeros((15, 2)), penalty=1.0, minimum_size=10) == []


class TestKernelSegmentation:
    def test_finds_a_planted_mean_step(self) -> None:
        signal = _steps([150, 150], [0.0, 1.0], noise=0.05)
        found, info = kernel_segmentation(signal, penalty_weight=1.0, minimum_size=10)
        assert len(found) == 1
        assert abs(found[0] - 150) <= 6
        assert info["selected_changepoints"] == 1.0

    def test_finds_a_variance_change_that_leaves_the_mean_alone(self) -> None:
        """The reason the kernel method is run beside PELT.

        Both halves have the same mean; only the spread changes.  At the frozen
        penalty weight the kernel method places exactly one boundary, at the
        transition.
        """

        rng = np.random.default_rng(11)
        quiet = rng.normal(0.0, 0.05, (200, 1))
        busy = rng.normal(0.0, 1.0, (200, 1))
        signal = np.concatenate([quiet, busy])

        found, _info = kernel_segmentation(
            signal, penalty_weight=KERNEL_PENALTY_WEIGHT, minimum_size=10
        )
        assert len(found) == 1
        assert abs(found[0] - 200) <= 5

    def test_no_pelt_penalty_recovers_a_pure_variance_change(self) -> None:
        """A structural limit of the L2 cost, pinned so it is not forgotten.

        A change-in-mean cost has no way to represent "the spread grew".  Swept
        across four orders of magnitude, PELT never passes through the correct
        answer: it either chops the noisy half into many fragments or, once the
        penalty is high enough to stop that, reports nothing at all.  This is
        why a second algorithm family is worth running, and it is a standing
        caveat on PELT's real-data output wherever motion energy changes scale.
        """

        rng = np.random.default_rng(11)
        signal = np.concatenate(
            [rng.normal(0.0, 0.05, (200, 1)), rng.normal(0.0, 1.0, (200, 1))]
        )
        variance = robust_variance(signal)
        counts = []
        for scale in (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
            found = pelt(
                signal,
                penalty=scale * np.log(signal.shape[0]) * variance,
                minimum_size=10,
            )
            counts.append(len(found))
        assert 1 not in counts, f"expected no single-boundary solution, got {counts}"
        assert max(counts) > 5
        assert min(counts) == 0

        # The kernel method, on the same signal at its frozen weight, does.
        kernel, _info = kernel_segmentation(
            signal, penalty_weight=KERNEL_PENALTY_WEIGHT, minimum_size=10
        )
        assert len(kernel) == 1

    def test_reports_no_boundary_on_a_homogeneous_signal(self) -> None:
        rng = np.random.default_rng(7)
        signal = rng.normal(0.0, 1.0, (300, 3))
        found, info = kernel_segmentation(signal, penalty_weight=1.0, minimum_size=20)
        assert found == []
        assert info["selected_changepoints"] == 0.0

    def test_a_larger_penalty_weight_never_gives_more_boundaries(self) -> None:
        signal = _steps([60] * 8, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], noise=0.08)
        counts = [
            len(kernel_segmentation(signal, penalty_weight=w, minimum_size=10)[0])
            for w in (0.25, 1.0, 4.0, 32.0, 256.0)
        ]
        assert counts == sorted(counts, reverse=True)

    def test_respects_the_minimum_segment_length(self) -> None:
        signal = _steps([15] * 24, list(range(24)), noise=0.02)
        found, _info = kernel_segmentation(signal, penalty_weight=0.1, minimum_size=40)
        edges = [0, *found, signal.shape[0]]
        assert all(b - a >= 40 for a, b in zip(edges[:-1], edges[1:], strict=True))

    def test_never_returns_an_endpoint(self) -> None:
        signal = _steps([100, 100, 100], [0.0, 2.0, 0.0], noise=0.05)
        found, _info = kernel_segmentation(signal, penalty_weight=1.0, minimum_size=10)
        assert all(0 < value < signal.shape[0] for value in found)

    def test_is_deterministic(self) -> None:
        signal = _steps([80, 80, 80], [0.0, 1.0, 0.3], noise=0.07, seed=9)
        first = kernel_segmentation(signal, penalty_weight=1.0, minimum_size=10)[0]
        second = kernel_segmentation(signal, penalty_weight=1.0, minimum_size=10)[0]
        assert first == second

    def test_boundaries_are_strictly_increasing_and_unique(self) -> None:
        signal = _steps([70] * 6, [0.0, 1.0, 0.0, 1.0, 0.0, 1.0], noise=0.06)
        found, _info = kernel_segmentation(signal, penalty_weight=0.5, minimum_size=10)
        assert found == sorted(set(found))

    def test_maximum_changepoints_is_honoured(self) -> None:
        signal = _steps([40] * 12, list(range(12)), noise=0.03)
        found, info = kernel_segmentation(
            signal, penalty_weight=0.05, minimum_size=10, maximum_changepoints=3
        )
        assert len(found) <= 3
        assert info["maximum_changepoints_considered"] <= 3.0


class TestKernelPieces:
    def test_gram_matrix_is_symmetric_with_a_unit_diagonal(self) -> None:
        values = np.random.default_rng(0).normal(size=(40, 3))
        gram = rbf_gram(values, 1.0)
        assert np.allclose(gram, gram.T)
        assert np.allclose(np.diag(gram), 1.0)
        assert ((gram >= 0.0) & (gram <= 1.0 + 1e-12)).all()

    def test_bandwidth_scales_with_the_data(self) -> None:
        values = np.random.default_rng(1).normal(size=(120, 2))
        small = median_heuristic_bandwidth(values)
        large = median_heuristic_bandwidth(values * 10.0)
        assert large == pytest.approx(small * 10.0, rel=1e-9)

    def test_bandwidth_is_positive_on_a_constant_signal(self) -> None:
        assert median_heuristic_bandwidth(np.ones((30, 2))) > 0.0


class TestFrozenPenalties:
    """The frozen defaults, and the synthetic evidence they were chosen on.

    Both values were calibrated against signals with known planted boundaries
    *before* either algorithm was run on a recording, and both sit inside a
    wide plateau rather than on a cliff -- which is what makes the sensitivity
    sweeps in Experiment 5B a stability check rather than a search.
    """

    def _planted(self):
        rng = np.random.default_rng(4)
        pieces = []
        truth = []
        position = 0
        for _ in range(12):
            length = int(rng.integers(80, 200))
            level = rng.normal(0.0, 0.15, (1, 8))
            pieces.append(
                np.repeat(level, length, axis=0) + rng.normal(0.0, 0.02, (length, 8))
            )
            position += length
            truth.append(position)
        return np.concatenate(pieces), truth[:-1]

    def test_frozen_values_are_what_the_experiment_declares(self) -> None:
        assert PELT_PENALTY_KAPPA == 1.0
        assert KERNEL_PENALTY_WEIGHT == 2.0

    def test_pelt_recovers_every_planted_boundary_at_the_frozen_kappa(self) -> None:
        signal, truth = self._planted()
        count, dims = signal.shape
        penalty = PELT_PENALTY_KAPPA * dims * np.log(count) * robust_variance(signal)
        found = pelt(signal, penalty=penalty, minimum_size=20)
        assert len(found) == len(truth)
        assert all(min(abs(f - t) for f in found) <= 10 for t in truth)

    def test_kernel_recovers_every_planted_boundary_at_the_frozen_weight(self) -> None:
        signal, truth = self._planted()
        found, _info = kernel_segmentation(
            signal, penalty_weight=KERNEL_PENALTY_WEIGHT, minimum_size=20
        )
        assert len(found) == len(truth)
        assert all(min(abs(f - t) for f in found) <= 10 for t in truth)

    def test_both_frozen_values_sit_inside_a_plateau(self) -> None:
        signal, truth = self._planted()
        count, dims = signal.shape
        variance = robust_variance(signal)
        for kappa in (0.5, PELT_PENALTY_KAPPA, 2.0):
            found = pelt(
                signal, penalty=kappa * dims * np.log(count) * variance, minimum_size=20
            )
            assert len(found) == len(truth), f"pelt kappa={kappa}"
        for weight in (1.0, KERNEL_PENALTY_WEIGHT, 5.0):
            found, _info = kernel_segmentation(
                signal, penalty_weight=weight, minimum_size=20
            )
            assert len(found) == len(truth), f"kernel weight={weight}"
