"""Experiment 6 feature and alignment-baseline behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from taichi_motion.alignment.baselines import (
    BAND_FRACTION,
    constrained_dtw,
    equal_percentage_path,
    method_agreement,
    nearest_neighbour_path,
    path_diagnostics,
)
from taichi_motion.alignment.features import (
    ANGLE_SCALE_DEGREES,
    FEATURE_VERSION,
    POSITION_LANDMARKS,
    SequenceFeatures,
    feature_dimension_labels,
    fill_unsupported,
    masked_distance_matrix,
    resample_grid,
)


def _sequence(
    values: np.ndarray,
    *,
    recording_id: str = "rec",
    hz: float = 10.0,
    support: np.ndarray | None = None,
) -> SequenceFeatures:
    count = values.shape[0]
    stamps = (np.arange(count, dtype=np.int64) * int(1e9 / hz)) + 7
    mask = np.isfinite(values) if support is None else support
    return SequenceFeatures(
        recording_id=recording_id,
        feature_version=FEATURE_VERSION,
        grid_positions=np.arange(count, dtype=np.int64),
        source_frames=np.arange(count, dtype=np.int64),
        timestamps_ns=stamps,
        values=np.where(mask, values, np.nan),
        support=mask,
        labels=tuple(f"d{i}" for i in range(values.shape[1])),
        coordinate_space="pelvis_scale",
    )


def _ramp(count: int, dims: int = 4, *, phase: float = 0.0, speed: float = 1.0) -> np.ndarray:
    t = np.linspace(0.0, 0.8, count) * speed + phase
    return np.stack([np.sin(2 * np.pi * (t + k / dims)) for k in range(dims)], axis=1)


class TestFeatureDefinition:
    def test_dimension_count_and_labels_are_stable(self) -> None:
        labels = feature_dimension_labels()
        assert len(labels) == 8 + 2 * len(POSITION_LANDMARKS) == 24
        assert labels[0].startswith("angle:")
        assert labels[-1] == f"position:{POSITION_LANDMARKS[-1]}:y"

    def test_dynamic_ablation_adds_exactly_one_dimension(self) -> None:
        assert len(feature_dimension_labels(dynamic=True)) == 25

    def test_angle_scale_maps_a_straight_limb_to_one(self) -> None:
        assert 180.0 / ANGLE_SCALE_DEGREES == pytest.approx(1.0)


class TestResampleGrid:
    def test_takes_the_nearest_real_frame(self) -> None:
        # 30 Hz source, 10 Hz grid: every third frame is nearest.
        stamps = (np.arange(31, dtype=np.int64) * 33_333_333) + 500
        grid = resample_grid(stamps, hz=10.0)
        assert grid.tolist() == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]

    def test_never_invents_a_timestamp_across_a_dropout(self) -> None:
        stamps = np.concatenate(
            [
                np.arange(10, dtype=np.int64) * 33_333_333,
                np.arange(10, 20, dtype=np.int64) * 33_333_333 + 700_000_000,
            ]
        )
        grid = resample_grid(stamps, hz=10.0)
        assert set(grid.tolist()) <= set(range(stamps.size))


class TestMaskedDistance:
    def test_identical_sequences_have_a_zero_diagonal(self) -> None:
        values = _ramp(40)
        sequence = _sequence(values)
        distance, counts = masked_distance_matrix(sequence, sequence)
        assert np.allclose(np.diagonal(distance), 0.0, atol=1e-6)
        assert (counts == values.shape[1]).all()

    def test_rescales_so_partial_support_is_not_artificially_close(self) -> None:
        left = np.array([[1.0, 1.0, 1.0, 1.0]])
        right = np.array([[0.0, 0.0, 0.0, 0.0]])
        full = masked_distance_matrix(_sequence(left), _sequence(right))[0][0, 0]

        masked = np.array([[True, True, False, False]])
        partial = masked_distance_matrix(
            _sequence(left, support=masked), _sequence(right)
        )[0][0, 0]
        # Two supported dimensions, each differing by one, rescaled to four:
        # the same distance as the fully supported case, not a smaller one.
        assert partial == pytest.approx(full)

    def test_cells_with_no_shared_support_are_not_a_number(self) -> None:
        left = _sequence(np.ones((1, 4)), support=np.array([[True, True, False, False]]))
        right = _sequence(np.ones((1, 4)), support=np.array([[False, False, True, True]]))
        distance, counts = masked_distance_matrix(left, right)
        assert counts[0, 0] == 0
        assert np.isnan(distance[0, 0])

    def test_penalty_fill_exceeds_the_observed_cost_range(self) -> None:
        distance = np.array([[0.0, 1.0], [2.0, np.nan]])
        filled, penalty = fill_unsupported(distance)
        assert penalty > 2.0
        assert filled[1, 1] == penalty
        assert np.isfinite(filled).all()


class TestEqualPercentage:
    def test_maps_endpoints_to_endpoints(self) -> None:
        reference = _sequence(_ramp(50))
        query = _sequence(_ramp(80), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = equal_percentage_path(reference, query, distance)
        assert path.query_indices[0] == 0
        assert path.query_indices[-1] == 79

    def test_is_linear_in_elapsed_time(self) -> None:
        reference = _sequence(_ramp(51))
        query = _sequence(_ramp(101), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = equal_percentage_path(reference, query, distance)
        assert path.query_indices[25] == pytest.approx(50, abs=1)


class TestNearestNeighbour:
    def test_recovers_the_identity_on_identical_sequences(self) -> None:
        sequence = _sequence(_ramp(60))
        distance, _ = masked_distance_matrix(sequence, sequence)
        path = nearest_neighbour_path(sequence, sequence, distance)
        assert path.query_indices.tolist() == list(range(60))

    def test_may_be_non_monotonic_and_reports_it(self) -> None:
        # A sequence that revisits its own start attracts late reference points
        # back to early query points, which is exactly the failure the
        # monotonicity diagnostic exists to expose.
        values = np.concatenate([_ramp(30), _ramp(30)])
        reference = _sequence(values)
        query = _sequence(_ramp(30), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = nearest_neighbour_path(reference, query, distance)
        diagnostics = path_diagnostics(path, reference, query)
        assert diagnostics["non_monotonic_step_fraction"] > 0.0
        assert diagnostics["is_monotonic"] == 0.0


class TestConstrainedDtw:
    def test_identical_sequences_align_on_the_diagonal(self) -> None:
        sequence = _sequence(_ramp(60))
        distance, _ = masked_distance_matrix(sequence, sequence)
        path = constrained_dtw(sequence, sequence, distance)
        assert path.reference_indices.tolist() == path.query_indices.tolist()
        assert path.total_cost == pytest.approx(0.0, abs=1e-6)

    def test_recovers_a_known_linear_time_warp(self) -> None:
        # The query runs the same trajectory 1.8x slower.  A correct alignment
        # maps reference progress onto query progress, so the midpoint of one
        # lands near the midpoint of the other.
        reference = _sequence(_ramp(60))
        query = _sequence(_ramp(107), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = constrained_dtw(reference, query, distance)
        pairs = dict(zip(path.reference_indices.tolist(), path.query_indices.tolist()))
        assert pairs[30] == pytest.approx(53, abs=6)

    def test_refuses_a_length_ratio_the_step_pattern_cannot_reach(self) -> None:
        # Symmetric P=1 bounds the slope to [1/2, 2], so a 3x length ratio has
        # no admissible path at all.  Failing loudly is the point: a silently
        # truncated or slope-violating path would be reported as an alignment.
        reference = _sequence(_ramp(40))
        query = _sequence(_ramp(121), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        with pytest.raises(ValueError, match="no admissible DTW path"):
            constrained_dtw(reference, query, distance, band_fraction=1.0)

    def test_path_is_monotonic_by_construction(self) -> None:
        reference = _sequence(_ramp(70))
        query = _sequence(_ramp(70, phase=0.13), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = constrained_dtw(reference, query, distance)
        assert (np.diff(path.query_indices) >= 0).all()
        assert (np.diff(path.reference_indices) >= 0).all()

    def test_step_pattern_bounds_local_expansion(self) -> None:
        # Symmetric P=1 forbids two consecutive moves in the same direction, so
        # no single reference index can absorb an unbounded run of query
        # indices however tempting the cost surface is.
        reference = _sequence(_ramp(60))
        query = _sequence(_ramp(60, phase=0.4), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = constrained_dtw(reference, query, distance)
        fan_in = np.bincount(path.reference_indices)
        assert fan_in.max() <= 2

    def test_endpoints_are_anchored(self) -> None:
        reference = _sequence(_ramp(40))
        query = _sequence(_ramp(45), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = constrained_dtw(reference, query, distance)
        assert (path.reference_indices[0], path.query_indices[0]) == (0, 0)
        assert (path.reference_indices[-1], path.query_indices[-1]) == (39, 44)

    def test_band_actually_constrains_the_path(self) -> None:
        reference = _sequence(_ramp(60))
        query = _sequence(_ramp(60, phase=0.5), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = constrained_dtw(reference, query, distance, band_fraction=0.05)
        normalized = np.abs(
            path.reference_indices / 59.0 - path.query_indices / 59.0
        )
        assert normalized.max() <= 0.05 + 1e-9

    def test_unsupported_cells_do_not_become_the_cheapest_route(self) -> None:
        reference = _sequence(_ramp(40))
        query = _sequence(_ramp(40, phase=0.05), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        # Knock a hole in the middle of the matrix.  If missing data were free,
        # the path would divert straight through it.
        holed = distance.copy()
        holed[15:25, 15:25] = np.nan
        path = constrained_dtw(reference, query, holed)
        pairs = list(zip(path.reference_indices.tolist(), path.query_indices.tolist()))
        inside = [1 for r, q in pairs if 15 <= r < 25 and 15 <= q < 25]
        assert len(inside) < 10


class TestDiagnosticsAndAgreement:
    def test_diagnostics_report_departure_from_uniform_time(self) -> None:
        reference = _sequence(_ramp(60))
        query = _sequence(_ramp(60), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        path = equal_percentage_path(reference, query, distance)
        diagnostics = path_diagnostics(path, reference, query)
        assert diagnostics["mean_absolute_departure_from_uniform_seconds"] < 0.2
        assert diagnostics["is_monotonic"] == 1.0

    def test_agreement_is_reported_for_every_method_pair(self) -> None:
        reference = _sequence(_ramp(50))
        query = _sequence(_ramp(50, phase=0.1), recording_id="other")
        distance, _ = masked_distance_matrix(reference, query)
        paths = [
            equal_percentage_path(reference, query, distance),
            nearest_neighbour_path(reference, query, distance),
            constrained_dtw(reference, query, distance),
        ]
        rows = method_agreement(paths, reference, query)
        assert len(rows) == 3
        assert all(np.isfinite(mean) for _a, _b, mean, _max in rows)

    def test_band_fraction_default_is_the_frozen_policy(self) -> None:
        assert BAND_FRACTION == 0.10
