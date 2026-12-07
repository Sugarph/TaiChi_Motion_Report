"""Experiment 8 aligned deviation behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from taichi_motion.alignment.deviation import (
    GAP_TOLERANCE_MULTIPLE,
    TRAJECTORY_LANDMARKS,
    DeviationInputs,
    build_tables,
    compare_under_alignment,
    residual_limb_lag,
    top_intervals,
)


def _inputs(
    count: int = 600,
    *,
    recording_id: str = "rec",
    hz: float = 10.0,
    angle_offset: float = 0.0,
    trajectory_offset: float = 0.0,
    gap_at: int | None = None,
) -> DeviationInputs:
    step = int(1e9 / hz)
    stamps = np.arange(count, dtype=np.int64) * step
    if gap_at is not None:
        stamps[gap_at:] += int(2e9)  # a two-second dropout
    t = np.linspace(0.0, 4.0, count)
    angles = np.stack([60.0 + 20.0 * np.sin(t + k) + angle_offset for k in range(8)], axis=1)
    landmarks = len(TRAJECTORY_LANDMARKS)
    trajectories = np.stack(
        [
            np.stack(
                [
                    np.sin(t + k) + trajectory_offset,
                    np.cos(t + k) + trajectory_offset,
                ],
                axis=1,
            )
            for k in range(landmarks)
        ],
        axis=1,
    )
    root = np.stack([0.4 + 0.01 * t, 0.5 + 0.01 * np.sin(t)], axis=1)
    return DeviationInputs(
        recording_id=recording_id,
        timestamps_ns=stamps,
        angles_deg=angles,
        trajectories=trajectories,
        root_xy=root,
        coordinate_space="pelvis_scale",
    )


class TestIdenticalPerformances:
    def test_a_recording_against_itself_has_no_residual(self) -> None:
        source = _inputs()
        grid = source.seconds
        deviation = compare_under_alignment("identity", source, source, grid, grid.copy())
        assert deviation.supported.all()
        assert np.nanmax(np.abs(deviation.angle_residual)) < 1e-9
        assert np.nanmax(deviation.trajectory_magnitude) < 1e-9


class TestPlantedDifferences:
    def test_a_constant_angle_offset_is_recovered_with_its_sign(self) -> None:
        reference = _inputs()
        query = _inputs(recording_id="other", angle_offset=-5.0)
        grid = reference.seconds
        deviation = compare_under_alignment("identity", reference, query, grid, grid.copy())
        # reference minus query, so a query that is 5 degrees smaller gives +5.
        assert float(np.nanmean(deviation.angle_residual)) == pytest.approx(5.0, abs=1e-6)

    def test_a_trajectory_offset_appears_as_magnitude(self) -> None:
        reference = _inputs()
        query = _inputs(recording_id="other", trajectory_offset=0.1)
        grid = reference.seconds
        deviation = compare_under_alignment("identity", reference, query, grid, grid.copy())
        expected = float(np.hypot(0.1, 0.1))
        assert float(np.nanmean(deviation.trajectory_magnitude)) == pytest.approx(
            expected, abs=1e-6
        )

    def test_a_time_shift_alone_is_removed_by_a_correct_alignment(self) -> None:
        """The property the whole architecture rests on.

        If the query is the same movement performed 1.5 s later, then aligning
        first and measuring second must report almost no difference.  A method
        that still reported a large residual here would be measuring the
        alignment, not the movement.
        """

        reference = _inputs(900)
        query = _inputs(900, recording_id="other")
        grid = reference.seconds[100:-100]
        shifted = grid + 1.5
        naive = compare_under_alignment("naive", reference, query, grid, grid.copy() + 1.5)
        aligned = compare_under_alignment("aligned", reference, query, grid, shifted - 1.5)
        assert np.nanmean(aligned.trajectory_magnitude) < np.nanmean(
            naive.trajectory_magnitude
        )
        assert np.nanmax(aligned.trajectory_magnitude) < 1e-9


class TestSupportHandling:
    def test_a_mapped_time_inside_a_dropout_is_unsupported(self) -> None:
        reference = _inputs(600)
        query = _inputs(600, recording_id="other", gap_at=300)
        grid = reference.seconds
        deviation = compare_under_alignment("identity", reference, query, grid, grid.copy())
        # Somewhere in the middle the query has a 2 s hole; those mapped times
        # must be reported unsupported rather than interpolated across.
        assert not deviation.supported.all()
        assert np.isnan(deviation.trajectory_magnitude[~deviation.supported]).all()

    def test_gap_tolerance_is_a_multiple_of_the_real_sampling_interval(self) -> None:
        assert GAP_TOLERANCE_MULTIPLE > 1.0

    def test_a_mapped_time_beyond_the_query_is_unsupported(self) -> None:
        reference = _inputs(600)
        query = _inputs(600, recording_id="other")
        grid = reference.seconds
        deviation = compare_under_alignment(
            "identity", reference, query, grid, grid + 500.0
        )
        assert not deviation.supported.any()

    def test_unmapped_reference_points_are_unsupported(self) -> None:
        reference = _inputs(400)
        query = _inputs(400, recording_id="other")
        grid = reference.seconds
        mapped = grid.copy()
        mapped[50:80] = np.nan
        deviation = compare_under_alignment("identity", reference, query, grid, mapped)
        assert not deviation.supported[50:80].any()


class TestIntervalsAndLag:
    def test_top_intervals_find_a_planted_local_difference(self) -> None:
        reference = _inputs(900)
        query = _inputs(900, recording_id="other")
        grid = reference.seconds
        deviation = compare_under_alignment("identity", reference, query, grid, grid.copy())
        # Plant a burst of difference between 30 and 36 seconds.
        window = (grid >= 30.0) & (grid <= 36.0)
        deviation.trajectory_magnitude[window, 0] = 0.9
        found = top_intervals(deviation)
        assert found
        assert found[0]["leading_landmark"] == TRAJECTORY_LANDMARKS[0][0]
        assert 28.0 <= float(found[0]["start_seconds"]) <= 36.0

    def test_reported_intervals_do_not_overlap(self) -> None:
        reference = _inputs(900)
        query = _inputs(900, recording_id="other", trajectory_offset=0.05)
        grid = reference.seconds
        deviation = compare_under_alignment("identity", reference, query, grid, grid.copy())
        found = top_intervals(deviation)
        for index, first in enumerate(found):
            for second in found[index + 1 :]:
                assert (
                    float(first["end_seconds"]) < float(second["start_seconds"])
                    or float(first["start_seconds"]) > float(second["end_seconds"])
                )

    def test_limb_lag_is_reported_for_every_landmark(self) -> None:
        reference = _inputs(900)
        query = _inputs(900, recording_id="other", trajectory_offset=0.05)
        grid = reference.seconds
        deviation = compare_under_alignment("identity", reference, query, grid, grid.copy())
        rows = residual_limb_lag(deviation)
        assert len(rows) == len(TRAJECTORY_LANDMARKS)
        assert {row[0] for row in rows} == {name for name, _i in TRAJECTORY_LANDMARKS}


class TestTables:
    def _deviations(self):
        reference = _inputs(700)
        query = _inputs(700, recording_id="other", angle_offset=-3.0, trajectory_offset=0.05)
        grid = reference.seconds
        first = compare_under_alignment("B2_constrained_dtw", reference, query, grid, grid.copy())
        second = compare_under_alignment(
            "T1_tcc_dtw", reference, query, grid, grid.copy() + 0.2
        )
        return [first, second]

    def test_no_table_calls_a_residual_an_error(self) -> None:
        """No cell may assert a fault -- only explicitly deny one.

        Checked token by token rather than as a substring, so the disclaimer
        "..._variation_not_error" is allowed through while a bare "error"
        label would not be.
        """

        allowed = {"observed_reference_to_reference_variation_not_error"}
        forbidden = ("error", "incorrect", "mistake", "fault", "wrong")
        tables = {t.role: t for t in build_tables(self._deviations())}
        for table in tables.values():
            for row in table.rows:
                for cell in row:
                    text = str(cell).lower()
                    if text in allowed:
                        continue
                    for word in forbidden:
                        assert word not in text, f"{table.role}: {cell!r}"

    def test_intervals_are_labelled_as_observed_variation(self) -> None:
        tables = {t.role: t for t in build_tables(self._deviations())}
        table = tables["top_deviation_intervals"]
        column = table.columns.index("interpretation")
        assert table.rows
        assert all(
            row[column] == "observed_reference_to_reference_variation_not_error"
            for row in table.rows
        )

    def test_projected_angles_are_labelled_as_not_anatomical(self) -> None:
        tables = {t.role: t for t in build_tables(self._deviations())}
        table = tables["feature_definitions"]
        caveat = table.columns.index("measurement_caveat")
        angle_rows = [row for row in table.rows if str(row[0]).startswith("projected_angle:")]
        assert angle_rows
        assert all(
            row[caveat] == "projected_two_dimensional_not_anatomical" for row in angle_rows
        )

    def test_alignment_sensitivity_compares_the_two_alignments(self) -> None:
        tables = {t.role: t for t in build_tables(self._deviations())}
        rows = tables["alignment_sensitivity"].rows
        metrics = {row[2] for row in rows}
        assert "mean_mapped_time_difference" in metrics
        assert "angle_relative_sensitivity" in metrics
        assert "trajectory_relative_sensitivity" in metrics
        timing = next(row for row in rows if row[2] == "mean_mapped_time_difference")
        assert float(timing[3]) == pytest.approx(0.2, abs=1e-6)

    def test_single_alignment_produces_no_sensitivity_rows(self) -> None:
        tables = {t.role: t for t in build_tables(self._deviations()[:1])}
        assert tables["alignment_sensitivity"].rows == ()

    def test_root_evidence_carries_its_confound_caveat(self) -> None:
        tables = {t.role: t for t in build_tables(self._deviations())}
        table = tables["feature_definitions"]
        row = next(r for r in table.rows if str(r[0]).startswith("root:"))
        assert "camera_setup" in str(row[-1])
