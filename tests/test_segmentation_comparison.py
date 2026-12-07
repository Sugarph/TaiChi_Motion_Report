"""Experiment 5B comparison, agreement, consensus and review-packet behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from taichi_motion.alignment.reference_scope import RecordingSignals
from taichi_motion.segmentation.comparison import (
    AGREEMENT_TOLERANCES,
    CONSENSUS_METHODS,
    MINIMUM_SEGMENT_SECONDS,
    PENDING_REVIEW,
    REVIEW_STATUS_VOCABULARY,
    BoundarySet,
    RecordingSegmentation,
    agreement_matrix,
    build_tables,
    consensus_boundaries,
    review_candidates,
    segment_recording,
)


def _signals(
    energy: np.ndarray, *, hz: float = 30.0, recording_id: str = "rec"
) -> RecordingSignals:
    count = energy.size
    stamps = (np.arange(count, dtype=np.int64) * int(1e9 / hz)) + 1_000
    return RecordingSignals(
        recording_id=recording_id,
        source_frames=np.arange(count, dtype=np.int64),
        timestamps_ns=stamps,
        motion_energy=energy.astype(np.float64),
    )


def _angles(count: int, steps: list[int], *, seed: int = 0) -> dict[int, list[float]]:
    """Eight angle channels with planted mean steps at the given frames."""

    rng = np.random.default_rng(seed)
    values = np.zeros((count, 8))
    level = rng.normal(60.0, 10.0, 8)
    edges = [0, *steps, count]
    for start, stop in zip(edges[:-1], edges[1:], strict=True):
        values[start:stop] = level + rng.normal(0.0, 0.4, (stop - start, 8))
        level = level + rng.normal(0.0, 12.0, 8)
    return {index: list(values[index]) for index in range(count)}


def _segmentation(
    *, count: int = 2700, steps: list[int] | None = None, recording_id: str = "rec"
) -> RecordingSegmentation:
    steps = steps if steps is not None else [700, 1400, 2100]
    energy = np.full(count, 1.0)
    for step in steps:
        energy[step - 20 : step + 20] = 0.05
    signals = _signals(energy, recording_id=recording_id)
    return segment_recording(signals, _angles(count, steps))


class TestSegmentRecording:
    def test_runs_every_method(self) -> None:
        result = _segmentation()
        assert [item.method_id for item in result.boundary_sets] == [
            "S0_whole_sequence",
            "S1_fixed_duration",
            "S2_energy_minima",
            "S3_energy_change",
            "S4_pelt_angles",
            "S5_kernel_angles",
        ]

    def test_whole_sequence_has_no_boundaries_and_one_segment(self) -> None:
        result = _segmentation()
        item = result.by_method("S0_whole_sequence")
        assert item.seconds == ()
        assert len(item.segments(result.duration_seconds)) == 1

    def test_change_point_methods_find_the_planted_angle_steps(self) -> None:
        result = _segmentation(steps=[700, 1400, 2100])
        expected = [700 / 30.0, 1400 / 30.0, 2100 / 30.0]
        for method_id in ("S4_pelt_angles", "S5_kernel_angles"):
            found = result.by_method(method_id).seconds
            assert found, method_id
            for target in expected:
                assert min(abs(f - target) for f in found) <= 0.5, method_id

    def test_no_boundary_lands_outside_the_recording(self) -> None:
        result = _segmentation()
        for item in result.boundary_sets:
            assert all(0.0 < second < result.duration_seconds for second in item.seconds)

    def test_no_method_proposes_a_segment_below_the_minimum(self) -> None:
        result = _segmentation()
        for method_id in ("S4_pelt_angles", "S5_kernel_angles"):
            item = result.by_method(method_id)
            spans = item.segments(result.duration_seconds)
            assert all(
                stop - start >= MINIMUM_SEGMENT_SECONDS - 1e-6 for start, stop in spans
            ), method_id

    def test_boundaries_are_strictly_increasing_and_unique(self) -> None:
        result = _segmentation()
        for item in result.boundary_sets:
            assert list(item.seconds) == sorted(set(item.seconds))

    def test_is_deterministic(self) -> None:
        first = _segmentation()
        second = _segmentation()
        for a, b in zip(first.boundary_sets, second.boundary_sets, strict=True):
            assert a.seconds == b.seconds

    def test_uses_real_timestamps_not_a_uniform_clock(self) -> None:
        """A dropout must shift later boundary times, not be smoothed over."""

        count = 2700
        steps = [700, 1400, 2100]
        energy = np.full(count, 1.0)
        for step in steps:
            energy[step - 20 : step + 20] = 0.05

        regular = _signals(energy)
        gapped = RecordingSignals(
            recording_id="rec",
            source_frames=regular.source_frames,
            timestamps_ns=regular.timestamps_ns
            + np.where(np.arange(count) >= 1000, int(2e9), 0),
            motion_energy=regular.motion_energy,
        )
        angles = _angles(count, steps)
        a = segment_recording(regular, angles).by_method("S4_pelt_angles").seconds
        b = segment_recording(gapped, angles).by_method("S4_pelt_angles").seconds
        late_a = [v for v in a if v > 40.0]
        late_b = [v for v in b if v > 40.0]
        assert late_a and late_b
        assert min(late_b) > min(late_a) + 1.0

    def test_reports_unavailable_when_angles_are_missing(self) -> None:
        count = 900
        signals = _signals(np.ones(count))
        result = segment_recording(signals, {})
        for method_id in ("S4_pelt_angles", "S5_kernel_angles"):
            item = result.by_method(method_id)
            assert item.status == "unavailable"
            assert item.seconds == ()


class TestAgreement:
    def _fixed(self, recording_id="rec", **method_seconds) -> RecordingSegmentation:
        sets = tuple(
            BoundarySet(
                method_id=name,
                recording_id=recording_id,
                seconds=tuple(values),
                source_frames=tuple(int(v * 30) for v in values),
                timestamps_ns=tuple(int(v * 1e9) for v in values),
            )
            for name, values in method_seconds.items()
        )
        grid = np.arange(0.0, 100.0, 0.1)
        return RecordingSegmentation(
            recording_id=recording_id,
            duration_seconds=100.0,
            grid_seconds=grid,
            grid_frames=(grid * 30).astype(np.int64),
            grid_timestamps_ns=(grid * 1e9).astype(np.int64),
            angles=np.zeros((grid.size, 8)),
            energy=np.ones(grid.size),
            boundary_sets=sets,
        )

    def test_identical_boundary_sets_agree_completely(self) -> None:
        result = self._fixed(A=[10.0, 20.0, 30.0], B=[10.0, 20.0, 30.0])
        matrix = agreement_matrix(result, 0.25)
        assert matrix[("A", "B")] == (3, 3, 1.0)

    def test_tolerance_decides_whether_a_near_miss_counts(self) -> None:
        result = self._fixed(A=[10.0], B=[10.4])
        assert agreement_matrix(result, 0.25)[("A", "B")][0] == 0
        assert agreement_matrix(result, 0.50)[("A", "B")][0] == 1
        assert agreement_matrix(result, 1.00)[("A", "B")][0] == 1

    def test_agreement_is_directional(self) -> None:
        """One method's boundaries all matched, the other's mostly not.

        Collapsing this to a single symmetric number would hide exactly the
        over-segmentation the comparison exists to expose.
        """

        result = self._fixed(Coarse=[10.0], Fine=[10.0, 20.0, 30.0, 40.0])
        matrix = agreement_matrix(result, 0.25)
        assert matrix[("Coarse", "Fine")] == (1, 1, 1.0)
        assert matrix[("Fine", "Coarse")][0] == 1
        assert matrix[("Fine", "Coarse")][2] == pytest.approx(0.25)

    def test_an_empty_method_matches_nothing(self) -> None:
        result = self._fixed(A=[10.0, 20.0], B=[])
        assert agreement_matrix(result, 1.0)[("A", "B")] == (0, 2, 0.0)
        assert np.isnan(agreement_matrix(result, 1.0)[("B", "A")][2])

    def test_tolerances_are_the_frozen_set(self) -> None:
        assert AGREEMENT_TOLERANCES == (0.25, 0.50, 1.00)


class TestConsensusAndReview:
    def test_only_evidence_driven_methods_vote(self) -> None:
        """A fixed 15 s grid must not be able to manufacture consensus."""

        assert "S1_fixed_duration" not in CONSENSUS_METHODS
        assert "S0_whole_sequence" not in CONSENSUS_METHODS
        assert set(CONSENSUS_METHODS) == {
            "S2_energy_minima",
            "S3_energy_change",
            "S4_pelt_angles",
            "S5_kernel_angles",
        }

    def test_nearby_proposals_group_into_one_event(self) -> None:
        result = _segmentation()
        grouped = consensus_boundaries(result, tolerance=1.0)
        times = [float(item["seconds"]) for item in grouped]
        assert times == sorted(times)
        assert all(b - a > 1.0 for a, b in zip(times[:-1], times[1:], strict=True))

    def test_support_never_exceeds_the_number_of_voting_methods(self) -> None:
        result = _segmentation()
        for item in consensus_boundaries(result):
            assert 1 <= int(item["support"]) <= len(CONSENSUS_METHODS)
            assert len(item["methods"]) == len(set(item["methods"]))

    def test_review_candidates_are_deduplicated_and_capped(self) -> None:
        result = _segmentation()
        candidates = review_candidates(result, limit=5)
        assert len(candidates) <= 5
        times = sorted(float(c["seconds"]) for c in candidates)
        assert all(b - a > 1.0 for a, b in zip(times[:-1], times[1:], strict=True))

    def test_every_review_candidate_starts_pending(self) -> None:
        result = _segmentation()
        for candidate in review_candidates(result):
            assert candidate["review_status"] == PENDING_REVIEW
            assert candidate["reviewer_note"] == ""

    def test_review_candidates_meet_the_support_threshold(self) -> None:
        result = _segmentation()
        for candidate in review_candidates(result, minimum_support=2):
            assert int(candidate["support"]) >= 2

    def test_candidates_carry_measured_context(self) -> None:
        result = _segmentation()
        candidates = review_candidates(result)
        assert candidates
        for candidate in candidates:
            assert candidate["context_start_seconds"] < float(candidate["seconds"])
            assert candidate["context_end_seconds"] > float(candidate["seconds"])
            assert "local_mean_motion_energy" in candidate
            assert "max_mean_angle_shift_degrees" in candidate

    def test_ranking_ignores_local_evidence(self) -> None:
        """Support and agreement decide the order, never how dramatic it looks."""

        result = _segmentation()
        candidates = review_candidates(result)
        keys = [
            (-int(c["support"]), float(c["spread_seconds"])) for c in candidates
        ]
        assert keys == sorted(keys)


class TestTables:
    def test_no_table_asserts_a_semantic_label(self) -> None:
        tables = build_tables([_segmentation()])
        forbidden = ("phase", "posture_name", "technique", "movement_name", "action_name")
        for table in tables.values() if isinstance(tables, dict) else tables:
            for row in table.rows:
                for cell in row:
                    text = str(cell).lower()
                    for word in forbidden:
                        assert word not in text, f"{table.role}: {cell!r}"

    def test_boundaries_are_labelled_as_candidates(self) -> None:
        tables = {t.role: t for t in build_tables([_segmentation()])}
        table = tables["boundary_proposals"]
        column = table.columns.index("claim")
        assert table.rows
        assert all(
            row[column] == "candidate_boundary_not_semantic" for row in table.rows
        )

    def test_segments_carry_no_correspondence_claim(self) -> None:
        tables = {t.role: t for t in build_tables([_segmentation()])}
        table = tables["segment_proposals"]
        column = table.columns.index("correspondence_claim")
        assert all(row[column] == "no_correspondence_claim" for row in table.rows)

    def test_agreement_rows_say_they_are_not_accuracy(self) -> None:
        tables = {t.role: t for t in build_tables([_segmentation()])}
        table = tables["inter_method_agreement"]
        column = table.columns.index("interpretation")
        assert table.rows
        assert all(
            row[column] == "inter_method_agreement_not_accuracy" for row in table.rows
        )

    def test_review_rows_are_all_pending(self) -> None:
        tables = {t.role: t for t in build_tables([_segmentation()])}
        table = tables["review_candidates"]
        column = table.columns.index("review_status")
        assert table.rows
        assert all(row[column] == PENDING_REVIEW for row in table.rows)

    def test_review_vocabulary_is_published_but_only_pending_is_written(self) -> None:
        tables = {t.role: t for t in build_tables([_segmentation()])}
        settings = dict(tables["configuration"].rows)
        assert settings["review_status_vocabulary"] == "|".join(REVIEW_STATUS_VOCABULARY)
        assert settings["semantic_boundary_validation"] == "pending_human_review"

    def test_configuration_records_what_signal_each_method_saw(self) -> None:
        tables = {t.role: t for t in build_tables([_segmentation()])}
        settings = dict(tables["configuration"].rows)
        for method_id in (
            "S0_whole_sequence",
            "S1_fixed_duration",
            "S2_energy_minima",
            "S3_energy_change",
            "S4_pelt_angles",
            "S5_kernel_angles",
        ):
            assert f"signal:{method_id}" in settings
        # The two change-point families must see identical input, so that a
        # difference between them is attributable to the algorithm.
        assert settings["signal:S4_pelt_angles"] == settings["signal:S5_kernel_angles"]


class TestIndependenceFromAlignmentWork:
    def test_segmentation_does_not_import_the_correspondence_modules(self) -> None:
        """Experiment 5B must owe nothing to Experiments 6, 7 or 8.

        Importing the segmentation package in a fresh interpreter must not drag
        in DTW, TCC or the deviation analysis, or its boundaries could no longer
        be treated as independent evidence about them.
        """

        import os
        import subprocess
        import sys
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        code = (
            "import sys; import taichi_motion.segmentation.comparison; "
            "print(','.join(sorted(m for m in sys.modules "
            "if 'tcc' in m or 'baselines' in m or 'deviation' in m)))"
        )
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(root / "src")
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.strip() == ""
