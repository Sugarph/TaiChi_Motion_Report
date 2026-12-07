"""Experiment 5 boundary-proposal behaviour."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from taichi_motion.alignment.reference_scope import (
    BOUNDARY_METHODS,
    FIXED_WINDOW_SECONDS,
    RecordingSignals,
    ReviewedEvents,
    build_tables,
    detect_energy_change,
    detect_energy_minima,
    fixed_windows,
    intervals_of,
    propose_boundaries,
    read_reviewed_events,
    reviewed_boundaries,
    self_similarity_boundaries,
    whole_sequence,
)


def _signals(
    energy: np.ndarray,
    *,
    hz: float = 30.0,
    recording_id: str = "rec",
) -> RecordingSignals:
    count = energy.size
    stamps = (np.arange(count, dtype=np.int64) * int(1e9 / hz)) + 1_000
    return RecordingSignals(
        recording_id=recording_id,
        source_frames=np.arange(count, dtype=np.int64),
        timestamps_ns=stamps,
        motion_energy=energy.astype(np.float64),
    )


def _pending() -> ReviewedEvents:
    return ReviewedEvents(status="pending_human_review", rows=(), path=Path("absent.csv"))


class TestWholeSequence:
    def test_produces_exactly_one_interval(self) -> None:
        signals = _signals(np.ones(300))
        result = whole_sequence(signals)
        assert intervals_of(signals, result) == [(0, 299)]

    def test_is_always_available_as_the_mandatory_baseline(self) -> None:
        signals = _signals(np.full(120, np.nan))
        assert whole_sequence(signals).status == "available"


class TestFixedWindows:
    def test_splits_on_real_elapsed_time_not_frame_count(self) -> None:
        # 60 s at 30 Hz, cut every 15 s, gives four intervals.
        signals = _signals(np.ones(1801))
        result = fixed_windows(signals, window_seconds=15.0)
        spans = intervals_of(signals, result)
        assert len(spans) == 4
        seconds = signals.seconds
        durations = [seconds[stop] - seconds[start] for start, stop in spans]
        assert all(abs(value - 15.0) < 0.1 for value in durations)

    def test_merges_a_trailing_sliver_instead_of_publishing_it(self) -> None:
        # 32 s: a 15/15/2 split would leave a 2 s stub, which is merged back.
        signals = _signals(np.ones(961))
        result = fixed_windows(signals, window_seconds=15.0)
        spans = intervals_of(signals, result)
        seconds = signals.seconds
        assert len(spans) == 2
        assert seconds[spans[-1][1]] - seconds[spans[-1][0]] > 15.0

    def test_keeps_a_substantial_trailing_window(self) -> None:
        # 25 s: the trailing 10 s exceeds half the nominal width, so it stays.
        signals = _signals(np.ones(751))
        spans = intervals_of(signals, fixed_windows(signals, window_seconds=15.0))
        assert len(spans) == 2


class TestEnergyMinima:
    def test_finds_a_planted_quiet_trough(self) -> None:
        energy = np.full(900, 1.0)
        energy[440:460] = 0.05
        signals = _signals(energy)
        result = detect_energy_minima(signals)
        interior = [int(v) for v in result.indices.tolist()][1:-1]
        assert len(interior) == 1
        assert 430 <= interior[0] <= 470

    def test_ignores_troughs_above_the_relative_threshold(self) -> None:
        energy = np.full(900, 1.0)
        energy[440:460] = 0.95  # a dip, but nowhere near quiet
        signals = _signals(energy)
        interior = [int(v) for v in detect_energy_minima(signals).indices.tolist()][1:-1]
        assert interior == []

    def test_refractory_collapses_one_trough_reported_twice(self) -> None:
        energy = np.full(900, 1.0)
        energy[440:450] = 0.05
        energy[460:470] = 0.04  # 0.33 s later: the same physical pause
        signals = _signals(energy)
        interior = [int(v) for v in detect_energy_minima(signals).indices.tolist()][1:-1]
        assert len(interior) == 1

    def test_separated_troughs_both_survive(self) -> None:
        energy = np.full(1800, 1.0)
        energy[300:320] = 0.05
        energy[1200:1220] = 0.05  # 30 s later
        signals = _signals(energy)
        interior = [int(v) for v in detect_energy_minima(signals).indices.tolist()][1:-1]
        assert len(interior) == 2

    def test_reports_unavailable_when_no_energy_is_supported(self) -> None:
        signals = _signals(np.full(600, np.nan))
        result = detect_energy_minima(signals)
        assert result.status == "unavailable"
        assert intervals_of(signals, result) == []


class TestEnergyChange:
    def test_finds_a_planted_step(self) -> None:
        energy = np.concatenate([np.full(450, 0.2), np.full(450, 1.6)])
        signals = _signals(energy)
        interior = [int(v) for v in detect_energy_change(signals).indices.tolist()][1:-1]
        assert len(interior) >= 1
        assert any(400 <= value <= 500 for value in interior)


class TestSelfSimilarityAndReview:
    def test_candidate_endpoints_become_boundaries_without_promotion(self) -> None:
        signals = _signals(np.ones(600))
        rows = [
            {
                "first_start_frame": "100",
                "first_end_frame": "160",
                "second_start_frame": "400",
                "second_end_frame": "460",
            }
        ]
        result = self_similarity_boundaries(signals, rows)
        assert {100, 160, 400, 460} <= set(int(v) for v in result.indices.tolist())
        assert result.reason == "candidate_endpoints_not_accepted_phases"

    def test_absent_human_contract_stays_pending_and_empty(self, tmp_path: Path) -> None:
        reviewed = read_reviewed_events(tmp_path)
        assert reviewed.status == "pending_human_review"
        assert reviewed.rows == ()

        signals = _signals(np.ones(300))
        result = reviewed_boundaries(signals, reviewed)
        assert result.status == "pending_human_review"
        # The critical property: nothing was invented to fill the gap.
        assert result.indices.size == 0
        assert intervals_of(signals, result) == []

    def test_present_human_contract_is_used(self, tmp_path: Path) -> None:
        config = tmp_path / "config"
        config.mkdir()
        (config / "reviewed_key_events.csv").write_text(
            "recording_id,event_id,bag_timestamp_ns,event_kind,reviewer_id,review_date,note\n"
            "rec,e1,5000000000,transition,alice,2026-09-10,planted\n",
            encoding="utf-8",
        )
        reviewed = read_reviewed_events(tmp_path)
        assert reviewed.status == "present"
        signals = _signals(np.ones(300))
        result = reviewed_boundaries(signals, reviewed)
        assert result.status == "available"
        assert result.indices.size == 3

    def test_malformed_contract_is_rejected_not_ignored(self, tmp_path: Path) -> None:
        config = tmp_path / "config"
        config.mkdir()
        (config / "reviewed_key_events.csv").write_text(
            "recording_id,when\nrec,5\n", encoding="utf-8"
        )
        with pytest.raises(ValueError, match="missing columns"):
            read_reviewed_events(tmp_path)


class TestTables:
    def test_every_interval_declares_no_correspondence(self) -> None:
        energy = np.concatenate([np.full(600, 1.0), np.full(60, 0.05), np.full(600, 1.0)])
        signals = _signals(energy)
        proposals = {signals.recording_id: propose_boundaries(signals, (), _pending())}
        tables = {table.role: table for table in build_tables([signals], proposals, _pending())}

        claim = tables["interval_proposals"].columns.index("correspondence_claim")
        assert tables["interval_proposals"].rows
        assert all(row[claim] == "no_correspondence_claim" for row in tables["interval_proposals"].rows)

        method_claim = tables["boundary_methods"].columns.index("correspondence_claim")
        assert all(
            row[method_claim] == "no_correspondence_claim"
            for row in tables["boundary_methods"].rows
        )

    def test_review_status_records_the_pending_state(self) -> None:
        signals = _signals(np.ones(600))
        proposals = {signals.recording_id: propose_boundaries(signals, (), _pending())}
        tables = {table.role: table for table in build_tables([signals], proposals, _pending())}
        row = tables["review_status"].rows[0]
        assert row[1] == "pending_human_review"
        assert row[2] == 0

    def test_all_methods_are_represented(self) -> None:
        signals = _signals(np.ones(600))
        proposals = propose_boundaries(signals, (), _pending())
        assert [item.method_id for item in proposals] == [m for m, _f, _d in BOUNDARY_METHODS]

    def test_sensitivity_marks_the_frozen_primary(self) -> None:
        signals = _signals(np.ones(1800))
        proposals = {signals.recording_id: propose_boundaries(signals, (), _pending())}
        tables = {table.role: table for table in build_tables([signals], proposals, _pending())}
        rows = tables["parameter_sensitivity"].rows
        primary = [
            row
            for row in rows
            if row[1] == "B_fixed_duration" and row[2] == "window_seconds" and row[6] == "primary"
        ]
        assert len(primary) == 1
        assert float(primary[0][3]) == pytest.approx(FIXED_WINDOW_SECONDS)
