"""Study infrastructure: tests use known clocks, not Tai Chi quality labels."""

from dataclasses import replace
import csv
import json
import numpy as np
import pytest

from taichi_motion.alignment.features import SequenceFeatures
from taichi_motion.alignment.reference_scope import RecordingSignals
from taichi_motion.alignment.segmented_tcc import (
    CoarseScaffold,
    PublishedSegmentation,
    SegmentInterval,
    associate_scopes,
)


def sequence(rid, times, values=None):
    times = np.asarray(times, float)
    values = times[:, None] if values is None else np.asarray(values, float)
    return SequenceFeatures(
        rid,
        "fixture",
        np.arange(len(times)),
        np.arange(len(times)),
        np.rint(times * 1e9).astype(np.int64) + 1000,
        values,
        np.isfinite(values),
        tuple(f"x{i}" for i in range(values.shape[1])),
        "fixture",
    )


def segmentation(a, b, edges=None, policy="S3_energy_change"):
    intervals = {}
    for seq in (a, b):
        cuts = edges if edges is not None else [0.0, seq.seconds[-1]]
        intervals[seq.recording_id, policy] = tuple(
            SegmentInterval(seq.recording_id, policy, i, lo, hi)
            for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True))
        )
    return PublishedSegmentation("fixture", "fixture", intervals)


def scaffold(a, b, mapped=None):
    return CoarseScaffold(
        "fixture",
        a.recording_id,
        b.recording_id,
        a.seconds,
        a.seconds.copy() if mapped is None else np.asarray(mapped, float),
    )


def test_timing_denominators_do_not_reward_missing_predictions():
    from taichi_motion.alignment.study_metrics import TimingTruth, timing_metrics

    truth = TimingTruth.point(np.array([1.0, 2.0, 3.0, 4.0]))
    got = timing_metrics(
        np.array([1.0, np.nan, 3.4, 4.0]), truth, np.array([True, False, False, True])
    )
    assert got["truth_points"] == 4
    assert got["available_truth_points"] == 3
    assert got["observed_truth_points"] == 2
    assert got["within_0.2_all_truth"] == 0.5
    assert got["within_0.2_available"] == pytest.approx(2 / 3)
    assert got["timing_mae_seconds"] == pytest.approx(0.4 / 3)


def test_hold_truth_is_an_interval_and_invalid_truth_stays_excluded():
    from taichi_motion.alignment.study_metrics import TimingTruth, timing_metrics

    truth = TimingTruth(
        np.array([0.0, 2.0, np.nan]),
        np.array([1.0, 4.0, np.nan]),
        np.array([True, True, False]),
    )
    got = timing_metrics(np.array([0.8, 5.0, 999.0]), truth)
    assert got["truth_points"] == 2
    assert got["timing_mae_seconds"] == 0.5
    assert got["timing_max_seconds"] == 1.0


def test_bad_truth_interval_is_rejected():
    from taichi_motion.alignment.study_metrics import TimingTruth

    with pytest.raises(ValueError):
        TimingTruth(np.array([2.0]), np.array([1.0]), np.array([True]))


def test_composition_never_bridges_missing_or_extrapolates():
    from taichi_motion.alignment.study_metrics import interpolate_supported

    got = interpolate_supported(
        np.arange(5.0),
        np.array([0.0, 2.0, np.nan, 6.0, 8.0]),
        np.array([-0.1, 0.0, 0.5, 1.5, 2.0, 2.5, 3.5, 4.0, 4.1]),
    )
    np.testing.assert_allclose(
        got,
        [np.nan, 0.0, 1.0, np.nan, np.nan, np.nan, 7.0, 8.0, np.nan],
        equal_nan=True,
    )


def test_s0_native_domain_restores_rounded_endpoint_and_ignores_scaffold():
    from taichi_motion.alignment.study import make_scopes

    a = sequence("A", [0.0, 1.0, 2.0000003])
    b = sequence("B", [0.0, 1.0, 2.0000003])
    seg = segmentation(a, b, [0.0, 2.0], "S0_whole_sequence")
    broken = scaffold(a, b, [np.nan] * 3)
    old = make_scopes(seg, a, b, broken, "S0_whole_sequence", mode="historical")
    new = make_scopes(seg, a, b, broken, "S0_whole_sequence", mode="native")
    assert old[0].association.reference_indices.tolist() == [0, 1]
    assert new[0].association.reference_indices.tolist() == [0, 1, 2]
    assert new[0].association.query_indices.tolist() == [0, 1, 2]
    assert new[0].status == "whole_sequence_domain"


def test_historical_scope_mode_keeps_original_association_exact():
    from taichi_motion.alignment.study import make_scopes

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    seg = segmentation(a, b, [0.0, 2.0, 4.0])
    sc = scaffold(a, b)
    got = make_scopes(seg, a, b, sc, "S3_energy_change", mode="historical")
    old = associate_scopes(seg, a, b, sc, "S3_energy_change")
    for x, y in zip(got, old, strict=True):
        np.testing.assert_array_equal(
            x.association.reference_indices, y.reference_indices
        )
        np.testing.assert_array_equal(x.association.query_indices, y.query_indices)


def test_missing_scaffold_is_tagged_and_not_counted_as_supported():
    from taichi_motion.alignment.study import make_scopes

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    got = make_scopes(
        segmentation(a, b), a, b, scaffold(a, b, [np.nan] * 5), "S3_energy_change"
    )
    assert got[0].status == "missing_scaffold_full_query_fallback"
    assert got[0].scaffold_available_points == 0
    assert got[0].association.feasible


def test_scope_outside_query_stays_empty_instead_of_forcing_nearest():
    from taichi_motion.alignment.study import evaluate_direction

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    got = evaluate_direction(
        a, b, segmentation(a, b), scaffold(a, b, [100.0] * 5), "S3_energy_change"
    )
    assert len(got.scopes[0].association.query_indices) == 0
    assert all(np.isnan(v).all() for v in got.maps.values())
    assert any(r["status"] == "empty_query_scope" for r in got.local_status)


def test_infeasible_dtw_keeps_complete_unavailable_grid():
    from taichi_motion.alignment.study import evaluate_direction

    a = sequence("A", np.arange(11.0))
    b = sequence("B", np.arange(3.0))
    got = evaluate_direction(
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
    )
    assert np.isnan(got.maps["B2_local_feature_dtw", ""]).all()
    assert len(got.maps["B2_local_feature_dtw", ""]) == 11
    assert np.isfinite(got.maps["B0_local_normalized_time", ""]).all()
    assert any(r["status"] == "infeasible_path" for r in got.local_status)


def test_missing_observation_is_separate_from_finite_penalty_match():
    from taichi_motion.alignment.study import evaluate_direction

    a = sequence("A", np.arange(5.0), [[0], [1], [np.nan], [3], [4]])
    b = sequence("B", np.arange(5.0))
    got = evaluate_direction(
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
    )
    assert np.isfinite(got.maps["B2_local_feature_dtw", ""][2])
    assert not got.observed["B2_local_feature_dtw", ""][2]


def test_raw_backward_join_survives_monotone_averaged_map():
    from taichi_motion.alignment.study import evaluate_direction

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    got = evaluate_direction(
        a, b, segmentation(a, b, [0.0, 2.0, 4.0]), scaffold(a, b), "S3_energy_change"
    )
    key = ("B0_local_normalized_time", "")
    assert (np.diff(got.maps[key]) >= 0).all()
    assert got.metrics[key]["backward_joins"] == 1
    assert got.metrics[key]["join_count"] == 1


def test_all_seeds_full_grids_raw_paths_and_both_roundtrips_export(tmp_path):
    from taichi_motion.alignment.study import evaluate_direction, export_results
    from taichi_motion.alignment.study_metrics import TimingTruth

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    seg = segmentation(a, b, policy="S0_whole_sequence")
    embeddings = {i: (a.values, b.values) for i in range(3)}
    f = evaluate_direction(
        a,
        b,
        seg,
        scaffold(a, b),
        "S0_whole_sequence",
        embeddings=embeddings,
        truth=TimingTruth.point(a.seconds),
    )
    r = evaluate_direction(
        b,
        a,
        seg,
        scaffold(b, a),
        "S0_whole_sequence",
        embeddings=embeddings,
        truth=TimingTruth.point(b.seconds),
    )
    out = tmp_path / "report"
    export_results(
        [f, r],
        out,
        metadata={"purpose": "software fixture, not learned-model evidence"},
    )
    rows = list(csv.DictReader((out / "maps.csv").open()))
    assert len(rows) == 90  # 2 directions x 9 seed-methods x 5 grid points
    assert {x["seed"] for x in rows if x["method"].startswith("T")} == {"0", "1", "2"}
    paths = list(csv.DictReader((out / "local_paths.csv").open()))
    assert len(paths) >= 90
    metrics = list(csv.DictReader((out / "metrics.csv").open()))
    rt = [x for x in metrics if x["metric"] == "round_trip_mean_seconds"]
    assert len(rt) == 18
    assert all(float(x["value"]) == 0.0 for x in rt)
    assert all(x["reason"] == "" for x in rt)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["metadata"]["purpose"].startswith("software fixture")
    with pytest.raises(FileExistsError):
        export_results([f, r], out, metadata={})


def test_no_truth_or_embeddings_have_reasons_not_zero_accuracy(tmp_path):
    from taichi_motion.alignment.study import evaluate_direction, export_results

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    got = evaluate_direction(
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
    )
    export_results([got], tmp_path / "report", metadata={})
    rows = list(csv.DictReader((tmp_path / "report" / "metrics.csv").open()))
    assert all(
        x["value"] == "" and x["reason"]
        for x in rows
        if x["metric"] == "timing_mae_seconds"
    )
    assert all(
        x["value"] == "" and x["reason"]
        for x in rows
        if x["metric"] == "round_trip_mean_seconds"
    )
    maps = list(csv.DictReader((tmp_path / "report" / "maps.csv").open()))
    assert len(maps) == 45
    assert all(
        x["mapped_query_seconds"] == "" for x in maps if x["method"].startswith("T")
    )


def test_truth_outside_scaffold_scope_is_reported_before_matching():
    from taichi_motion.alignment.study import evaluate_direction
    from taichi_motion.alignment.study_metrics import TimingTruth

    a = sequence("A", np.arange(11.0))
    b = sequence("B", np.arange(11.0))
    got = evaluate_direction(
        a,
        b,
        segmentation(a, b),
        scaffold(a, b, np.zeros(11)),
        "S3_energy_change",
        truth=TimingTruth.point(a.seconds),
    )
    assert (
        got.metrics["B0_local_normalized_time", ""]["truth_outside_scope_points"] == 8
    )


def test_adapter_preserves_exact_domain_and_unavailable_angles():
    from taichi_motion.segmentation.study import build_policy_bundle

    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0000003])
    signals = RecordingSignals(
        "new", np.arange(5), np.rint(t * 1e9).astype(np.int64) + 1000, np.ones(5)
    )
    got = build_policy_bundle([signals], {"new": {}})
    assert (
        got.segmentation.for_recording("new", "S0_whole_sequence")[-1].end_seconds
        == 4.0000003
    )
    assert got.status["new", "S4_pelt_angles"] != "available"
    assert got.segmentation.for_recording("new", "S4_pelt_angles") == ()
    assert got.status["new", "S0_whole_sequence"] == "available"


def test_adapter_uses_native_angles_and_does_not_accept_wrong_width():
    from taichi_motion.segmentation.study import build_policy_bundle

    t = np.arange(100) / 10
    signals = RecordingSignals(
        "new", np.arange(100), np.rint(t * 1e9).astype(np.int64) + 1000, np.ones(100)
    )
    with pytest.raises(ValueError):
        build_policy_bundle([signals], {"new": {i: [30.0] * 7 for i in range(100)}})
    got = build_policy_bundle(
        [signals], {"new": {i: [30.0 if i < 50 else 150.0] * 8 for i in range(100)}}
    )
    assert len(got.segmentation.for_recording("new", "S4_pelt_angles")) >= 2
    assert len(got.segmentation.for_recording("new", "S5_kernel_angles")) >= 2


def test_open_query_endpoints_recover_known_opening_hold():
    from taichi_motion.alignment.study import evaluate_direction
    from taichi_motion.alignment.study_metrics import TimingTruth

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(7.0), [[-1], [-0.5], [0], [1], [2], [3], [4]])
    got = evaluate_direction(
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
        truth=TimingTruth.point(a.seconds + 2),
    )
    np.testing.assert_allclose(got.maps["B2_local_feature_dtw", ""], [2, 3, 4, 5, 6])
    assert got.metrics["B2_local_feature_dtw", ""]["timing_mae_seconds"] == 0.0


def test_truth_never_enters_matching():
    from taichi_motion.alignment.study import evaluate_direction
    from taichi_motion.alignment.study_metrics import TimingTruth

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    args = (a, b, segmentation(a, b), scaffold(a, b), "S3_energy_change")
    first = evaluate_direction(*args, truth=TimingTruth.point(a.seconds))
    second = evaluate_direction(*args, truth=TimingTruth.point(a.seconds[::-1]))
    for key in first.maps:
        np.testing.assert_allclose(first.maps[key], second.maps[key], equal_nan=True)


def test_paired_comparison_uses_same_points_and_reports_individual_availability():
    from taichi_motion.alignment.study_metrics import TimingTruth, paired_timing_metrics

    truth = TimingTruth.point(np.array([0.0, 1.0, 2.0]))
    result = paired_timing_metrics(
        {"a": np.array([0.0, 1.0, np.nan]), "b": np.array([np.nan, 2.0, 2.0])}, truth
    )
    assert result["a"]["paired_common_points"] == 1
    assert result["a"]["available_truth_points"] == 2
    assert result["a"]["paired_timing_mae_seconds"] == 0.0
    assert result["b"]["paired_timing_mae_seconds"] == 1.0


def test_empty_policy_exports_unavailable_instead_of_using_whole_sequence(tmp_path):
    from taichi_motion.alignment.study import evaluate_direction, export_results

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    seg = PublishedSegmentation(
        "fixture", "fixture", {("A", "S4_pelt_angles"): (), ("B", "S4_pelt_angles"): ()}
    )
    result = evaluate_direction(a, b, seg, scaffold(a, b), "S4_pelt_angles")
    assert all(np.isnan(v).all() for v in result.maps.values())
    export_results([result], tmp_path / "empty", metadata={})
    assert all(x["status"] == "policy_unavailable" for x in result.local_status)
    assert len(list(csv.DictReader((tmp_path / "empty" / "maps.csv").open()))) == 45


def test_export_rejects_same_recording_id_with_different_observations(tmp_path):
    from taichi_motion.alignment.study import evaluate_direction, export_results

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    seg = segmentation(a, b, policy="S0_whole_sequence")
    first = evaluate_direction(a, b, seg, scaffold(a, b), "S0_whole_sequence")
    changed = replace(a, values=a.values + 10)
    second = evaluate_direction(
        b, changed, seg, scaffold(b, changed), "S0_whole_sequence"
    )
    with pytest.raises(ValueError):
        export_results([first, second], tmp_path / "bad", metadata={})
    assert not (tmp_path / "bad").exists()


def test_truth_unavailable_keeps_same_metric_schema():
    from taichi_motion.alignment.study import evaluate_direction
    from taichi_motion.alignment.study_metrics import TimingTruth

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    args = (
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
    )
    missing = evaluate_direction(*args)
    known = evaluate_direction(*args, truth=TimingTruth.point(a.seconds))
    assert (
        missing.metrics["B2_local_feature_dtw", ""].keys()
        == known.metrics["B2_local_feature_dtw", ""].keys()
    )


def test_empty_exports_keep_the_same_headers(tmp_path):
    from taichi_motion.alignment.study import evaluate_direction, export_results

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    full = evaluate_direction(
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
    )
    seg = PublishedSegmentation(
        "fixture", "fixture", {("A", "S4_pelt_angles"): (), ("B", "S4_pelt_angles"): ()}
    )
    empty = evaluate_direction(a, b, seg, scaffold(a, b), "S4_pelt_angles")
    export_results([full], tmp_path / "full", metadata={})
    export_results([empty], tmp_path / "empty", metadata={})
    for name in (
        "maps",
        "local_paths",
        "scopes",
        "scope_candidates",
        "local_status",
        "joins",
        "metrics",
    ):
        with (tmp_path / "full" / f"{name}.csv").open() as f, (
            tmp_path / "empty" / f"{name}.csv"
        ).open() as e:
            assert next(csv.reader(f)) == next(csv.reader(e)), name


def test_export_rejects_embeddings_changed_between_policies(tmp_path):
    from taichi_motion.alignment.study import evaluate_direction, export_results

    a = sequence("A", np.arange(5.0))
    b = sequence("B", np.arange(5.0))
    first = evaluate_direction(
        a,
        b,
        segmentation(a, b, policy="S0_whole_sequence"),
        scaffold(a, b),
        "S0_whole_sequence",
        embeddings={0: (a.values, b.values)},
    )
    second = evaluate_direction(
        a,
        b,
        segmentation(a, b),
        scaffold(a, b),
        "S3_energy_change",
        embeddings={0: (a.values + 1, b.values)},
    )
    with pytest.raises(ValueError):
        export_results([first, second], tmp_path / "bad", metadata={})
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "energy,policy,reason",
    [
        ([1.0, 1.0], "S2_energy_minima", "insufficient_supported_energy"),
        ([1.0, 1.0], "S3_energy_change", "insufficient_supported_energy"),
        ([1.0, 1.0, 1.0, 1.0], "S3_energy_change", "insufficient_supported_energy"),
        (
            [1.0, np.nan, np.nan, np.nan, np.nan],
            "S3_energy_change",
            "no_supported_rate",
        ),
    ],
)
def test_adapter_preserves_unavailable_energy_detector(energy, policy, reason):
    from taichi_motion.segmentation.study import build_policy_bundle

    n = len(energy)
    signal = RecordingSignals(
        "short",
        np.arange(n),
        np.arange(n, dtype=np.int64) * 1_000_000_000,
        np.array(energy),
    )
    bundle = build_policy_bundle([signal], {"short": {}})
    assert bundle.status["short", policy] == "unavailable"
    assert bundle.reasons["short", policy] == reason
    assert bundle.segmentation.for_recording("short", policy) == ()
    assert bundle.status["short", "S0_whole_sequence"] == "available"
