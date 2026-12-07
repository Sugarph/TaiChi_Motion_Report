import numpy as np
from scripts.study_report_metrics import supported_query_coverage


def test_coverage_clips_query_missing_span():
    got = supported_query_coverage(
        np.array([0.0, 4.0]),
        np.ones(2, bool),
        np.arange(5.0),
        np.array([1, 1, 0, 1, 1], bool),
    )
    assert got["query_observed_forward_union_seconds"] == 2
    assert got["query_observed_support_seconds"] == 2
    assert got["query_observed_support_coverage"] == 1


def test_backsteps_and_missing_reference_endpoints_do_not_bridge():
    got = supported_query_coverage(
        np.array([0.0, 2.0, 1.0, 4.0]),
        np.array([1, 1, 0, 1], bool),
        np.arange(5.0),
        np.ones(5, bool),
    )
    assert got["query_observed_forward_union_seconds"] == 2
    assert got["query_observed_support_coverage"] == 0.5


def test_overlaps_count_once_and_no_support_is_unavailable():
    got = supported_query_coverage(
        np.array([0.0, 2.0, 1.0, 4.0]),
        np.ones(4, bool),
        np.arange(5.0),
        np.ones(5, bool),
    )
    assert got["query_observed_forward_union_seconds"] == 4
    got = supported_query_coverage(
        np.array([np.nan, np.nan]), np.zeros(2, bool), np.arange(3.0), np.zeros(3, bool)
    )
    assert np.isnan(got["query_observed_support_coverage"])
