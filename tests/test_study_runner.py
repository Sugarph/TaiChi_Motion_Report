from types import SimpleNamespace
import numpy as np
import pytest
from scripts.run_segmentation_alignment_study import (
    extra_metrics,
    paired_policy_metrics,
    validate_reuse,
)


def test_raw_backward_steps_include_join():
    seq = SimpleNamespace(seconds=np.arange(4.0))
    result = SimpleNamespace(
        reference=seq,
        query=seq,
        maps={("B2", ""): np.array([0.0, 1.0, 0.0, 1.0])},
        observed={("B2", ""): np.ones(4, bool)},
        scopes=[],
        truth=None,
        paths={
            ("B2", ""): [
                SimpleNamespace(query_indices=np.array([0, 1])),
                SimpleNamespace(query_indices=np.array([0, 1])),
            ]
        },
    )
    assert extra_metrics(result, ("B2", ""))[
        "raw_backward_step_fraction"
    ] == pytest.approx(1 / 3)


def test_paired_policy_common_support_excludes_different_missing_rows():
    from taichi_motion.alignment.study_metrics import TimingTruth

    key = ("B2", "")
    truth = TimingTruth.point(np.arange(4.0))
    first = SimpleNamespace(
        truth=truth,
        maps={key: np.array([9.0, 1.0, 2.0, 3.0])},
        observed={key: np.array([1, 1, 0, 1], bool)},
    )
    baseline = SimpleNamespace(
        truth=truth,
        maps={key: np.array([0.0, 2.0, 2.0, 3.0])},
        observed={key: np.array([0, 1, 1, 1], bool)},
    )
    m = paired_policy_metrics(first, baseline, key)
    assert m["paired_S0_observed_truth_points"] == 2
    assert m["paired_policy_timing_mae_seconds"] == 0
    assert m["paired_S0_timing_mae_seconds"] == 0.5
    assert m["paired_delta_timing_mae_seconds"] == -0.5


def test_resume_rejects_changed_protocol_before_skipping(tmp_path):
    import json

    (tmp_path / "complete.json").write_text(
        json.dumps({"source_hashes": {"a": "old"}, "model_hashes": {}})
    )
    with pytest.raises(ValueError, match="protocol"):
        validate_reuse(tmp_path, tmp_path, [], {}, {"a": "new"})


def test_resume_rejects_changed_models_before_skipping(tmp_path):
    import json

    (tmp_path / "complete.json").write_text(
        json.dumps({"source_hashes": {}, "model_hashes": {"0": "old"}})
    )
    model = SimpleNamespace(manifest={"weights_sha256": "new"})
    with pytest.raises(ValueError, match="model"):
        validate_reuse(tmp_path, tmp_path, [], {0: model}, {})
