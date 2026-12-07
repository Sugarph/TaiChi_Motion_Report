"""Experiment 2 unit tests: angle geometry, native-time derivatives, publication."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest

from taichi_motion.analysis.generation import (
    TableSpec,
    canonical_json_bytes,
    publish_generation,
    semantic_token,
)
from taichi_motion.analysis.motion_features import (
    ANGLE_DEFINITIONS,
    LANDMARK_COUNT,
    SELECTED_VARIANT,
    _angles,
    _derivatives,
    build_tables,
    compute_recording_features,
    read_variant_frames,
)


def _frames(count: int) -> np.ndarray:
    return np.full((count, LANDMARK_COUNT, 2), np.nan, dtype=np.float64)


def test_angle_is_exactly_ninety_degrees_for_a_right_angle() -> None:
    coordinates = _frames(1)
    # left_elbow is (11, 13, 15): shoulder, elbow, wrist.
    coordinates[0, 13] = (0.0, 0.0)
    coordinates[0, 11] = (1.0, 0.0)
    coordinates[0, 15] = (0.0, 1.0)
    angles = _angles(coordinates)
    assert angles[0, 0] == pytest.approx(90.0, abs=1e-9)


def test_angle_is_straight_and_folded_at_the_two_extremes() -> None:
    coordinates = _frames(2)
    coordinates[0, 13] = (0.0, 0.0)
    coordinates[0, 11] = (1.0, 0.0)
    coordinates[0, 15] = (-1.0, 0.0)
    coordinates[1, 13] = (0.0, 0.0)
    coordinates[1, 11] = (1.0, 0.0)
    coordinates[1, 15] = (1.0, 0.0)
    angles = _angles(coordinates)
    assert angles[0, 0] == pytest.approx(180.0, abs=1e-9)
    assert angles[1, 0] == pytest.approx(0.0, abs=1e-9)


def test_angle_is_unavailable_when_any_contributing_landmark_is_missing() -> None:
    coordinates = _frames(1)
    coordinates[0, 13] = (0.0, 0.0)
    coordinates[0, 11] = (1.0, 0.0)
    # landmark 15 stays NaN
    assert not np.isfinite(_angles(coordinates)[0, 0])


def test_derivatives_use_real_elapsed_time_not_frame_index() -> None:
    """Constant velocity over deliberately irregular sampling."""

    seconds = np.array([0.0, 0.5, 1.7, 2.0, 3.9])
    timestamps = (seconds * 1e9).astype(np.int64)
    coordinates = _frames(seconds.size)
    coordinates[:, 15, 0] = 3.0 * seconds  # 3 units per second along x
    coordinates[:, 15, 1] = 0.0

    speed, acceleration = _derivatives(coordinates, timestamps)
    interior = speed[1:-1, 15]
    assert np.allclose(interior, 3.0)
    # Constant velocity means zero acceleration regardless of uneven spacing.
    assert np.allclose(acceleration[1:-1, 15], 0.0, atol=1e-9)
    # Endpoints have no central difference at all.
    assert not np.isfinite(speed[0, 15])
    assert not np.isfinite(speed[-1, 15])


def test_derivatives_recover_a_known_constant_acceleration() -> None:
    seconds = np.linspace(0.0, 2.0, 41)
    timestamps = (seconds * 1e9).astype(np.int64)
    coordinates = _frames(seconds.size)
    coordinates[:, 16, 0] = 0.5 * 4.0 * seconds**2  # a = 4 units/s^2
    coordinates[:, 16, 1] = 0.0
    _speed, acceleration = _derivatives(coordinates, timestamps)
    assert np.allclose(acceleration[1:-1, 16], 4.0, atol=1e-6)


def test_reader_selects_only_the_requested_variant(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows: dict[str, list[object]] = {
        name: []
        for name in (
            "source_frame_index",
            "bag_timestamp_ns",
            "landmark_index",
            "x",
            "y",
            "available",
            "variant",
            "coordinate_system",
        )
    }
    for frame in range(3):
        for variant, offset in ((SELECTED_VARIANT, 0.25), ("masked_image", 0.75)):
            for landmark in range(LANDMARK_COUNT):
                rows["source_frame_index"].append(frame)
                rows["bag_timestamp_ns"].append(frame * 33_000_000)
                rows["landmark_index"].append(landmark)
                rows["x"].append(offset)
                rows["y"].append(offset)
                rows["available"].append(True)
                rows["variant"].append(variant)
                rows["coordinate_system"].append("pelvis_scale")
    path = tmp_path / "conditioned_pose.parquet"
    pq.write_table(pa.table(rows), path)

    frames, stamps, coordinates, available, space = read_variant_frames(path)
    assert frames.tolist() == [0, 1, 2]
    assert stamps.tolist() == [0, 33_000_000, 66_000_000]
    assert space == "pelvis_scale"
    assert available.all()
    # Only the selected variant's value, never the other one.
    assert np.allclose(coordinates[..., 0], 0.25)


def test_unavailable_coordinates_are_not_treated_as_observed_positions(
    tmp_path: Path,
) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    rows: dict[str, list[object]] = {
        name: []
        for name in (
            "source_frame_index",
            "bag_timestamp_ns",
            "landmark_index",
            "x",
            "y",
            "available",
            "variant",
            "coordinate_system",
        )
    }
    for landmark in range(LANDMARK_COUNT):
        rows["source_frame_index"].append(0)
        rows["bag_timestamp_ns"].append(0)
        rows["landmark_index"].append(landmark)
        # A zero coordinate carrying available=False must not become a position.
        rows["x"].append(0.0)
        rows["y"].append(0.0)
        rows["available"].append(landmark != 15)
        rows["variant"].append(SELECTED_VARIANT)
        rows["coordinate_system"].append("pelvis_scale")
    path = tmp_path / "conditioned_pose.parquet"
    pq.write_table(pa.table(rows), path)

    _frames_out, _stamps, coordinates, available, _space = read_variant_frames(path)
    assert not available[0, 15]
    assert not np.isfinite(coordinates[0, 15]).any()


def test_build_tables_emits_every_frame_and_marks_unsupported_rows(
    tmp_path: Path,
) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    frame_count = 6
    rows: dict[str, list[object]] = {
        name: []
        for name in (
            "source_frame_index",
            "bag_timestamp_ns",
            "landmark_index",
            "x",
            "y",
            "available",
            "variant",
            "coordinate_system",
        )
    }
    for frame in range(frame_count):
        for landmark in range(LANDMARK_COUNT):
            rows["source_frame_index"].append(frame)
            rows["bag_timestamp_ns"].append(frame * 33_000_000)
            rows["landmark_index"].append(landmark)
            rows["x"].append(0.01 * frame + 0.001 * landmark)
            rows["y"].append(0.02 * frame)
            rows["available"].append(True)
            rows["variant"].append(SELECTED_VARIANT)
            rows["coordinate_system"].append("pelvis_scale")
    path = tmp_path / "conditioned_pose.parquet"
    pq.write_table(pa.table(rows), path)

    features = compute_recording_features("rec", path)
    tables = {table.role: table for table in build_tables([features])}

    assert len(tables["joint_angles"].rows) == frame_count * len(ANGLE_DEFINITIONS)
    assert len(tables["motion_energy"].rows) == frame_count
    # First and last frames have no central difference, so their energy row is
    # explicitly unavailable rather than silently dropped.
    statuses = [row[6] for row in tables["motion_energy"].rows]
    assert statuses[0] == "unavailable"
    assert statuses[-1] == "unavailable"
    assert statuses[1:-1] == ["available"] * (frame_count - 2)
    assert {row[3] for row in tables["feature_definitions"].rows} == {
        "degrees",
        "pelvis_scale_per_s",
        "pelvis_scale_per_s2",
    }


def test_generation_token_is_the_hash_of_the_semantic_block_only() -> None:
    semantic = {"a": 1, "b": ["x", "y"]}
    assert semantic_token(semantic) == semantic_token(dict(semantic))
    assert canonical_json_bytes(semantic) == b'{"a":1,"b":["x","y"]}'
    assert semantic_token(semantic) != semantic_token({"a": 2, "b": ["x", "y"]})


def test_publish_writes_hashed_artifacts_and_refuses_to_overwrite(
    tmp_path: Path,
) -> None:
    table = TableSpec("demo", "demo.csv", ("a", "b"), [(1, 2), (3, 4)])
    semantic = {"configuration": {"k": "v"}, "limitations": ["measurement_only"]}
    root, token = publish_generation(
        report_root=tmp_path,
        run_id="20260101T000000.000000Z-motion-features",
        title="Demo",
        scope="test",
        semantic=semantic,
        tables=[table],
        started_utc="2026-01-01T00:00:00.000000Z",
        runtime_duration_seconds=1.5,
    )
    payload = json.loads((root / "experiment.json").read_text(encoding="utf-8"))
    assert payload["generation_token"] == token == semantic_token(semantic)
    assert (root / "tables" / "demo.csv").read_text(encoding="utf-8") == "a,b\n1,2\n3,4\n"

    listed = {item["relative_path"] for item in payload["artifacts"]}
    assert listed == {"experiment.md", "tables/demo.csv"}
    for item in payload["artifacts"]:
        assert (root / item["relative_path"]).stat().st_size == item["byte_count"]

    with pytest.raises(FileExistsError):
        publish_generation(
            report_root=tmp_path,
            run_id="20260101T000000.000000Z-motion-features",
            title="Demo",
            scope="test",
            semantic=semantic,
            tables=[table],
            started_utc="2026-01-01T00:00:00.000000Z",
            runtime_duration_seconds=1.5,
        )


def test_publish_leaves_no_partial_generation_when_it_fails(tmp_path: Path) -> None:
    """An interrupted publish must not leave anything a reader could adopt."""

    with pytest.raises(TypeError):
        publish_generation(
            report_root=tmp_path,
            run_id="20260101T000000.000000Z-motion-features",
            title="Demo",
            scope="test",
            # A set is not JSON-encodable, so this fails after staging exists.
            semantic={"unencodable": {1, 2}},
            tables=[TableSpec("demo", "demo.csv", ("a",), [(1,)])],
            started_utc="2026-01-01T00:00:00.000000Z",
            runtime_duration_seconds=0.1,
        )
    generations = tmp_path / "generations"
    assert list(generations.iterdir()) == []
