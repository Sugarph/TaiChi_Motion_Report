from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

import taichi_motion.pose as pose_package
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES
import taichi_motion.pose.storage as storage
from taichi_motion.pose.storage import (
    PoseParquetSink,
    RawPoseRow,
    pose_arrow_schema,
    read_pose_table,
    verify_pose_table,
)


pytest.importorskip("pyarrow")


SOURCE_SHA = "1" * 64
MODEL_SHA = "2" * 64


def test_pose_package_exports_storage_contract_without_eager_pyarrow() -> None:
    assert pose_package.RawPoseRow is storage.RawPoseRow
    assert pose_package.PoseParquetSink is storage.PoseParquetSink


def _row(
    frame_index: int,
    landmark_index: int,
    *,
    valid: bool = True,
    tracking_status: str = "selected",
) -> RawPoseRow:
    return RawPoseRow(
        recording_id="20240321_184704",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        bag_timestamp_ns=1_000_000_000 + frame_index * 33_333_333,
        header_timestamp_ns=2_000_000_000 + frame_index * 33_333_333,
        source_frame_index=frame_index,
        mediapipe_timestamp_ms=1_000 + frame_index * 34,
        image_width=640,
        image_height=480,
        landmark_index=landmark_index,
        landmark_name=POSE_LANDMARK_NAMES[landmark_index],
        track_id=0 if tracking_status == "selected" else None,
        raw_hypothesis_count=1 if tracking_status == "selected" else 2,
        group_count=1 if tracking_status == "selected" else 2,
        tracking_status=tracking_status,
        x=0.1 + landmark_index / 100 if valid else None,
        y=0.2 + landmark_index / 100 if valid else None,
        z=-0.1 if valid else None,
        world_x=0.01 if valid else None,
        world_y=0.02 if valid else None,
        world_z=0.03 if valid else None,
        visibility=0.9 if valid else None,
        presence=0.8 if valid else None,
        valid=valid,
        variant="raw",
        diagnostic_codes=() if valid else ("ambiguous_person",),
    )


def _frame(
    frame_index: int,
    *,
    valid: bool = True,
    tracking_status: str = "selected",
) -> tuple[RawPoseRow, ...]:
    values = tuple(
        _row(
            frame_index,
            landmark_index,
            valid=valid,
            tracking_status=tracking_status,
        )
        for landmark_index in range(33)
    )
    return values


def _frames(count: int, *, start: int = 0) -> tuple[RawPoseRow, ...]:
    return tuple(row for index in range(start, start + count) for row in _frame(index))


def test_raw_pose_schema_round_trip_preserves_exact_frame_groups(tmp_path: Path) -> None:
    rows = _frame(0) + _frame(1, valid=False, tracking_status="ambiguous")
    path = tmp_path / "raw_pose.parquet"

    with PoseParquetSink(path, batch_frames=300) as sink:
        sink.append_frames(rows)
        summary = sink.finish()

    table = read_pose_table(path)
    assert table.num_rows == 66
    assert table.column("landmark_index").to_pylist() == list(range(33)) * 2
    assert table.column("variant").to_pylist() == ["raw"] * 66
    assert summary.frame_count == 2
    assert summary.row_count == 66
    assert summary.row_group_count == 1
    assert verify_pose_table(path, summary) == summary


def test_arrow_schema_has_exact_fields_and_nullability() -> None:
    schema = pose_arrow_schema()
    assert schema.names == [
        "recording_id",
        "source_sha256",
        "model_sha256",
        "bag_timestamp_ns",
        "header_timestamp_ns",
        "source_frame_index",
        "mediapipe_timestamp_ms",
        "image_width",
        "image_height",
        "landmark_index",
        "landmark_name",
        "track_id",
        "raw_hypothesis_count",
        "group_count",
        "tracking_status",
        "x",
        "y",
        "z",
        "world_x",
        "world_y",
        "world_z",
        "visibility",
        "presence",
        "valid",
        "variant",
        "diagnostic_codes",
    ]
    assert schema.field("recording_id").nullable is False
    assert schema.field("header_timestamp_ns").nullable is True
    assert schema.field("x").nullable is True
    assert schema.field("valid").nullable is False


@pytest.mark.parametrize(
    "mutation",
    (
        lambda row: replace(row, landmark_name="wrong"),
        lambda row: replace(row, x=float("nan")),
        lambda row: replace(row, valid=False),
        lambda row: replace(row, tracking_status="missing"),
        lambda row: replace(row, diagnostic_codes=("z", "a")),
    ),
)
def test_raw_pose_row_rejects_semantic_tamper(mutation) -> None:
    with pytest.raises(ValueError):
        mutation(_row(0, 0))


def test_invalid_rows_clear_every_measurement() -> None:
    row = _frame(0, valid=False, tracking_status="unavailable")[0]
    assert row.valid is False
    assert (
        row.x,
        row.y,
        row.z,
        row.world_x,
        row.world_y,
        row.world_z,
        row.visibility,
        row.presence,
    ) == (None,) * 8


def test_sink_never_writes_more_than_9900_rows_per_row_group(tmp_path: Path) -> None:
    path = tmp_path / "raw_pose.parquet"
    with PoseParquetSink(path, batch_frames=300) as sink:
        sink.append_frames(_frames(300))
        sink.append_frames(_frames(1, start=300))
        summary = sink.finish()

    assert summary.row_group_count == 2
    assert summary.frame_count == 301
    assert read_pose_table(path).num_rows == 301 * 33


def test_sink_rejects_more_than_configured_frames_per_append(tmp_path: Path) -> None:
    with PoseParquetSink(tmp_path / "raw_pose.parquet", batch_frames=300) as sink:
        with pytest.raises(ValueError, match="at most 300 frames"):
            sink.append_frames(_frames(301))


@pytest.mark.parametrize(
    "rows",
    (
        _frame(0)[:-1],
        _frame(0) + _frame(0),
        tuple(reversed(_frame(0))),
        _frame(1) + _frame(0),
    ),
)
def test_sink_rejects_incomplete_duplicate_or_reordered_frames(
    tmp_path: Path,
    rows: tuple[RawPoseRow, ...],
) -> None:
    with PoseParquetSink(tmp_path / "raw_pose.parquet", batch_frames=300) as sink:
        with pytest.raises(ValueError):
            sink.append_frames(rows)


def test_table_verifier_rejects_post_write_byte_tamper(tmp_path: Path) -> None:
    path = tmp_path / "raw_pose.parquet"
    with PoseParquetSink(path, batch_frames=300) as sink:
        sink.append_frames(_frame(0))
        summary = sink.finish()
    with path.open("ab") as handle:
        handle.write(b"foreign")

    with pytest.raises(ValueError, match="hash|size"):
        verify_pose_table(path, summary)
