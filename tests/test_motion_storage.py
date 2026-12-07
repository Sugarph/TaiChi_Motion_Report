from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from taichi_motion.motion.schema import (
    EXPECTED_EXTRACTION_GENERATION_TOKEN,
    EXPECTED_VARIANTS,
    DerivedPoseRow,
    RawPoseFrame,
)
from taichi_motion.motion.storage import (
    ConditioningParquetSink,
    conditioning_arrow_schema,
    iter_verified_raw_frames,
    read_conditioning_table,
    verify_conditioning_table,
)
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES
from taichi_motion.pose.storage import PoseParquetSink, RawPoseRow


pytest.importorskip("pyarrow")


SOURCE_SHA = "a" * 64
MODEL_SHA = "b" * 64
DERIVED_TOKEN = EXPECTED_EXTRACTION_GENERATION_TOKEN


def _derived_row(
    frame_index: int,
    variant: str,
    landmark_index: int,
    *,
    diagnostic_codes: tuple[str, ...] = (),
) -> DerivedPoseRow:
    coordinate_system = "image" if variant in EXPECTED_VARIANTS[:5] else "pelvis_scale"
    return DerivedPoseRow(
        recording_id="take_a",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        extraction_generation_token=DERIVED_TOKEN,
        bag_timestamp_ns=1_000_000 + frame_index * 100,
        header_timestamp_ns=None,
        source_frame_index=frame_index,
        landmark_index=landmark_index,
        landmark_name=POSE_LANDMARK_NAMES[landmark_index],
        track_id=7,
        raw_tracking_status="selected",
        visibility=0.8,
        presence=0.7,
        reliability=0.7,
        x=0.1 + landmark_index / 100.0,
        y=0.2 + frame_index / 100.0,
        available=True,
        coordinate_system=coordinate_system,
        variant=variant,
        diagnostic_codes=diagnostic_codes,
    )


def _nine_variant_frames(frame_count: int = 2) -> tuple[DerivedPoseRow, ...]:
    return tuple(
        row
        for frame_index in range(frame_count)
        for variant in EXPECTED_VARIANTS
        for landmark_index in range(33)
        for row in (_derived_row(frame_index, variant, landmark_index),)
    )


def _row(frame_index: int, landmark_index: int) -> RawPoseRow:
    return RawPoseRow(
        recording_id="take_a",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        bag_timestamp_ns=1_000_000 + frame_index * 100,
        header_timestamp_ns=None,
        source_frame_index=frame_index,
        mediapipe_timestamp_ms=1_000 + frame_index,
        image_width=640,
        image_height=480,
        landmark_index=landmark_index,
        landmark_name=POSE_LANDMARK_NAMES[landmark_index],
        track_id=7,
        raw_hypothesis_count=1,
        group_count=1,
        tracking_status="selected",
        x=0.1,
        y=0.2,
        z=0.3,
        world_x=0.4,
        world_y=0.5,
        world_z=0.6,
        visibility=0.9,
        presence=0.8,
        valid=True,
        variant="raw",
        diagnostic_codes=(),
    )


def _frame(frame_index: int) -> tuple[RawPoseRow, ...]:
    return tuple(_row(frame_index, landmark_index) for landmark_index in range(33))


def _synthetic_raw_table(tmp_path: Path, *, frames: int = 2) -> tuple[Path, object]:
    path = tmp_path / "raw_pose.parquet"
    with PoseParquetSink(path, batch_frames=300) as sink:
        sink.append_frames(tuple(row for index in range(frames) for row in _frame(index)))
        summary = sink.finish()
    return path, summary


def test_raw_reader_yields_one_canonical_frame_group(tmp_path: Path) -> None:
    path, summary = _synthetic_raw_table(tmp_path, frames=2)

    frames = tuple(iter_verified_raw_frames(path, summary))

    assert isinstance(frames[0], RawPoseFrame)
    assert [frame.source_frame_index for frame in frames] == [0, 1]
    assert all(
        tuple(row.landmark_index for row in frame.rows) == tuple(range(33))
        for frame in frames
    )


def test_raw_reader_carries_rows_across_arrow_batches(tmp_path: Path) -> None:
    path, summary = _synthetic_raw_table(tmp_path, frames=130)

    frames = tuple(iter_verified_raw_frames(path, summary))

    assert len(frames) == 130
    assert frames[-1].source_frame_index == 129


@pytest.mark.parametrize(
    ("field", "message"),
    (("sha256", "hash"), ("schema_sha256", "schema")),
)
def test_raw_reader_rejects_wrong_authority_hashes(
    tmp_path: Path,
    field: str,
    message: str,
) -> None:
    path, summary = _synthetic_raw_table(tmp_path)

    with pytest.raises(ValueError, match=message):
        tuple(iter_verified_raw_frames(path, replace(summary, **{field: "c" * 64})))


@pytest.mark.parametrize(
    "rows",
    (
        _frame(0)[:-1],
        _frame(0) + _frame(1)[:1],
    ),
    ids=("32_rows", "34_rows"),
)
def test_raw_reader_rejects_incomplete_33_row_groups(
    tmp_path: Path,
    rows: tuple[RawPoseRow, ...],
) -> None:
    path = tmp_path / "raw_pose.parquet"

    with PoseParquetSink(path, batch_frames=300) as sink:
        with pytest.raises(ValueError, match="complete 33-row"):
            sink.append_frames(rows)


@pytest.mark.parametrize(
    "rows",
    (
        tuple([*_frame(0)[:1], *_frame(0)[:1], *_frame(0)[2:]]),
        tuple(reversed(_frame(0))),
    ),
    ids=("duplicate_landmark", "reordered_landmark"),
)
def test_raw_reader_rejects_duplicate_or_reordered_landmarks(
    tmp_path: Path,
    rows: tuple[RawPoseRow, ...],
) -> None:
    path = tmp_path / "raw_pose.parquet"

    with PoseParquetSink(path, batch_frames=300) as sink:
        with pytest.raises(ValueError, match="ordered canonical"):
            sink.append_frames(rows)


@pytest.mark.parametrize(
    "rows",
    (
        _frame(1) + _frame(0),
        _frame(0)
        + tuple(replace(row, bag_timestamp_ns=999_999) for row in _frame(1)),
    ),
    ids=("nonmonotonic_frame", "nonmonotonic_timestamp"),
)
def test_raw_reader_rejects_nonmonotonic_frame_or_timestamp(
    tmp_path: Path,
    rows: tuple[RawPoseRow, ...],
) -> None:
    path = tmp_path / "raw_pose.parquet"

    with PoseParquetSink(path, batch_frames=300) as sink:
        with pytest.raises(ValueError, match="indices|timestamps"):
            sink.append_frames(rows)


@pytest.mark.parametrize(
    ("field", "message"),
    (("source_sha256", "source hash"), ("model_sha256", "model hash")),
)
def test_raw_reader_rejects_changed_source_or_model(
    tmp_path: Path,
    field: str,
    message: str,
) -> None:
    path = tmp_path / "raw_pose.parquet"
    changed = tuple(replace(row, **{field: "c" * 64}) for row in _frame(1))

    with PoseParquetSink(path, batch_frames=300) as sink:
        with pytest.raises(ValueError, match=message):
            sink.append_frames(_frame(0) + changed)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("valid", False, "invalid rows"),
        ("variant", "other", "variant must be raw"),
        ("tracking_status", "unknown", "tracking_status is invalid"),
    ),
)
def test_raw_reader_upstream_row_contract_rejects_malformed_values(
    field: str,
    value: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(_row(0, 0), **{field: value})


def test_conditioning_table_round_trip_preserves_nine_variants(tmp_path: Path) -> None:
    path = tmp_path / "conditioned_pose.parquet"
    rows = _nine_variant_frames(frame_count=2)

    with ConditioningParquetSink(path, batch_frames=300) as sink:
        sink.append_frames(rows)
        summary = sink.finish()

    assert summary.frame_count == 2
    assert summary.row_count == 2 * 33 * 9
    assert summary.variant_ids == EXPECTED_VARIANTS
    assert verify_conditioning_table(path, summary) == summary
    table = read_conditioning_table(path)
    assert table.num_rows == summary.row_count
    assert table.schema.names == [
        "recording_id",
        "source_sha256",
        "model_sha256",
        "extraction_generation_token",
        "bag_timestamp_ns",
        "header_timestamp_ns",
        "source_frame_index",
        "landmark_index",
        "landmark_name",
        "track_id",
        "raw_tracking_status",
        "visibility",
        "presence",
        "reliability",
        "x",
        "y",
        "available",
        "coordinate_system",
        "variant",
        "diagnostic_codes",
    ]
    assert table.schema.equals(conditioning_arrow_schema(), check_metadata=False)
    assert not any(name.startswith("z") or name.startswith("world") for name in table.schema.names)
    import pyarrow.parquet as pq

    metadata = pq.ParquetFile(path).metadata.metadata
    assert metadata[b"recording_id"] == b"take_a"
    assert metadata[b"source_sha256"] == SOURCE_SHA.encode()
    assert metadata[b"model_sha256"] == MODEL_SHA.encode()
    assert metadata[b"extraction_generation_token"] == DERIVED_TOKEN.encode()
    assert summary.schema_sha256 == hashlib.sha256(
        pq.ParquetFile(path).schema_arrow.serialize().to_pybytes()
    ).hexdigest()


def test_conditioning_arrow_schema_has_exact_types_and_nullability() -> None:
    schema = conditioning_arrow_schema()
    import pyarrow as pa

    assert "model_sha256" in schema.names
    assert schema.field("model_sha256").type == pa.string()
    assert schema.field("model_sha256").nullable is False
    assert schema.names == [
        "recording_id",
        "source_sha256",
        "model_sha256",
        "extraction_generation_token",
        "bag_timestamp_ns",
        "header_timestamp_ns",
        "source_frame_index",
        "landmark_index",
        "landmark_name",
        "track_id",
        "raw_tracking_status",
        "visibility",
        "presence",
        "reliability",
        "x",
        "y",
        "available",
        "coordinate_system",
        "variant",
        "diagnostic_codes",
    ]
    assert schema.field("recording_id").type == pa.string()
    assert schema.field("source_sha256").type == pa.string()
    assert schema.field("extraction_generation_token").type == pa.string()
    assert schema.field("bag_timestamp_ns").type == pa.int64()
    assert schema.field("landmark_index").type == pa.int16()
    assert schema.field("visibility").type == pa.float32()
    assert schema.field("available").type == pa.bool_()
    assert schema.field("diagnostic_codes").type == pa.list_(pa.string())
    assert schema.field("recording_id").nullable is False
    assert schema.field("header_timestamp_ns").nullable is True
    assert schema.field("track_id").nullable is True
    assert schema.field("x").nullable is True
    assert schema.field("available").nullable is False
    assert schema.field("diagnostic_codes").nullable is False
    assert not {field.name for field in schema if field.name.startswith("z") or field.name.startswith("world")}


def test_conditioning_sink_bounds_row_groups_to_whole_source_frames(tmp_path: Path) -> None:
    path = tmp_path / "conditioned_pose.parquet"
    rows = _nine_variant_frames(frame_count=301)

    with ConditioningParquetSink(path, batch_frames=300) as sink:
        sink.append_frames(rows[: 300 * 33 * 9])
        sink.append_frames(rows[300 * 33 * 9 :])
        summary = sink.finish()

    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path)
    assert summary.row_group_count == 2
    assert all(
        parquet.metadata.row_group(index).num_rows <= 300 * 33 * 9
        for index in range(parquet.metadata.num_row_groups)
    )


def test_conditioning_sink_rejects_batch_frames_over_hard_cap(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="300"):
        ConditioningParquetSink(tmp_path / "conditioned_pose.parquet", batch_frames=301)


@pytest.mark.parametrize(
    "mutated",
    (
        lambda rows: rows[: -33],
        lambda rows: rows[: 33] + rows[:33] + rows[66:],
        lambda rows: rows[: 33] + tuple(reversed(rows[33:66])) + rows[66:],
        lambda rows: tuple(
            replace(row, diagnostic_codes=("z", "a")) if index == 0 else row
            for index, row in enumerate(rows)
        ),
    ),
    ids=("missing_variant", "duplicate_variant", "reordered_frame", "changed_diagnostic"),
)
def test_conditioning_sink_rejects_incomplete_or_noncanonical_frames(mutated, tmp_path: Path) -> None:
    path = tmp_path / "conditioned_pose.parquet"
    rows = _nine_variant_frames(frame_count=1)
    with ConditioningParquetSink(path) as sink:
        with pytest.raises((TypeError, ValueError)):
            sink.append_frames(mutated(rows))


def test_conditioning_sink_rejects_exact_32_landmark_input(tmp_path: Path) -> None:
    with ConditioningParquetSink(tmp_path / "conditioned_pose.parquet") as sink:
        with pytest.raises(ValueError, match="complete|33"):
            sink.append_frames(_nine_variant_frames(frame_count=1)[:-1])


def test_conditioning_rows_reject_coordinate_and_availability_tamper() -> None:
    row = _derived_row(0, EXPECTED_VARIANTS[0], 0)
    with pytest.raises(ValueError, match="coordinate system"):
        replace(row, coordinate_system="pelvis_scale")
    with pytest.raises(ValueError, match="unavailable"):
        replace(row, available=False)
    with pytest.raises(ValueError, match="available"):
        replace(row, x=None)


def test_conditioning_import_keeps_pyarrow_lazy() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(source_root), environment.get("PYTHONPATH", "")) if part
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import taichi_motion.motion.storage; "
                "assert 'pyarrow' not in sys.modules"
            ),
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_conditioning_verifier_rejects_summary_and_authority_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "conditioned_pose.parquet"
    with ConditioningParquetSink(path) as sink:
        sink.append_frames(_nine_variant_frames())
        summary = sink.finish()

    with pytest.raises(ValueError, match="table|summary|source hash"):
        verify_conditioning_table(path, replace(summary, row_count=summary.row_count + 1))
    with pytest.raises(ValueError, match="summary|source hash"):
        verify_conditioning_table(path, replace(summary, source_sha256="c" * 64))
    with pytest.raises(ValueError, match="summary|extraction"):
        verify_conditioning_table(path, replace(summary, extraction_generation_token="d" * 64))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("diagnostic_codes", ["z", "a"], "diagnostic"),
        ("coordinate_system", "pelvis_scale", "coordinate"),
        ("available", False, "unavailable"),
    ),
)
def test_conditioning_verifier_rejects_persisted_semantic_tamper(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    path = tmp_path / "conditioned_pose.parquet"
    with ConditioningParquetSink(path) as sink:
        sink.append_frames(_nine_variant_frames())
        summary = sink.finish()

    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = read_conditioning_table(path).to_pylist()
    rows[0][field] = value
    path.unlink()
    writer = pq.ParquetWriter(path, conditioning_arrow_schema(), compression="zstd")
    writer.add_key_value_metadata(
        {
            "recording_id": "take_a",
            "source_sha256": SOURCE_SHA,
            "extraction_generation_token": DERIVED_TOKEN,
            "variant_ids": "|".join(EXPECTED_VARIANTS),
        }
    )
    writer.write_table(pa.Table.from_pylist(rows, schema=conditioning_arrow_schema()))
    writer.close()
    tampered = replace(
        summary,
        byte_size=path.stat().st_size,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        schema_sha256=hashlib.sha256(
            pq.ParquetFile(path).schema_arrow.serialize().to_pybytes()
        ).hexdigest(),
    )

    with pytest.raises(ValueError, match=message):
        verify_conditioning_table(path, tampered)


def test_conditioning_verifier_rejects_post_write_file_byte_tamper(tmp_path: Path) -> None:
    path = tmp_path / "conditioned_pose.parquet"
    with ConditioningParquetSink(path) as sink:
        sink.append_frames(_nine_variant_frames())
        summary = sink.finish()
    with path.open("ab") as handle:
        handle.write(b"foreign")

    with pytest.raises(ValueError, match="hash|size"):
        verify_conditioning_table(path, summary)


def test_conditioning_sink_rejects_unsafe_output_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="safe"):
        ConditioningParquetSink(tmp_path / ".." / "escape.parquet")
