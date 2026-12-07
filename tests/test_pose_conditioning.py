from __future__ import annotations

import hashlib
import json
from pathlib import Path
import inspect

import pytest

from taichi_motion.motion.schema import EXPECTED_EXTRACTION_GENERATION_TOKEN, EXPECTED_VARIANTS
from taichi_motion.motion.storage import read_conditioning_table, verify_conditioning_table
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES
from taichi_motion.pose.storage import PoseParquetSink, RawPoseRow


pytest.importorskip("pyarrow")

SOURCE_SHA = "a" * 64
MODEL_SHA = "b" * 64


def _raw_row(
    frame_index: int,
    landmark_index: int,
    *,
    unavailable: bool = False,
    missing_normalization_geometry: bool = False,
    recording_id: str = "take_a",
    source_sha256: str = SOURCE_SHA,
    model_sha256: str = MODEL_SHA,
) -> RawPoseRow:
    # Keep the torso landmarks non-degenerate so normalization has evidence.
    geometry = {
        11: (0.2, 0.2),
        12: (0.8, 0.2),
        23: (0.35, 0.7),
        24: (0.65, 0.7),
    }
    if unavailable or missing_normalization_geometry:
        x = y = z = world_x = world_y = world_z = None
        visibility = presence = None
        valid = False
        status = "unavailable"
        track_id = None
    else:
        base_x, base_y = geometry.get(
            landmark_index,
            (0.15 + landmark_index * 0.01, 0.2 + landmark_index * 0.008),
        )
        x = base_x + frame_index * 0.002
        y = base_y + frame_index * 0.001
        z = 0.0
        world_x = world_y = world_z = 0.0
        visibility = 0.8
        presence = 0.7
        valid = True
        status = "selected"
        track_id = 7
    return RawPoseRow(
        recording_id=recording_id,
        source_sha256=source_sha256,
        model_sha256=model_sha256,
        bag_timestamp_ns=frame_index * 1_000_000,
        header_timestamp_ns=None,
        source_frame_index=frame_index,
        mediapipe_timestamp_ms=frame_index + 1,
        image_width=640,
        image_height=480,
        landmark_index=landmark_index,
        landmark_name=POSE_LANDMARK_NAMES[landmark_index],
        track_id=track_id,
        raw_hypothesis_count=1,
        group_count=1,
        tracking_status=status,
        x=x,
        y=y,
        z=z,
        world_x=world_x,
        world_y=world_y,
        world_z=world_z,
        visibility=visibility,
        presence=presence,
        valid=valid,
        variant="raw",
        diagnostic_codes=(),
    )


def _synthetic_extraction_and_table(
    tmp_path: Path,
    *,
    frames: int = 20,
    unavailable_frames: frozenset[int] = frozenset({10}),
    missing_normalization_geometry: bool = False,
) -> tuple[dict[str, object], Path]:
    raw_path = tmp_path / "raw_pose.parquet"
    rows = tuple(
        _raw_row(
            frame_index,
            landmark_index,
            unavailable=frame_index in unavailable_frames,
            missing_normalization_geometry=missing_normalization_geometry,
        )
        for frame_index in range(frames)
        for landmark_index in range(33)
    )
    with PoseParquetSink(raw_path) as sink:
        summary = sink.append_frames(rows)
        del summary
        table = sink.finish()
    payload = {
        "recording_id": "take_a",
        "model_sha256": MODEL_SHA,
        "expected_source_sha256": SOURCE_SHA,
        "extraction_generation_token": EXPECTED_EXTRACTION_GENERATION_TOKEN,
        "frame_count": frames,
        "row_count": frames * 33,
        "table": {
            "relative_path": raw_path.name,
            "byte_size": table.byte_size,
            "sha256": table.sha256,
            "schema_sha256": table.schema_sha256,
            "recording_id": table.recording_id,
            "source_sha256": table.source_sha256,
            "model_sha256": table.model_sha256,
            "frame_count": table.frame_count,
            "row_count": table.row_count,
            "row_group_count": table.row_group_count,
        },
    }
    return payload, raw_path


def _synthetic_extraction_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create two tiny authoritative-shaped tables under the fixed run root."""

    from taichi_motion.motion import schema

    model_sha = schema.EXPECTED_MODEL_SHA256
    extraction_run = schema.EXPECTED_EXTRACTION_RUN_ID
    raw_root = tmp_path / "experiments" / "02_pose_extraction" / "runs" / extraction_run
    report_root = tmp_path / "reports" / "pose_extractions" / "generations" / extraction_run
    report_root.mkdir(parents=True)
    from PIL import Image

    recordings: list[dict[str, object]] = []
    hashes: dict[str, str] = {}
    for recording_id in ("20240321_184704", "20240321_185711"):
        raw_path = raw_root / recording_id / "raw_pose.parquet"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        rows = tuple(
            _raw_row(
                frame,
                landmark,
                unavailable=False,
                recording_id=recording_id,
                source_sha256=SOURCE_SHA,
                model_sha256=model_sha,
            )
            for frame in range(5)
            for landmark in range(33)
        )
        with PoseParquetSink(raw_path) as sink:
            table = sink.append_frames(rows)
            del table
            summary = sink.finish()
        hashes[recording_id] = summary.sha256
        overlay_root = report_root / "overlays" / recording_id
        overlay_root.mkdir(parents=True, exist_ok=True)
        overlays: list[dict[str, object]] = []
        for role, source_frame_index in (("beginning", 0), ("end", 4)):
            overlay_path = overlay_root / f"{role}.png"
            Image.new("RGB", (1, 1), (0, 0, 0)).save(overlay_path, format="PNG")
            overlay_bytes = overlay_path.read_bytes()
            overlays.append(
                {
                    "relative_path": f"overlays/{recording_id}/{role}.png",
                    "role": role,
                    "source_frame_index": source_frame_index,
                    "tracking_status": "selected",
                    "width": 1,
                    "height": 1,
                    "byte_size": len(overlay_bytes),
                    "sha256": hashlib.sha256(overlay_bytes).hexdigest(),
                }
            )
        fingerprints = {
            "basename": f"{recording_id}.bag",
            "size_bytes": 1,
            "created_utc": "2024-01-01T00:00:00.000000Z",
            "modified_utc": "2024-01-01T00:00:00.000000Z",
            "sha256": SOURCE_SHA,
        }
        recordings.append(
            {
                "recording_id": recording_id,
                "role": "full_candidate",
                "expected_source_sha256": SOURCE_SHA,
                "source_before": fingerprints,
                "source_after": fingerprints,
                "model_basename": "pose_landmarker_full.task",
                "model_sha256": model_sha,
                "selected_topic": "/synthetic/pose",
                "first_source_frame_index": 0,
                "last_source_frame_index": 4,
                "first_bag_timestamp_ns": 0,
                "last_bag_timestamp_ns": 4_000_000,
                "frame_count": 5,
                "row_count": 165,
                "selected_frame_count": 5,
                "ambiguous_frame_count": 0,
                "unavailable_frame_count": 0,
                "inference_failed_frame_count": 0,
                "decoder_diagnostic_frame_count": 0,
                "invalid_landmark_count": 0,
                "table": {
                    "relative_path": f"{recording_id}/raw_pose.parquet",
                    "byte_size": summary.byte_size,
                    "sha256": summary.sha256,
                    "schema_sha256": summary.schema_sha256,
                    "recording_id": recording_id,
                    "source_sha256": SOURCE_SHA,
                    "model_sha256": model_sha,
                    "frame_count": 5,
                    "row_count": 165,
                    "row_group_count": summary.row_group_count,
                },
                "estimator_created": True,
                "estimator_close_succeeded": True,
                "manifest_built_after_estimator_close": True,
                "evidence_policy_id": "audit_only_content_identity_v1",
                "decision_token": "4bad7e6f28b09f532e02caaf8070c3ec479d19ce86c807bc1f25c8cd1d97bd7b",
                "burst_generation_token": "61a41da4a5e4a00b878e64bef48adbba2a21c55ac6cebe37d8a49b71e382c933",
                "catalog_generation_token": "776d23b0e6cb23b4c02d2a5de02f0393955595630ac6beb627fc658bc46a6dbf",
                "overlay_candidate_frame_indices": [0, 4],
                "overlays": overlays,
            }
        )
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", hashes)
    payload = {
        "schema_version": 1,
        "run_id": extraction_run,
        "decision_token": "4bad7e6f28b09f532e02caaf8070c3ec479d19ce86c807bc1f25c8cd1d97bd7b",
        "burst_run_id": "20260810T171404.174259Z-temporal-bursts",
        "burst_generation_token": "61a41da4a5e4a00b878e64bef48adbba2a21c55ac6cebe37d8a49b71e382c933",
        "catalog_generation_token": "776d23b0e6cb23b4c02d2a5de02f0393955595630ac6beb627fc658bc46a6dbf",
        "model_sha256": model_sha,
        "evidence_policy_id": "audit_only_content_identity_v1",
        "recordings": recordings,
        "frame_count": 10,
        "row_count": 330,
        "selected_frame_count": 10,
        "ambiguous_frame_count": 0,
        "unavailable_frame_count": 0,
        "inference_failed_frame_count": 0,
        "invalid_landmark_count": 0,
        "raw_pose_only": True,
        "full_rgb_retained": False,
        "depth_extracted": False,
        "valid_for_cleaning_review": False,
        "tcc_authorized": False,
        "form_or_quality_assessment_authorized": False,
        "generation_token": EXPECTED_EXTRACTION_GENERATION_TOKEN,
    }
    semantic = dict(payload)
    semantic.pop("generation_token")
    generation_token = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    payload["generation_token"] = generation_token
    monkeypatch.setattr(schema, "EXPECTED_EXTRACTION_GENERATION_TOKEN", generation_token)
    from taichi_motion.motion import cleaning

    monkeypatch.setattr(cleaning, "EXPECTED_EXTRACTION_GENERATION_TOKEN", generation_token)
    (report_root / "pose_extraction.json").write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n"
    )
    (report_root / "pose_extraction.md").write_text(
        "# Raw Pose Extraction Evidence\n\n"
        f"- Run ID: `{extraction_run}`\n"
        f"- Generation token: `{generation_token}`\n"
        "- Decision token: `4bad7e6f28b09f532e02caaf8070c3ec479d19ce86c807bc1f25c8cd1d97bd7b`\n"
        "- Burst generation token: `61a41da4a5e4a00b878e64bef48adbba2a21c55ac6cebe37d8a49b71e382c933`\n"
        "- Catalog generation token: `776d23b0e6cb23b4c02d2a5de02f0393955595630ac6beb627fc658bc46a6dbf`\n"
        "- Scope: raw pose only; no cleaning, depth extraction, TCC, form, or quality assessment.\n\n"
        "| Recording | Frames | Rows | Selected | Ambiguous | Unavailable |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        "| 20240321_184704 | 5 | 165 | 5 | 0 | 0 |\n"
        "| 20240321_185711 | 5 | 165 | 5 | 0 | 0 |\n",
        encoding="utf-8",
        newline="",
    )
    (report_root / ".transaction-owner.json").write_text(
        '{"owner":"00000000-0000-0000-0000-000000000001","run_id":"20260810T191046.503273Z-pose-extraction"}',
        encoding="utf-8",
        newline="",
    )
    return report_root / "pose_extraction.json"


def test_condition_recording_writes_verified_nine_variant_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion.conditioning import condition_pose_recording

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(
        schema,
        "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING",
        {"take_a": table_hash},
    )

    manifest = condition_pose_recording(extraction, raw_path, tmp_path / "run")

    assert manifest.frame_count == 20
    assert manifest.variant_ids == EXPECTED_VARIANTS
    assert manifest.raw_before_sha256 == manifest.raw_after_sha256 == table_hash
    assert verify_conditioning_table(manifest.table.path, manifest.table) == manifest.table
    conditioned_rows = read_conditioning_table(manifest.table.path).to_pylist()
    assert {row["model_sha256"] for row in conditioned_rows} == {MODEL_SHA}
    assert {path.name for path in (tmp_path / "run" / "take_a" / "qc").glob("*.png")} == {
        "confidence_coverage.png",
        "gap_neighborhoods.png",
        "smoothing_displacement.png",
        "pelvis_scale.png",
        "normalized_trajectory.png",
    }


@pytest.mark.parametrize(
    ("unavailable_frames", "expected_reason"),
    (
        (frozenset({10}), "interpolated"),
        (frozenset({10, 11}), "gap_length_not_one"),
    ),
)
def test_recording_serializes_gap_and_smoothing_unavailability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unavailable_frames: frozenset[int],
    expected_reason: str,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion.conditioning import condition_pose_recording

    extraction, raw_path = _synthetic_extraction_and_table(
        tmp_path,
        unavailable_frames=unavailable_frames,
    )
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    manifest = condition_pose_recording(extraction, raw_path, tmp_path / "run")

    gap = next(item for item in manifest.gaps if item.source_frame_index == 10 and item.landmark_index == 0)
    if expected_reason == "interpolated":
        assert gap.disposition == expected_reason
        assert gap.reason_codes == ()
    else:
        assert gap.disposition == "unavailable"
        assert expected_reason in gap.reason_codes
    tail = [item for item in manifest.smoothing if item.window == 15 and item.source_frame_index == 19]
    assert len(tail) == 1
    assert "smoothing_window_unavailable" in tail[0].reason_codes


def test_interpolated_normalization_evidence_matches_persisted_float32_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning, schema

    extraction, raw_path = _synthetic_extraction_and_table(
        tmp_path,
        unavailable_frames=frozenset({10}),
    )
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})

    manifest = conditioning.condition_pose_recording(
        extraction,
        raw_path,
        tmp_path / "run",
    )
    _, persisted_normalization = conditioning._persisted_variant_evidence(manifest.table.path)

    assert manifest.normalization[10] == persisted_normalization[10]


def test_interpolated_coordinates_match_persisted_float32_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning, schema
    from taichi_motion.motion.cleaning import interpolate_internal_one_frame, mask_frame
    from taichi_motion.motion.storage import iter_verified_raw_frames

    extraction, raw_path = _synthetic_extraction_and_table(
        tmp_path,
        unavailable_frames=frozenset({10}),
    )
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})

    manifest = conditioning.condition_pose_recording(
        extraction,
        raw_path,
        tmp_path / "run",
    )
    raw_summary = conditioning._table_summary(extraction, raw_path)
    masked = tuple(
        mask_frame(frame) for frame in iter_verified_raw_frames(raw_path, raw_summary)
    )
    interpolated, _ = interpolate_internal_one_frame(masked)
    runtime_row = interpolated[10][0]
    persisted_row = next(
        row
        for row in read_conditioning_table(manifest.table.path).to_pylist()
        if row["source_frame_index"] == 10
        and row["variant"] == "interpolated_image"
        and row["landmark_index"] == 0
    )

    assert runtime_row.x == persisted_row["x"]
    assert runtime_row.y == persisted_row["y"]


def test_recording_serializes_zero_usable_normalized_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion.conditioning import condition_pose_recording

    extraction, raw_path = _synthetic_extraction_and_table(
        tmp_path,
        frames=5,
        unavailable_frames=frozenset(),
        missing_normalization_geometry=True,
    )
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    manifest = condition_pose_recording(extraction, raw_path, tmp_path / "run")

    assert manifest.normalization
    assert all(not evidence.available for evidence in manifest.normalization)
    table = read_conditioning_table(manifest.table.path).to_pylist()
    normalized = [row for row in table if row["variant"] == "normalized_image_unsmoothed"]
    assert normalized and all(not row["available"] for row in normalized)
    assert all("normalization_unavailable" in row["diagnostic_codes"] for row in normalized)


def test_qc_manifest_is_contained_dimension_and_hash_validated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion.conditioning import condition_pose_recording

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path, frames=5)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    condition_pose_recording(extraction, raw_path, tmp_path / "run")

    qc_root = tmp_path / "run" / "take_a" / "qc"
    manifest = json.loads((qc_root / "qc_manifest.json").read_text(encoding="utf-8"))
    assert [item["role"] for item in manifest["artifacts"]] == [
        "confidence_coverage",
        "gap_neighborhoods",
        "smoothing_displacement",
        "pelvis_scale",
        "normalized_trajectory",
    ]
    for item in manifest["artifacts"]:
        artifact = (qc_root / item["relative_path"]).resolve()
        assert artifact.is_relative_to(qc_root.resolve())
        assert artifact.stat().st_size == item["byte_size"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == item["sha256"]
        assert item["width"] > 0 and item["height"] > 0


def test_recording_rejects_raw_mutation_with_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion import conditioning

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})

    original_sink = conditioning.ConditioningParquetSink

    class MutatingSink(original_sink):
        def finish(self):  # type: ignore[no-untyped-def]
            result = super().finish()
            with raw_path.open("ab") as handle:
                handle.write(b"mutation")
            return result

    monkeypatch.setattr(conditioning, "ConditioningParquetSink", MutatingSink)
    with pytest.raises(ValueError, match="raw input mutated"):
        conditioning.condition_pose_recording(extraction, raw_path, tmp_path / "run")


def test_recording_failure_cleans_only_owned_outputs_and_preserves_foreign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion import conditioning

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "foreign.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="foreign owner"):
        conditioning.condition_pose_recording(extraction, raw_path, run_dir)
    assert (run_dir / "foreign.txt").read_text(encoding="utf-8") == "keep"
    (run_dir / "foreign.txt").unlink()

    original_qc = conditioning._write_qc_artifacts

    def fail_qc(root: Path, recording_id: str, data: object) -> None:
        del recording_id, data
        (root / "foreign.txt").write_text("keep", encoding="utf-8")
        raise RuntimeError("qc failure")

    monkeypatch.setattr(conditioning, "_write_qc_artifacts", fail_qc)
    with pytest.raises(RuntimeError, match="qc failure"):
        conditioning.condition_pose_recording(extraction, raw_path, run_dir)
    monkeypatch.setattr(conditioning, "_write_qc_artifacts", original_qc)
    assert (run_dir / "foreign.txt").read_text(encoding="utf-8") == "keep"
    assert not (run_dir / "take_a" / "conditioned_pose.parquet").exists()
    assert not list((run_dir / "take_a" / "qc").glob("*.png"))


def test_recording_writer_failure_rolls_back_only_owned_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion import conditioning

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    run_dir = tmp_path / "run"

    original_sink = conditioning.ConditioningParquetSink

    class FailingSink(original_sink):
        def append_frames(self, rows):  # type: ignore[no-untyped-def]
            del rows
            raise RuntimeError("writer failure")

    monkeypatch.setattr(conditioning, "ConditioningParquetSink", FailingSink)
    with pytest.raises(RuntimeError, match="writer failure"):
        conditioning.condition_pose_recording(extraction, raw_path, run_dir)
    assert not (run_dir / "take_a" / "conditioned_pose.parquet").exists()


def test_recording_collision_preserves_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion.conditioning import condition_pose_recording

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    run_dir = tmp_path / "run"
    output = run_dir / "take_a" / "conditioned_pose.parquet"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"foreign table")
    (run_dir / ".conditioning-owner").write_text("1:2:" + "a" * 32, encoding="ascii")

    with pytest.raises(FileExistsError, match="collision"):
        condition_pose_recording(extraction, raw_path, run_dir)
    assert output.read_bytes() == b"foreign table"


def test_conditioning_does_not_import_forbidden_media_or_estimator_surfaces() -> None:
    from taichi_motion.motion import conditioning

    source = inspect.getsource(conditioning).casefold()
    for forbidden in ("mediapipe", "rosbags", "pyrealsense", "bag_reader", "estimator", "rgb", "depth"):
        assert forbidden not in source


def test_recording_owner_claim_is_unique_and_exclusive(tmp_path: Path) -> None:
    from taichi_motion.motion import conditioning

    root, owner, created = conditioning._claim_owner(tmp_path / "run")
    assert root == (tmp_path / "run").resolve()
    assert owner
    assert created is True
    assert (root / ".conditioning-owner").read_text(encoding="ascii") == owner
    with pytest.raises((FileExistsError, ValueError)):
        conditioning._claim_owner(root)


def test_cleanup_refuses_foreign_live_owner_after_qc_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion import conditioning

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})

    def replace_owner(root: Path, recording_id: str, data: object) -> None:
        del recording_id, data
        (root / ".conditioning-owner").write_text("foreign-live-owner", encoding="ascii")
        raise RuntimeError("qc failure")

    monkeypatch.setattr(conditioning, "_write_qc_artifacts", replace_owner)
    run_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match="qc failure"):
        conditioning.condition_pose_recording(extraction, raw_path, run_dir)
    assert (run_dir / ".conditioning-owner").read_text(encoding="ascii") == "foreign-live-owner"
    assert (run_dir / "take_a" / "conditioned_pose.parquet").exists()


def test_recording_writer_constructor_partial_file_is_owned_before_constructor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion import conditioning

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    original_path = tmp_path / "run" / "take_a" / "conditioned_pose.parquet"

    def partial_constructor(path: Path, **kwargs: object) -> object:
        del kwargs
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"partial writer output")
        raise RuntimeError("writer constructor failure")

    monkeypatch.setattr(conditioning, "ConditioningParquetSink", partial_constructor)
    with pytest.raises(RuntimeError, match="writer constructor failure"):
        conditioning.condition_pose_recording(extraction, raw_path, tmp_path / "run")
    assert not original_path.exists()


def test_recording_sink_close_error_cannot_hide_raw_mutation_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion import conditioning

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    original_sink = conditioning.ConditioningParquetSink

    class CloseFailSink(original_sink):
        def finish(self):  # type: ignore[no-untyped-def]
            super().finish()
            with raw_path.open("ab") as handle:
                handle.write(b"raw mutation")
            raise RuntimeError("writer primary failure")

        def __exit__(self, *args: object) -> None:
            super().__exit__(*args)
            raise RuntimeError("sink close failure")

    monkeypatch.setattr(conditioning, "ConditioningParquetSink", CloseFailSink)
    with pytest.raises(ValueError, match="raw input mutated"):
        conditioning.condition_pose_recording(extraction, raw_path, tmp_path / "run")


def test_empty_qc_evidence_is_labeled_unavailable(tmp_path: Path) -> None:
    from taichi_motion.motion.conditioning import _QCData, _write_qc_artifacts

    _write_qc_artifacts(tmp_path, "take_a", _QCData.create())
    payload = json.loads(
        (tmp_path / "take_a" / "qc" / "qc_manifest.json").read_text(encoding="utf-8")
    )
    assert payload["availability"]["confidence_coverage"] == "unavailable"
    assert payload["availability"]["gap_neighborhoods"] == "unavailable"
    assert payload["availability"]["smoothing_displacement"] == "unavailable"
    assert payload["availability"]["pelvis_scale"] == "unavailable"
    assert payload["availability"]["normalized_trajectory"] == "unavailable"


def test_qc_manifest_retains_landmark_variant_coverage_and_pelvis_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import schema
    from taichi_motion.motion.conditioning import condition_pose_recording

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path, frames=5)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    condition_pose_recording(extraction, raw_path, tmp_path / "run")
    payload = json.loads(
        (tmp_path / "run" / "take_a" / "qc" / "qc_manifest.json").read_text(encoding="utf-8")
    )
    assert len(payload["coverage_by_landmark"]) == 33
    assert set(payload["coverage_by_variant"]) == set(EXPECTED_VARIANTS)
    assert len(payload["pelvis_x"]) == 5
    assert len(payload["pelvis_y"]) == 5
    assert len(payload["scale"]) == 5


@pytest.mark.parametrize("dimensions", ((0, 100), (100, 0), (-1, 20), (20, -1)))
def test_qc_rejects_nonpositive_png_dimensions(dimensions: tuple[int, int]) -> None:
    from taichi_motion.motion.conditioning import _validate_png_dimensions

    with pytest.raises(ValueError, match="positive"):
        _validate_png_dimensions(dimensions)


def test_collection_publishes_only_after_both_tables_and_raw_inputs_verify(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RED contract for the paired transaction/publication boundary."""

    from taichi_motion.motion.conditioning import (
        run_pose_conditioning_collection,
        verify_pose_conditioning_generation_pair,
    )

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    report = run_pose_conditioning_collection(
        extraction_report,
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = verify_pose_conditioning_generation_pair(report)
    assert payload["recording_ids"] == ["20240321_184704", "20240321_185711"]
    assert payload["valid_for_comparability_review"] is False
    assert payload["dtw_authorized"] is False
    assert payload["tcc_authorized"] is False


def test_extraction_verifier_accepts_only_terminal_crlf_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    report = _synthetic_extraction_report(tmp_path, monkeypatch)
    raw = report.read_bytes()
    assert raw.endswith(b"\n") and not raw.endswith(b"\r\n")
    report.write_bytes(raw[:-1] + b"\r\n")

    project_root, recordings, authority = conditioning._verify_extraction_input(report)

    assert project_root == tmp_path.resolve()
    assert [row[0]["recording_id"] for row in recordings] == [
        "20240321_184704",
        "20240321_185711",
    ]
    assert authority["evidence_policy_id"] == conditioning._EXPECTED_POLICY_ID


def test_conditioning_verifier_accepts_only_terminal_crlf_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    raw = report.read_bytes()
    assert raw.endswith(b"\n") and not raw.endswith(b"\r\n")
    report.write_bytes(raw[:-1] + b"\r\n")

    payload = conditioning.verify_pose_conditioning_generation_pair(report)

    assert payload["recording_ids"] == ["20240321_184704", "20240321_185711"]


@pytest.mark.parametrize(
    ("document", "accepted"),
    (
        pytest.param(b'{"alpha":1,"beta":2}\n', True, id="terminal-lf"),
        pytest.param(b'{"alpha":1,"beta":2}\r\n', True, id="terminal-crlf"),
        pytest.param(b'{"alpha":1,"beta":2}', False, id="no-terminal-newline"),
        pytest.param(b'{"alpha":1,"beta":2}\n\n', False, id="two-trailing-newlines"),
        pytest.param(b'{"alpha":1,\r\n"beta":2}\n', False, id="internal-crlf"),
        pytest.param(b'\xef\xbb\xbf{"alpha":1,"beta":2}\n', False, id="utf8-bom"),
        pytest.param(b'{"alpha":9,"beta":2}\n', False, id="one-body-byte-changed"),
        pytest.param(b'{"alpha":1, "beta":2}\n', False, id="added-space"),
        pytest.param(b'{"beta":2,"alpha":1}\n', False, id="noncanonical-key-order"),
    ),
)
def test_canonical_json_document_accepts_only_one_terminal_eol(
    document: bytes,
    accepted: bool,
) -> None:
    from taichi_motion.motion import conditioning

    payload: dict[str, object] = {"alpha": 1, "beta": 2}

    assert conditioning._is_canonical_json_document(document, payload) is accepted


def test_collection_report_retains_all_authoritative_input_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))

    assert payload["decision_token"] == conditioning._EXPECTED_DECISION_TOKEN
    assert payload["burst_generation_token"] == conditioning._EXPECTED_BURST_TOKEN
    assert payload["catalog_generation_token"] == conditioning._EXPECTED_CATALOG_TOKEN
    assert payload["evidence_policy_id"] == conditioning._EXPECTED_POLICY_ID


@pytest.mark.parametrize(
    "field",
    ("decision_token", "burst_generation_token", "catalog_generation_token", "evidence_policy_id"),
)
def test_collection_verifier_rejects_retokened_input_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload[field] = "tampered"
    semantic = dict(payload)
    semantic.pop("generation_token")
    payload["generation_token"] = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    report.with_name("pose_conditioning.md").write_bytes(
        conditioning._pose_conditioning_markdown(payload).encode("utf-8")
    )
    with pytest.raises(ValueError, match=field):
        conditioning.verify_pose_conditioning_generation_pair(report)


def test_collection_verifier_rejects_changed_markdown_and_unknown_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion.conditioning import (
        run_pose_conditioning_collection,
        verify_pose_conditioning_generation_pair,
    )

    report = run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    markdown = report.with_name("pose_conditioning.md")
    markdown.write_bytes(markdown.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="Markdown"):
        verify_pose_conditioning_generation_pair(report)
    markdown.write_bytes(markdown.read_bytes()[:-6])
    payload = json.loads(report.read_text(encoding="utf-8"))
    payload["unknown"] = True
    report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    with pytest.raises(ValueError, match="keys"):
        verify_pose_conditioning_generation_pair(report)


def test_collection_second_recording_failure_leaves_no_canonical_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    original = conditioning.condition_pose_recording
    calls = 0

    def fail_second(payload: object, raw_path: Path, run_dir: Path):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("second recording failed")
        return original(payload, raw_path, run_dir)

    monkeypatch.setattr(conditioning, "condition_pose_recording", fail_second)
    with pytest.raises(RuntimeError, match="second recording failed"):
        conditioning.run_pose_conditioning_collection(
            extraction_report,
            tmp_path / "experiments" / "03_pose_conditioning" / "runs",
            tmp_path / "reports" / "pose_conditioning",
        )
    generations = tmp_path / "reports" / "pose_conditioning" / "generations"
    assert not generations.exists() or not tuple(generations.iterdir())


def test_collection_verifier_rejects_qc_artifact_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion.conditioning import (
        run_pose_conditioning_collection,
        verify_pose_conditioning_generation_pair,
    )

    report = run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    artifact = payload["recordings"][0]["qc"]["artifacts"][0]
    path = (
        tmp_path
        / "experiments"
        / "03_pose_conditioning"
        / "runs"
        / payload["run_id"]
        / payload["recordings"][0]["recording_id"]
        / "qc"
        / artifact["relative_path"]
    )
    with path.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="artifact|QC"):
        verify_pose_conditioning_generation_pair(report)


@pytest.mark.parametrize("tamper", ("selected_topic", "fingerprint", "overlay"))
def test_collection_rejects_extraction_semantic_tamper_with_unchanged_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    from taichi_motion.motion.conditioning import run_pose_conditioning_collection

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    payload = json.loads(extraction_report.read_text(encoding="utf-8"))
    recording = payload["recordings"][0]
    if tamper == "selected_topic":
        recording["selected_topic"] = "/synthetic/tampered"
    elif tamper == "fingerprint":
        recording["source_before"]["size_bytes"] += 1
    else:
        recording["overlay_candidate_frame_indices"] = [0]
    extraction_report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    output_root = tmp_path / "experiments" / "03_pose_conditioning" / "runs"
    with pytest.raises(ValueError):
        run_pose_conditioning_collection(
            extraction_report,
            output_root,
            tmp_path / "reports" / "pose_conditioning",
        )
    assert not output_root.exists() or not tuple(output_root.iterdir())


def test_collection_supports_a_contained_nondefault_output_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion.conditioning import (
        run_pose_conditioning_collection,
        verify_pose_conditioning_generation_pair,
    )

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    output_root = tmp_path / "experiments" / "03_pose_conditioning" / "custom-runs"
    report = run_pose_conditioning_collection(
        extraction_report,
        output_root,
        tmp_path / "reports" / "pose_conditioning",
    )
    assert verify_pose_conditioning_generation_pair(report)["recording_ids"] == [
        "20240321_184704",
        "20240321_185711",
    ]
    assert report.is_file()


def test_collection_rejects_noncanonical_report_root_without_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion.conditioning import run_pose_conditioning_collection

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    output_root = tmp_path / "experiments" / "03_pose_conditioning" / "runs"
    with pytest.raises(ValueError):
        run_pose_conditioning_collection(
            extraction_report,
            output_root,
            tmp_path / "reports" / "other" / "pose_conditioning",
        )
    assert not output_root.exists() or not tuple(output_root.iterdir())


def test_generation_claim_does_not_replace_a_concurrent_final_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    original_move = conditioning._atomic_no_replace_directory_move
    raced = False

    def race(source: Path, destination: Path) -> None:
        nonlocal raced
        destination = Path(destination)
        if not raced:
            raced = True
            destination.mkdir()
            (destination / "foreign.txt").write_text("foreign", encoding="utf-8")
        original_move(source, destination)

    monkeypatch.setattr(conditioning, "_atomic_no_replace_directory_move", race)
    with pytest.raises(FileExistsError):
        conditioning.run_pose_conditioning_collection(
            extraction_report,
            tmp_path / "experiments" / "03_pose_conditioning" / "runs",
            tmp_path / "reports" / "pose_conditioning",
        )
    generations = tmp_path / "reports" / "pose_conditioning" / "generations"
    finals = tuple(path for path in generations.iterdir() if not path.name.startswith("."))
    assert len(finals) == 1
    assert (finals[0] / "foreign.txt").read_text(encoding="utf-8") == "foreign"


def test_generation_verifier_binds_qc_counts_to_recording_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion.conditioning import (
        run_pose_conditioning_collection,
        verify_pose_conditioning_generation_pair,
    )

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    report = run_pose_conditioning_collection(
        extraction_report,
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    qc = payload["recordings"][0]["qc"]
    qc["frame_count"] += 1
    qc["pelvis_x"].append(None)
    qc["pelvis_y"].append(None)
    qc["scale"].append(None)
    for values in qc["coverage_by_variant"].values():
        values.append(0.0)
    qc_path = (
        tmp_path
        / "experiments"
        / "03_pose_conditioning"
        / "runs"
        / payload["run_id"]
        / payload["recordings"][0]["recording_id"]
        / "qc"
        / "qc_manifest.json"
    )
    disk_qc = json.loads(qc_path.read_text(encoding="utf-8"))
    disk_qc.update(
        {
            "frame_count": qc["frame_count"],
            "pelvis_x": qc["pelvis_x"],
            "pelvis_y": qc["pelvis_y"],
            "scale": qc["scale"],
            "coverage_by_variant": qc["coverage_by_variant"],
        }
    )
    qc_path.write_bytes(
        json.dumps(disk_qc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    )
    semantic = dict(payload)
    semantic.pop("generation_token")
    payload["generation_token"] = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    with pytest.raises(ValueError, match="QC|frame"):
        verify_pose_conditioning_generation_pair(report)


def test_conditioning_cli_failure_is_path_free_and_contextual(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from taichi_motion import experiment_cli
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    project_root = tmp_path
    (project_root / "config").mkdir()
    (project_root / "config" / "recordings.yaml").write_text("recordings: []\n", encoding="utf-8")
    message = f"failed at {tmp_path / 'private' / 'absolute-output'}"

    def fail(*args: object, **kwargs: object) -> Path:
        del args, kwargs
        raise RuntimeError(message)

    monkeypatch.setattr(conditioning, "run_pose_conditioning_collection", fail)
    result = experiment_cli.condition_pose_cli(
        ["--extraction-report", str(extraction_report)]
    )
    assert result == 2
    event = json.loads(capsys.readouterr().err)
    assert event["event"] == "pose_conditioning_failed"
    assert event["stage"] == "pose_conditioning"
    assert event["run_id"] == json.loads(extraction_report.read_text(encoding="utf-8"))["run_id"]
    assert event["input_token"] == json.loads(extraction_report.read_text(encoding="utf-8"))["generation_token"]
    assert str(tmp_path) not in json.dumps(event)


def test_generation_interruption_leaves_no_canonical_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)

    def interrupt(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RuntimeError("simulated publication interruption")

    monkeypatch.setattr(conditioning, "_atomic_no_replace_directory_move", interrupt)
    with pytest.raises(RuntimeError, match="interruption"):
        conditioning.run_pose_conditioning_collection(
            extraction_report,
            tmp_path / "experiments" / "03_pose_conditioning" / "runs",
            tmp_path / "reports" / "pose_conditioning",
        )
    generations = tmp_path / "reports" / "pose_conditioning" / "generations"
    assert not generations.exists() or not tuple(
        path for path in generations.iterdir() if not path.name.startswith(".")
    )


def test_generation_concurrent_final_claim_preserves_foreign_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    original_move = conditioning._atomic_no_replace_directory_move
    raced = False

    def race(source: Path, destination: Path) -> None:
        nonlocal raced
        destination = Path(destination)
        if not raced:
            raced = True
            destination.mkdir()
            (destination / "foreign.txt").write_text("foreign", encoding="utf-8")
        original_move(source, destination)

    monkeypatch.setattr(conditioning, "_atomic_no_replace_directory_move", race)
    with pytest.raises(FileExistsError):
        conditioning.run_pose_conditioning_collection(
            extraction_report,
            tmp_path / "experiments" / "03_pose_conditioning" / "runs",
            tmp_path / "reports" / "pose_conditioning",
        )
    generations = tmp_path / "reports" / "pose_conditioning" / "generations"
    finals = tuple(path for path in generations.iterdir() if not path.name.startswith("."))
    assert len(finals) == 1
    assert (finals[0] / "foreign.txt").read_text(encoding="utf-8") == "foreign"


def test_generation_verifier_rejects_retokened_valid_range_qc_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    report = conditioning.run_pose_conditioning_collection(
        extraction_report,
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    qc = payload["recordings"][0]["qc"]
    qc["coverage_by_landmark"][0] = 0.5
    qc["availability"]["confidence_coverage"] = "unavailable"
    qc_path = (
        tmp_path
        / "experiments"
        / "03_pose_conditioning"
        / "runs"
        / payload["run_id"]
        / payload["recordings"][0]["recording_id"]
        / "qc"
        / "qc_manifest.json"
    )
    disk_qc = json.loads(qc_path.read_text(encoding="utf-8"))
    disk_qc["coverage_by_landmark"][0] = 0.5
    disk_qc["availability"]["confidence_coverage"] = "unavailable"
    qc_path.write_bytes(
        json.dumps(disk_qc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    )
    semantic = dict(payload)
    semantic.pop("generation_token")
    payload["generation_token"] = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    markdown = report.with_name("pose_conditioning.md")
    markdown.write_bytes(conditioning._pose_conditioning_markdown(payload).encode("utf-8"))
    with pytest.raises(ValueError, match="QC|coverage|availability"):
        conditioning.verify_pose_conditioning_generation_pair(report)


@pytest.mark.parametrize("tamper", ("gap", "smoothing", "normalization", "normalization_distances"))
def test_generation_verifier_rejects_retokened_disposition_evidence_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tamper: str,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    recording = payload["recordings"][0]
    if tamper == "gap":
        recording["gaps"].append(
            {
                "source_frame_index": 99,
                "landmark_index": 0,
                "disposition": "none",
                "reason_codes": [],
                "left_boundary_source_frame_index": None,
                "right_boundary_source_frame_index": None,
                "gap_length": 1,
            }
        )
    elif tamper == "smoothing":
        recording["smoothing"][0]["available_count"] += 1
    elif tamper == "normalization":
        recording["normalization"][0]["pelvis_x"] += 0.25
    else:
        recording["normalization"][0]["contributing_distances"] = [1.0, 1.0]
    semantic = dict(payload)
    semantic.pop("generation_token")
    payload["generation_token"] = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    report.with_name("pose_conditioning.md").write_bytes(
        conditioning._pose_conditioning_markdown(payload).encode("utf-8")
    )
    with pytest.raises(ValueError, match="gap|smoothing|normalization|evidence|disposition"):
        conditioning.verify_pose_conditioning_generation_pair(report)


def test_generation_qc_projection_rejects_submicro_retokened_numeric_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)
    report = conditioning.run_pose_conditioning_collection(
        extraction_report,
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    qc = payload["recordings"][0]["qc"]
    qc["coverage_by_variant"]["masked_image"][0] = 0.99999995
    # Round 3 will also bind these complete deterministic fields.
    qc["smoothing"]["displacement"]["5"][0] += 0.00000005
    qc["normalization"]["pelvis_x"][0] += 0.00000005
    qc["normalized_trajectory"]["11"]["x"][0] += 0.00000005
    qc_path = (
        tmp_path
        / "experiments"
        / "03_pose_conditioning"
        / "runs"
        / payload["run_id"]
        / payload["recordings"][0]["recording_id"]
        / "qc"
        / "qc_manifest.json"
    )
    disk_qc = json.loads(qc_path.read_text(encoding="utf-8"))
    disk_qc["coverage_by_variant"]["masked_image"][0] = 0.99999995
    if "smoothing" in disk_qc:
        disk_qc["smoothing"]["displacement"]["5"][0] += 0.00000005
    if "normalization" in disk_qc:
        disk_qc["normalization"]["pelvis_x"][0] += 0.00000005
    if "normalized_trajectory" in disk_qc:
        disk_qc["normalized_trajectory"]["11"]["x"][0] += 0.00000005
    qc_path.write_bytes(
        json.dumps(disk_qc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    )
    semantic = dict(payload)
    semantic.pop("generation_token")
    payload["generation_token"] = hashlib.sha256(
        json.dumps(semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    report.write_bytes(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        + b"\n"
    )
    report.with_name("pose_conditioning.md").write_bytes(
        conditioning._pose_conditioning_markdown(payload).encode("utf-8")
    )
    with pytest.raises(ValueError, match="QC|table-derived|smoothing|normalization"):
        conditioning.verify_pose_conditioning_generation_pair(report)


def test_generation_qc_projection_streams_bounded_conditioned_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    extraction_report = _synthetic_extraction_report(tmp_path, monkeypatch)

    def fail_materialization(path: Path) -> object:
        del path
        raise AssertionError("whole conditioned table materialization is forbidden")

    monkeypatch.setattr(conditioning, "read_conditioning_table", fail_materialization)
    report = conditioning.run_pose_conditioning_collection(
        extraction_report,
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    assert report.is_file()


def test_generation_qc_projection_publishes_smoothing_distribution_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning, schema

    extraction, raw_path = _synthetic_extraction_and_table(tmp_path, frames=20)
    table_hash = str(extraction["table"]["sha256"])
    monkeypatch.setattr(schema, "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING", {"take_a": table_hash})
    manifest = conditioning.condition_pose_recording(extraction, raw_path, tmp_path / "run")

    projection = conditioning._conditioning_qc_projection(manifest.table.path)
    smoothing = projection["smoothing"]
    assert isinstance(smoothing, dict)
    frames = tuple(conditioning._iter_conditioning_frames(manifest.table.path))
    from taichi_motion.motion.cleaning import summarize_smoothing

    for field in (
        "rms_displacement",
        "displacement_quantiles",
        "input_first_difference_quantiles",
        "output_first_difference_quantiles",
    ):
        assert set(smoothing[field]) == {"5", "9", "15"}
    for window in (5, 9, 15):
        summary = summarize_smoothing(
            tuple(frame["interpolated_image"] for frame in frames),
            tuple(frame[f"smoothed_image_w{window}"] for frame in frames),
            window,
        )
        assert smoothing["rms_displacement"][str(window)] == pytest.approx(
            summary.rms_displacement
        )
        assert smoothing["displacement_quantiles"][str(window)] == pytest.approx(
            summary.displacement_quantiles
        )
        assert smoothing["input_first_difference_quantiles"][str(window)] == pytest.approx(
            summary.input_first_difference_quantiles
        )
        assert smoothing["output_first_difference_quantiles"][str(window)] == pytest.approx(
            summary.output_first_difference_quantiles
        )
        assert smoothing["common_count"][str(window)] == summary.common_count
        assert smoothing["coverage_by_landmark"][str(window)] == pytest.approx(
            summary.coverage_by_landmark
        )


def test_published_generation_contains_verified_qc_plots_for_both_recordings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    generation_root = report.parent
    roles = (
        "confidence_coverage",
        "gap_neighborhoods",
        "smoothing_displacement",
        "pelvis_scale",
        "normalized_trajectory",
    )
    for recording_id in ("20240321_184704", "20240321_185711"):
        for role in roles:
            assert (generation_root / recording_id / "qc" / f"{role}.png").is_file()
    assert not tuple(generation_root.rglob("*.parquet"))


def test_published_generation_verifier_rejects_qc_plot_tamper_and_extra_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    plot = report.parent / "20240321_184704" / "qc" / "confidence_coverage.png"
    with plot.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="QC|artifact"):
        conditioning.verify_pose_conditioning_generation_pair(report)

    # Recreate a clean generation, then prove the strict published set rejects
    # a foreign file even when all tokenized bytes remain unchanged.
    second_root = tmp_path / "second"
    second_root.mkdir()
    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(second_root, monkeypatch),
        second_root / "experiments" / "03_pose_conditioning" / "runs",
        second_root / "reports" / "pose_conditioning",
    )
    extra = report.parent / "20240321_184704" / "qc" / "foreign.txt"
    extra.write_text("foreign", encoding="utf-8")
    with pytest.raises(ValueError, match="QC|file set"):
        conditioning.verify_pose_conditioning_generation_pair(report)


def test_published_generation_verifier_rejects_extra_root_and_recording_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from taichi_motion.motion import conditioning

    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(tmp_path, monkeypatch),
        tmp_path / "experiments" / "03_pose_conditioning" / "runs",
        tmp_path / "reports" / "pose_conditioning",
    )
    (report.parent / "foreign.txt").write_text("foreign", encoding="utf-8")
    with pytest.raises(ValueError, match="generation|file set|canonical"):
        conditioning.verify_pose_conditioning_generation_pair(report)

    second_root = tmp_path / "second"
    second_root.mkdir()
    report = conditioning.run_pose_conditioning_collection(
        _synthetic_extraction_report(second_root, monkeypatch),
        second_root / "experiments" / "03_pose_conditioning" / "runs",
        second_root / "reports" / "pose_conditioning",
    )
    (report.parent / "foreign_recording").mkdir()
    with pytest.raises(ValueError, match="generation|file set|canonical"):
        conditioning.verify_pose_conditioning_generation_pair(report)
