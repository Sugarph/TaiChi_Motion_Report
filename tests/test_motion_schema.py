from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict, replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from taichi_motion.motion.schema import (
    EXPECTED_EXTRACTION_GENERATION_TOKEN,
    EXPECTED_MODEL_SHA256,
    EXPECTED_RAW_TABLE_SHA256,
    EXPECTED_RAW_TABLE_SHA256_BY_RECORDING,
    EXPECTED_RECORDING_IDS,
    EXPECTED_VARIANTS,
    ConditioningTableSummary,
    ConfidenceSummary,
    DerivedPoseRow,
    GapDisposition,
    LandmarkConfidenceSummary,
    NormalizationEvidence,
    PoseConditioningCollection,
    RawPoseFrame,
    RecordingConditioningManifest,
    SmoothingDisposition,
)
from taichi_motion.pose.schema import POSE_LANDMARK_NAMES
from taichi_motion.pose.storage import RawPoseRow


SOURCE_SHA = "a" * 64
MODEL_SHA = EXPECTED_MODEL_SHA256


def _raw_row(
    index: int,
    *,
    recording_id: str = "take_a",
    source_sha256: str = SOURCE_SHA,
    valid: bool = True,
    tracking_status: str = "selected",
    track_id: int | None = 3,
) -> RawPoseRow:
    coordinate = index / 100.0 if valid else None
    return RawPoseRow(
        recording_id=recording_id,
        source_sha256=source_sha256,
        model_sha256=MODEL_SHA,
        bag_timestamp_ns=1_000_000,
        header_timestamp_ns=None,
        source_frame_index=0,
        mediapipe_timestamp_ms=1_000,
        image_width=640,
        image_height=480,
        landmark_index=index,
        landmark_name=POSE_LANDMARK_NAMES[index],
        track_id=track_id,
        raw_hypothesis_count=1,
        group_count=1,
        tracking_status=tracking_status,
        x=coordinate,
        y=coordinate,
        z=0.0 if valid else None,
        world_x=0.0 if valid else None,
        world_y=0.0 if valid else None,
        world_z=0.0 if valid else None,
        visibility=0.5 if valid else None,
        presence=0.5 if valid else None,
        valid=valid,
        variant="raw",
        diagnostic_codes=() if valid else ("unavailable",),
    )


def _raw_frame(
    *,
    recording_id: str = "take_a",
    source_sha256: str = SOURCE_SHA,
    tracking_status: str = "selected",
) -> RawPoseFrame:
    rows = tuple(
        _raw_row(
            index,
            recording_id=recording_id,
            source_sha256=source_sha256,
            valid=tracking_status == "selected",
            tracking_status=tracking_status,
        )
        for index in range(33)
    )
    return RawPoseFrame(
        recording_id=recording_id,
        source_sha256=source_sha256,
        model_sha256=MODEL_SHA,
        bag_timestamp_ns=1_000_000,
        header_timestamp_ns=None,
        source_frame_index=0,
        mediapipe_timestamp_ms=1_000,
        track_id=3,
        tracking_status=tracking_status,
        rows=rows,
    )


def _derived_row(
    *,
    variant: str = "masked_image",
    x: float | None = 0.5,
    y: float | None = 0.25,
    available: bool = True,
    diagnostic_codes: tuple[str, ...] = (),
    coordinate_system: str | None = None,
) -> DerivedPoseRow:
    if coordinate_system is None:
        coordinate_system = "image" if variant in EXPECTED_VARIANTS[:5] else "pelvis_scale"
    return DerivedPoseRow(
        recording_id="take_a",
        source_sha256=SOURCE_SHA,
        model_sha256=MODEL_SHA,
        extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
        bag_timestamp_ns=1_000_000,
        header_timestamp_ns=None,
        source_frame_index=0,
        landmark_index=0,
        landmark_name=POSE_LANDMARK_NAMES[0],
        track_id=3,
        raw_tracking_status="selected",
        visibility=0.5,
        presence=0.25,
        reliability=0.25,
        x=x,
        y=y,
        available=available,
        coordinate_system=coordinate_system,
        variant=variant,
        diagnostic_codes=diagnostic_codes,
    )


def _table_summary(recording_id: str, source_sha256: str) -> ConditioningTableSummary:
    return ConditioningTableSummary(
        path=Path(f"{recording_id}/conditioned_pose.parquet"),
        byte_size=1,
        sha256="b" * 64,
        schema_sha256="c" * 64,
        recording_id=recording_id,
        source_sha256=source_sha256,
        extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
        frame_count=1,
        row_count=33 * len(EXPECTED_VARIANTS),
        row_group_count=1,
        variant_ids=EXPECTED_VARIANTS,
    )


def _landmark_confidence_summaries(frame_count: int = 1) -> tuple[LandmarkConfidenceSummary, ...]:
    return tuple(
        LandmarkConfidenceSummary(
            landmark_index=index,
            landmark_name=POSE_LANDMARK_NAMES[index],
            confidence=ConfidenceSummary(raw_count=frame_count, eligible_count=frame_count),
        )
        for index in range(33)
    )


def _recording_manifest(recording_id: str, source_sha256: str) -> RecordingConditioningManifest:
    table = _table_summary(recording_id, source_sha256)
    raw_table_sha256 = EXPECTED_RAW_TABLE_SHA256[EXPECTED_RECORDING_IDS.index(recording_id)]
    return RecordingConditioningManifest(
        recording_id=recording_id,
        source_sha256=source_sha256,
        extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
        frame_count=1,
        row_count=33 * len(EXPECTED_VARIANTS),
        table=table,
        confidence=ConfidenceSummary(raw_count=33, eligible_count=33),
        landmark_confidence=_landmark_confidence_summaries(),
        gaps=(GapDisposition(source_frame_index=0, landmark_index=0, disposition="none"),),
        smoothing=(SmoothingDisposition(window=5, available_count=1, total_count=1),),
        normalization=(
            NormalizationEvidence(
                source_frame_index=0,
                available=True,
                pelvis_x=0.5,
                pelvis_y=0.5,
                scale=1.0,
                contributing_distances=(1.0, 1.0, 1.0),
            ),
        ),
        raw_before_sha256=raw_table_sha256,
        raw_after_sha256=raw_table_sha256,
        raw_row_count=33,
    )


def test_derived_row_requires_canonical_variant_and_clears_unavailable_coordinates() -> None:
    row = _derived_row(variant="masked_image", x=None, y=None, available=False)
    assert row.variant == "masked_image"
    assert EXPECTED_VARIANTS[0] == "masked_image"
    with pytest.raises(FrozenInstanceError):
        row.x = 0.5  # type: ignore[misc]
    with pytest.raises(ValueError, match="unavailable derived row"):
        _derived_row(variant="masked_image", x=0.5, y=None, available=False)


@pytest.mark.parametrize("distances", ((), (1.0,), (1.0, 2.0)))
def test_available_normalization_evidence_requires_three_positive_distances(
    distances: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="three|3|distance"):
        NormalizationEvidence(
            source_frame_index=0,
            available=True,
            pelvis_x=0.5,
            pelvis_y=0.5,
            scale=1.0,
            contributing_distances=distances,
        )


def test_derived_row_retains_model_sha256_digest() -> None:
    payload = asdict(_derived_row())
    payload["model_sha256"] = MODEL_SHA

    row = DerivedPoseRow(**payload)

    assert row.model_sha256 == MODEL_SHA


def test_gap_disposition_exposes_read_only_brief_compatibility_aliases() -> None:
    disposition = GapDisposition(
        source_frame_index=1,
        disposition="interpolated",
        left_boundary_source_frame_index=0,
        right_boundary_source_frame_index=2,
    )

    assert disposition.status == "interpolated"
    assert disposition.left_source_frame_index == 0
    assert disposition.right_source_frame_index == 2
    with pytest.raises((FrozenInstanceError, TypeError)):
        disposition.status = "unavailable"  # type: ignore[misc]


def test_raw_frame_requires_exact_canonical_rows_and_is_immutable() -> None:
    frame = _raw_frame()
    assert tuple(row.landmark_index for row in frame.rows) == tuple(range(33))
    with pytest.raises(FrozenInstanceError):
        frame.rows = ()  # type: ignore[misc]

    shuffled = list(frame.rows)
    shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
    with pytest.raises(ValueError, match="ordered canonical"):
        RawPoseFrame(
            recording_id=frame.recording_id,
            source_sha256=frame.source_sha256,
            model_sha256=frame.model_sha256,
            bag_timestamp_ns=frame.bag_timestamp_ns,
            header_timestamp_ns=frame.header_timestamp_ns,
            source_frame_index=frame.source_frame_index,
            mediapipe_timestamp_ms=frame.mediapipe_timestamp_ms,
            track_id=frame.track_id,
            tracking_status=frame.tracking_status,
            rows=tuple(shuffled),
        )


@pytest.mark.parametrize("recording_id", ("", "../escape", "take/a", " space"))
def test_contracts_reject_unsafe_recording_ids(recording_id: str) -> None:
    with pytest.raises(ValueError, match="safe"):
        _derived_row().__class__(
            recording_id=recording_id,
            source_sha256=SOURCE_SHA,
            model_sha256=MODEL_SHA,
            extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
            bag_timestamp_ns=1,
            header_timestamp_ns=None,
            source_frame_index=0,
            landmark_index=0,
            landmark_name=POSE_LANDMARK_NAMES[0],
            track_id=None,
            raw_tracking_status="selected",
            visibility=None,
            presence=None,
            reliability=None,
            x=None,
            y=None,
            available=False,
            coordinate_system="image",
            variant="masked_image",
            diagnostic_codes=(),
        )


@pytest.mark.parametrize("digest", ("A" * 64, "a" * 63, "g" * 64))
def test_derived_row_requires_lowercase_sha256(digest: str) -> None:
    with pytest.raises(ValueError, match="SHA-256"):
        _derived_row().__class__(
            recording_id="take_a",
            source_sha256=digest,
            model_sha256=MODEL_SHA,
            extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
            bag_timestamp_ns=1,
            header_timestamp_ns=None,
            source_frame_index=0,
            landmark_index=0,
            landmark_name=POSE_LANDMARK_NAMES[0],
            track_id=None,
            raw_tracking_status="selected",
            visibility=None,
            presence=None,
            reliability=None,
            x=None,
            y=None,
            available=False,
            coordinate_system="image",
            variant="masked_image",
            diagnostic_codes=(),
        )


def test_derived_row_requires_canonical_name_finite_coordinates_and_sorted_diagnostics() -> None:
    with pytest.raises(ValueError, match="canonical"):
        replace(_derived_row(), landmark_name="right_eye")

    with pytest.raises(ValueError, match="finite"):
        _derived_row(x=float("nan"))

    with pytest.raises(ValueError, match="sorted"):
        _derived_row(diagnostic_codes=("z", "a"))
    with pytest.raises(ValueError, match="sorted"):
        _derived_row(diagnostic_codes=("a", "a"))


def test_derived_row_requires_variant_coordinate_system_pairing() -> None:
    with pytest.raises(ValueError, match="coordinate system"):
        _derived_row(variant="normalized_image_w5", coordinate_system="image")
    with pytest.raises(ValueError, match="variant"):
        _derived_row(variant="raw")
    with pytest.raises(ValueError, match="coordinate system"):
        _derived_row(variant="masked_image", coordinate_system="world")


def test_aggregate_contracts_are_immutable_and_use_exact_variant_order() -> None:
    assert EXPECTED_VARIANTS == (
        "masked_image",
        "interpolated_image",
        "smoothed_image_w5",
        "smoothed_image_w9",
        "smoothed_image_w15",
        "normalized_image_unsmoothed",
        "normalized_image_w5",
        "normalized_image_w9",
        "normalized_image_w15",
    )
    with pytest.raises(ValueError, match="positive"):
        ConditioningTableSummary(
            path=Path("take_a/conditioned_pose.parquet"),
            byte_size=0,
            sha256="b" * 64,
            schema_sha256="c" * 64,
            recording_id="take_a",
            source_sha256=SOURCE_SHA,
            extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
            frame_count=1,
            row_count=297,
            row_group_count=1,
            variant_ids=EXPECTED_VARIANTS,
        )

    manifest = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)
    with pytest.raises(FrozenInstanceError):
        manifest.frame_count = 2  # type: ignore[misc]


def test_landmark_confidence_summary_requires_canonical_identity_and_is_frozen() -> None:
    summary = LandmarkConfidenceSummary(
        landmark_index=0,
        landmark_name=POSE_LANDMARK_NAMES[0],
        confidence=ConfidenceSummary(raw_count=1, eligible_count=1),
    )
    with pytest.raises(FrozenInstanceError):
        summary.landmark_index = 1  # type: ignore[misc]
    with pytest.raises(ValueError, match="canonical"):
        LandmarkConfidenceSummary(
            landmark_index=0,
            landmark_name=POSE_LANDMARK_NAMES[1],
            confidence=ConfidenceSummary(raw_count=1, eligible_count=1),
        )


def test_motion_package_lazily_exports_landmark_confidence_contracts() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        part
        for part in (str(source_root), environment.get("PYTHONPATH", ""))
        if part
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import taichi_motion.motion as motion; "
                "assert 'LandmarkConfidenceSummary' in motion.__all__; "
                "assert motion.LandmarkConfidenceSummary.__name__ == "
                "'LandmarkConfidenceSummary'; "
                "assert 'pyarrow' not in sys.modules; "
                "assert 'mediapipe' not in sys.modules"
            ),
        ],
        check=True,
        env=environment,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "landmark_confidence",
    (
        _landmark_confidence_summaries()[:-1],
        tuple(reversed(_landmark_confidence_summaries())),
        tuple(
            replace(
                item,
                confidence=ConfidenceSummary(raw_count=2, eligible_count=2),
            )
            if item.landmark_index == 0
            else item
            for item in _landmark_confidence_summaries()
        ),
    ),
    ids=("missing", "reordered", "wrong_frame_count"),
)
def test_recording_manifest_requires_complete_landmark_confidence(
    landmark_confidence: tuple[LandmarkConfidenceSummary, ...],
) -> None:
    manifest = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)

    with pytest.raises(ValueError, match="landmark confidence"):
        replace(manifest, landmark_confidence=landmark_confidence)


def test_raw_table_authority_mapping_is_immutable_and_exact() -> None:
    assert tuple(EXPECTED_RAW_TABLE_SHA256_BY_RECORDING) == EXPECTED_RECORDING_IDS
    assert tuple(EXPECTED_RAW_TABLE_SHA256_BY_RECORDING.values()) == EXPECTED_RAW_TABLE_SHA256
    with pytest.raises(TypeError):
        EXPECTED_RAW_TABLE_SHA256_BY_RECORDING[EXPECTED_RECORDING_IDS[0]] = "d" * 64  # type: ignore[index]


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("raw_before_sha256", None),
        ("raw_after_sha256", None),
        ("raw_before_sha256", "d" * 64),
        ("raw_after_sha256", "d" * 64),
    ),
)
def test_recording_manifest_requires_exact_raw_table_hashes(field: str, value: str | None) -> None:
    manifest = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)
    with pytest.raises(ValueError, match="raw table"):
        replace(manifest, **{field: value})


def test_recording_manifest_rejects_mismatched_raw_before_after_hashes() -> None:
    manifest = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)
    with pytest.raises(ValueError, match="byte-identical"):
        replace(manifest, raw_after_sha256=EXPECTED_RAW_TABLE_SHA256[1])


def test_recording_manifest_requires_positive_and_reprojecting_confidence_counts() -> None:
    with pytest.raises(ValueError, match="positive"):
        ConfidenceSummary(raw_count=0, eligible_count=0)

    manifest = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)
    with pytest.raises(ValueError, match="confidence"):
        replace(manifest, confidence=ConfidenceSummary(raw_count=32, eligible_count=32))


def test_collection_rejects_non_manifest_entries_with_type_error() -> None:
    first = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)
    with pytest.raises(TypeError, match="RecordingConditioningManifest"):
        PoseConditioningCollection(
            extraction_run_id="20260810T191046.503273Z-pose-extraction",
            extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
            model_sha256=MODEL_SHA,
            recordings=(first, object()),  # type: ignore[arg-type]
        )


def test_collection_cross_checks_manifest_raw_table_authority() -> None:
    first = _recording_manifest(EXPECTED_RECORDING_IDS[0], SOURCE_SHA)
    second = _recording_manifest(EXPECTED_RECORDING_IDS[1], "b" * 64)
    object.__setattr__(first, "raw_before_sha256", "d" * 64)
    with pytest.raises(ValueError, match="raw table"):
        PoseConditioningCollection(
            extraction_run_id="20260810T191046.503273Z-pose-extraction",
            extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
            model_sha256=MODEL_SHA,
            recordings=(first, second),
        )


def test_collection_requires_authorized_pair_and_fixed_false_flags() -> None:
    first = _recording_manifest(EXPECTED_RECORDING_IDS[0], "a" * 64)
    second = _recording_manifest(EXPECTED_RECORDING_IDS[1], "b" * 64)
    collection = PoseConditioningCollection(
        extraction_run_id="20260810T191046.503273Z-pose-extraction",
        extraction_generation_token=EXPECTED_EXTRACTION_GENERATION_TOKEN,
        model_sha256=MODEL_SHA,
        recordings=(first, second),
    )
    assert collection.measurement_only is True
    assert collection.valid_for_comparability_review is False
    assert collection.dtw_authorized is False
    assert collection.tcc_authorized is False
    assert collection.form_or_quality_assessment_authorized is False
    with pytest.raises(ValueError, match="two recording"):
        PoseConditioningCollection(
            extraction_run_id=collection.extraction_run_id,
            extraction_generation_token=collection.extraction_generation_token,
            model_sha256=MODEL_SHA,
            recordings=(first,),
        )

    with pytest.raises(ValueError, match="authorized"):
        PoseConditioningCollection(
            extraction_run_id=collection.extraction_run_id,
            extraction_generation_token=collection.extraction_generation_token,
            model_sha256=MODEL_SHA,
            recordings=(first, second),
            dtw_authorized=True,
        )
