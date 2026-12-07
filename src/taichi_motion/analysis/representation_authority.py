"""Lightweight acceptance of the immutable conditioned-table authority.

The conditioning generation is already a separately verified input.  This
module therefore checks only its hash-bound report, table footers/schema, and
declared provenance.  It intentionally does not import the conditioning
verifier and never consumes Arrow batches or row values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .representation_schema import (
    ConditioningAuthority,
    ConditioningRecordingAuthority,
    DEFAULT_CONFIG,
    ExperimentConfig,
    EXPECTED_VARIANTS,
)


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_HASH_BLOCK_SIZE = 8 * 1024 * 1024
_ROWS_PER_FRAME = 33 * len(EXPECTED_VARIANTS)
_EXPECTED_RUN_ROOT_RELATIVE = "experiments/03_pose_conditioning/runs"
_RUN_ID_PATTERN = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-pose-conditioning\Z")

# Task 2 accepts the compact authority projection emitted by the synthetic
# fixture and the next-stage ingest.  Exact key sets keep an accidental field
# addition from becoming silently hash-bound evidence.
_AUTHORITY_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "extraction_run_id",
        "extraction_generation_token",
        "model_sha256",
        "decision_token",
        "burst_generation_token",
        "catalog_generation_token",
        "evidence_policy_id",
        "output_root_relative",
        "recording_ids",
        "recordings",
        "frame_count",
        "row_count",
        "raw_row_count",
        "measurement_only",
        "valid_for_comparability_review",
        "dtw_authorized",
        "tcc_authorized",
        "form_or_quality_assessment_authorized",
        "generation_token",
    }
)
_RECORDING_KEYS = frozenset(
    {
        "recording_id",
        "source_sha256",
        "model_sha256",
        "extraction_generation_token",
        "frame_count",
        "row_count",
        "raw_row_count",
        "raw_before_sha256",
        "raw_after_sha256",
        "table",
        "variant_ids",
    }
)
_FULL_RECORDING_KEYS = frozenset(
    {
        "recording_id",
        "source_sha256",
        "extraction_generation_token",
        "frame_count",
        "row_count",
        "raw_row_count",
        "raw_before_sha256",
        "raw_after_sha256",
        "raw_table",
        "table",
        "confidence",
        "landmark_confidence",
        "gaps",
        "smoothing",
        "normalization",
        "variant_ids",
        "qc",
    }
)
_RAW_TABLE_KEYS = frozenset(
    {
        "relative_path",
        "byte_size",
        "sha256",
        "schema_sha256",
        "recording_id",
        "source_sha256",
        "model_sha256",
        "frame_count",
        "row_count",
        "row_group_count",
    }
)
_TABLE_KEYS = frozenset(
    {
        "relative_path",
        "byte_size",
        "sha256",
        "schema_sha256",
        "recording_id",
        "source_sha256",
        "extraction_generation_token",
        "frame_count",
        "row_count",
        "row_group_count",
        "variant_ids",
    }
)


def _canonical_json_bytes(payload: Mapping[str, object]) -> bytes:
    """Encode one canonical JSON body without a terminal EOL."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_payload_token(payload: Mapping[str, object]) -> str:
    semantic = dict(payload)
    semantic.pop("generation_token", None)
    return hashlib.sha256(_canonical_json_bytes(semantic)).hexdigest()


def _read_canonical_json(path: Path) -> dict[str, object]:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError("canonical JSON is unreadable") from exc
    try:
        text = raw.decode("utf-8")
        payload = json.loads(
            text,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {value}")
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
        raise ValueError("canonical JSON is malformed") from exc
    if not isinstance(payload, dict):
        raise ValueError("canonical JSON must contain an object")
    body = _canonical_json_bytes(payload)
    if raw != body + b"\n" and raw != body + b"\r\n":
        raise ValueError("canonical JSON bytes or terminal EOL are noncanonical")
    return payload


def _require_sha(value: object, context: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{context} must be a lowercase SHA-256")
    return value


def _require_string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _require_run_id(value: object) -> str:
    if not isinstance(value, str) or _RUN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("conditioning run ID is noncanonical")
    return value


def _require_int(value: object, context: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{context} must be positive")
    if value < 0:
        raise ValueError(f"{context} must be non-negative")
    return value


def _require_exact_generation(payload: Mapping[str, object], expected: str) -> None:
    """Require independently pinned conditioning and extraction identities."""

    expected = _require_sha(expected, "conditioning generation token")
    generation_value = _require_sha(payload.get("generation_token"), "generation token")
    semantic = _canonical_payload_token(payload)
    if generation_value != semantic or generation_value != expected:
        raise ValueError("generation token is nonmatching")
    # The extraction identity is whatever this report declares, not one
    # published run.  Every recording row and table must then agree with it,
    # and the conditioning token above is the true hash of this content, so an
    # independently produced chain stays internally exact without being forced
    # to be *our* chain.
    _require_sha(
        payload.get("extraction_generation_token"),
        "extraction generation token",
    )


def _resolve_contained(base: Path, relative: object, context: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"{context} path is malformed")
    candidate = Path(relative)
    if candidate.is_absolute() or any(part == ".." for part in candidate.parts):
        raise ValueError(f"{context} path escapes its root")
    if "\x00" in relative:
        raise ValueError(f"{context} path is malformed")
    root = Path(base).resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{context} path escapes its root") from exc
    return resolved


def _resolve_declared_run_root(payload: Mapping[str, object], project_root: Path) -> Path:
    relative = payload.get("output_root_relative", payload.get("run_root_relative"))
    if relative != _EXPECTED_RUN_ROOT_RELATIVE:
        raise ValueError("conditioning run root is noncanonical")
    root = _resolve_contained(Path(project_root), relative, "conditioning run root")
    run_id = _require_run_id(payload.get("run_id"))
    child = root / run_id
    if not child.is_dir():
        raise ValueError("conditioning run root is missing")
    root = child.resolve()
    if not root.is_dir():
        raise ValueError("conditioning run root is missing")
    return root


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(_HASH_BLOCK_SIZE)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _schema_sha256(schema: Any) -> str:
    return hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()


def _load_parquet_file(path: Path) -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("pyarrow is required for conditioning authority acceptance") from exc
    return pq.ParquetFile(path)


def _expected_conditioning_schema() -> Any:
    # The storage module exposes only the immutable Arrow schema at this
    # boundary; no verifier or semantic reader is imported or called.
    from ..motion.storage import conditioning_arrow_schema

    return conditioning_arrow_schema()


def _metadata_text(metadata: Mapping[bytes, bytes], key: str) -> str:
    value = metadata.get(key.encode("utf-8"))
    if value is None:
        raise ValueError(f"conditioning table metadata is missing {key}")
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"conditioning table metadata {key} is malformed") from exc


def _exact_mapping(value: object, keys: frozenset[str], context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or frozenset(value) != keys:
        raise ValueError(f"{context} keys are nonmatching")
    return value


def _exact_recording_mapping(value: object) -> tuple[Mapping[str, object], bool]:
    if not isinstance(value, Mapping):
        raise ValueError("conditioning recording keys are nonmatching")
    actual = frozenset(value)
    if actual == _RECORDING_KEYS:
        return value, False
    if actual == _FULL_RECORDING_KEYS:
        return value, True
    raise ValueError("conditioning recording keys are nonmatching")


def _accept_recording(
    row: object,
    run_root: Path,
    project_root: Path,
    payload: Mapping[str, object],
    config: ExperimentConfig,
) -> ConditioningRecordingAuthority:
    if not isinstance(row, Mapping):
        raise ValueError("conditioning recording authority is malformed")
    row, has_full_projection = _exact_recording_mapping(row)
    recording_id = _require_string(row.get("recording_id"), "recording ID")
    source_sha256 = _require_sha(row.get("source_sha256"), "source SHA-256")
    model_sha256 = _require_sha(payload.get("model_sha256"), "model SHA-256")
    row_model = row.get("model_sha256")
    if row_model is not None and _require_sha(row_model, "recording model SHA-256") != model_sha256:
        raise ValueError("recording model provenance is nonmatching")
    declared_extraction_token = _require_sha(
        payload.get("extraction_generation_token"),
        "extraction generation token",
    )
    extraction_token = _require_sha(
        row.get("extraction_generation_token", declared_extraction_token),
        "recording extraction generation token",
    )
    if extraction_token != declared_extraction_token:
        raise ValueError("recording extraction generation token is nonmatching")
    frame_count = _require_int(row.get("frame_count"), "recording frame count", positive=True)
    row_count = _require_int(row.get("row_count"), "recording row count", positive=True)
    expected_row_count = frame_count * _ROWS_PER_FRAME
    if row_count != expected_row_count:
        raise ValueError("recording row count is nonmatching")
    variants = row.get("variant_ids")
    if not isinstance(variants, list) or tuple(variants) != config.variant_ids:
        raise ValueError("recording variant list is noncanonical")

    raw_row_count = _require_int(row.get("raw_row_count"), "raw row count", positive=True)
    if raw_row_count != frame_count * 33:
        raise ValueError("raw row count is nonmatching")
    raw_before = _require_sha(row.get("raw_before_sha256"), "raw table hash")
    raw_after = _require_sha(row.get("raw_after_sha256"), "raw table hash")
    if raw_before != raw_after:
        raise ValueError("raw table hash is not byte-identical")

    if has_full_projection:
        raw_table = _exact_mapping(row.get("raw_table"), _RAW_TABLE_KEYS, "conditioning raw table")
        if (
            raw_table.get("relative_path") != f"{recording_id}/raw_pose.parquet"
            or raw_table.get("recording_id") != recording_id
            or raw_table.get("source_sha256") != source_sha256
            or raw_table.get("model_sha256") != model_sha256
            or raw_table.get("frame_count") != frame_count
            or raw_table.get("row_count") != raw_row_count
            or raw_table.get("sha256") != raw_before
        ):
            raise ValueError("conditioning raw table provenance is nonmatching")
        _require_int(raw_table.get("byte_size"), "raw table byte size", positive=True)
        _require_sha(raw_table.get("sha256"), "raw table hash")
        _require_sha(raw_table.get("schema_sha256"), "raw schema SHA-256")
        _require_int(raw_table.get("row_group_count"), "raw table row-group count", positive=True)

    table = _exact_mapping(row.get("table"), _TABLE_KEYS, "conditioning table")
    relative = table.get("relative_path")
    expected_relative = f"{recording_id}/conditioned_pose.parquet"
    if relative != expected_relative:
        raise ValueError("conditioning table path is noncanonical")
    table_path = _resolve_contained(run_root, relative, "conditioning table")
    try:
        table_path.relative_to(Path(project_root).resolve())
    except ValueError as exc:
        raise ValueError("conditioning table path escapes project root") from exc
    if not table_path.is_file():
        raise ValueError("conditioning table path is missing")
    table_sha256 = _require_sha(table.get("sha256"), "table SHA-256")
    if _file_sha256(table_path) != table_sha256:
        raise ValueError("table SHA-256 is nonmatching")
    table_byte_size = _require_int(table.get("byte_size"), "conditioning table byte size", positive=True)
    if table_path.stat().st_size != table_byte_size:
        raise ValueError("conditioning table byte size is nonmatching")
    schema_declared = _require_sha(table.get("schema_sha256"), "schema SHA-256")
    table_recording_id = _require_string(table.get("recording_id"), "table recording ID")
    table_source_sha256 = _require_sha(table.get("source_sha256"), "table source SHA-256")
    table_token = _require_sha(
        table.get("extraction_generation_token"),
        "table extraction generation token",
    )
    table_frame_count = _require_int(table.get("frame_count"), "table frame count", positive=True)
    table_row_count = _require_int(table.get("row_count"), "table row count", positive=True)
    table_row_group_count = _require_int(
        table.get("row_group_count"),
        "table row-group count",
        positive=True,
    )
    table_variants = table.get("variant_ids")
    if not isinstance(table_variants, list) or tuple(table_variants) != config.variant_ids:
        raise ValueError("table variant list is noncanonical")
    if (
        table_recording_id != recording_id
        or table_source_sha256 != source_sha256
        or table_token != declared_extraction_token
        or table_frame_count != frame_count
        or table_row_count != row_count
        or table_row_group_count <= 0
    ):
        raise ValueError("conditioning table provenance or counts are nonmatching")
    try:
        parquet = _load_parquet_file(table_path)
    except Exception as exc:
        raise ValueError("conditioning table metadata/schema is unreadable") from exc
    schema = parquet.schema_arrow
    expected_schema = _expected_conditioning_schema()
    if not schema.equals(expected_schema, check_metadata=False):
        raise ValueError("conditioning table schema is nonmatching")
    actual_schema_sha256 = _schema_sha256(schema)
    if actual_schema_sha256 != schema_declared:
        raise ValueError("schema SHA-256 is nonmatching")
    metadata = parquet.metadata.metadata if parquet.metadata is not None else None
    if parquet.metadata is None or metadata is None:
        raise ValueError("conditioning table metadata is missing")
    if parquet.metadata.num_rows != row_count:
        raise ValueError("conditioning table row count is nonmatching")
    if parquet.metadata.num_row_groups != table_row_group_count:
        raise ValueError("conditioning table row-group count is nonmatching")
    for index in range(parquet.metadata.num_row_groups):
        row_group = parquet.metadata.row_group(index)
        if row_group.num_rows <= 0 or row_group.num_rows > 300 * _ROWS_PER_FRAME:
            raise ValueError("conditioning table row-group count is nonmatching")
        if row_group.num_rows % _ROWS_PER_FRAME:
            raise ValueError("conditioning table row-group structure is nonmatching")
    metadata_values = {
        "recording_id": _metadata_text(metadata, "recording_id"),
        "source_sha256": _metadata_text(metadata, "source_sha256"),
        "model_sha256": _metadata_text(metadata, "model_sha256"),
        "extraction_generation_token": _metadata_text(metadata, "extraction_generation_token"),
        "variant_ids": _metadata_text(metadata, "variant_ids"),
    }
    if (
        metadata_values["recording_id"] != recording_id
        or metadata_values["source_sha256"] != source_sha256
        or metadata_values["model_sha256"] != model_sha256
        or metadata_values["extraction_generation_token"] != extraction_token
        or metadata_values["variant_ids"] != "|".join(config.variant_ids)
    ):
        raise ValueError("conditioning table metadata provenance is nonmatching")
    return ConditioningRecordingAuthority(
        recording_id=recording_id,
        table_path=table_path,
        table_sha256=table_sha256,
        table_byte_size=table_byte_size,
        schema_sha256=schema_declared,
        frame_count=frame_count,
        row_count=row_count,
        row_group_count=table_row_group_count,
        source_sha256=source_sha256,
        model_sha256=model_sha256,
        extraction_generation_token=extraction_token,
    )


def canonical_conditioning_markdown(payload: Mapping[str, object]) -> bytes:
    """Render the deterministic compact conditioning Markdown projection."""

    recordings = payload.get("recordings")
    if not isinstance(recordings, Sequence) or isinstance(recordings, (str, bytes)):
        raise ValueError("conditioning Markdown recordings are malformed")
    lines = [
        "# Pose Conditioning Evidence",
        "",
        f"- Run ID: `{payload.get('run_id', '')}`",
        f"- Generation token: `{payload.get('generation_token', '')}`",
        f"- Extraction run ID: `{payload.get('extraction_run_id', '')}`",
        f"- Extraction generation token: `{payload.get('extraction_generation_token', '')}`",
        f"- Model SHA-256: `{payload.get('model_sha256', '')}`",
        f"- Decision token: `{payload.get('decision_token', '')}`",
        f"- Burst generation token: `{payload.get('burst_generation_token', '')}`",
        f"- Catalog generation token: `{payload.get('catalog_generation_token', '')}`",
        f"- Evidence policy ID: `{payload.get('evidence_policy_id', '')}`",
        "- Scope: measurement-only candidates; no comparability, DTW, TCC, form, or quality authorization.",
        "",
        "| Recording | Frames | Rows | Raw rows | Table SHA-256 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in recordings:
        if not isinstance(row, Mapping):
            raise ValueError("conditioning Markdown recording is malformed")
        table = row.get("table")
        if not isinstance(table, Mapping):
            raise ValueError("conditioning Markdown table is malformed")
        lines.append(
            f"| {row.get('recording_id', '')} | {row.get('frame_count', '')} | "
            f"{row.get('row_count', '')} | {row.get('raw_row_count', '')} | "
            f"{table.get('sha256', '')} |"
        )
    lines.extend(
        [
            "",
            f"- Measurement only: `{str(payload.get('measurement_only', '')).lower()}`",
            f"- Valid for comparability review: `{str(payload.get('valid_for_comparability_review', '')).lower()}`",
            f"- DTW authorized: `{str(payload.get('dtw_authorized', '')).lower()}`",
            f"- TCC authorized: `{str(payload.get('tcc_authorized', '')).lower()}`",
            f"- Form or quality assessment authorized: `{str(payload.get('form_or_quality_assessment_authorized', '')).lower()}`",
        ]
    )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _verify_markdown_projection(path: Path, payload: Mapping[str, object]) -> None:
    try:
        actual = path.read_bytes()
    except OSError as exc:
        raise ValueError("conditioning Markdown projection is missing") from exc
    if actual != canonical_conditioning_markdown(payload):
        raise ValueError("conditioning Markdown projection is nonmatching")


def accept_conditioning_authority(
    report_path: Path,
    project_root: Path,
    config: ExperimentConfig = DEFAULT_CONFIG,
) -> ConditioningAuthority:
    """Accept one canonical hash-bound conditioning generation."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    report = Path(report_path).resolve()
    project = Path(project_root).resolve()
    if not report.is_file():
        raise ValueError("conditioning report is missing")
    if report.name != "pose_conditioning.json":
        raise ValueError("conditioning report basename is invalid")
    payload = _read_canonical_json(report)
    payload = _exact_mapping(payload, _AUTHORITY_KEYS, "conditioning authority")
    _require_exact_generation(payload, config.conditioning_generation_token)
    run_id = _require_run_id(payload.get("run_id"))
    schema_version = payload.get("schema_version")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version != 1:
        raise ValueError("conditioning report schema version is nonmatching")
    _require_sha(payload.get("model_sha256"), "model SHA-256")
    for field, expected in (
        ("measurement_only", True),
        ("valid_for_comparability_review", False),
        ("dtw_authorized", False),
        ("tcc_authorized", False),
        ("form_or_quality_assessment_authorized", False),
    ):
        if payload.get(field) is not expected:
            raise ValueError(f"conditioning authority flag {field} is nonmatching")
    expected_report_parent = project / "reports" / "pose_conditioning" / "generations" / run_id
    if report.parent != expected_report_parent.resolve():
        raise ValueError("conditioning report root is noncanonical")
    _verify_markdown_projection(report.with_suffix(".md"), payload)
    run_root = _resolve_declared_run_root(payload, project)
    recordings_value = payload.get("recordings")
    recording_ids_value = payload.get("recording_ids")
    if not isinstance(recordings_value, list) or not isinstance(recording_ids_value, list):
        raise ValueError("conditioning recordings are malformed")
    if len(recordings_value) != len(recording_ids_value) or len(recordings_value) != 2:
        raise ValueError("conditioning recordings are incomplete")
    recording_ids = tuple(_require_string(value, "recording ID") for value in recording_ids_value)
    if len(set(recording_ids)) != len(recording_ids):
        raise ValueError("conditioning recording IDs are duplicated")
    if recording_ids != tuple(sorted(recording_ids)):
        raise ValueError("conditioning recording order is noncanonical")
    recordings = tuple(
        _accept_recording(row, run_root, project, payload, config)
        for row in recordings_value
    )
    if tuple(recording.recording_id for recording in recordings) != recording_ids:
        raise ValueError("conditioning recording order is nonmatching")
    for field in ("frame_count", "row_count", "raw_row_count"):
        declared = _require_int(payload.get(field), f"conditioning aggregate {field}")
        actual = sum(int(row.get(field, 0)) for row in recordings_value if isinstance(row, Mapping))
        if declared != actual:
            raise ValueError(f"conditioning aggregate {field} is nonmatching")
    return ConditioningAuthority(
        report_path=report,
        run_root=run_root,
        generation_token=config.conditioning_generation_token,
        recording_ids=recording_ids,
        recordings=recordings,
    )


__all__ = ["accept_conditioning_authority", "canonical_conditioning_markdown"]
