"""Streaming rehydration of verified raw pose tables.

The extraction Parquet table is the immutable source of conditioning.  This
module verifies the table before opening a batch iterator and reconstructs only
one canonical 33-landmark frame at a time.  PyArrow remains an optional,
function-local dependency just as it is in :mod:`taichi_motion.pose.storage`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

from ..pose.storage import PoseTableSummary, RawPoseRow, verify_pose_table
from .schema import (
    EXPECTED_VARIANTS,
    ConditioningTableSummary,
    DerivedPoseRow,
    LANDMARK_COUNT,
    RawPoseFrame,
)


def _row_from_mapping(value: dict[str, Any]) -> RawPoseRow:
    """Rehydrate one Arrow mapping using the source-row contract."""

    payload = dict(value)
    diagnostics = payload.get("diagnostic_codes")
    if not isinstance(diagnostics, (list, tuple)):
        raise ValueError("diagnostic_codes column is malformed")
    payload["diagnostic_codes"] = tuple(diagnostics)
    return RawPoseRow(**payload)


def _load_parquet_file() -> Any:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "pyarrow is not installed; install only the project [pose] optional group"
        ) from exc
    return pq.ParquetFile


def _load_pyarrow() -> tuple[Any, Any]:
    """Load the optional Arrow dependencies only at a storage boundary."""

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "pyarrow is not installed; install only the project [pose] optional group"
        ) from exc
    return pa, pq


def conditioning_arrow_schema() -> Any:
    """Return the fixed two-dimensional derived-pose Arrow schema."""

    pa, _ = _load_pyarrow()
    return pa.schema(
        [
            pa.field("recording_id", pa.string(), nullable=False),
            pa.field("source_sha256", pa.string(), nullable=False),
            pa.field("model_sha256", pa.string(), nullable=False),
            pa.field("extraction_generation_token", pa.string(), nullable=False),
            pa.field("bag_timestamp_ns", pa.int64(), nullable=False),
            pa.field("header_timestamp_ns", pa.int64()),
            pa.field("source_frame_index", pa.int64(), nullable=False),
            pa.field("landmark_index", pa.int16(), nullable=False),
            pa.field("landmark_name", pa.string(), nullable=False),
            pa.field("track_id", pa.int64()),
            pa.field("raw_tracking_status", pa.string(), nullable=False),
            pa.field("visibility", pa.float32()),
            pa.field("presence", pa.float32()),
            pa.field("reliability", pa.float32()),
            pa.field("x", pa.float32()),
            pa.field("y", pa.float32()),
            pa.field("available", pa.bool_(), nullable=False),
            pa.field("coordinate_system", pa.string(), nullable=False),
            pa.field("variant", pa.string(), nullable=False),
            pa.field("diagnostic_codes", pa.list_(pa.string()), nullable=False),
        ]
    )


def _same_frame_fields(rows: tuple[RawPoseRow, ...]) -> None:
    """Require all provenance fields that define one source frame to agree."""

    first = rows[0]
    fields = (
        "recording_id",
        "source_sha256",
        "model_sha256",
        "bag_timestamp_ns",
        "header_timestamp_ns",
        "source_frame_index",
        "mediapipe_timestamp_ms",
        "image_width",
        "image_height",
        "track_id",
        "raw_hypothesis_count",
        "group_count",
        "tracking_status",
    )
    if any(
        getattr(row, field) != getattr(first, field)
        for row in rows
        for field in fields
    ):
        raise ValueError("frame row provenance is nonmatching")


def _rehydrate_frame(
    rows: tuple[RawPoseRow, ...],
    expected: PoseTableSummary,
    previous: RawPoseFrame | None,
) -> RawPoseFrame:
    if len(rows) != LANDMARK_COUNT:
        raise ValueError("raw table contains an incomplete 33-row frame")
    if tuple(row.landmark_index for row in rows) != tuple(range(LANDMARK_COUNT)):
        raise ValueError("raw frame landmarks must be ordered canonical indices")
    _same_frame_fields(rows)
    first = rows[0]
    if first.recording_id != expected.recording_id:
        raise ValueError("raw table recording ID is nonmatching")
    if first.source_sha256 != expected.source_sha256:
        raise ValueError("raw table source hash is nonmatching")
    if first.model_sha256 != expected.model_sha256:
        raise ValueError("raw table model hash is nonmatching")
    if previous is not None:
        if first.source_frame_index <= previous.source_frame_index:
            raise ValueError("source frame indices must increase strictly")
        if first.bag_timestamp_ns < previous.bag_timestamp_ns:
            raise ValueError("bag timestamps must be nondecreasing")
        if first.mediapipe_timestamp_ms <= previous.mediapipe_timestamp_ms:
            raise ValueError("MediaPipe timestamps must increase strictly")
    return RawPoseFrame(
        recording_id=first.recording_id,
        source_sha256=first.source_sha256,
        model_sha256=first.model_sha256,
        bag_timestamp_ns=first.bag_timestamp_ns,
        header_timestamp_ns=first.header_timestamp_ns,
        source_frame_index=first.source_frame_index,
        mediapipe_timestamp_ms=first.mediapipe_timestamp_ms,
        track_id=first.track_id,
        tracking_status=first.tracking_status,
        rows=rows,
    )


def iter_verified_raw_frames(
    path: Path,
    expected: PoseTableSummary,
) -> Iterator[RawPoseFrame]:
    """Verify and lazily yield canonical 33-row frames from a raw table.

    Verification happens before the first batch is consumed.  Arrow batches
    are intentionally independent of frame boundaries; at most the current
    batch plus a partial frame is held in Python memory.  The source table is
    never rewritten or materialized as one list of rows.
    """

    if not isinstance(expected, PoseTableSummary):
        raise TypeError("expected must be a PoseTableSummary")
    source = Path(path)
    if expected.row_count != expected.frame_count * LANDMARK_COUNT:
        raise ValueError("raw table summary row_count must equal frame_count * 33")

    # This is the byte/schema/semantic authority gate.  It also rejects
    # malformed source rows before any conditioning frame can be yielded.
    verified = verify_pose_table(source, expected)
    if verified != expected:
        raise ValueError("verified raw table summary is nonmatching")

    parquet_file_type = _load_parquet_file()
    parquet = parquet_file_type(source)
    pending: list[RawPoseRow] = []
    previous: RawPoseFrame | None = None
    yielded = 0
    for batch in parquet.iter_batches(batch_size=4096):
        pending.extend(_row_from_mapping(value) for value in batch.to_pylist())
        while len(pending) >= LANDMARK_COUNT:
            frame_rows = tuple(pending[:LANDMARK_COUNT])
            del pending[:LANDMARK_COUNT]
            frame = _rehydrate_frame(frame_rows, expected, previous)
            previous = frame
            yielded += 1
            yield frame
    if pending:
        raise ValueError("raw table ended with an incomplete 33-row frame")
    if yielded != expected.frame_count:
        raise ValueError("raw table frame count is nonmatching")


_VARIANT_COUNT = len(EXPECTED_VARIANTS)
_ROWS_PER_FRAME = LANDMARK_COUNT * _VARIANT_COUNT
_DEFAULT_BATCH_FRAMES = 300
_METADATA_KEYS = (
    "recording_id",
    "source_sha256",
    "model_sha256",
    "extraction_generation_token",
    "variant_ids",
)


@dataclass(frozen=True, slots=True)
class _ConditioningState:
    recording_id: str | None = None
    source_sha256: str | None = None
    model_sha256: str | None = None
    extraction_generation_token: str | None = None
    previous_frame_index: int | None = None
    previous_bag_timestamp_ns: int | None = None
    frame_count: int = 0
    row_count: int = 0


def _safe_conditioning_path(path: Path) -> Path:
    """Resolve a table path while rejecting traversal and non-file targets."""

    try:
        candidate = Path(path)
    except (TypeError, ValueError) as exc:
        raise ValueError("conditioning table path is unsafe") from exc
    if "\x00" in str(candidate) or any(part == ".." for part in candidate.parts):
        raise ValueError("conditioning table path is unsafe")
    resolved = candidate.resolve()
    if resolved == resolved.parent or not resolved.name:
        raise ValueError("conditioning table path is unsafe")
    if resolved.exists() and resolved.is_dir():
        raise ValueError("conditioning table path is unsafe")
    return resolved


def _schema_sha256(schema: Any) -> str:
    return hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _conditioning_row_mapping(row: DerivedPoseRow) -> dict[str, object]:
    value = asdict(row)
    value["diagnostic_codes"] = list(row.diagnostic_codes)
    return value


def _conditioning_row_from_mapping(value: dict[str, object]) -> DerivedPoseRow:
    payload = dict(value)
    diagnostics = payload.get("diagnostic_codes")
    if not isinstance(diagnostics, list):
        raise ValueError("diagnostic_codes column is malformed")
    payload["diagnostic_codes"] = tuple(diagnostics)
    try:
        return DerivedPoseRow(**payload)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"conditioning row is semantically invalid: {exc}") from exc


def _same_conditioning_frame_fields(rows: tuple[DerivedPoseRow, ...]) -> None:
    first = rows[0]
    fields = (
        "recording_id",
        "source_sha256",
        "model_sha256",
        "extraction_generation_token",
        "bag_timestamp_ns",
        "header_timestamp_ns",
        "source_frame_index",
        "track_id",
        "raw_tracking_status",
    )
    if any(
        getattr(row, field) != getattr(first, field)
        for row in rows
        for field in fields
    ):
        raise ValueError("conditioning frame provenance is nonmatching")


def _validate_conditioning_rows(
    rows: Sequence[DerivedPoseRow],
    state: _ConditioningState,
) -> _ConditioningState:
    values = tuple(rows)
    if not values or len(values) % _ROWS_PER_FRAME:
        raise ValueError("rows must contain complete nine-variant 33-row frame groups")
    if any(not isinstance(row, DerivedPoseRow) for row in values):
        raise TypeError("conditioning rows must contain DerivedPoseRow values")

    current = state
    expected_order = tuple(
        (variant, landmark_index)
        for variant in EXPECTED_VARIANTS
        for landmark_index in range(LANDMARK_COUNT)
    )
    for start in range(0, len(values), _ROWS_PER_FRAME):
        frame = values[start : start + _ROWS_PER_FRAME]
        actual_order = tuple((row.variant, row.landmark_index) for row in frame)
        if actual_order != expected_order:
            raise ValueError(
                "each conditioning frame must contain exact canonical variant and landmark order"
            )
        _same_conditioning_frame_fields(frame)
        first = frame[0]
        if current.recording_id is not None and first.recording_id != current.recording_id:
            raise ValueError("conditioning table cannot mix recordings")
        if current.source_sha256 is not None and first.source_sha256 != current.source_sha256:
            raise ValueError("conditioning table source hash changed")
        if current.model_sha256 is not None and first.model_sha256 != current.model_sha256:
            raise ValueError("conditioning table model hash changed")
        if (
            current.extraction_generation_token is not None
            and first.extraction_generation_token != current.extraction_generation_token
        ):
            raise ValueError("conditioning extraction generation token changed")
        if (
            current.previous_frame_index is not None
            and first.source_frame_index <= current.previous_frame_index
        ):
            raise ValueError("source frame indices must increase strictly")
        if (
            current.previous_bag_timestamp_ns is not None
            and first.bag_timestamp_ns < current.previous_bag_timestamp_ns
        ):
            raise ValueError("bag timestamps must be nondecreasing")
        current = _ConditioningState(
            recording_id=first.recording_id,
            source_sha256=first.source_sha256,
            model_sha256=first.model_sha256,
            extraction_generation_token=first.extraction_generation_token,
            previous_frame_index=first.source_frame_index,
            previous_bag_timestamp_ns=first.bag_timestamp_ns,
            frame_count=current.frame_count + 1,
            row_count=current.row_count + _ROWS_PER_FRAME,
        )
    return current


def _metadata_for(first: DerivedPoseRow) -> dict[str, str]:
    return {
        "recording_id": first.recording_id,
        "source_sha256": first.source_sha256,
        "model_sha256": first.model_sha256,
        "extraction_generation_token": first.extraction_generation_token,
        "variant_ids": "|".join(EXPECTED_VARIANTS),
    }


def _metadata_text(metadata: dict[bytes, bytes], key: str) -> str:
    value = metadata.get(key.encode("utf-8"))
    if value is None:
        raise ValueError(f"conditioning metadata is missing {key}")
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"conditioning metadata {key} is malformed") from exc


def _validate_conditioning_metadata(
    metadata: dict[bytes, bytes],
    state: _ConditioningState,
) -> None:
    values = {key: _metadata_text(metadata, key) for key in _METADATA_KEYS}
    if values["variant_ids"] != "|".join(EXPECTED_VARIANTS):
        raise ValueError("conditioning metadata variants are noncanonical")
    if (
        state.recording_id is None
        or values["recording_id"] != state.recording_id
        or values["source_sha256"] != state.source_sha256
        or values["model_sha256"] != state.model_sha256
        or values["extraction_generation_token"] != state.extraction_generation_token
    ):
        raise ValueError("conditioning metadata provenance is nonmatching")


def _scan_conditioning_file(path: Path) -> tuple[Any, _ConditioningState]:
    """Read schema, metadata, and all row groups independently after writing."""

    _, pq = _load_pyarrow()
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    expected_schema = conditioning_arrow_schema()
    if not schema.equals(expected_schema, check_metadata=False):
        raise ValueError("conditioning table schema is nonmatching")
    if parquet.metadata is None or parquet.metadata.num_row_groups <= 0:
        raise ValueError("conditioning table must contain at least one row group")
    state = _ConditioningState()
    for index in range(parquet.metadata.num_row_groups):
        row_group = parquet.metadata.row_group(index)
        if row_group.num_rows <= 0 or row_group.num_rows > _DEFAULT_BATCH_FRAMES * _ROWS_PER_FRAME:
            raise ValueError("conditioning row group exceeds 300 source frames")
        if row_group.num_rows % _ROWS_PER_FRAME:
            raise ValueError("conditioning row group must contain complete source frames")
        table = parquet.read_row_group(index)
        rows = tuple(
            _conditioning_row_from_mapping(value) for value in table.to_pylist()
        )
        state = _validate_conditioning_rows(rows, state)
    if state.frame_count <= 0:
        raise ValueError("conditioning table must contain at least one frame")
    _validate_conditioning_metadata(parquet.metadata.metadata or {}, state)
    return parquet, state


class ConditioningParquetSink:
    """Append complete nine-variant source frames to bounded Parquet groups."""

    def __init__(self, path: Path, *, batch_frames: int = _DEFAULT_BATCH_FRAMES) -> None:
        if isinstance(batch_frames, bool) or not isinstance(batch_frames, int) or batch_frames <= 0:
            raise ValueError("batch_frames must be a positive integer")
        if batch_frames > _DEFAULT_BATCH_FRAMES:
            raise ValueError("batch_frames must not exceed 300")
        self.path = _safe_conditioning_path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_frames = batch_frames
        self._state = _ConditioningState()
        self._finished = False
        self._pa, self._pq = _load_pyarrow()
        self._schema = conditioning_arrow_schema()
        self._writer = self._pq.ParquetWriter(
            self.path,
            self._schema,
            compression="zstd",
        )

    def __enter__(self) -> "ConditioningParquetSink":
        return self

    def append_frames(self, rows: Sequence[DerivedPoseRow]) -> None:
        if self._finished or self._writer is None:
            raise RuntimeError("conditioning parquet sink is closed")
        values = tuple(rows)
        if len(values) > self.batch_frames * _ROWS_PER_FRAME:
            raise ValueError(f"append may contain at most {self.batch_frames} frames")
        next_state = _validate_conditioning_rows(values, self._state)
        table = self._pa.Table.from_pylist(
            [_conditioning_row_mapping(row) for row in values],
            schema=self._schema,
        )
        if self._state.frame_count == 0:
            self._writer.add_key_value_metadata(_metadata_for(values[0]))
        # Counts are committed only after the Arrow writer confirms the write.
        self._writer.write_table(table, row_group_size=len(values))
        self._state = next_state

    def finish(self) -> ConditioningTableSummary:
        if self._finished or self._writer is None:
            raise RuntimeError("conditioning parquet sink is already finished")
        if self._state.frame_count == 0:
            raise ValueError("conditioning parquet table must contain at least one frame")
        self._writer.close()
        self._writer = None
        self._finished = True
        parquet, readback_state = _scan_conditioning_file(self.path)
        if readback_state != self._state:
            raise ValueError("conditioning table read-back summary is nonmatching")
        return ConditioningTableSummary(
            path=self.path,
            byte_size=self.path.stat().st_size,
            sha256=_file_sha256(self.path),
            schema_sha256=_schema_sha256(parquet.schema_arrow),
            recording_id=readback_state.recording_id or "",
            source_sha256=readback_state.source_sha256 or "",
            extraction_generation_token=readback_state.extraction_generation_token or "",
            frame_count=readback_state.frame_count,
            row_count=readback_state.row_count,
            row_group_count=parquet.metadata.num_row_groups,
            variant_ids=EXPECTED_VARIANTS,
        )

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def read_conditioning_table(path: Path) -> Any:
    """Read a derived table for focused analysis and tests."""

    source = _safe_conditioning_path(path)
    _, pq = _load_pyarrow()
    return pq.read_table(source)


def verify_conditioning_table(
    path: Path,
    expected: ConditioningTableSummary,
) -> ConditioningTableSummary:
    """Verify schema, metadata, semantic frame groups, counts, and digests."""

    if not isinstance(expected, ConditioningTableSummary):
        raise TypeError("expected must be a ConditioningTableSummary")
    source = _safe_conditioning_path(path)
    if source != expected.path.resolve():
        raise ValueError("conditioning table path is nonmatching")
    if not source.is_file():
        raise ValueError("conditioning table path is missing")
    if source.stat().st_size != expected.byte_size:
        raise ValueError("conditioning table size is nonmatching")
    if _file_sha256(source) != expected.sha256:
        raise ValueError("conditioning table hash is nonmatching")
    parquet, state = _scan_conditioning_file(source)
    schema_sha256 = _schema_sha256(parquet.schema_arrow)
    if schema_sha256 != expected.schema_sha256:
        raise ValueError("conditioning table schema hash is nonmatching")
    actual = ConditioningTableSummary(
        path=source,
        byte_size=source.stat().st_size,
        sha256=_file_sha256(source),
        schema_sha256=schema_sha256,
        recording_id=state.recording_id or "",
        source_sha256=state.source_sha256 or "",
        extraction_generation_token=state.extraction_generation_token or "",
        frame_count=state.frame_count,
        row_count=state.row_count,
        row_group_count=parquet.metadata.num_row_groups,
        variant_ids=EXPECTED_VARIANTS,
    )
    if actual != expected:
        raise ValueError("conditioning table semantic summary is nonmatching")
    return actual


__all__ = [
    "ConditioningParquetSink",
    "conditioning_arrow_schema",
    "iter_verified_raw_frames",
    "read_conditioning_table",
    "verify_conditioning_table",
]
