"""Fixed raw-pose Arrow schema and bounded Parquet storage."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Sequence

from .schema import POSE_LANDMARK_NAMES


_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_TRACKING_STATUSES = frozenset({"selected", "ambiguous", "unavailable"})


def _load_pyarrow() -> tuple[Any, Any]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised in import smoke tests
        raise RuntimeError(
            "pyarrow is not installed; install only the project [pose] optional group"
        ) from exc
    return pa, pq


def pose_arrow_schema():
    """Return the sole raw-pose Arrow schema without importing PyArrow eagerly."""

    pa, _ = _load_pyarrow()
    return pa.schema(
        [
            pa.field("recording_id", pa.string(), nullable=False),
            pa.field("source_sha256", pa.string(), nullable=False),
            pa.field("model_sha256", pa.string(), nullable=False),
            pa.field("bag_timestamp_ns", pa.int64(), nullable=False),
            pa.field("header_timestamp_ns", pa.int64()),
            pa.field("source_frame_index", pa.int64(), nullable=False),
            pa.field("mediapipe_timestamp_ms", pa.int64(), nullable=False),
            pa.field("image_width", pa.int32(), nullable=False),
            pa.field("image_height", pa.int32(), nullable=False),
            pa.field("landmark_index", pa.int16(), nullable=False),
            pa.field("landmark_name", pa.string(), nullable=False),
            pa.field("track_id", pa.int64()),
            pa.field("raw_hypothesis_count", pa.int16(), nullable=False),
            pa.field("group_count", pa.int16(), nullable=False),
            pa.field("tracking_status", pa.string(), nullable=False),
            pa.field("x", pa.float32()),
            pa.field("y", pa.float32()),
            pa.field("z", pa.float32()),
            pa.field("world_x", pa.float32()),
            pa.field("world_y", pa.float32()),
            pa.field("world_z", pa.float32()),
            pa.field("visibility", pa.float32()),
            pa.field("presence", pa.float32()),
            pa.field("valid", pa.bool_(), nullable=False),
            pa.field("variant", pa.string(), nullable=False),
            pa.field("diagnostic_codes", pa.list_(pa.string()), nullable=False),
        ]
    )


def _integer(value: object, field: str, *, nullable: bool = False) -> int | None:
    if nullable and value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


def _finite(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite real number or None")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite real number or None")
    return number


@dataclass(frozen=True, slots=True)
class RawPoseRow:
    recording_id: str
    source_sha256: str
    model_sha256: str
    bag_timestamp_ns: int
    header_timestamp_ns: int | None
    source_frame_index: int
    mediapipe_timestamp_ms: int
    image_width: int
    image_height: int
    landmark_index: int
    landmark_name: str
    track_id: int | None
    raw_hypothesis_count: int
    group_count: int
    tracking_status: str
    x: float | None
    y: float | None
    z: float | None
    world_x: float | None
    world_y: float | None
    world_z: float | None
    visibility: float | None
    presence: float | None
    valid: bool
    variant: str
    diagnostic_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*", self.recording_id
        ) is None:
            raise ValueError("recording_id must be a safe identifier")
        for field in ("source_sha256", "model_sha256"):
            value = getattr(self, field)
            if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
                raise ValueError(f"{field} must be a lowercase SHA-256")
        for field in (
            "bag_timestamp_ns",
            "source_frame_index",
            "mediapipe_timestamp_ms",
            "image_width",
            "image_height",
            "landmark_index",
            "raw_hypothesis_count",
            "group_count",
        ):
            value = _integer(getattr(self, field), field)
            assert value is not None
            if value < 0:
                raise ValueError(f"{field} must be non-negative")
        _integer(self.header_timestamp_ns, "header_timestamp_ns", nullable=True)
        _integer(self.track_id, "track_id", nullable=True)
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")
        if not 0 <= self.landmark_index < len(POSE_LANDMARK_NAMES):
            raise ValueError("landmark_index must be between 0 and 32")
        if self.landmark_name != POSE_LANDMARK_NAMES[self.landmark_index]:
            raise ValueError("landmark name and index are nonmatching")
        if self.tracking_status not in _TRACKING_STATUSES:
            raise ValueError("tracking_status is invalid")
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a boolean")
        if self.variant != "raw":
            raise ValueError("variant must be raw")
        if not isinstance(self.diagnostic_codes, tuple) or any(
            not isinstance(code, str) or not code for code in self.diagnostic_codes
        ):
            raise ValueError("diagnostic_codes must be a tuple of non-empty strings")
        if self.diagnostic_codes != tuple(sorted(set(self.diagnostic_codes))):
            raise ValueError("diagnostic_codes must be sorted and unique")
        measurements = tuple(
            _finite(getattr(self, field), field)
            for field in (
                "x",
                "y",
                "z",
                "world_x",
                "world_y",
                "world_z",
                "visibility",
                "presence",
            )
        )
        if self.valid:
            if self.tracking_status != "selected" or any(
                value is None for value in measurements[:3]
            ):
                raise ValueError("valid rows require selected finite image coordinates")
        elif any(value is not None for value in measurements):
            raise ValueError("invalid rows must clear every measurement")


@dataclass(frozen=True, slots=True)
class PoseTableSummary:
    path: Path
    byte_size: int
    sha256: str
    schema_sha256: str
    recording_id: str
    source_sha256: str
    model_sha256: str
    frame_count: int
    row_count: int
    row_group_count: int


@dataclass(frozen=True, slots=True)
class _SequenceState:
    recording_id: str | None = None
    source_sha256: str | None = None
    model_sha256: str | None = None
    previous_frame_index: int | None = None
    previous_bag_timestamp_ns: int | None = None
    previous_mediapipe_timestamp_ms: int | None = None
    frame_count: int = 0
    row_count: int = 0


def _validate_frames(
    rows: Sequence[RawPoseRow],
    state: _SequenceState,
) -> _SequenceState:
    values = tuple(rows)
    if not values or len(values) % 33:
        raise ValueError("rows must contain complete 33-row frame groups")
    current = state
    for start in range(0, len(values), 33):
        frame = values[start : start + 33]
        if tuple(row.landmark_index for row in frame) != tuple(range(33)):
            raise ValueError("each frame must contain ordered canonical landmarks")
        first = frame[0]
        frame_fields = (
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
            for row in frame
            for field in frame_fields
        ):
            raise ValueError("frame row provenance is nonmatching")
        if current.recording_id is not None and first.recording_id != current.recording_id:
            raise ValueError("pose table cannot mix recordings")
        if current.source_sha256 is not None and first.source_sha256 != current.source_sha256:
            raise ValueError("pose table source hash changed")
        if current.model_sha256 is not None and first.model_sha256 != current.model_sha256:
            raise ValueError("pose table model hash changed")
        if current.previous_frame_index is not None and first.source_frame_index <= current.previous_frame_index:
            raise ValueError("source frame indices must increase strictly")
        if current.previous_bag_timestamp_ns is not None and first.bag_timestamp_ns < current.previous_bag_timestamp_ns:
            raise ValueError("bag timestamps must be nondecreasing")
        if (
            current.previous_mediapipe_timestamp_ms is not None
            and first.mediapipe_timestamp_ms <= current.previous_mediapipe_timestamp_ms
        ):
            raise ValueError("MediaPipe timestamps must increase strictly")
        current = _SequenceState(
            recording_id=first.recording_id,
            source_sha256=first.source_sha256,
            model_sha256=first.model_sha256,
            previous_frame_index=first.source_frame_index,
            previous_bag_timestamp_ns=first.bag_timestamp_ns,
            previous_mediapipe_timestamp_ms=first.mediapipe_timestamp_ms,
            frame_count=current.frame_count + 1,
            row_count=current.row_count + 33,
        )
    return current


def _schema_sha256(schema: object) -> str:
    return hashlib.sha256(schema.serialize().to_pybytes()).hexdigest()  # type: ignore[attr-defined]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_mapping(row: RawPoseRow) -> dict[str, object]:
    value = asdict(row)
    value["diagnostic_codes"] = list(row.diagnostic_codes)
    return value


class PoseParquetSink:
    """Append validated complete frames to bounded Parquet row groups."""

    def __init__(self, path: Path, *, batch_frames: int = 300) -> None:
        if isinstance(batch_frames, bool) or not isinstance(batch_frames, int) or batch_frames <= 0:
            raise ValueError("batch_frames must be a positive integer")
        self.path = Path(path).resolve()
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_frames = batch_frames
        self._state = _SequenceState()
        self._finished = False
        self._pa, self._pq = _load_pyarrow()
        self._schema = pose_arrow_schema()
        self._writer = self._pq.ParquetWriter(
            self.path,
            self._schema,
            compression="zstd",
        )

    def __enter__(self) -> "PoseParquetSink":
        return self

    def append_frames(self, rows: Sequence[RawPoseRow]) -> None:
        if self._finished or self._writer is None:
            raise RuntimeError("pose parquet sink is closed")
        values = tuple(rows)
        if len(values) > self.batch_frames * 33:
            raise ValueError(f"append may contain at most {self.batch_frames} frames")
        next_state = _validate_frames(values, self._state)
        table = self._pa.Table.from_pylist(
            [_row_mapping(row) for row in values],
            schema=self._schema,
        )
        self._writer.write_table(table, row_group_size=len(values))
        self._state = next_state

    def finish(self) -> PoseTableSummary:
        if self._finished or self._writer is None:
            raise RuntimeError("pose parquet sink is already finished")
        if self._state.frame_count == 0:
            raise ValueError("pose parquet table must contain at least one frame")
        self._writer.close()
        self._writer = None
        self._finished = True
        parquet = self._pq.ParquetFile(self.path)
        assert self._state.recording_id is not None
        assert self._state.source_sha256 is not None
        assert self._state.model_sha256 is not None
        return PoseTableSummary(
            path=self.path,
            byte_size=self.path.stat().st_size,
            sha256=_file_sha256(self.path),
            schema_sha256=_schema_sha256(parquet.schema_arrow),
            recording_id=self._state.recording_id,
            source_sha256=self._state.source_sha256,
            model_sha256=self._state.model_sha256,
            frame_count=self._state.frame_count,
            row_count=self._state.row_count,
            row_group_count=parquet.metadata.num_row_groups,
        )

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def read_pose_table(path: Path):
    """Read a pose table for focused analysis/tests."""

    _, pq = _load_pyarrow()
    return pq.read_table(Path(path))


def _row_from_mapping(value: dict[str, object]) -> RawPoseRow:
    value = dict(value)
    diagnostic_codes = value.get("diagnostic_codes")
    if not isinstance(diagnostic_codes, list):
        raise ValueError("diagnostic_codes column is malformed")
    value["diagnostic_codes"] = tuple(diagnostic_codes)
    return RawPoseRow(**value)  # type: ignore[arg-type]


def verify_pose_table(path: Path, expected: PoseTableSummary) -> PoseTableSummary:
    """Stream-verify schema, semantics, counts, and digest of a Parquet table."""

    source = Path(path).resolve()
    if source != expected.path.resolve():
        raise ValueError("pose table path is nonmatching")
    if source.stat().st_size != expected.byte_size:
        raise ValueError("pose table size is nonmatching")
    if _file_sha256(source) != expected.sha256:
        raise ValueError("pose table hash is nonmatching")
    _, pq = _load_pyarrow()
    parquet = pq.ParquetFile(source)
    schema = pose_arrow_schema()
    # Parquet normalizes the list child name from ``item`` to ``element``;
    # logical types and field nullability remain identical.
    if not parquet.schema_arrow.equals(schema, check_metadata=False):
        raise ValueError("pose table schema is nonmatching")
    if _schema_sha256(parquet.schema_arrow) != expected.schema_sha256:
        raise ValueError("pose table schema hash is nonmatching")
    state = _SequenceState()
    for index in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(index)
        rows = tuple(_row_from_mapping(value) for value in table.to_pylist())
        state = _validate_frames(rows, state)
    actual = PoseTableSummary(
        path=source,
        byte_size=source.stat().st_size,
        sha256=_file_sha256(source),
        schema_sha256=_schema_sha256(parquet.schema_arrow),
        recording_id=state.recording_id or "",
        source_sha256=state.source_sha256 or "",
        model_sha256=state.model_sha256 or "",
        frame_count=state.frame_count,
        row_count=state.row_count,
        row_group_count=parquet.metadata.num_row_groups,
    )
    if actual != expected:
        raise ValueError("pose table semantic summary is nonmatching")
    return actual


__all__ = [
    "PoseParquetSink",
    "PoseTableSummary",
    "RawPoseRow",
    "pose_arrow_schema",
    "read_pose_table",
    "verify_pose_table",
]
