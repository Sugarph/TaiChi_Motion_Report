"""Bounded, evidence-preserving previews for generic ROS1 sensor topics.

The ROS extractor is deliberately narrower than a general ROS decoder.  The
caller supplies the topics selected during structural inspection and only
those connections are deserialized.  Image layouts are decoded from their
declared ``sensor_msgs/Image`` encoding, including row padding and byte order;
unknown layouts are diagnostics rather than opportunities to guess.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
import base64
import csv
import hashlib
import json
import math
import shutil
from operator import index as _index
from pathlib import Path
from typing import Any, Callable

from .fingerprint import fingerprint_file, verify_unchanged
from .media import (
    plot_timestamp_intervals,
    save_depth_visualization,
    save_raw_depth,
    verify_media,
    write_preview_video,
)
from .models import Diagnostic
from .preview import PreviewArtifact, PreviewManifest, artifact_sha256, validate_artifact

try:  # Optional until the ROS evidence gate selects this branch.
    from rosbags.highlevel import AnyReader
except ImportError:  # pragma: no cover - exercised without the optional extra
    AnyReader = None  # type: ignore[assignment,misc]


_NANOSECONDS_PER_SECOND = 1_000_000_000
_DEFAULT_MAX_GAP_NS = _NANOSECONDS_PER_SECOND
# These budgets intentionally cover a 640x480, 5-second stream at 60 FPS
# (twice the common 30 FPS rate, with an endpoint margin) while remaining
# finite. They are module constants so tests and deployments can inspect or
# tighten them explicitly.
_MAX_REQUIRED_FRAMES = 360
_MAX_REQUIRED_DECODED_BYTES = 640 * 480 * 4 * _MAX_REQUIRED_FRAMES
_MAX_OPTIONAL_RECORDS = 8_192
_MAX_OPTIONAL_BYTES = 64 * 1024 * 1024
_MAX_CALIBRATION_RECORDS = 512
_MAX_CALIBRATION_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class SelectedTopics:
    """Topics selected by structural ROS inspection for bounded extraction."""

    color: str | None
    depth: str | None
    infrared: tuple[str, ...] = ()
    imu: tuple[str, ...] = ()
    calibration: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.color is not None and (not isinstance(self.color, str) or not self.color):
            raise ValueError("color must be a non-empty topic string or None")
        if self.depth is not None and (not isinstance(self.depth, str) or not self.depth):
            raise ValueError("depth must be a non-empty topic string or None")
        for field_name in ("infrared", "imu", "calibration"):
            values = getattr(self, field_name)
            if isinstance(values, str) or not isinstance(values, Iterable):
                raise TypeError(f"{field_name} must be a tuple of topic strings")
            normalized = tuple(values)
            if any(not isinstance(value, str) or not value for value in normalized):
                raise ValueError(f"{field_name} must contain non-empty topic strings")
            object.__setattr__(self, field_name, normalized)
        all_topics = [topic for topic in (self.color, self.depth) if topic is not None]
        all_topics.extend(self.infrared)
        all_topics.extend(self.imu)
        all_topics.extend(self.calibration)
        if len(all_topics) != len(set(all_topics)):
            raise ValueError("selected topics must be unique across stream roles")


@dataclass(frozen=True, slots=True)
class _DecodedImage:
    values: Any
    encoding: str
    width: int
    height: int
    step: int
    declared_format: str | None = None


@dataclass(slots=True)
class _Sample:
    topic: str
    msgtype: str
    bag_timestamp_ns: int
    header_timestamp_ns: int | None
    values: Any
    encoding: str
    metadata: dict[str, object] = field(default_factory=dict)
    rawdata: bytes | None = None
    connection_metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class _TopicState:
    topic: str
    role: str
    records: list[_Sample] = field(default_factory=list)
    last_timestamp_ns: int | None = None
    retained_nbytes: int = 0

    def reset(self) -> None:
        self.records.clear()
        self.last_timestamp_ns = None
        self.retained_nbytes = 0


class _BoundedCandidateError(ValueError):
    """A required topic exceeded a finite candidate retention budget."""

    def __init__(self, topic: str, detail: str) -> None:
        self.topic = topic
        self.detail = detail
        super().__init__(f"bounded candidate budget exceeded for topic {topic}: {detail}")


class _BoundedSamples:
    """Bounded optional/calibration retention with explicit overflow state."""

    def __init__(self, *, max_records: int, max_bytes: int) -> None:
        self.max_records = max_records
        self.max_bytes = max_bytes
        self.records: deque[_Sample] = deque()
        self.nbytes = 0
        self.overflow_count = 0

    def append(self, sample: _Sample) -> bool:
        sample_bytes = _sample_nbytes(sample)
        if len(self.records) >= self.max_records or self.nbytes + sample_bytes > self.max_bytes:
            self.overflow_count += 1
            return False
        self.records.append(sample)
        self.nbytes += sample_bytes
        return True

    def __iter__(self):
        return iter(self.records)


def _numpy():
    import numpy as np

    return np


def _sample_nbytes(sample: _Sample) -> int:
    values = sample.values
    nbytes = getattr(values, "nbytes", None)
    if isinstance(nbytes, int) and nbytes >= 0:
        return nbytes
    if sample.rawdata is not None:
        return len(sample.rawdata)
    try:
        return len(json.dumps(_jsonable(values), ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return 0


def _as_int(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer")
    try:
        return int(_index(value))
    except TypeError:
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        raise ValueError(f"{field_name} must be an integer") from None


def _timestamp_ns(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be finite")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite")
    try:
        return _as_int(value, field_name)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be finite") from exc


def _header_timestamp_ns(message: object) -> int | None:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None) if header is not None else None
    if stamp is None:
        return None
    sec = getattr(stamp, "sec", None)
    if sec is None:
        sec = getattr(stamp, "secs", None)
    nanosec = getattr(stamp, "nanosec", None)
    if nanosec is None:
        nanosec = getattr(stamp, "nsecs", None)
    if sec is None and nanosec is None:
        return None
    if sec is None:
        sec = 0
    if nanosec is None:
        nanosec = 0
    seconds = _as_int(sec, "header stamp seconds")
    nanos = _as_int(nanosec, "header stamp nanoseconds")
    if nanos < 0 or nanos >= _NANOSECONDS_PER_SECOND:
        raise ValueError("header stamp nanoseconds must be in [0, 1000000000)")
    return seconds * _NANOSECONDS_PER_SECOND + nanos


def _message_data(message: object, field_name: str = "data") -> bytes:
    value = getattr(message, field_name, None)
    if value is None:
        raise ValueError(f"image message has no {field_name} field")
    try:
        return bytes(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image {field_name} is not a byte sequence") from exc


_IMAGE_SPECS: dict[str, tuple[int, str]] = {
    "rgb8": (3, "u1"),
    "bgr8": (3, "u1"),
    "rgba8": (4, "u1"),
    "bgra8": (4, "u1"),
    "mono8": (1, "u1"),
    "mono16": (1, "u2"),
    "16UC1": (1, "u2"),
    "32FC1": (1, "f4"),
}


def _decode_uncompressed_image(message: object, *, topic: str | None = None) -> _DecodedImage:
    np = _numpy()
    encoding = getattr(message, "encoding", None)
    if not isinstance(encoding, str) or encoding not in _IMAGE_SPECS:
        where = f" for topic {topic}" if topic else ""
        raise ValueError(
            f"unknown image encoding {encoding!r}{where}; refusing to guess"
        )
    channels, dtype_code = _IMAGE_SPECS[encoding]
    width = _as_int(getattr(message, "width", None), "image width")
    height = _as_int(getattr(message, "height", None), "image height")
    step = _as_int(getattr(message, "step", None), "image step")
    if width <= 0 or height <= 0:
        raise ValueError("image width and height must be positive")
    if step <= 0:
        raise ValueError("image step must be positive")
    endian = _as_int(getattr(message, "is_bigendian", 0), "image is_bigendian")
    if endian not in (0, 1):
        raise ValueError("image is_bigendian must be 0 or 1")
    itemsize = np.dtype(dtype_code).itemsize
    row_bytes = width * channels * itemsize
    if step < row_bytes:
        raise ValueError(f"image step {step} is smaller than required row bytes {row_bytes}")
    data = _message_data(message)
    expected_bytes = step * height
    if len(data) != expected_bytes:
        raise ValueError(
            f"image data length {len(data)} does not equal step*height {expected_bytes}"
        )
    byte_order = ">" if endian else "<"
    dtype = np.dtype(dtype_code).newbyteorder(byte_order)
    raw = np.frombuffer(data, dtype=dtype)
    shape = (height, width, channels) if channels > 1 else (height, width)
    strides = (step, channels * itemsize, itemsize) if channels > 1 else (step, itemsize)
    values = np.ndarray(shape=shape, dtype=dtype, buffer=raw, strides=strides).copy()
    if encoding == "bgr8":
        values = values[..., ::-1].copy()
    elif encoding == "bgra8":
        values = values[..., (2, 1, 0)].copy()
    elif encoding == "rgba8":
        values = values[..., :3].copy()
    return _DecodedImage(values=np.ascontiguousarray(values), encoding=encoding, width=width, height=height, step=step)


def _decode_compressed_image(message: object, *, topic: str | None = None) -> _DecodedImage:
    from io import BytesIO
    from PIL import Image

    declared = getattr(message, "format", None)
    if not isinstance(declared, str) or not declared.strip():
        raise ValueError("CompressedImage.format is missing; refusing to guess codec")
    normalized = declared.strip().lower()
    if "compresseddepth" in normalized or "compressed depth" in normalized:
        raise ValueError(f"compressedDepth format {declared!r} is unsupported; refusing to guess")
    tokens = [token.strip() for token in normalized.replace(";", " ").split() if token.strip()]
    codec = next((token for token in tokens if token in {"jpeg", "jpg", "png"}), None)
    if codec is None:
        raise ValueError(f"unsupported CompressedImage format {declared!r}; expected jpeg or png")
    pixel_format = next(
        (token for token in tokens if token in {"rgb8", "bgr8", "rgba8", "bgra8", "mono8"}),
        None,
    )
    data = _message_data(message)
    if not data:
        raise ValueError("compressed image data is empty")
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            values = _numpy().asarray(image).copy()
    except Exception as exc:
        where = f" for topic {topic}" if topic else ""
        raise ValueError(f"compressed image decode failed{where}: {exc}") from exc
    if pixel_format == "bgr8" and values.ndim == 3 and values.shape[-1] >= 3:
        values = values[..., :3][..., ::-1].copy()
    elif pixel_format == "bgra8" and values.ndim == 3 and values.shape[-1] >= 3:
        values = values[..., (2, 1, 0)].copy()
    elif pixel_format == "rgba8" and values.ndim == 3 and values.shape[-1] == 4:
        values = values[..., :3].copy()
    height, width = values.shape[:2]
    return _DecodedImage(
        values=values,
        encoding="compressed",
        width=width,
        height=height,
        step=0,
        declared_format=declared,
    )


def decode_ros_image(
    message: object,
    *,
    topic: str | None = None,
    compressed: bool | None = None,
) -> _DecodedImage:
    """Decode one confirmed ROS image and retain its declared layout.

    The returned array owns its bytes, so a ROS reader may reuse its receive
    buffer immediately.  BGR/BGRA are converted to RGB for presentation.
    RGBA/BGRA alpha is dropped only as this explicit RGB normalization; raw
    depth values and their declared byte order are otherwise retained.
    """

    if compressed is None:
        compressed = not hasattr(message, "encoding") and hasattr(message, "format")
    decoded = _decode_compressed_image(message, topic=topic) if compressed else _decode_uncompressed_image(message, topic=topic)
    return decoded


def decode_image_message(
    message: object,
    *,
    topic: str | None = None,
    compressed: bool | None = None,
) -> Any:
    """Decode one confirmed ROS image and return its owned value array."""

    return decode_ros_image(message, topic=topic, compressed=compressed).values


# Explicit aliases make the decoder straightforward to exercise from focused
# tests and keep compatibility with small generated-message adapters.
decode_image = decode_image_message
_decode_image = decode_image_message


def _normalize_msgtype(value: object) -> str:
    text = str(value).strip().lstrip("/")
    parts = text.split("/")
    if len(parts) == 3 and parts[1] == "msg":
        return f"{parts[0]}/{parts[2]}"
    return text


def _image_message_kind(msgtype: object) -> str | None:
    normalized = _normalize_msgtype(msgtype)
    if normalized == "sensor_msgs/Image":
        return "image"
    if normalized == "sensor_msgs/CompressedImage":
        return "compressed"
    return None


def _diagnostic(
    code: str,
    message: str,
    source: Path,
    *,
    topic: str | None = None,
    timestamp_ns: int | None = None,
    severity: str = "warning",
) -> Diagnostic:
    prefix = f"topic {topic}: " if topic else ""
    return Diagnostic(
        code=code,
        severity=severity,
        message=prefix + message,
        backend="rosbags",
        source=str(source),
        timestamp_ns=timestamp_ns,
    )


def _jsonable(value: object, *, _seen: set[int] | None = None) -> object:
    """Convert generated ROS values to deterministic JSON primitives."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if _seen is None:
        _seen = set()
    identity = id(value)
    if identity in _seen:
        return "<recursive>"
    if isinstance(value, bytes):
        return list(value)
    if isinstance(value, bytearray):
        return list(value)
    if isinstance(value, Mapping):
        _seen.add(identity)
        result = {str(key): _jsonable(item, _seen=_seen) for key, item in value.items()}
        _seen.discard(identity)
        return result
    if isinstance(value, (tuple, list)):
        _seen.add(identity)
        result = [_jsonable(item, _seen=_seen) for item in value]
        _seen.discard(identity)
        return result
    try:
        item = value.item()  # NumPy scalars
    except (AttributeError, TypeError, ValueError):
        item = None
    if item is not None and item is not value:
        return _jsonable(item, _seen=_seen)
    if is_dataclass(value):
        _seen.add(identity)
        result = {key: _jsonable(getattr(value, key), _seen=_seen) for key in value.__dataclass_fields__}
        _seen.discard(identity)
        return result
    fields = getattr(value, "get_fields_and_field_types", None)
    if callable(fields):
        try:
            names = tuple(fields().keys())
        except Exception:
            names = ()
    else:
        slots = getattr(value, "__slots__", ())
        names = tuple(name for name in slots if isinstance(name, str) and not name.startswith("_"))
    if not names and hasattr(value, "__dict__"):
        names = tuple(key for key in vars(value) if not key.startswith("_"))
    if names:
        _seen.add(identity)
        result = {name: _jsonable(getattr(value, name), _seen=_seen) for name in names if hasattr(value, name)}
        _seen.discard(identity)
        return result
    try:
        return [_jsonable(item, _seen=_seen) for item in value]  # type: ignore[operator]
    except (TypeError, ValueError):
        return str(value)


def _connection_metadata(connection: object) -> dict[str, object]:
    """Retain selected ROS connection provenance without reader internals."""

    metadata: dict[str, object] = {}
    for name in ("topic", "msgtype", "id", "digest", "md5sum"):
        value = getattr(connection, name, None)
        if value is not None:
            metadata[name] = _jsonable(value)
    msgdef = getattr(connection, "msgdef", None)
    if msgdef is not None:
        metadata["msgdef"] = _jsonable(msgdef)
    return metadata


def _prepare_run_dir(path: Path) -> Path:
    root = Path(path)
    if root.exists() and not root.is_dir():
        raise NotADirectoryError(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError(f"refusing to collide with existing run outputs: {root}")
    return root.resolve()


def _cleanup_run_dir(root: Path) -> None:
    resolved_root = root.resolve()
    if not resolved_root.is_dir():
        return
    for child in tuple(resolved_root.iterdir()):
        candidate = child.resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise RuntimeError(f"refusing to clean output outside run directory: {child}") from exc
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink(missing_ok=True)


def _claim(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"preview output escapes run directory: {relative}") from exc
    if candidate.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {candidate}")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def _write_json(root: Path, relative: str, value: object) -> Path:
    destination = _claim(root, relative)
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


def _write_failure_diagnostics(
    root: Path,
    *,
    source: Path,
    before: object | None,
    after: object | None,
    diagnostics: list[Diagnostic],
    error: Exception,
    skipped_frames: int,
    states: Mapping[str, _TopicState] | None,
    optional_records: Mapping[str, _BoundedSamples] | None,
    calibration_records: _BoundedSamples | None,
) -> None:
    retained = {
        topic: {
            "frames": len(state.records),
            "nbytes": state.retained_nbytes,
        }
        for topic, state in sorted((states or {}).items())
    }
    payload = {
        "source_path": str(source),
        "source_sha256": getattr(before, "sha256", None),
        "source_after_sha256": getattr(after, "sha256", None),
        "source_unchanged": (
            before is not None
            and after is not None
            and getattr(before, "sha256", None) == getattr(after, "sha256", None)
            and getattr(before, "size_bytes", None) == getattr(after, "size_bytes", None)
        ),
        "error_type": type(error).__name__,
        "error": str(error),
        "skipped_frames": skipped_frames,
        "budgets": {
            "required_frames": _MAX_REQUIRED_FRAMES,
            "required_decoded_bytes": _MAX_REQUIRED_DECODED_BYTES,
            "optional_records": _MAX_OPTIONAL_RECORDS,
            "optional_bytes": _MAX_OPTIONAL_BYTES,
            "calibration_records": _MAX_CALIBRATION_RECORDS,
            "calibration_bytes": _MAX_CALIBRATION_BYTES,
        },
        "retained_required": retained,
        "retained_optional": {
            topic: {
                "frames": len(buffer.records),
                "nbytes": buffer.nbytes,
                "overflow_count": buffer.overflow_count,
            }
            for topic, buffer in sorted((optional_records or {}).items())
        },
        "retained_calibration": (
            {
                "frames": len(calibration_records.records),
                "nbytes": calibration_records.nbytes,
                "overflow_count": calibration_records.overflow_count,
            }
            if calibration_records is not None
            else None
        ),
        "diagnostics": [asdict(item) for item in diagnostics],
    }
    _write_json(root, "failure_diagnostics.json", payload)


def _artifact(
    root: Path,
    path: Path,
    *,
    kind: str,
    source: str,
    encoding: str,
    frame_count: int,
    start_ns: int,
    end_ns: int,
) -> PreviewArtifact:
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    item = PreviewArtifact(
        kind=kind,
        path=relative,
        source=source,
        encoding=encoding,
        frame_count=frame_count,
        start_ns=start_ns,
        end_ns=end_ns,
        sha256=artifact_sha256(path),
    )
    validate_artifact(item, root)
    return item


def _representative_indices(count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    return tuple(dict.fromkeys((0, count // 2, count - 1)))


def _message_parts(value: object) -> tuple[object, object, object]:
    if isinstance(value, tuple) and len(value) >= 2:
        return value[0], value[1], value[2] if len(value) > 2 else None
    try:
        return value.connection, value.timestamp, value.rawdata
    except AttributeError as exc:
        raise TypeError("ROS reader message must provide connection, timestamp, and rawdata") from exc


def _reader_deserialize(reader: object, rawdata: object, msgtype: str) -> object:
    deserialize = getattr(reader, "deserialize", None)
    if callable(deserialize):
        return deserialize(rawdata, msgtype)
    typestore = getattr(reader, "typestore", None)
    deserialize = getattr(typestore, "deserialize", None)
    if callable(deserialize):
        return deserialize(rawdata, msgtype)
    raise RuntimeError("rosbags reader exposes no deserialize method")


_MAX_ROS1_IMAGE_DIMENSION = 100_000
_MAX_ROS1_IMAGE_STRING_BYTES = 1_000_000
_MAX_ROS1_IMAGE_DATA_BYTES = 1 << 30


def _valid_ros1_image_four_byte_trailer(rawdata: object) -> bool:
    """Validate a ROS1 Image wire payload ending four vendor bytes later.

    This parser only walks bounded scalar/string lengths in a standard ROS1
    ``sensor_msgs/Image`` layout. It never allocates according to a declared
    length and accepts the compatibility form only when the declared data
    field ends exactly four bytes before the supplied payload.
    """

    try:
        view = memoryview(rawdata)
        if view.format != "B" or view.itemsize != 1 or view.ndim != 1:
            view = view.cast("B")
    except (TypeError, ValueError):
        return False
    total_length = len(view)
    if total_length < 4:
        return False
    payload_limit = total_length - 4
    offset = 0

    def read_u32() -> int | None:
        nonlocal offset
        if offset + 4 > payload_limit:
            return None
        value = int.from_bytes(view[offset : offset + 4], "little", signed=False)
        offset += 4
        return value

    # std_msgs/Header: seq, stamp.sec, stamp.nanosec, frame_id string.
    if read_u32() is None or read_u32() is None or read_u32() is None:
        return False
    frame_length = read_u32()
    if (
        frame_length is None
        or frame_length > _MAX_ROS1_IMAGE_STRING_BYTES
        or offset + frame_length > payload_limit
    ):
        return False
    offset += frame_length

    height = read_u32()
    width = read_u32()
    encoding_length = read_u32()
    if height is None or width is None or encoding_length is None:
        return False
    if (
        height == 0
        or width == 0
        or height > _MAX_ROS1_IMAGE_DIMENSION
        or width > _MAX_ROS1_IMAGE_DIMENSION
        or encoding_length == 0
        or encoding_length > _MAX_ROS1_IMAGE_STRING_BYTES
        or offset + encoding_length > payload_limit
    ):
        return False
    if any(int(value) > 0x7F for value in view[offset : offset + encoding_length]):
        return False
    offset += encoding_length

    if offset + 1 > payload_limit:
        return False
    is_bigendian = int(view[offset])
    offset += 1
    if is_bigendian not in (0, 1):
        return False
    step = read_u32()
    data_length = read_u32()
    if step is None or data_length is None:
        return False
    if (
        step == 0
        or step > _MAX_ROS1_IMAGE_DATA_BYTES
        or data_length > _MAX_ROS1_IMAGE_DATA_BYTES
        or height * step > _MAX_ROS1_IMAGE_DATA_BYTES
        or data_length != height * step
        or offset + data_length != payload_limit
    ):
        return False
    return True


def deserialize_ros_message(
    reader: object, rawdata: object, msgtype: str
) -> tuple[object, bool]:
    """Deserialize once normally, then narrowly retry a validated ROS1 Image.

    ``rosbags`` can reject certain ROS1 Image payloads whose vendor container
    appends exactly four bytes. Only that specific ``AssertionError`` and the
    canonical Image message type permit a single retry against the payload
    without those bytes. All other exceptions and message types are preserved.
    """

    try:
        return _reader_deserialize(reader, rawdata, msgtype), False
    except AssertionError:
        if _normalize_msgtype(msgtype) != "sensor_msgs/Image":
            raise
        if not _valid_ros1_image_four_byte_trailer(rawdata):
            raise
        try:
            trimmed = memoryview(rawdata)[:-4].tobytes()
        except (TypeError, ValueError):
            raise
        return _reader_deserialize(reader, trimmed, msgtype), True


# Keep the reviewed private name available to existing preview callers and
# adapters while exposing one authoritative compatibility implementation to
# reusable frame streams.
_reader_deserialize_with_ros1_image_compat = deserialize_ros_message


def _deserialize_error_text(error: Exception) -> str:
    detail = str(error).strip()
    return detail or type(error).__name__


def _is_selected_connection(connection: object, selected_topics: set[str]) -> bool:
    return str(getattr(connection, "topic", "")) in selected_topics


def _state_add(
    state: _TopicState,
    sample: _Sample,
    *,
    max_gap_ns: int,
    diagnostics: list[Diagnostic],
    source: Path,
    max_candidate_span_ns: int | None = None,
    max_frames: int = _MAX_REQUIRED_FRAMES,
    max_nbytes: int = _MAX_REQUIRED_DECODED_BYTES,
    duration_ns: int | None = None,
) -> bool:
    previous = state.last_timestamp_ns
    if previous is not None and sample.bag_timestamp_ns <= previous:
        diagnostics.append(
            _diagnostic(
                "timestamp_nonmonotonic",
                f"bag timestamp {sample.bag_timestamp_ns} is not strictly greater than {previous}; candidate reset",
                source,
                topic=state.topic,
                timestamp_ns=sample.bag_timestamp_ns,
            )
        )
        state.reset()
    elif previous is not None and sample.bag_timestamp_ns - previous > max_gap_ns:
        diagnostics.append(
            _diagnostic(
                "timestamp_gap",
                f"bag timestamp gap {sample.bag_timestamp_ns - previous} ns exceeds continuity bound {max_gap_ns} ns; candidate reset",
                source,
                topic=state.topic,
                timestamp_ns=sample.bag_timestamp_ns,
            )
        )
        state.reset()
    state.records.append(sample)
    state.last_timestamp_ns = sample.bag_timestamp_ns
    state.retained_nbytes += _sample_nbytes(sample)
    if max_candidate_span_ns is not None:
        while (
            len(state.records) > 1
            and state.records[-1].bag_timestamp_ns - state.records[0].bag_timestamp_ns
            > max_candidate_span_ns
        ):
            removed = state.records.pop(0)
            state.retained_nbytes -= _sample_nbytes(removed)
    if len(state.records) > max_frames or state.retained_nbytes > max_nbytes:
        raise _BoundedCandidateError(
            state.topic,
            f"retained_frames={len(state.records)} (limit {max_frames}), "
            f"retained_nbytes={state.retained_nbytes} (limit {max_nbytes})",
        )
    return True


def _common_window(states: tuple[_TopicState, ...], duration_ns: int) -> tuple[int, int] | None:
    if not states or any(not state.records for state in states):
        return None
    starts = [state.records[0].bag_timestamp_ns for state in states]
    ends = [state.records[-1].bag_timestamp_ns for state in states]
    start = max(starts)
    end = start + duration_ns
    if end <= min(ends):
        return start, end
    return None


def _trim_records(records: list[_Sample], start_ns: int, end_ns: int) -> list[_Sample]:
    selected = [item for item in records if start_ns <= item.bag_timestamp_ns <= end_ns]
    if not selected:
        raise ValueError("common window has no retained samples")
    return selected


def _imu_values(message: object) -> dict[str, object]:
    values: dict[str, object] = {}
    for field_name in ("orientation", "angular_velocity", "linear_acceleration"):
        value = getattr(message, field_name, None)
        if value is not None:
            values[field_name] = _jsonable(value)
    if not values:
        payload = _jsonable(message)
        if isinstance(payload, dict):
            values = payload
        else:
            values["value"] = payload
    return values


def _write_timestamps(root: Path, role: str, records: list[_Sample]) -> Path:
    destination = _claim(root, f"timestamps_{role}.csv")
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("index", "topic", "bag_timestamp_ns", "header_timestamp_ns", "interval_ns", "interval_s"))
        previous: int | None = None
        for index, record in enumerate(records):
            interval = "" if previous is None else record.bag_timestamp_ns - previous
            interval_s = "" if previous is None else f"{(record.bag_timestamp_ns - previous) / _NANOSECONDS_PER_SECOND:.9f}"
            writer.writerow((index, record.topic, record.bag_timestamp_ns, record.header_timestamp_ns if record.header_timestamp_ns is not None else "", interval, interval_s))
            previous = record.bag_timestamp_ns
    return destination


def _write_pairs(root: Path, color: list[_Sample], depth: list[_Sample]) -> tuple[Path, tuple[int, ...]]:
    destination = _claim(root, "timestamp_pairs.csv")
    depth_times = [record.bag_timestamp_ns for record in depth]
    skew: list[int] = []
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("color_index", "depth_index", "color_bag_timestamp_ns", "depth_bag_timestamp_ns", "bag_skew_ns"))
        for color_index, color_record in enumerate(color):
            depth_index = min(range(len(depth)), key=lambda index: (abs(depth_times[index] - color_record.bag_timestamp_ns), index))
            depth_record = depth[depth_index]
            delta = color_record.bag_timestamp_ns - depth_record.bag_timestamp_ns
            skew.append(delta)
            writer.writerow((color_index, depth_index, color_record.bag_timestamp_ns, depth_record.bag_timestamp_ns, delta))
    return destination, tuple(skew)


def extract_ros_preview(
    path: Path,
    topics: SelectedTopics,
    run_dir: Path,
    duration_s: float,
    *,
    reader_factory: Callable[[tuple[Path, ...]], object] | None = None,
    max_gap_ns: int = _DEFAULT_MAX_GAP_NS,
) -> PreviewManifest:
    """Extract the first common continuous ROS sensor window.

    Bag timestamps drive selection and pairing.  Header timestamps are
    retained as a separate column and are never substituted when missing or
    inconsistent.  The iterator is stopped as soon as the requested common
    interval is available, so a complete recording is never retained in RAM.
    """

    if not isinstance(topics, SelectedTopics):
        raise TypeError("topics must be SelectedTopics")
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        raise TypeError("duration_s must be a real number")
    if not math.isfinite(float(duration_s)) or not 3.0 <= float(duration_s) <= 5.0:
        raise ValueError("duration_s must be between 3.0 and 5.0 seconds")
    max_gap_ns = _as_int(max_gap_ns, "max_gap_ns")
    if max_gap_ns <= 0:
        raise ValueError("max_gap_ns must be positive")
    required_topics = tuple(topic for topic in (topics.color, topics.depth) if topic is not None)
    if not required_topics:
        raise ValueError("at least one color or depth topic must be selected")
    source = Path(path)
    root = _prepare_run_dir(Path(run_dir))
    diagnostics: list[Diagnostic] = []
    skipped_frames = 0
    trailing_vendor_bytes_ignored_count = 0
    pre = None
    states: dict[str, _TopicState] = {}
    optional_records: dict[str, _BoundedSamples] = {}
    calibration_records: _BoundedSamples | None = None
    try:
        pre = fingerprint_file(source)
        factory = reader_factory if reader_factory is not None else AnyReader
        if factory is None:
            raise RuntimeError("rosbags is not installed; install only the project [ros] optional group")
        selected_topic_set = set(required_topics) | set(topics.infrared) | set(topics.imu) | set(topics.calibration)
        role_by_topic: dict[str, str] = {}
        if topics.color is not None:
            role_by_topic[topics.color] = "color"
        if topics.depth is not None:
            role_by_topic[topics.depth] = "depth"
        for topic in topics.infrared:
            role_by_topic[topic] = "infrared"
        for topic in topics.imu:
            role_by_topic[topic] = "imu"
        for topic in topics.calibration:
            role_by_topic[topic] = "calibration"
        states = {topic: _TopicState(topic=topic, role=role_by_topic[topic]) for topic in required_topics}
        optional_records = {
            topic: _BoundedSamples(max_records=_MAX_OPTIONAL_RECORDS, max_bytes=_MAX_OPTIONAL_BYTES)
            for topic in sorted(set(topics.infrared) | set(topics.imu))
        }
        # Calibration is metadata rather than a frame stream.  Keep a capped
        # selected-topic history so a static CameraInfo published before the
        # sensor window is not silently discarded.
        calibration_records = _BoundedSamples(
            max_records=_MAX_CALIBRATION_RECORDS,
            max_bytes=_MAX_CALIBRATION_BYTES,
        )
        overflow_reported: set[str] = set()
        window: tuple[int, int] | None = None
        selected_connections: list[object] = []
        with factory((source,)) as reader:
            connections = tuple(getattr(reader, "connections", ()))
            by_topic: dict[str, list[object]] = {}
            for connection in connections:
                by_topic.setdefault(str(getattr(connection, "topic", "")), []).append(connection)
            for topic in sorted(selected_topic_set):
                candidates = by_topic.get(topic, [])
                if len(candidates) != 1:
                    if not candidates:
                        diagnostics.append(_diagnostic("selected_topic_missing", "selected topic is absent from reader connections", source, topic=topic, severity="error"))
                    else:
                        diagnostics.append(_diagnostic("ambiguous_selected_topic", "multiple connections expose the selected topic; refusing to guess", source, topic=topic, severity="error"))
                    continue
                connection = candidates[0]
                msgtype = str(getattr(connection, "msgtype", ""))
                role = role_by_topic[topic]
                if role in {"color", "depth", "infrared"} and _image_message_kind(msgtype) is None:
                    diagnostics.append(_diagnostic("unsupported_message_type", f"selected {role} topic has unsupported message type {msgtype!r}", source, topic=topic, severity="error"))
                    continue
                selected_connections.append(connection)
            required_connections = [connection for connection in selected_connections if str(getattr(connection, "topic", "")) in required_topics]
            if len(required_connections) != len(required_topics):
                details = "; ".join(
                    diagnostic.message
                    for diagnostic in diagnostics
                    if diagnostic.severity == "error"
                )
                raise ValueError(
                    "one or more selected required image topics cannot be decoded"
                    + (f": {details}" if details else "")
                )
            selected_by_topic = {str(getattr(connection, "topic", "")): connection for connection in selected_connections}
            selected_connection_ids = {id(connection) for connection in selected_connections}
            selected_messages = reader.messages(selected_connections)
            duration_ns = int(round(float(duration_s) * _NANOSECONDS_PER_SECOND))
            for item in selected_messages:
                connection, timestamp_value, rawdata = _message_parts(item)
                topic = str(getattr(connection, "topic", ""))
                if topic not in selected_topic_set or topic not in selected_by_topic or id(connection) not in selected_connection_ids:
                    continue
                msgtype = str(getattr(connection, "msgtype", ""))
                try:
                    bag_timestamp_ns = _timestamp_ns(timestamp_value, "bag timestamp")
                except ValueError as exc:
                    diagnostics.append(_diagnostic("invalid_timestamp", str(exc), source, topic=topic, severity="error"))
                    if topic in states:
                        states[topic].reset()
                    skipped_frames += 1
                    continue
                role = role_by_topic[topic]
                calibration_sample: _Sample | None = None
                if role == "calibration":
                    # Capture selected calibration provenance before attempting
                    # deserialization. The raw serialized payload and
                    # connection metadata remain useful evidence even when a
                    # generated-message adapter cannot decode the value.
                    calibration_sample = _Sample(
                        topic,
                        msgtype,
                        bag_timestamp_ns,
                        None,
                        None,
                        "ros",
                        {"message": None},
                        rawdata=bytes(rawdata) if rawdata is not None else b"",
                        connection_metadata=_connection_metadata(connection),
                    )
                    retained = calibration_records.append(calibration_sample)
                    if not retained and topic not in overflow_reported:
                        overflow_reported.add(topic)
                        diagnostics.append(
                            _diagnostic(
                                "calibration_buffer_overflow",
                                f"calibration buffer exceeded frame/byte budget ("
                                f"{_MAX_CALIBRATION_RECORDS} frames, {_MAX_CALIBRATION_BYTES} bytes); "
                                "later samples were not retained",
                                source,
                                topic=topic,
                            )
                        )
                try:
                    message, ignored_trailing_vendor_bytes = _reader_deserialize_with_ros1_image_compat(
                        reader, rawdata, msgtype
                    )
                except Exception as exc:
                    error_text = _deserialize_error_text(exc)
                    diagnostics.append(_diagnostic("deserialize_failed", f"deserialization failed: {error_text}", source, topic=topic, timestamp_ns=bag_timestamp_ns, severity="error"))
                    if calibration_sample is not None:
                        calibration_sample.metadata["decode_error"] = error_text
                    if topic in states:
                        states[topic].reset()
                    skipped_frames += 1
                    continue
                if ignored_trailing_vendor_bytes:
                    trailing_vendor_bytes_ignored_count += 1
                    diagnostics.append(
                        _diagnostic(
                            "ros1_trailing_vendor_bytes_ignored",
                            "validated sensor_msgs/Image ROS1 payload had exactly four trailing vendor bytes; ignored them for deserialization",
                            source,
                            topic=topic,
                            timestamp_ns=bag_timestamp_ns,
                        )
                    )
                try:
                    header_timestamp_ns = _header_timestamp_ns(message)
                except ValueError as exc:
                    diagnostics.append(_diagnostic("invalid_header_timestamp", str(exc), source, topic=topic, timestamp_ns=bag_timestamp_ns))
                    header_timestamp_ns = None
                if calibration_sample is not None:
                    calibration_sample.header_timestamp_ns = header_timestamp_ns
                    calibration_sample.metadata["message"] = _jsonable(message)
                if role in {"color", "depth", "infrared"}:
                    compressed = _image_message_kind(msgtype) == "compressed"
                    try:
                        decoded = _decode_compressed_image(message, topic=topic) if compressed else _decode_uncompressed_image(message, topic=topic)
                    except ValueError as exc:
                        error_text = str(exc)
                        if error_text.startswith("unknown image encoding"):
                            error_code = "unknown_encoding"
                        elif "compressedDepth" in error_text:
                            error_code = "unsupported_compressed_depth"
                        elif "unsupported CompressedImage format" in error_text:
                            error_code = "unsupported_compressed_format"
                        elif "image step" in error_text or "image data length" in error_text:
                            error_code = "invalid_image_layout"
                        else:
                            error_code = "image_decode_failed"
                        diagnostics.append(_diagnostic(error_code, error_text, source, topic=topic, timestamp_ns=bag_timestamp_ns, severity="error" if topic in states else "warning"))
                        if topic in states:
                            states[topic].reset()
                        skipped_frames += 1
                        continue
                    sample = _Sample(
                        topic,
                        msgtype,
                        bag_timestamp_ns,
                        header_timestamp_ns,
                        decoded.values,
                        decoded.encoding,
                        {
                            "width": decoded.width,
                            "height": decoded.height,
                            "step": decoded.step,
                            "compressed_format": decoded.declared_format,
                        },
                    )
                    if topic in states:
                        try:
                            _state_add(
                                states[topic],
                                sample,
                                max_gap_ns=max_gap_ns,
                                diagnostics=diagnostics,
                                source=source,
                                max_candidate_span_ns=duration_ns + max_gap_ns,
                                max_frames=_MAX_REQUIRED_FRAMES,
                                max_nbytes=_MAX_REQUIRED_DECODED_BYTES,
                                duration_ns=duration_ns,
                            )
                        except _BoundedCandidateError as exc:
                            diagnostics.append(
                                _diagnostic(
                                    "bounded_candidate_budget",
                                    str(exc),
                                    source,
                                    topic=topic,
                                    timestamp_ns=bag_timestamp_ns,
                                    severity="error",
                                )
                            )
                            raise
                    else:
                        retained = optional_records[topic].append(sample)
                        if not retained and topic not in overflow_reported:
                            overflow_reported.add(topic)
                            diagnostics.append(
                                _diagnostic(
                                    "optional_buffer_overflow",
                                    f"optional buffer exceeded frame/byte budget ("
                                    f"{_MAX_OPTIONAL_RECORDS} frames, {_MAX_OPTIONAL_BYTES} bytes); "
                                    "later samples were not retained",
                                    source,
                                    topic=topic,
                                )
                            )
                elif role == "imu":
                    sample = _Sample(topic, msgtype, bag_timestamp_ns, header_timestamp_ns, _imu_values(message), "ros", {})
                    retained = optional_records[topic].append(sample)
                    if not retained and topic not in overflow_reported:
                        overflow_reported.add(topic)
                        diagnostics.append(
                            _diagnostic(
                                "optional_buffer_overflow",
                                f"optional buffer exceeded frame/byte budget ("
                                f"{_MAX_OPTIONAL_RECORDS} frames, {_MAX_OPTIONAL_BYTES} bytes); "
                                "later samples were not retained",
                                source,
                                topic=topic,
                            )
                        )
                else:
                    # Calibration provenance was buffered before deserialization
                    # above; successful values have already populated it.
                    pass
                window = _common_window(tuple(states.values()), duration_ns)
                if window is not None:
                    break
        if window is None:
            diagnostics.append(_diagnostic("no_common_window", f"no continuous valid {duration_s:g}-second window found", source, severity="error"))
            raise ValueError("no continuous valid common window found")
        window_start_ns, window_end_ns = window
        selected_records = {topic: _trim_records(state.records, window_start_ns, window_end_ns) for topic, state in states.items()}
        color_records = selected_records.get(topics.color, []) if topics.color is not None else []
        depth_records = selected_records.get(topics.depth, []) if topics.depth is not None else []
        artifacts: list[PreviewArtifact] = []
        from PIL import Image

        if color_records:
            for index in _representative_indices(len(color_records)):
                destination = _claim(root, f"color/color_{index:06d}.png")
                Image.fromarray(_png_values(color_records[index].values)).save(destination, format="PNG")
                artifacts.append(_artifact(root, destination, kind="color", source=color_records[index].topic, encoding="png", frame_count=1, start_ns=color_records[index].bag_timestamp_ns, end_ns=color_records[index].bag_timestamp_ns))
            video_path = _claim(root, "color_video.mp4")
            try:
                write_preview_video((record.values for record in color_records), video_path, fps=_estimate_fps(color_records))
                verify_media(video_path, expected_frames=len(color_records))
            except Exception as exc:
                video_path.unlink(missing_ok=True)
                diagnostics.append(_diagnostic("video_encode_failed", f"RGB H264 preview unavailable: {exc}", source, topic=color_records[0].topic))
            else:
                artifacts.append(_artifact(root, video_path, kind="color_video", source=color_records[0].topic, encoding="h264/yuv420p", frame_count=len(color_records), start_ns=color_records[0].bag_timestamp_ns, end_ns=color_records[-1].bag_timestamp_ns))
        if depth_records:
            for index, record in enumerate(depth_records):
                raw_path = save_raw_depth(record.values, _claim(root, f"depth_raw/depth_{index:06d}"))
                artifacts.append(_artifact(root, raw_path, kind="depth_raw", source=record.topic, encoding=record.encoding, frame_count=1, start_ns=record.bag_timestamp_ns, end_ns=record.bag_timestamp_ns))
                visual_path = _claim(root, f"depth_visualization/depth_{index:06d}.png")
                try:
                    save_depth_visualization(record.values, visual_path)
                except Exception as exc:
                    visual_path.unlink(missing_ok=True)
                    diagnostics.append(_diagnostic("depth_visualization_failed", f"depth visualization unavailable: {exc}", source, topic=record.topic, timestamp_ns=record.bag_timestamp_ns))
                else:
                    artifacts.append(_artifact(root, visual_path, kind="depth_visualization", source=record.topic, encoding="png", frame_count=1, start_ns=record.bag_timestamp_ns, end_ns=record.bag_timestamp_ns))
        for topic, records in selected_records.items():
            timestamp_path = _write_timestamps(root, states[topic].role, records)
            artifacts.append(_artifact(root, timestamp_path, kind="timestamps", source=topic, encoding="csv/utf-8", frame_count=len(records), start_ns=records[0].bag_timestamp_ns, end_ns=records[-1].bag_timestamp_ns))
        timestamp_skew: tuple[int, ...] = ()
        if color_records and depth_records:
            pair_path, timestamp_skew = _write_pairs(root, color_records, depth_records)
            artifacts.append(_artifact(root, pair_path, kind="timestamp_pairs", source="color/depth", encoding="csv/utf-8", frame_count=len(color_records), start_ns=window_start_ns, end_ns=window_end_ns))
        plot_records = color_records or depth_records
        if plot_records:
            plot_path = _claim(root, "timestamps.png")
            plot_timestamp_intervals([record.bag_timestamp_ns for record in plot_records], plot_path)
            artifacts.append(_artifact(root, plot_path, kind="timestamp_plot", source=plot_records[0].topic, encoding="png", frame_count=len(plot_records), start_ns=plot_records[0].bag_timestamp_ns, end_ns=plot_records[-1].bag_timestamp_ns))
        for topic in sorted(optional_records):
            records = [
                record
                for record in optional_records[topic]
                if window_start_ns <= record.bag_timestamp_ns <= window_end_ns
            ]
            if not records:
                continue
            if role_by_topic[topic] == "infrared":
                for index in _representative_indices(len(records)):
                    destination = _claim(root, f"infrared/{_safe_name(topic)}_{index:06d}.png")
                    values = records[index].values
                    if getattr(values, "dtype", None) is not None and values.dtype.itemsize > 1:
                        np = _numpy()
                        values = np.asarray(values, dtype=np.uint16)
                    Image.fromarray(_png_values(values)).save(destination, format="PNG")
                    artifacts.append(_artifact(root, destination, kind="infrared_frame", source=topic, encoding=records[index].encoding, frame_count=1, start_ns=records[index].bag_timestamp_ns, end_ns=records[index].bag_timestamp_ns))
                infrared_timestamp_path = _write_timestamps(root, "infrared", records)
                artifacts.append(
                    _artifact(
                        root,
                        infrared_timestamp_path,
                        kind="infrared_timestamps",
                        source=topic,
                        encoding="csv/utf-8",
                        frame_count=len(records),
                        start_ns=records[0].bag_timestamp_ns,
                        end_ns=records[-1].bag_timestamp_ns,
                    )
                )
            else:
                imu_path = _claim(root, f"imu/{_safe_name(topic)}.csv")
                with imu_path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle, lineterminator="\n")
                    writer.writerow(("index", "topic", "bag_timestamp_ns", "header_timestamp_ns", "values"))
                    for index, record in enumerate(records):
                        writer.writerow((index, topic, record.bag_timestamp_ns, record.header_timestamp_ns if record.header_timestamp_ns is not None else "", json.dumps(record.values, ensure_ascii=False, sort_keys=True)))
                artifacts.append(_artifact(root, imu_path, kind="imu", source=topic, encoding="csv/utf-8", frame_count=len(records), start_ns=records[0].bag_timestamp_ns, end_ns=records[-1].bag_timestamp_ns))
        calibration_payload = {
            "topics": [
                {
                    "topic": record.topic,
                    "msgtype": record.msgtype,
                    "bag_timestamp_ns": record.bag_timestamp_ns,
                    "header_timestamp_ns": record.header_timestamp_ns,
                    "connection": record.connection_metadata,
                    "raw_b64": base64.b64encode(record.rawdata or b"").decode("ascii"),
                    "raw_sha256": hashlib.sha256(record.rawdata or b"").hexdigest(),
                    "raw_size": len(record.rawdata or b""),
                    "message": record.metadata.get("message"),
                    "decode_error": record.metadata.get("decode_error"),
                }
                for record in calibration_records
            ]
        }
        if topics.calibration:
            calibration_path = _write_json(root, "calibration.json", calibration_payload)
            artifacts.append(_artifact(root, calibration_path, kind="calibration", source="ros", encoding="json", frame_count=len(calibration_payload["topics"]), start_ns=window_start_ns, end_ns=window_end_ns))
        topic_metadata = {
            "selected": asdict(topics),
            "connections": [
                {
                    "topic": topic,
                    "role": role_by_topic[topic],
                    "msgtype": str(getattr(selected_by_topic.get(topic), "msgtype", "")),
                    "observed_formats": sorted(
                        {
                            str(record.metadata["compressed_format"])
                            for record in selected_records.get(topic, [])
                            if record.metadata.get("compressed_format")
                        }
                    ),
                }
                for topic in sorted(selected_topic_set)
                if topic in selected_by_topic
            ],
        }
        metadata_path = _write_json(root, "topic_metadata.json", topic_metadata)
        artifacts.append(_artifact(root, metadata_path, kind="topic_metadata", source="rosbags", encoding="json", frame_count=1, start_ns=window_start_ns, end_ns=window_end_ns))
        diagnostics_path = _write_json(root, "diagnostics.json", {"skipped_frames": skipped_frames, "diagnostics": [asdict(item) for item in diagnostics]})
        artifacts.append(_artifact(root, diagnostics_path, kind="diagnostics", source="rosbags", encoding="json", frame_count=1, start_ns=window_start_ns, end_ns=window_end_ns))
        post = fingerprint_file(source)
        verify_unchanged(pre, post)
        manifest = PreviewManifest(
            run_id=root.name,
            source_path=str(source),
            backend="rosbags",
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            duration_s=float(duration_s),
            artifacts=tuple(artifacts),
            skipped_frames=skipped_frames,
            diagnostics=tuple(diagnostics),
            pre_sha256=pre.sha256,
            post_sha256=post.sha256,
            timestamp_skew_ns=timestamp_skew,
            metadata={
                "pairing": "nearest_neighbor_bag_timestamp" if color_records and depth_records else "independent_topic_sequence",
                "continuity": "independent_bag_timestamp_streams",
                "max_gap_ns": max_gap_ns,
                "selected_topics": asdict(topics),
                "header_timestamps_preserved": True,
                "alpha_dropped_rgb_normalization": True,
                "float_display_normalization": True,
                "ros1_trailing_vendor_bytes_ignored": trailing_vendor_bytes_ignored_count,
                "ros1_trailing_vendor_bytes_ignored_count": trailing_vendor_bytes_ignored_count,
                "ros1_trailing_vendor_bytes_ignored_bytes": trailing_vendor_bytes_ignored_count * 4,
                "ros1_trailing_vendor_bytes_each": 4,
                "compressed_formats": {
                    topic: sorted(
                        {
                            str(record.metadata["compressed_format"])
                            for record in selected_records.get(topic, [])
                            if record.metadata.get("compressed_format")
                        }
                    )
                    for topic in sorted(selected_records)
                    if any(
                        record.metadata.get("compressed_format")
                        for record in selected_records.get(topic, [])
                    )
                },
            },
        )
        _write_json(root, "preview_manifest.json", asdict(manifest))
        return manifest
    except Exception as exc:
        after = None
        try:
            after = fingerprint_file(source)
        except Exception:
            pass
        try:
            _cleanup_run_dir(root)
        except Exception as cleanup_error:
            exc.add_note(f"could not clean partial ROS preview outputs: {cleanup_error}")
        try:
            _write_failure_diagnostics(
                root,
                source=source,
                before=pre,
                after=after,
                diagnostics=diagnostics,
                error=exc,
                skipped_frames=skipped_frames,
                states=states,
                optional_records=optional_records,
                calibration_records=calibration_records,
            )
        except Exception as failure_error:
            exc.add_note(f"could not persist ROS preview failure diagnostics: {failure_error}")
        raise


def _estimate_fps(records: list[_Sample]) -> float:
    if len(records) < 2:
        return 1.0
    span = records[-1].bag_timestamp_ns - records[0].bag_timestamp_ns
    if span <= 0:
        return 1.0
    return max(1.0, (len(records) - 1) / (span / _NANOSECONDS_PER_SECOND))


def _safe_name(topic: str) -> str:
    value = topic.strip("/").replace("/", "_")
    return value or "topic"


def _png_values(values: Any) -> Any:
    """Normalize only presentation-only float/color arrays for PNG writers."""

    np = _numpy()
    array = np.asarray(values)
    if array.dtype.kind == "f":
        finite = np.isfinite(array)
        if not finite.any():
            raise ValueError("image has no finite values for PNG presentation")
        if float(np.nanmax(array)) <= 1.0 and float(np.nanmin(array)) >= 0.0:
            normalized = np.clip(array * 255.0, 0.0, 255.0)
        else:
            minimum = float(np.nanmin(array))
            maximum = float(np.nanmax(array))
            denominator = maximum - minimum or 1.0
            normalized = np.clip((array - minimum) / denominator * 255.0, 0.0, 255.0)
        return np.nan_to_num(normalized, nan=0.0).astype(np.uint8)
    if array.dtype.kind in "ui" and array.dtype.itemsize > 2 and array.ndim >= 2:
        return np.clip(array, 0, 255).astype(np.uint8)
    return array


__all__ = [
    "SelectedTopics",
    "decode_ros_image",
    "decode_image",
    "decode_image_message",
    "deserialize_ros_message",
    "extract_ros_preview",
]
