"""Bounded, read-only iteration over selected ROS image messages.

The iterator is intentionally a thin layer over the decoder reviewed by the
ROS preview implementation.  It never opens a source until its arguments are
validated, deserializes only one unambiguous connection per selected topic,
and verifies the source fingerprint on every exit path.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from operator import index as _index
from pathlib import Path
import re
from typing import Any, ContextManager, TypeAlias

from . import preview_ros as _preview_ros
from .fingerprint import fingerprint_file, verify_unchanged
from .preview_ros import SelectedTopics, decode_ros_image, deserialize_ros_message


ReaderFactory: TypeAlias = Callable[[tuple[Path, ...]], ContextManager[object]]


@dataclass(frozen=True, slots=True)
class FrameObservation:
    """One decoded image and its bag/header timestamp provenance."""

    topic: str
    msgtype: str
    bag_timestamp_ns: int
    header_timestamp_ns: int | None
    encoding: str
    width: int
    height: int
    values: Any
    diagnostic_codes: tuple[str, ...]
    # Deterministic source lineage.  Existing callers may omit these for
    # synthetic observations; real stream output always populates them.
    message_index: int | None = None
    frame_index: int | None = None
    sample_stride: int | None = None

    @property
    def source_message_index(self) -> int | None:
        return self.message_index

    @property
    def source_frame_index(self) -> int | None:
        return self.frame_index


@dataclass(frozen=True, slots=True)
class FrameIndexWindow:
    """One exact inclusive eleven-frame source-index window."""

    window_id: str
    start_frame_index: int
    end_frame_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*", self.window_id
        ) is None:
            raise ValueError("window_id must be a safe non-empty identifier")
        start = _integer(self.start_frame_index, "start_frame_index")
        end = _integer(self.end_frame_index, "end_frame_index")
        if start < 0 or end < 0:
            raise ValueError("frame window indices must be non-negative")
        if end < start:
            raise ValueError("end_frame_index must be greater than or equal to start_frame_index")
        if end - start != 10:
            raise ValueError("frame windows must contain exactly eleven inclusive frames")
        object.__setattr__(self, "start_frame_index", start)
        object.__setattr__(self, "end_frame_index", end)

    @property
    def anchor_frame_index(self) -> int:
        return (self.start_frame_index + self.end_frame_index) // 2


@dataclass(frozen=True, slots=True)
class WindowFrameObservation:
    """One decoded observation bound to its exact window and signed offset."""

    window_id: str
    offset: int
    observation: FrameObservation

    def __post_init__(self) -> None:
        if not isinstance(self.window_id, str) or not self.window_id:
            raise TypeError("window_id must be a non-empty string")
        offset = _integer(self.offset, "offset")
        if not -5 <= offset <= 5:
            raise ValueError("offset must be between -5 and 5")
        if not isinstance(self.observation, FrameObservation):
            raise TypeError("observation must be FrameObservation")
        if self.observation.frame_index is None:
            raise ValueError("window observations require a source frame index")
        if self.observation.sample_stride != 1:
            raise ValueError("window observations require sample_stride=1")
        object.__setattr__(self, "offset", offset)


def _integer(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return int(_index(value))
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None


def _validate_topics(topics: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(topics, tuple):
        raise TypeError("topics must be a tuple of topic strings")
    if not topics:
        raise ValueError("topics must contain at least one topic")
    if any(not isinstance(topic, str) or not topic.strip() for topic in topics):
        raise ValueError("topics must contain non-empty topic strings")
    if len(set(topics)) != len(topics):
        raise ValueError("topics must be unique")
    return topics


def _validate_bounds(
    start_ns: int | None,
    end_ns: int | None,
    stride: int,
) -> tuple[int | None, int | None, int]:
    start = None if start_ns is None else _integer(start_ns, "start_ns")
    end = None if end_ns is None else _integer(end_ns, "end_ns")
    if start is not None and end is not None and start > end:
        raise ValueError("start_ns must be less than or equal to end_ns")
    normalized_stride = _integer(stride, "stride")
    if normalized_stride <= 0:
        raise ValueError("stride must be a positive integer")
    return start, end, normalized_stride


def _validate_windows(windows: tuple[FrameIndexWindow, ...]) -> tuple[FrameIndexWindow, ...]:
    if not isinstance(windows, tuple):
        raise TypeError("windows must be a tuple of FrameIndexWindow values")
    if not windows:
        raise ValueError("windows must contain at least one frame window")
    if any(not isinstance(window, FrameIndexWindow) for window in windows):
        raise TypeError("windows must contain FrameIndexWindow values")
    window_ids = tuple(window.window_id for window in windows)
    if len(set(window_ids)) != len(window_ids):
        raise ValueError("window IDs must be unique")
    for previous, current in zip(windows, windows[1:], strict=False):
        if current.start_frame_index < previous.start_frame_index:
            raise ValueError("windows must remain in source order")
        if current.start_frame_index <= previous.end_frame_index:
            raise ValueError("frame windows must not overlap")
    return windows


def _message_parts(value: object) -> tuple[object, object, object]:
    if isinstance(value, tuple) and len(value) >= 3:
        return value[0], value[1], value[2]
    try:
        return value.connection, value.timestamp, value.rawdata
    except AttributeError as exc:
        raise TypeError("ROS reader message must provide connection, timestamp, and rawdata") from exc


def _reader_for(path: Path, reader_factory: ReaderFactory | None) -> ContextManager[object]:
    factory: object
    if reader_factory is not None:
        factory = reader_factory
    else:
        factory = _preview_ros.AnyReader
        if factory is None:
            raise RuntimeError("rosbags is not installed; install only the project [ros] optional group")
    if not callable(factory):
        raise TypeError("reader_factory must be callable")
    reader = factory((path,))  # type: ignore[operator]
    if not hasattr(reader, "__enter__") or not hasattr(reader, "__exit__"):
        raise TypeError("reader_factory must return a context manager")
    return reader  # type: ignore[return-value]


def _selected_connections(reader: object, topics: tuple[str, ...]) -> tuple[object, ...]:
    connections = tuple(getattr(reader, "connections", ()))
    by_topic: dict[str, list[object]] = {topic: [] for topic in topics}
    for connection in connections:
        topic = str(getattr(connection, "topic", ""))
        if topic in by_topic:
            by_topic[topic].append(connection)
    missing = [topic for topic in topics if not by_topic[topic]]
    if missing:
        raise ValueError(f"selected topic is absent from reader connections: {missing[0]}")
    ambiguous = [topic for topic in topics if len(by_topic[topic]) > 1]
    if ambiguous:
        raise ValueError(f"selected topic has multiple reader connections: {ambiguous[0]}")
    return tuple(by_topic[topic][0] for topic in topics)


def _header_timestamp(message: object) -> tuple[int | None, tuple[str, ...]]:
    try:
        return _preview_ros._header_timestamp_ns(message), ()
    except ValueError:
        return None, ("invalid_header_timestamp",)


def _decode_observation(
    reader: object,
    connection: object,
    timestamp_ns: int,
    rawdata: object,
) -> FrameObservation:
    topic = str(getattr(connection, "topic", ""))
    msgtype = str(getattr(connection, "msgtype", ""))
    message, trailer_ignored = deserialize_ros_message(reader, rawdata, msgtype)
    decoded = decode_ros_image(
        message,
        topic=topic,
        compressed=_preview_ros._image_message_kind(msgtype) == "compressed",
    )
    header_timestamp_ns, diagnostic_codes = _header_timestamp(message)
    if trailer_ignored:
        diagnostic_codes = diagnostic_codes + ("ros1_trailing_vendor_bytes_ignored",)
    return FrameObservation(
        topic=topic,
        msgtype=msgtype,
        bag_timestamp_ns=timestamp_ns,
        header_timestamp_ns=header_timestamp_ns,
        encoding=decoded.encoding,
        width=decoded.width,
        height=decoded.height,
        values=decoded.values,
        diagnostic_codes=diagnostic_codes,
    )


def iter_ros_frames(
    path: Path,
    topics: tuple[str, ...],
    *,
    start_ns: int | None = None,
    end_ns: int | None = None,
    stride: int = 1,
    reader_factory: ReaderFactory | None = None,
) -> Iterator[FrameObservation]:
    """Yield selected, decoded image messages within inclusive bag bounds.

    ``stride`` counts successful in-bounds selected image messages from zero;
    therefore the first eligible frame is always retained.  Timestamps must
    increase strictly for each selected topic.  All reader and decoder exits,
    including caller cancellation via ``close()``, pass through the source
    fingerprint gate.
    """

    selected_topics = _validate_topics(topics)
    start, end, normalized_stride = _validate_bounds(start_ns, end_ns, stride)
    source = Path(path)
    before = fingerprint_file(source)
    try:
        with _reader_for(source, reader_factory) as reader:
            selected = _selected_connections(reader, selected_topics)
            selected_ids = {id(connection) for connection in selected}
            previous_by_topic: dict[str, int] = {}
            eligible_index = 0
            frame_index_by_topic: dict[str, int] = {}
            messages = getattr(reader, "messages", None)
            if not callable(messages):
                raise RuntimeError("rosbags reader exposes no messages method")
            for message_index, item in enumerate(messages(connections=selected)):
                connection, timestamp_value, rawdata = _message_parts(item)
                timestamp_ns = _integer(timestamp_value, "bag timestamp")
                if end is not None and timestamp_ns > end:
                    break
                topic = str(getattr(connection, "topic", ""))
                if id(connection) not in selected_ids or topic not in selected_topics:
                    continue
                frame_index = frame_index_by_topic.get(topic, 0)
                frame_index_by_topic[topic] = frame_index + 1
                previous = previous_by_topic.get(topic)
                if previous is not None and timestamp_ns <= previous:
                    raise ValueError(
                        "timestamp_nonmonotonic: bag timestamps must be strictly increasing "
                        f"for topic {topic} ({timestamp_ns} <= {previous})"
                    )
                previous_by_topic[topic] = timestamp_ns
                if start is not None and timestamp_ns < start:
                    continue
                include = eligible_index % normalized_stride == 0
                eligible_index += 1
                if include:
                    observation = _decode_observation(reader, connection, timestamp_ns, rawdata)
                    observation = FrameObservation(
                        topic=observation.topic,
                        msgtype=observation.msgtype,
                        bag_timestamp_ns=observation.bag_timestamp_ns,
                        header_timestamp_ns=observation.header_timestamp_ns,
                        encoding=observation.encoding,
                        width=observation.width,
                        height=observation.height,
                        values=observation.values,
                        diagnostic_codes=observation.diagnostic_codes,
                        message_index=message_index,
                        frame_index=frame_index,
                        sample_stride=normalized_stride,
                    )
                    yield observation
    finally:
        verify_unchanged(before, fingerprint_file(source))


def iter_ros_frame_windows(
    path: Path,
    topic: str,
    windows: tuple[FrameIndexWindow, ...],
    *,
    reader_factory: ReaderFactory | None = None,
) -> Iterator[WindowFrameObservation]:
    """Yield exact source-index windows while decoding target frames only.

    Windows remain in caller evidence order and must be non-overlapping.  The
    selected RGB connection is scanned once, source indices are counted before
    decode, and iteration stops immediately after the largest requested index.
    Every exit passes through the same before/after source fingerprint gate as
    :func:`iter_ros_frames`.
    """

    if not isinstance(topic, str) or not topic.strip():
        raise ValueError("topic must be a non-empty topic string")
    selected_windows = _validate_windows(windows)
    targets = {
        frame_index: (window.window_id, frame_index - window.anchor_frame_index)
        for window in selected_windows
        for frame_index in range(window.start_frame_index, window.end_frame_index + 1)
    }
    largest_target = selected_windows[-1].end_frame_index
    expected_by_window = {
        window.window_id: tuple(range(window.start_frame_index, window.end_frame_index + 1))
        for window in selected_windows
    }
    observed_by_window: dict[str, list[int]] = {
        window.window_id: [] for window in selected_windows
    }
    source = Path(path)
    before = fingerprint_file(source)
    try:
        with _reader_for(source, reader_factory) as reader:
            selected = _selected_connections(reader, (topic,))
            selected_connection = selected[0]
            messages = getattr(reader, "messages", None)
            if not callable(messages):
                raise RuntimeError("rosbags reader exposes no messages method")
            previous_timestamp: int | None = None
            source_frame_index = 0
            for message_index, item in enumerate(messages(connections=selected)):
                connection, timestamp_value, rawdata = _message_parts(item)
                if id(connection) != id(selected_connection) or str(
                    getattr(connection, "topic", "")
                ) != topic:
                    continue
                timestamp_ns = _integer(timestamp_value, "bag timestamp")
                if previous_timestamp is not None and timestamp_ns <= previous_timestamp:
                    raise ValueError(
                        "timestamp_nonmonotonic: bag timestamps must be strictly increasing "
                        f"for topic {topic} ({timestamp_ns} <= {previous_timestamp})"
                    )
                previous_timestamp = timestamp_ns
                target = targets.get(source_frame_index)
                if target is not None:
                    window_id, offset = target
                    observation = _decode_observation(
                        reader,
                        connection,
                        timestamp_ns,
                        rawdata,
                    )
                    observation = FrameObservation(
                        topic=observation.topic,
                        msgtype=observation.msgtype,
                        bag_timestamp_ns=observation.bag_timestamp_ns,
                        header_timestamp_ns=observation.header_timestamp_ns,
                        encoding=observation.encoding,
                        width=observation.width,
                        height=observation.height,
                        values=observation.values,
                        diagnostic_codes=observation.diagnostic_codes,
                        message_index=message_index,
                        frame_index=source_frame_index,
                        sample_stride=1,
                    )
                    observed_by_window[window_id].append(source_frame_index)
                    yield WindowFrameObservation(
                        window_id=window_id,
                        offset=offset,
                        observation=observation,
                    )
                if source_frame_index >= largest_target:
                    break
                source_frame_index += 1
        for window in selected_windows:
            if tuple(observed_by_window[window.window_id]) != expected_by_window[window.window_id]:
                raise ValueError(f"source window is incomplete: {window.window_id}")
    finally:
        verify_unchanged(before, fingerprint_file(source))


__all__ = [
    "FrameIndexWindow",
    "FrameObservation",
    "ReaderFactory",
    "SelectedTopics",
    "WindowFrameObservation",
    "iter_ros_frame_windows",
    "iter_ros_frames",
]
