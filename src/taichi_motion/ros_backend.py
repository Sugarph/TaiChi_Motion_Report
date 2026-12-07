"""Read-only structural inspection for ROS1 bags.

The structural pass deliberately consumes only the connection and timestamp
metadata yielded by :mod:`rosbags`.  Message bytes are received so the reader
can advance through the bag, but they are never passed to ``deserialize``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .models import ConnectionInfo, Diagnostic

try:  # The dependency is optional until ROS evidence gates this backend.
    from rosbags.highlevel import AnyReader
except ImportError:  # pragma: no cover - exercised only without the optional extra
    AnyReader = None  # type: ignore[assignment,misc]

try:  # The low-level reader is the metadata-only fallback for missing msgdefs.
    from rosbags.rosbag1 import Reader
except ImportError:  # pragma: no cover - exercised only without the optional extra
    Reader = None  # type: ignore[assignment,misc]



_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class RosTiming:
    """Global timestamp range and message count for one ROS recording."""

    start_ns: int
    end_ns: int
    duration_s: float
    message_count: int


@dataclass(frozen=True, slots=True)
class RosInspection:
    """Normalized structural observations from a ROS1 recording."""

    connections: tuple[ConnectionInfo, ...]
    timing: RosTiming
    diagnostics: tuple[Diagnostic, ...]


@dataclass(slots=True)
class _TimingAccumulator:
    count: int = 0
    start_ns: int | None = None
    end_ns: int | None = None

    def add(self, timestamp_ns: int) -> None:
        self.count += 1
        if self.start_ns is None or timestamp_ns < self.start_ns:
            self.start_ns = timestamp_ns
        if self.end_ns is None or timestamp_ns > self.end_ns:
            self.end_ns = timestamp_ns


def _rate_hz(count: int, start_ns: int | None, end_ns: int | None) -> float | None:
    """Derive frequency from the number of intervals over timestamp span."""

    if count < 2 or start_ns is None or end_ns is None:
        return None
    span_ns = end_ns - start_ns
    if span_ns <= 0:
        return None
    return (count - 1) / (span_ns / _NANOSECONDS_PER_SECOND)


def summarize_connection(
    topic: str,
    msgtype: str,
    timestamps: Iterable[int],
) -> ConnectionInfo:
    """Summarize one topic from its message timestamps.

    ``timestamps`` is consumed once.  The start/end range is the minimum and
    maximum observed timestamp, so an out-of-order stream still receives a
    truthful span and rate rather than relying on iteration order.
    """

    timing = _TimingAccumulator()
    for value in timestamps:
        timing.add(int(value))
    return ConnectionInfo(
        topic=str(topic),
        msgtype=str(msgtype),
        count=timing.count,
        start_ns=timing.start_ns,
        end_ns=timing.end_ns,
        rate_hz=_rate_hz(timing.count, timing.start_ns, timing.end_ns),
    )


def _diagnostic(
    code: str,
    message: str,
    path: Path,
    *,
    severity: str = "warning",
    timestamp_ns: int | None = None,
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=severity,
        message=message,
        backend="rosbags",
        source=str(path),
        timestamp_ns=timestamp_ns,
    )


def _numeric_connection_id(connection: object) -> int | None:
    """Return a connection ID only when it is an unambiguous numeric value."""

    identifier = getattr(connection, "id", None)
    if isinstance(identifier, bool) or not isinstance(identifier, int):
        return None
    return identifier


def _connection_text(connection: object) -> tuple[str, str]:
    topic = str(getattr(connection, "topic", ""))
    msgtype = str(getattr(connection, "msgtype", ""))
    return topic, msgtype


def _message_parts(message: object) -> tuple[object, object, object]:
    """Extract ``connection``, timestamp, and raw bytes from AnyReader output.

    rosbags 0.10+ yields a tuple.  A small object-shaped form is accepted as a
    convenience for metadata-only fixtures and keeps the backend independent
    of a particular rosbags minor release.
    """

    if isinstance(message, tuple) and len(message) >= 2:
        connection, timestamp = message[0], message[1]
        rawdata = message[2] if len(message) > 2 else None
        return connection, timestamp, rawdata
    try:
        return message.connection, message.timestamp, message.rawdata
    except AttributeError as exc:
        raise TypeError("rosbags message must provide connection and timestamp") from exc


def _normalize_msgtype(msgtype: str) -> str:
    """Normalize ROS1 ``package/Type`` to rosbags' ``package/msg/Type`` form."""

    parts = str(msgtype).strip().lstrip("/").split("/")
    if len(parts) == 2:
        parts.insert(1, "msg")
    return "/".join(parts)


def _reader_typestore_types(reader: object) -> frozenset[str]:
    """Return exact normalized type names exposed by a reader typestore."""

    typestore = getattr(reader, "typestore", None)
    if typestore is None:
        return frozenset()
    names: set[str] = set()
    for attribute in ("fielddefs", "types"):
        values = getattr(typestore, attribute, {})
        if hasattr(values, "keys"):
            names.update(_normalize_msgtype(value) for value in values.keys())
    return frozenset(names)


def _has_usable_definition(connection: object, reader: object) -> bool:
    """Require embedded definitions or exact reader typestore evidence.

    A missing embedded definition is not inferred from the package name.  Only
    an exact normalized type present in the reader's typestore is accepted.
    """

    msgdef = getattr(connection, "msgdef", None)
    fmt = getattr(msgdef, "format", None)
    if msgdef is not None and fmt is not None:
        value = getattr(fmt, "value", fmt)
        if value != 0 and str(fmt).upper().split(".")[-1] != "NONE":
            data = getattr(msgdef, "data", None)
            return data is None or bool(str(data).strip())
    elif msgdef is not None and getattr(msgdef, "data", ""):
        return True

    _, msgtype = _connection_text(connection)
    return _normalize_msgtype(msgtype) in _reader_typestore_types(reader)


def _unsupported_type_diagnostic(
    connection: object,
    path: Path,
    reader: object,
) -> Diagnostic | None:
    if _has_usable_definition(connection, reader):
        return None
    topic, msgtype = _connection_text(connection)
    return _diagnostic(
        "unsupported_message_type",
        f"message definition unavailable; structural metadata retained without deserialization: "
        f"{topic} ({msgtype})",
        path,
    )


def _empty_timing() -> RosTiming:
    return RosTiming(start_ns=0, end_ns=0, duration_s=0.0, message_count=0)


def _global_timing(accumulator: _TimingAccumulator) -> RosTiming:
    if accumulator.count == 0 or accumulator.start_ns is None or accumulator.end_ns is None:
        return _empty_timing()
    return RosTiming(
        start_ns=accumulator.start_ns,
        end_ns=accumulator.end_ns,
        duration_s=(accumulator.end_ns - accumulator.start_ns) / _NANOSECONDS_PER_SECOND,
        message_count=accumulator.count,
    )


def _append_diagnostic_once(
    diagnostics: list[Diagnostic],
    seen: set[tuple[str, str]],
    diagnostic: Diagnostic,
) -> None:
    key = (diagnostic.code, diagnostic.message)
    if key not in seen:
        seen.add(key)
        diagnostics.append(diagnostic)


def _enumerate_reader(reader: object, bag_path: Path) -> RosInspection:
    """Enumerate one open reader using object identity for attribution."""

    diagnostics: list[Diagnostic] = []
    seen_diagnostics: set[tuple[str, str]] = set()
    raw_connections = tuple(getattr(reader, "connections", ()))
    states: dict[int, _TimingAccumulator] = {}
    connection_by_identity: dict[int, object] = {}
    connections_by_numeric_id: dict[int, list[int]] = {}

    for connection in raw_connections:
        identity = id(connection)
        if identity in connection_by_identity:
            _append_diagnostic_once(
                diagnostics,
                seen_diagnostics,
                _diagnostic(
                    "duplicate_connection_object",
                    "the reader exposed the same connection object more than once; "
                    "duplicate entries share one count",
                    bag_path,
                ),
            )
            continue
        connection_by_identity[identity] = connection
        states[identity] = _TimingAccumulator()
        numeric_id = _numeric_connection_id(connection)
        if numeric_id is not None:
            connections_by_numeric_id.setdefault(numeric_id, []).append(identity)
        unsupported = _unsupported_type_diagnostic(connection, bag_path, reader)
        if unsupported is not None:
            _append_diagnostic_once(diagnostics, seen_diagnostics, unsupported)

    for numeric_id, identities in connections_by_numeric_id.items():
        if len(identities) > 1:
            topics = ", ".join(
                _connection_text(connection_by_identity[identity])[0]
                for identity in identities
            )
            _append_diagnostic_once(
                diagnostics,
                seen_diagnostics,
                _diagnostic(
                    "duplicate_connection_id",
                    f"numeric connection id {numeric_id} is shared by topics: {topics}; "
                    "messages are attributed by object identity",
                    bag_path,
                ),
            )

    def resolve_connection(connection: object) -> int | None:
        identity = id(connection)
        if identity in states:
            return identity
        numeric_id = _numeric_connection_id(connection)
        if numeric_id is not None:
            candidates = connections_by_numeric_id.get(numeric_id, [])
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                _append_diagnostic_once(
                    diagnostics,
                    seen_diagnostics,
                    _diagnostic(
                        "ambiguous_connection_id",
                        f"message connection id {numeric_id} matches multiple reader connections; "
                        "message was not assigned to a topic",
                        bag_path,
                    ),
                )
                return None
        topic, msgtype = _connection_text(connection)
        _append_diagnostic_once(
            diagnostics,
            seen_diagnostics,
            _diagnostic(
                "unknown_connection",
                f"message referenced an unknown connection; not assigned: {topic} ({msgtype})",
                bag_path,
            ),
        )
        return None

    global_state = _TimingAccumulator()
    try:
        messages = reader.messages(raw_connections)
        for message in messages:
            try:
                connection, timestamp_value, _rawdata = _message_parts(message)
                timestamp_ns = int(timestamp_value)
            except (TypeError, ValueError, OverflowError) as exc:
                _append_diagnostic_once(
                    diagnostics,
                    seen_diagnostics,
                    _diagnostic(
                        "invalid_timestamp",
                        f"could not read message timestamp: {exc}",
                        bag_path,
                    ),
                )
                continue

            global_state.add(timestamp_ns)
            identity = resolve_connection(connection)
            if identity is not None:
                states[identity].add(timestamp_ns)
    except Exception as exc:  # reader errors are reportable observations
        _append_diagnostic_once(
            diagnostics,
            seen_diagnostics,
            _diagnostic(
                "message_stream_failed",
                f"could not enumerate message metadata: {exc}",
                bag_path,
                severity="error",
            ),
        )

    summaries: list[ConnectionInfo] = []
    for identity, connection in connection_by_identity.items():
        state = states[identity]
        topic, msgtype = _connection_text(connection)
        summaries.append(
            ConnectionInfo(
                topic=topic,
                msgtype=msgtype,
                count=state.count,
                start_ns=state.start_ns,
                end_ns=state.end_ns,
                rate_hz=_rate_hz(state.count, state.start_ns, state.end_ns),
            )
        )
    summaries.sort(key=lambda item: (item.topic, item.msgtype))
    return RosInspection(
        connections=tuple(summaries),
        timing=_global_timing(global_state),
        diagnostics=tuple(diagnostics),
    )


def _with_diagnostic(result: RosInspection, diagnostic: Diagnostic) -> RosInspection:
    return RosInspection(
        connections=result.connections,
        timing=result.timing,
        diagnostics=(diagnostic, *result.diagnostics),
    )


def inspect_ros1(path: Path) -> RosInspection:
    """Enumerate ROS1 connections and timestamp metadata without decoding data.

    The source path is opened by ``rosbags`` in read-only mode.  If high-level
    typestore registration fails before connections can be enumerated, a
    low-level ROS1 reader is attempted so topic/type/count/timestamp metadata
    remains available without deserialization.
    """

    bag_path = Path(path)
    if AnyReader is None:
        return RosInspection(
            connections=(),
            timing=_empty_timing(),
            diagnostics=(
                _diagnostic(
                    "backend_unavailable",
                    "rosbags is not installed; install only the project [ros] optional group",
                    bag_path,
                    severity="error",
                ),
            ),
        )

    try:
        reader_context = AnyReader((bag_path,))
        with reader_context as reader:
            return _enumerate_reader(reader, bag_path)
    except Exception as exc:
        high_level_diagnostic = _diagnostic(
            "backend_open_failed",
            f"could not open ROS1 bag structurally with AnyReader: {exc}",
            bag_path,
            severity="error",
        )

    if Reader is None:
        return RosInspection(
            connections=(),
            timing=_empty_timing(),
            diagnostics=(high_level_diagnostic,)
        )

    try:
        with Reader(bag_path) as reader:
            return _with_diagnostic(_enumerate_reader(reader, bag_path), high_level_diagnostic)
    except Exception as exc:
        fallback_diagnostic = _diagnostic(
            "fallback_open_failed",
            f"could not enumerate ROS1 metadata with low-level Reader: {exc}",
            bag_path,
            severity="error",
        )
        return RosInspection(
            connections=(),
            timing=_empty_timing(),
            diagnostics=(high_level_diagnostic, fallback_diagnostic),
        )


__all__ = ["RosInspection", "RosTiming", "inspect_ros1", "summarize_connection"]
