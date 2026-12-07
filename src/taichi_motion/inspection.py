"""Evidence-first, read-only inspection transaction orchestration."""

from __future__ import annotations

from datetime import UTC, datetime
import importlib.metadata
import json
from pathlib import Path
import re
from typing import Any

from .classify import classify
from .config import DataConfig, load_data_config
from .fingerprint import FileFingerprint, fingerprint_file, verify_unchanged
from .models import (
    CalibrationInfo,
    ConnectionInfo,
    Diagnostic,
    FormatKind,
    InspectionResult,
    RawProbe,
    StreamInfo,
)
from .raw_probe import probe_file
from .reporting import inspection_to_dict, write_inspection_reports
from .run_paths import allocate_run_dir


def inspect_ros1(path: Path) -> object:
    """Lazily import and invoke the optional ROS structural adapter."""

    from .ros_backend import inspect_ros1 as implementation

    return implementation(path)


def validate_realsense(path: Path) -> object:
    """Lazily import and invoke the optional RealSense metadata adapter."""

    from .realsense_backend import validate_realsense as implementation

    return implementation(path)


def _json_value(value: Any) -> Any:
    """Serialize dataclasses/enums/paths used in raw run evidence."""

    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value") and value.__class__.__name__ not in {
        "FileFingerprint",
        "RawProbe",
    }:
        enum_value = getattr(value, "value", None)
        if isinstance(enum_value, (str, int, float, bool)) or enum_value is None:
            return enum_value
    if hasattr(value, "__dataclass_fields__"):
        return {
            key: _json_value(getattr(value, key))
            for key in value.__dataclass_fields__  # type: ignore[attr-defined]
        }
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    # Test doubles and optional backends may return lightweight object-shaped
    # records instead of dataclasses.  Preserve their normalized attributes;
    # never attempt to serialize arbitrary SDK internals or bytes.
    known_attributes = (
        "connections",
        "timing",
        "diagnostics",
        "streams",
        "calibration",
        "device_info",
        "start_ns",
        "end_ns",
        "duration_s",
        "message_count",
    )
    attributes = {
        name: _json_value(getattr(value, name))
        for name in known_attributes
        if hasattr(value, name)
    }
    if attributes:
        return attributes
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{id(value)}.tmp")
    try:
        temporary.write_text(
            json.dumps(_json_value(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


class _RunLogger:
    """Tiny JSON-lines logger shared by the console and one run directory."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, name: str, **fields: object) -> None:
        record: dict[str, object] = {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="microseconds").replace(
                "+00:00", "Z"
            ),
            "event": name,
            **fields,
        }
        line = json.dumps(_json_value(record), ensure_ascii=False, sort_keys=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        print(line, flush=True)


def _diagnostic(
    code: str,
    message: str,
    source: Path,
    *,
    severity: str = "warning",
    backend: str | None = None,
) -> Diagnostic:
    return Diagnostic(
        code=code,
        severity=severity,
        message=message,
        backend=backend,
        source=str(source),
    )


def _backend_version(distribution: str, module: object | None = None) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        if module is not None:
            version = getattr(module, "__version__", None)
            return str(version) if version else None
    except Exception:
        return None
    return None


def _timing_from_ros(ros_result: object) -> tuple[int | None, int | None, float | None]:
    timing = getattr(ros_result, "timing", None)
    if timing is None:
        return None, None, None
    start = getattr(timing, "start_ns", None)
    end = getattr(timing, "end_ns", None)
    count = getattr(timing, "message_count", None)
    if count == 0:
        return None, None, None
    start_ns = int(start) if start is not None else None
    end_ns = int(end) if end is not None else None
    duration = getattr(timing, "duration_s", None)
    return start_ns, end_ns, float(duration) if duration is not None else None


def _is_image_connection(connection: ConnectionInfo) -> bool:
    message_name = connection.msgtype.lower().split("/")[-1]
    return message_name in {"image", "compressedimage"}


def _connection_has_usable_frame(connection: ConnectionInfo) -> bool:
    """Require a positive frame count and a non-inverted timestamp range."""

    if connection.count <= 0:
        return False
    if connection.start_ns is None or connection.end_ns is None:
        return False
    return connection.end_ns >= connection.start_ns


def _stream_has_usable_frame(stream: StreamInfo) -> bool:
    if stream.frame_count <= 0:
        return False
    if stream.start_ns is None or stream.end_ns is None:
        return False
    return stream.end_ns >= stream.start_ns


def _deduplicate_diagnostics(
    diagnostics: tuple[Diagnostic, ...] | list[Diagnostic],
) -> tuple[Diagnostic, ...]:
    """Keep one copy of each identical normalized diagnostic."""

    values: list[Diagnostic] = []
    seen: set[Diagnostic] = set()
    for diagnostic in diagnostics:
        if diagnostic not in seen:
            seen.add(diagnostic)
            values.append(diagnostic)
    return tuple(values)


def _normal_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _stream_match_score(stream: StreamInfo, connection: ConnectionInfo) -> int:
    """Score a ROS image topic against a RealSense profile without guessing."""

    if not _is_image_connection(connection):
        return -1
    topic = connection.topic.lower()
    topic_token = _normal_token(topic)
    kind = _normal_token(stream.kind)
    source = _normal_token(stream.source)
    score = 0
    if kind and kind in topic_token:
        score += 2
    if source and source != kind and source in topic_token:
        score += 2
    if "/image/data" in topic or "/image_raw" in topic:
        score += 1
    # RealSense ROS topics conventionally expose the profile name as
    # ``<Kind>_<index>``.  A profile without an index remains matchable when
    # exactly one candidate survives the kind/source checks.
    if kind and re.search(rf"/{re.escape(kind)}_[0-9]+(?:/|$)", topic, re.IGNORECASE):
        score += 1
    return score


def _merge_realsense_streams(
    streams: tuple[StreamInfo, ...],
    connections: tuple[ConnectionInfo, ...],
    diagnostics: tuple[Diagnostic, ...],
    source: Path,
) -> tuple[tuple[StreamInfo, ...], tuple[Diagnostic, ...]]:
    """Attach structural ROS timing/counts to matching SDK stream profiles."""

    image_connections = tuple(
        connection
        for connection in connections
        if _is_image_connection(connection) and _connection_has_usable_frame(connection)
    )
    merged: list[StreamInfo] = []
    unmatched: list[tuple[StreamInfo, tuple[str, ...]]] = []
    reserved_connections: set[int] = set()
    for stream in streams:
        scored = sorted(
            (
                (_stream_match_score(stream, connection), index, connection)
                for index, connection in enumerate(image_connections)
                if index not in reserved_connections
            ),
            key=lambda item: (-item[0], item[2].topic, item[1]),
        )
        best_score = scored[0][0] if scored else -1
        top_candidates = [item for item in scored if item[0] == best_score]
        if best_score < 3 or len(top_candidates) != 1:
            merged.append(stream)
            unmatched.append(
                (
                    stream,
                    tuple(item[2].topic for item in top_candidates) if best_score >= 3 else (),
                )
            )
            continue
        _, connection_index, connection = scored[0]
        reserved_connections.add(connection_index)
        # The only normalized rate field on StreamInfo is ``fps``.  Structural
        # timing is the measured value; retain the SDK profile value only when
        # no rate can be derived from the structural timestamps.
        merged.append(
            StreamInfo(
                kind=stream.kind,
                source=stream.source,
                width=stream.width,
                height=stream.height,
                encoding=stream.encoding,
                pixel_format=stream.pixel_format,
                fps=connection.rate_hz if connection.rate_hz is not None else stream.fps,
                frame_count=connection.count,
                start_ns=connection.start_ns,
                end_ns=connection.end_ns,
            )
        )

    retained = tuple(
        diagnostic
        for diagnostic in diagnostics
        if diagnostic.code != "frame_metadata_unavailable"
    )
    if unmatched:
        retained += tuple(
            _diagnostic(
                "frame_metadata_unavailable",
                (
                    f"ambiguous structural ROS image connections matched RealSense profile "
                    f"{stream.kind}/{stream.source}; equally scored candidates: "
                    f"{', '.join(candidates)}; frame count and timestamp bounds remain unavailable"
                    if candidates
                    else f"no unique structural ROS image connection matched RealSense profile "
                    f"{stream.kind}/{stream.source}; frame count and timestamp bounds remain unavailable"
                ),
                source,
                backend="pyrealsense2",
            )
            for stream, candidates in unmatched
        )
    return tuple(merged), _deduplicate_diagnostics(retained)


def _append_decision_diagnostics(
    diagnostics: list[Diagnostic],
    conflicts: tuple[str, ...],
    source: Path,
) -> None:
    for conflict in conflicts:
        diagnostic = _diagnostic("classification_conflict", conflict, source)
        if diagnostic not in diagnostics:
            diagnostics.append(diagnostic)


def _run_base(config: DataConfig) -> Path:
    # Output roots are validated beneath the project; keeping raw evidence in
    # an ignored child avoids ever writing beside the configured source bag.
    return config.output_root / "inspection_runs"


def _write_raw_evidence(
    run_dir: Path,
    *,
    source_before: FileFingerprint,
    probe: RawProbe,
    initial_decision: object,
    final_decision: object,
    ros_result: object | None,
    realsense_result: object | None,
    diagnostics: tuple[Diagnostic, ...] = (),
    source_after: FileFingerprint | None = None,
    unchanged_verified: bool = False,
) -> None:
    payload = {
        "run_id": run_dir.name,
        "source_before": source_before,
        "source_after": source_after,
        "unchanged_verified": unchanged_verified,
        "probe": probe,
        "initial_decision": initial_decision,
        "final_decision": final_decision,
        "ros": ros_result,
        "realsense": realsense_result,
        "diagnostics": diagnostics,
    }
    _write_json(run_dir / "inspection_evidence.json", payload)


def run_inspection(config_path: Path) -> InspectionResult:
    """Run one immutable-source inspection and publish canonical reports."""

    config_file = Path(config_path)
    config = load_data_config(config_file)
    run_dir = allocate_run_dir(_run_base(config), "inspection")
    logger = _RunLogger(run_dir / "inspection.log")
    logger.event("inspection_started", config=str(config_file), source=str(config.source_bag))

    source_before = fingerprint_file(config.source_bag)
    logger.event("source_fingerprinted", sha256=source_before.sha256, size_bytes=source_before.size_bytes)

    raw_probe = probe_file(config.source_bag)
    initial_decision = classify(raw_probe)
    logger.event(
        "raw_probe_completed",
        magic=raw_probe.magic,
        bytes_sampled=raw_probe.bytes_sampled,
        strings=list(raw_probe.strings),
        detected_format=initial_decision.kind.value,
        confidence=initial_decision.confidence,
    )

    diagnostics: list[Diagnostic] = []
    _append_decision_diagnostics(diagnostics, initial_decision.conflicts, config.source_bag)
    ros_result: object | None = None
    realsense_result: object | None = None
    connections: tuple[ConnectionInfo, ...] = ()
    streams: tuple[StreamInfo, ...] = ()
    calibration = CalibrationInfo(intrinsics=(), extrinsics=(), depth_scale=None)
    backend: str | None = None
    backend_version: str | None = None
    start_ns: int | None = None
    end_ns: int | None = None
    duration_s: float | None = None

    # A ROS1 header establishes ancestry even when bounded vendor strings make
    # the first decision medium-confidence RealSense.  Structural enumeration
    # is the evidence gate that upgrades that provisional decision to high
    # confidence and supplies the counts/timing used by the final report.
    if raw_probe.magic == "#ROSBAG V2.0":
        backend = "rosbags"
        backend_version = _backend_version("rosbags")
        try:
            ros_result = inspect_ros1(config.source_bag)
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "backend_failed",
                    f"ROS structural inspection failed: {exc}",
                    config.source_bag,
                    severity="error",
                    backend="rosbags",
                )
            )
        else:
            connections = tuple(getattr(ros_result, "connections", ()))
            diagnostics.extend(tuple(getattr(ros_result, "diagnostics", ())))
            start_ns, end_ns, duration_s = _timing_from_ros(ros_result)
            logger.event(
                "ros_structure_completed",
                connection_count=len(connections),
                diagnostic_count=len(getattr(ros_result, "diagnostics", ())),
            )

    final_decision = classify(raw_probe, connections)
    _append_decision_diagnostics(diagnostics, final_decision.conflicts, config.source_bag)
    logger.event(
        "classification_completed",
        detected_format=final_decision.kind.value,
        confidence=final_decision.confidence,
        reasons=list(final_decision.reasons),
        conflicts=list(final_decision.conflicts),
    )

    if final_decision.kind is FormatKind.REALSENSE and final_decision.confidence == "high":
        try:
            realsense_result = validate_realsense(config.source_bag)
        except Exception as exc:
            diagnostics.append(
                _diagnostic(
                    "backend_failed",
                    f"RealSense validation failed: {exc}",
                    config.source_bag,
                    severity="error",
                    backend="pyrealsense2",
                )
            )
        else:
            streams = tuple(getattr(realsense_result, "streams", ()))
            calibration = getattr(
                realsense_result,
                "calibration",
                CalibrationInfo(intrinsics=(), extrinsics=(), depth_scale=None),
            )
            rs_diagnostics = tuple(getattr(realsense_result, "diagnostics", ()))
            streams, rs_diagnostics = _merge_realsense_streams(
                streams,
                connections,
                rs_diagnostics,
                config.source_bag,
            )
            diagnostics.extend(rs_diagnostics)
            backend = "pyrealsense2"
            backend_version = _backend_version("pyrealsense2")
            logger.event(
                "realsense_validation_completed",
                stream_count=len(streams),
                diagnostic_count=len(rs_diagnostics),
            )

    if final_decision.kind is FormatKind.UNKNOWN:
        diagnostics.append(
            _diagnostic(
                "unsupported_format",
                "bounded evidence did not establish a supported recording format; no extraction backend was attempted",
                config.source_bag,
            )
        )
    elif final_decision.kind is FormatKind.ROS1_CONTAINER:
        diagnostics.append(
            _diagnostic(
                "ambiguous_format",
                "ROS1 container ancestry was observed but no topic/type/vendor evidence established a supported stream format",
                config.source_bag,
            )
        )
    elif final_decision.confidence != "high":
        diagnostics.append(
            _diagnostic(
                "ambiguous_format",
                f"format evidence remained {final_decision.confidence}-confidence; preview extraction is disabled",
                config.source_bag,
            )
        )

    preview_eligible = False
    if final_decision.kind is FormatKind.GENERIC_ROS1 and final_decision.confidence == "high":
        preview_eligible = any(
            _is_image_connection(connection) and _connection_has_usable_frame(connection)
            for connection in connections
        ) and not any(diagnostic.severity == "error" for diagnostic in diagnostics)
    elif final_decision.kind is FormatKind.REALSENSE and final_decision.confidence == "high":
        preview_eligible = bool(streams) and all(
            _stream_has_usable_frame(stream) for stream in streams
        ) and not any(diagnostic.severity == "error" for diagnostic in diagnostics)

    _write_raw_evidence(
        run_dir,
        source_before=source_before,
        probe=raw_probe,
        initial_decision=initial_decision,
        final_decision=final_decision,
        ros_result=ros_result,
        realsense_result=realsense_result,
        diagnostics=_deduplicate_diagnostics(diagnostics),
    )

    source_after = fingerprint_file(config.source_bag)
    try:
        verify_unchanged(source_before, source_after)
    except RuntimeError as exc:
        mismatch = _diagnostic(
            "source_fingerprint_mismatch",
            "source fingerprint changed: "
            f"before sha256={source_before.sha256}, size_bytes={source_before.size_bytes}; "
            f"after sha256={source_after.sha256}, size_bytes={source_after.size_bytes}; {exc}",
            config.source_bag,
            severity="error",
        )
        diagnostics = list(_deduplicate_diagnostics([*diagnostics, mismatch]))
        _write_raw_evidence(
            run_dir,
            source_before=source_before,
            probe=raw_probe,
            initial_decision=initial_decision,
            final_decision=final_decision,
            ros_result=ros_result,
            realsense_result=realsense_result,
            diagnostics=tuple(diagnostics),
            source_after=source_after,
            unchanged_verified=False,
        )
        logger.event(
            "source_verification_failed",
            before_sha256=source_before.sha256,
            after_sha256=source_after.sha256,
            diagnostic=mismatch.message,
        )
        raise
    _write_raw_evidence(
        run_dir,
        source_before=source_before,
        probe=raw_probe,
        initial_decision=initial_decision,
        final_decision=final_decision,
        ros_result=ros_result,
        realsense_result=realsense_result,
        diagnostics=_deduplicate_diagnostics(diagnostics),
        source_after=source_after,
        unchanged_verified=True,
    )
    logger.event("source_verified_unchanged", sha256=source_after.sha256)

    result = InspectionResult(
        source=source_after,
        detected_format=final_decision.kind.value,
        confidence=final_decision.confidence,
        reasons=final_decision.reasons,
        backend=backend,
        backend_version=backend_version,
        start_ns=start_ns,
        end_ns=end_ns,
        duration_s=duration_s,
        connections=connections,
        streams=streams,
        calibration=calibration,
        diagnostics=_deduplicate_diagnostics(diagnostics),
        preview_eligible=preview_eligible,
    )
    _write_json(run_dir / "normalized_result.json", inspection_to_dict(result))
    write_inspection_reports(
        result,
        config.report_root / "bag_inspection.json",
        config.report_root / "bag_inspection.md",
    )
    logger.event(
        "inspection_published",
        report_json=str(config.report_root / "bag_inspection.json"),
        report_markdown=str(config.report_root / "bag_inspection.md"),
        preview_eligible=preview_eligible,
    )
    return result


__all__ = ["run_inspection"]
