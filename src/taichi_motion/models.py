"""Format-neutral value objects used by bag inspection stages."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .fingerprint import FileFingerprint


class FormatKind(str, Enum):
    """Supported evidence-level recording classifications."""

    UNKNOWN = "unknown"
    ROS1_CONTAINER = "ros1_container"
    GENERIC_ROS1 = "generic_ros1"
    REALSENSE = "realsense"
    ROS2_RELATED = "ros2_related"


@dataclass(frozen=True, slots=True)
class RawProbe:
    """Bounded byte evidence collected from a source file."""

    magic: str | None
    bytes_sampled: int
    strings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ConnectionInfo:
    """Normalized metadata for one recorded topic/connection."""

    topic: str
    msgtype: str
    count: int
    start_ns: int | None = None
    end_ns: int | None = None
    rate_hz: float | None = None


@dataclass(frozen=True, slots=True)
class StreamInfo:
    """Normalized metadata for one media or sensor stream."""

    kind: str
    source: str
    width: int | None
    height: int | None
    encoding: str | None
    pixel_format: str | None
    fps: float | None
    frame_count: int
    start_ns: int | None
    end_ns: int | None


@dataclass(frozen=True, slots=True)
class CalibrationInfo:
    """Calibration observations, retained as structured backend dictionaries."""

    intrinsics: tuple[dict[str, object], ...]
    extrinsics: tuple[dict[str, object], ...]
    depth_scale: float | None


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """A normalized warning or error emitted during inspection."""

    code: str
    severity: str
    message: str
    backend: str | None = None
    source: str | None = None
    timestamp_ns: int | None = None


@dataclass(frozen=True, slots=True)
class DetectionDecision:
    """Evidence aggregation result from the format classifier."""

    kind: FormatKind
    confidence: str
    reasons: tuple[str, ...]
    conflicts: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class InspectionResult:
    """Normalized result published by the later inspection transaction."""

    source: FileFingerprint
    detected_format: str
    confidence: str
    reasons: tuple[str, ...]
    backend: str | None
    backend_version: str | None
    start_ns: int | None
    end_ns: int | None
    duration_s: float | None
    connections: tuple[ConnectionInfo, ...]
    streams: tuple[StreamInfo, ...]
    calibration: CalibrationInfo
    diagnostics: tuple[Diagnostic, ...]
    preview_eligible: bool


__all__ = [
    "CalibrationInfo",
    "ConnectionInfo",
    "DetectionDecision",
    "Diagnostic",
    "FormatKind",
    "InspectionResult",
    "RawProbe",
    "StreamInfo",
]
