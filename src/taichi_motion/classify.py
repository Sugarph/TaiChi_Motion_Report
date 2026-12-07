"""Evidence aggregation for bounded bag probes and normalized connections."""

from __future__ import annotations

import re

from .models import ConnectionInfo, DetectionDecision, FormatKind, RawProbe


_ROS1_MAGIC = "#ROSBAG V2.0"
_ROS2_MAGIC = "SQLite format 3"
_ROS2_MARKERS = ("rosbag2", "ros2", "rosbag_2", "storage_id", "metadata.yaml")
_TOPIC_MARKER = re.compile(r"(?<!\w)/[a-zA-Z][a-zA-Z0-9_]*(?:/[a-zA-Z0-9_]+)*")
_MESSAGE_TYPE_MARKER = re.compile(
    r"(?<![/\w])[a-zA-Z][a-zA-Z0-9_]*(?:/[a-zA-Z][a-zA-Z0-9_]*){1,2}(?![/\w])"
)
_MESSAGE_TYPE_FIELD = re.compile(
    r"\b(?:type|msgtype|message_type)\s*[:=]\s*"
    r"([a-zA-Z][a-zA-Z0-9_]*(?:/[a-zA-Z][a-zA-Z0-9_]*){1,2})",
    re.IGNORECASE,
)
_CANONICAL_REALSENSE_TOPIC = re.compile(
    r"^/device_[0-9]+/sensor_[0-9]+/[a-z][a-z0-9]*_[0-9]+(?:/|$)",
    re.IGNORECASE,
)


def _describe_connection(connection: ConnectionInfo) -> str:
    return f"topic/type evidence: {connection.topic} ({connection.msgtype})"


def _has_realsense_marker(topic: str, msgtype: str) -> bool:
    """Recognize explicit vendor or canonical device/stream evidence."""

    combined = f"{topic} {msgtype}".lower()
    if any(marker in combined for marker in ("realsense", "real_sense", "realsense_msgs/")):
        return True
    return bool(_CANONICAL_REALSENSE_TOPIC.match(topic.strip()))


def _contains_message_type(text: str) -> bool:
    return bool(_MESSAGE_TYPE_FIELD.search(text) or _MESSAGE_TYPE_MARKER.search(text))


def _connection_evidence(
    connections: tuple[ConnectionInfo, ...],
) -> tuple[list[str], list[str], list[str]]:
    """Return generic, RealSense, and conflict observations for connections."""

    generic: list[str] = []
    realsense: list[str] = []
    conflicts: list[str] = []
    for connection in connections:
        topic = connection.topic.strip()
        msgtype = connection.msgtype.strip()
        description = _describe_connection(connection)
        if not topic or not msgtype:
            conflicts.append(f"incomplete connection evidence: {description}")
            continue
        generic.append(description)
        if _has_realsense_marker(topic, msgtype):
            realsense.append(description)
    return generic, realsense, conflicts


def _string_evidence(strings: tuple[str, ...]) -> tuple[list[str], list[str], list[str]]:
    generic: list[str] = []
    realsense: list[str] = []
    ros2: list[str] = []
    has_topic = False
    has_message_type = False
    for value in strings:
        text = value.strip()
        if not text:
            continue
        lowered = text.lower()
        bounded = f"bounded string evidence: {text}"
        topic_match = _TOPIC_MARKER.search(text)
        topic_value = topic_match.group(0) if topic_match else text
        if _has_realsense_marker(topic_value, text):
            realsense.append(bounded)
        if any(marker in lowered for marker in _ROS2_MARKERS):
            ros2.append(bounded)
        if topic_match:
            has_topic = True
        if _contains_message_type(text):
            has_message_type = True
        # A compact serialized connection can include both fields in one
        # printable region; retain it as generic evidence without parsing it.
        if topic_match and _contains_message_type(text):
            generic.append(bounded)
    if has_topic and has_message_type and not generic:
        generic.append("bounded strings contain both ROS topic and message-type evidence")
    return generic, realsense, ros2


def classify(
    probe: RawProbe,
    connections: tuple[ConnectionInfo, ...] = (),
) -> DetectionDecision:
    """Classify a recording from bounded and structural observations.

    A ROS1 magic header establishes only the container ancestry.  Generic ROS1
    and RealSense decisions additionally require topic/type or vendor evidence.
    """

    reasons: list[str] = []
    conflicts: list[str] = []
    connection_generic, connection_realsense, connection_conflicts = _connection_evidence(
        tuple(connections)
    )
    string_generic, string_realsense, string_ros2 = _string_evidence(probe.strings)
    conflicts.extend(connection_conflicts)

    generic_evidence = connection_generic + string_generic
    realsense_evidence = connection_realsense + string_realsense
    ros1_container = probe.magic == _ROS1_MAGIC
    ros2_container = probe.magic == _ROS2_MAGIC

    if ros1_container:
        reasons.append("#ROSBAG V2.0 header identifies a ROS1 bag container")
    elif probe.magic:
        reasons.append(f"recognized container signature: {probe.magic}")
    if ros2_container:
        reasons.append("SQLite format 3 signature is compatible with ROS2 storage")
    for evidence in generic_evidence:
        if evidence not in reasons:
            reasons.append(evidence)
    for evidence in realsense_evidence:
        if evidence not in reasons:
            reasons.append(evidence)
    for evidence in string_ros2:
        if evidence not in reasons:
            reasons.append(evidence)

    if ros1_container and string_ros2:
        conflicts.append("ROS1 bag header conflicts with ROS2-related marker evidence")
    if ros1_container and ros2_container:
        conflicts.append("multiple incompatible container signatures were observed")
    if ros2_container and generic_evidence:
        conflicts.append("ROS2-compatible container has ROS1 topic/type evidence")
    if realsense_evidence and string_ros2:
        conflicts.append("RealSense vendor evidence conflicts with ROS2-related marker evidence")
    if realsense_evidence:
        confidence = "high" if ros1_container and connection_realsense else "medium"
        return DetectionDecision(
            kind=FormatKind.REALSENSE,
            confidence=confidence,
            reasons=tuple(reasons),
            conflicts=tuple(conflicts),
        )

    if generic_evidence:
        confidence = "high" if ros1_container and connection_generic else "medium"
        return DetectionDecision(
            kind=FormatKind.GENERIC_ROS1,
            confidence=confidence,
            reasons=tuple(reasons),
            conflicts=tuple(conflicts),
        )

    if string_ros2 and ros2_container:
        return DetectionDecision(
            kind=FormatKind.ROS2_RELATED,
            confidence="high",
            reasons=tuple(reasons),
            conflicts=tuple(conflicts),
        )
    if string_ros2:
        return DetectionDecision(
            kind=FormatKind.ROS2_RELATED,
            confidence="medium",
            reasons=tuple(reasons),
            conflicts=tuple(conflicts),
        )

    if ros1_container:
        reasons.append("no topic/type/vendor evidence was supplied; container ancestry only")
        return DetectionDecision(
            kind=FormatKind.ROS1_CONTAINER,
            confidence="high",
            reasons=tuple(reasons),
            conflicts=tuple(conflicts),
        )

    if ros2_container:
        reasons.append("SQLite signature alone does not establish a ROS2 recording")
    else:
        reasons.append("no recognized container or topic/type/vendor evidence")
    return DetectionDecision(
        kind=FormatKind.UNKNOWN,
        confidence="low",
        reasons=tuple(reasons),
        conflicts=tuple(conflicts),
    )


__all__ = ["classify"]
