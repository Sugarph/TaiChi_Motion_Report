"""Deterministic JSON/Markdown projections for normalized inspections."""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .models import InspectionResult


def _json_value(value: Any) -> Any:
    """Convert model values to JSON primitives without relying on ``asdict``."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def inspection_to_dict(result: InspectionResult) -> dict[str, Any]:
    """Return the stable machine-readable representation of an inspection."""

    value = _json_value(result)
    if not isinstance(value, dict):  # pragma: no cover - InspectionResult is a dataclass
        raise TypeError("inspection result did not serialize to a mapping")
    kinds = {stream.kind.strip().lower() for stream in result.streams}
    value["availability"] = {
        "rgb": "observed" if kinds.intersection({"color", "rgb"}) else "unavailable",
        "depth": "observed" if "depth" in kinds else "unavailable",
        "infrared": "observed" if kinds.intersection({"infrared", "ir"}) else "unavailable",
        "imu": "observed" if "imu" in kinds else "unavailable",
    }
    return value


def _report_generation(result: InspectionResult) -> str:
    """Derive a stable pair-generation token from the normalized payload."""

    payload = json.dumps(
        inspection_to_dict(result),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _markdown_cell(value: object) -> str:
    if value is None:
        return "unavailable"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_inspection_markdown(result: InspectionResult) -> str:
    """Render the same normalized facts as a compact human-readable report."""

    source = result.source
    lines = [
        "# Bag inspection",
        "",
        "## Source",
        "",
        f"- Path: `{source.path}`",
        f"- Size (bytes): `{source.size_bytes}`",
        f"- Created (UTC): `{source.created_utc}`",
        f"- Modified (UTC): `{source.modified_utc}`",
        f"- SHA256: `{source.sha256}`",
        "",
        "## Detection",
        "",
        f"- Detected format: `{result.detected_format}`",
        f"- Confidence: `{result.confidence}`",
        f"- Backend: `{_markdown_cell(result.backend)}`",
        f"- Backend version: `{_markdown_cell(result.backend_version)}`",
        f"- Report generation: `{_report_generation(result)}`",
        f"- Preview eligible: `{str(result.preview_eligible).lower()}`",
        "",
        "### Reasons",
        "",
    ]
    if result.reasons:
        lines.extend(f"- {reason}" for reason in result.reasons)
    else:
        lines.append("- unavailable")

    lines.extend(
        [
            "",
            "## Timing",
            "",
            f"- Start (ns): `{_markdown_cell(result.start_ns)}`",
            f"- End (ns): `{_markdown_cell(result.end_ns)}`",
            f"- Duration (s): `{_markdown_cell(result.duration_s)}`",
            "",
            "## Connections",
            "",
            "| Topic | Message type | Count | Start (ns) | End (ns) | Rate (Hz) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    if result.connections:
        lines.extend(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    connection.topic,
                    connection.msgtype,
                    connection.count,
                    connection.start_ns,
                    connection.end_ns,
                    connection.rate_hz,
                )
            )
            + " |"
            for connection in result.connections
        )
    else:
        lines.append("| unavailable | unavailable | 0 | unavailable | unavailable | unavailable |")

    lines.extend(
        [
            "",
            "## Streams",
            "",
            "| Kind | Source | Width | Height | Encoding | Pixel format | FPS | Frame count | Start (ns) | End (ns) |",
            "| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    if result.streams:
        lines.extend(
            "| "
            + " | ".join(
                _markdown_cell(value)
                for value in (
                    stream.kind,
                    stream.source,
                    stream.width,
                    stream.height,
                    stream.encoding,
                    stream.pixel_format,
                    stream.fps,
                    stream.frame_count,
                    stream.start_ns,
                    stream.end_ns,
                )
            )
            + " |"
            for stream in result.streams
        )
    else:
        lines.append(
            "| unavailable | unavailable | unavailable | unavailable | unavailable | "
            "unavailable | unavailable | 0 | unavailable | unavailable |"
        )

    availability = inspection_to_dict(result)["availability"]
    lines.extend(
        [
            "",
            "## Availability",
            "",
            f"- RGB/color: `{availability['rgb']}`",
            f"- Depth: `{availability['depth']}`",
            f"- Infrared: `{availability['infrared']}` (no confirmed stream)"
            if availability["infrared"] == "unavailable"
            else f"- Infrared: `{availability['infrared']}`",
            f"- IMU: `{availability['imu']}` (no confirmed stream)"
            if availability["imu"] == "unavailable"
            else f"- IMU: `{availability['imu']}`",
        ]
    )

    calibration = result.calibration
    lines.extend(
        [
            "",
            "## Calibration",
            "",
            f"- Depth scale: `{_markdown_cell(calibration.depth_scale)}`",
            f"- Intrinsics: `{json.dumps(_json_value(calibration.intrinsics), sort_keys=True)}`",
            f"- Extrinsics: `{json.dumps(_json_value(calibration.extrinsics), sort_keys=True)}`",
            "",
            "## Diagnostics",
            "",
        ]
    )
    if result.diagnostics:
        lines.extend(
            "- "
            + ": ".join(
                _markdown_cell(value)
                for value in (
                    diagnostic.severity,
                    diagnostic.code,
                    diagnostic.message,
                    diagnostic.backend,
                    diagnostic.source,
                    diagnostic.timestamp_ns,
                )
            )
            for diagnostic in result.diagnostics
        )
    else:
        lines.append("- none")
    lines.append("")
    return "\n".join(lines)


def _prepare_temp(path: Path, content: str) -> Path:
    """Write one same-directory temporary, leaving replacement to the caller."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    return temporary


def _restore_report(path: Path, existed: bool, content: bytes | None) -> None:
    """Restore one target after a pair replacement failure."""

    if existed:
        if content is not None:
            path.write_bytes(content)
    elif path.exists():
        path.unlink()


def write_inspection_reports(
    result: InspectionResult,
    json_path: Path,
    markdown_path: Path,
) -> None:
    """Atomically publish matching JSON and Markdown inspection projections."""

    generation = _report_generation(result)
    payload_object = inspection_to_dict(result)
    payload_object["report_generation"] = generation
    payload = json.dumps(
        payload_object,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    markdown = render_inspection_markdown(result)
    json_destination = Path(json_path)
    markdown_destination = Path(markdown_path)
    original_json_exists = json_destination.exists()
    original_markdown_exists = markdown_destination.exists()
    original_json = json_destination.read_bytes() if original_json_exists else None
    original_markdown = markdown_destination.read_bytes() if original_markdown_exists else None
    json_temporary: Path | None = None
    markdown_temporary: Path | None = None
    try:
        # Prepare both files before replacing either canonical target.  A
        # replacement failure therefore has a complete prior pair available
        # for rollback instead of leaving mixed generations.
        json_temporary = _prepare_temp(json_destination, payload)
        markdown_temporary = _prepare_temp(markdown_destination, markdown)
        try:
            json_temporary.replace(json_destination)
            json_temporary = None
            markdown_temporary.replace(markdown_destination)
            markdown_temporary = None
        except Exception:
            _restore_report(json_destination, original_json_exists, original_json)
            _restore_report(markdown_destination, original_markdown_exists, original_markdown)
            raise
    finally:
        for temporary in (json_temporary, markdown_temporary):
            if temporary is not None and temporary.exists():
                temporary.unlink()


__all__ = [
    "inspection_to_dict",
    "render_inspection_markdown",
    "write_inspection_reports",
]
