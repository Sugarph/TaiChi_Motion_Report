"""Validated configuration for the multi-recording motion experiments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml


_REQUIRED_KEYS = frozenset(
    {"version", "pose_model", "pose_model_sha256", "catalog_root", "recordings"}
)
_RECORDING_KEYS = frozenset(
    {"source_bag", "expected_sha256", "role", "enabled", "notes"}
)
_ROLES = frozenset({"full_candidate", "partial", "start_pose", "unknown"})
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


@dataclass(frozen=True, slots=True)
class RecordingSpec:
    """Immutable description of one source recording."""

    recording_id: str
    source_bag: Path
    expected_sha256: str | None
    role: str
    enabled: bool
    notes: str


@dataclass(frozen=True, slots=True)
class RecordingRegistry:
    """Immutable runtime registry shared by all multi-recording commands."""

    version: int
    pose_model: Path
    pose_model_sha256: str
    catalog_root: Path
    recordings: tuple[RecordingSpec, ...]


def _format_keys(keys: set[object] | frozenset[object]) -> str:
    return ", ".join(sorted((str(key) for key in keys)))


def _require_exact_keys(
    values: object, expected: frozenset[str], context: str
) -> Mapping[str, Any]:
    if not isinstance(values, Mapping):
        raise ValueError(f"{context} must be a mapping")

    actual = frozenset(values)
    if actual != expected:
        missing = expected - actual
        unknown = actual - expected
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {_format_keys(missing)}")
        if unknown:
            details.append(f"unknown keys: {_format_keys(unknown)}")
        raise ValueError(f"{context} keys are not exact (" + "; ".join(details) + ")")
    return values


def _require_text(value: object, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _parse_sha256(value: object, key: str, *, nullable: bool = False) -> str | None:
    if nullable and value is None:
        return None
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{key} must be a 64-character SHA256 hex digest")
    return value.lower()


def _resolve_project_path(value: object, key: str, project_root: Path) -> Path:
    text = _require_text(value, key)
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    resolved = candidate.resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{key} must be beneath project_root") from exc
    if not relative.parts:
        raise ValueError(f"{key} must be beneath project_root")
    return resolved


def _normalize_recording_id(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("recording_id must be a non-empty string")
    normalized = value.strip().casefold()
    if not normalized:
        raise ValueError("recording_id must be a non-empty string")
    return normalized


def _parse_recording(
    recording_id: object, values: object
) -> RecordingSpec:
    normalized_id = _normalize_recording_id(recording_id)
    mapping = _require_exact_keys(values, _RECORDING_KEYS, f"recording {normalized_id!r}")

    source_value = _require_text(mapping["source_bag"], "source_bag")
    source_bag = Path(source_value)
    if not source_bag.is_absolute():
        raise ValueError("source_bag must be an absolute path")

    expected_sha256 = _parse_sha256(
        mapping["expected_sha256"], "expected_sha256", nullable=True
    )
    role = mapping["role"]
    if not isinstance(role, str) or role not in _ROLES:
        allowed = ", ".join(sorted(_ROLES))
        raise ValueError(f"role must be one of: {allowed}")

    enabled = mapping["enabled"]
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be a boolean")

    notes = mapping["notes"]
    if not isinstance(notes, str):
        raise ValueError("notes must be a string")

    return RecordingSpec(
        recording_id=normalized_id,
        source_bag=source_bag,
        expected_sha256=expected_sha256,
        role=role,
        enabled=enabled,
        notes=notes,
    )


def load_recording_registry(
    path: Path, project_root: Path | None = None
) -> RecordingRegistry:
    """Load and validate the sole runtime recording registry.

    Source recordings and the pose model are intentionally absolute paths, so
    this configuration cannot silently redirect a command based on its current
    working directory.  Output roots are the only paths resolved relative to
    ``project_root`` and must remain beneath it.
    """

    config_path = Path(path)
    values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mapping = _require_exact_keys(values, _REQUIRED_KEYS, "configuration")

    version = mapping["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("version must be the integer 1")

    pose_model_text = _require_text(mapping["pose_model"], "pose_model")
    pose_model = Path(pose_model_text)
    if not pose_model.is_absolute():
        raise ValueError("pose_model must be an absolute path")
    pose_model_sha256 = _parse_sha256(mapping["pose_model_sha256"], "pose_model_sha256")
    assert pose_model_sha256 is not None

    root = (
        Path(project_root).resolve()
        if project_root is not None
        else config_path.resolve().parent.parent
    )
    catalog_root = _resolve_project_path(mapping["catalog_root"], "catalog_root", root)

    recordings_value = mapping["recordings"]
    if not isinstance(recordings_value, Mapping):
        raise ValueError("recordings must be a mapping")
    if not recordings_value:
        raise ValueError("recordings must contain at least one recording")

    recordings: list[RecordingSpec] = []
    seen_ids: set[str] = set()
    for recording_id, recording_values in recordings_value.items():
        recording = _parse_recording(recording_id, recording_values)
        if recording.recording_id in seen_ids:
            raise ValueError(f"duplicate recording_id after normalization: {recording.recording_id}")
        seen_ids.add(recording.recording_id)
        recordings.append(recording)

    return RecordingRegistry(
        version=version,
        pose_model=pose_model,
        pose_model_sha256=pose_model_sha256,
        catalog_root=catalog_root,
        recordings=tuple(recordings),
    )


__all__ = ["RecordingRegistry", "RecordingSpec", "load_recording_registry"]
