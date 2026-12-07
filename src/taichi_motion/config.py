"""Validated configuration for the read-only bag inspection workspace."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import yaml


_REQUIRED_KEYS = frozenset(
    {"source_bag", "preview_seconds", "data_root", "output_root", "report_root"}
)
_MIN_PREVIEW_SECONDS = 3.0
_MAX_PREVIEW_SECONDS = 5.0
_PROJECT_PATH_KEYS = ("data_root", "output_root", "report_root")


@dataclass(frozen=True, slots=True)
class DataConfig:
    """Resolved paths and bounded preview settings for one project."""

    source_bag: Path
    preview_seconds: float
    data_root: Path
    output_root: Path
    report_root: Path


def _as_project_path(value: Any, key: str, project_root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty path")

    candidate = Path(value)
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


def load_data_config(path: Path, project_root: Path | None = None) -> DataConfig:
    """Load and validate a project data configuration from YAML.

    The source bag must already be represented by an absolute path. Project
    output paths are resolved beneath ``project_root`` (the parent of the
    ``config`` directory when no root is supplied).
    """

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle)

    if not isinstance(values, dict):
        raise ValueError("configuration must be a mapping")
    actual_keys = frozenset(values)
    if actual_keys != _REQUIRED_KEYS:
        missing = sorted(_REQUIRED_KEYS - actual_keys)
        unknown = sorted(actual_keys - _REQUIRED_KEYS)
        details: list[str] = []
        if missing:
            details.append(f"missing keys: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown keys: {', '.join(unknown)}")
        raise ValueError("configuration keys are not exact (" + "; ".join(details) + ")")

    source_value = values["source_bag"]
    if not isinstance(source_value, str) or not source_value.strip():
        raise ValueError("source_bag must be a non-empty absolute path")
    source_bag = Path(source_value)
    if not source_bag.is_absolute():
        raise ValueError("source_bag must be an absolute path")

    preview_value = values["preview_seconds"]
    if isinstance(preview_value, bool):
        raise ValueError("preview_seconds must be between 3.0 and 5.0 seconds")
    try:
        preview_seconds = float(preview_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("preview_seconds must be between 3.0 and 5.0 seconds") from exc
    if not math.isfinite(preview_seconds) or not (
        _MIN_PREVIEW_SECONDS <= preview_seconds <= _MAX_PREVIEW_SECONDS
    ):
        raise ValueError("preview_seconds must be between 3.0 and 5.0 seconds")

    if project_root is None:
        root = config_path.resolve().parent.parent
    else:
        root = Path(project_root).resolve()

    resolved_paths = {
        key: _as_project_path(values[key], key, root) for key in _PROJECT_PATH_KEYS
    }
    return DataConfig(
        source_bag=source_bag,
        preview_seconds=preview_seconds,
        data_root=resolved_paths["data_root"],
        output_root=resolved_paths["output_root"],
        report_root=resolved_paths["report_root"],
    )


__all__ = ["DataConfig", "load_data_config"]
