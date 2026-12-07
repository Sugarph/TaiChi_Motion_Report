"""Collision-safe output directories for inspection and preview runs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path


_SUPPORTED_KINDS = frozenset(
    {
        "inspection",
        "preview",
        "catalog",
        "pose-feasibility",
        "pose-extraction",
        "pose-conditioning",
        "pose",
        "motion-features",
        "comparability",
        "dtw",
        "depth-pose",
        "tcc",
    }
)


def _as_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if not isinstance(value, datetime):
        raise TypeError("now must be a datetime or None")
    if value.tzinfo is None or value.utcoffset() is None:
        # A naive explicit timestamp has no local-time interpretation in this
        # API; treating it as UTC keeps allocation deterministic.
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _format_run_timestamp(value: datetime) -> str:
    return (
        f"{value.year:04d}{value.month:02d}{value.day:02d}"
        f"T{value.hour:02d}{value.minute:02d}{value.second:02d}."
        f"{value.microsecond:06d}Z"
    )


def allocate_run_dir(base: Path, kind: str, now: datetime | None = None) -> Path:
    """Create and return a unique timestamped run directory beneath ``base``."""

    if not isinstance(kind, str) or kind not in _SUPPORTED_KINDS:
        raise ValueError(
            "kind must be one of: " + ", ".join(sorted(_SUPPORTED_KINDS))
        )

    base_path = Path(base)
    base_path.mkdir(parents=True, exist_ok=True)
    run_dir = base_path / f"{_format_run_timestamp(_as_utc(now))}-{kind}"
    run_dir.mkdir(exist_ok=False)
    return run_dir


__all__ = ["allocate_run_dir"]
