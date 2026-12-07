"""Immutable source-file fingerprints for read-only inspection runs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from pathlib import Path
import stat


@dataclass(frozen=True, slots=True)
class FileFingerprint:
    """Stable metadata and content digest captured for one source file."""

    path: str
    size_bytes: int
    created_utc: str
    modified_utc: str
    sha256: str


def _format_utc_timestamp(timestamp: float) -> str:
    """Serialize a filesystem timestamp with an explicit UTC designator."""

    return (
        datetime.fromtimestamp(timestamp, tz=UTC)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def fingerprint_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> FileFingerprint:
    """Read ``path`` and return its metadata plus a SHA-256 digest.

    The source is opened in binary read-only mode and fed to the digest in
    fixed-size chunks.  Filesystem times are converted to timezone-aware UTC
    strings so the serialized fingerprint is independent of local timezone.
    """

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    file_path = Path(path)
    stat_result = file_path.stat()
    if not stat.S_ISREG(stat_result.st_mode):
        raise ValueError("source path must be a regular file")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)

    created_timestamp = getattr(stat_result, "st_birthtime", None)
    if created_timestamp is None:
        created_timestamp = stat_result.st_ctime

    return FileFingerprint(
        path=str(file_path),
        size_bytes=stat_result.st_size,
        created_utc=_format_utc_timestamp(created_timestamp),
        modified_utc=_format_utc_timestamp(stat_result.st_mtime),
        sha256=digest.hexdigest(),
    )


def verify_unchanged(before: FileFingerprint, after: FileFingerprint) -> None:
    """Raise when a source's size or SHA-256 differs between two captures."""

    if before.size_bytes != after.size_bytes or before.sha256 != after.sha256:
        raise RuntimeError("source fingerprint changed")


__all__ = ["FileFingerprint", "fingerprint_file", "verify_unchanged"]
