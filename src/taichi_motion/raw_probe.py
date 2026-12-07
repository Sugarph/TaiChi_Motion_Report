"""Read-only, bounded signature probing for unknown recording files."""

from __future__ import annotations

from pathlib import Path
import re
import stat

from .models import RawProbe


_DEFAULT_SAMPLE_BYTES = 1_048_576
_MAX_STRING_LENGTH = 128
_MAX_STRINGS_PER_REGION = 64
_MAX_STRING_COUNT = 128
_PRINTABLE_RUN = re.compile(rb"[\x20-\x7e]{4,}")
_MAGIC_SIGNATURES = (
    (b"#ROSBAG V2.0", "#ROSBAG V2.0"),
    (b"SQLite format 3", "SQLite format 3"),
    (b"MCAP", "MCAP"),
)


def _validate_sample_bytes(sample_bytes: int) -> None:
    if isinstance(sample_bytes, bool) or not isinstance(sample_bytes, int):
        raise ValueError("sample_bytes must be a positive integer")
    if sample_bytes <= 0:
        raise ValueError("sample_bytes must be a positive integer")


def _read_head_tail(path: Path, sample_bytes: int) -> tuple[bytes, bytes]:
    """Read at most one head and one tail sample, without scanning the gap."""

    stat_result = path.stat()
    if not stat.S_ISREG(stat_result.st_mode):
        raise ValueError("source path must be a regular file")

    file_size = stat_result.st_size
    with path.open("rb") as handle:
        head_size = min(sample_bytes, file_size)
        head = handle.read(head_size)

        remaining = max(file_size - head_size, 0)
        tail_size = min(sample_bytes, remaining)
        if tail_size:
            handle.seek(file_size - tail_size)
            tail = handle.read(tail_size)
        else:
            tail = b""
    return head, tail


def _find_magic(head: bytes) -> str | None:
    for signature, label in _MAGIC_SIGNATURES:
        if head.startswith(signature):
            return label
    return None


def _extract_strings(regions: tuple[bytes, ...]) -> tuple[str, ...]:
    values: list[str] = []
    seen: set[str] = set()
    for region in regions:
        region_count = 0
        for match in _PRINTABLE_RUN.finditer(region):
            value = match.group(0).decode("ascii", errors="ignore")
            if len(value) > _MAX_STRING_LENGTH:
                value = value[:_MAX_STRING_LENGTH]
            value = value.strip()
            if value and value not in seen:
                seen.add(value)
                values.append(value)
                region_count += 1
                if len(values) >= _MAX_STRING_COUNT:
                    return tuple(values)
                if region_count >= _MAX_STRINGS_PER_REGION:
                    break
    return tuple(values)


def probe_file(path: Path, sample_bytes: int = _DEFAULT_SAMPLE_BYTES) -> RawProbe:
    """Capture bounded magic and printable-string evidence from ``path``.

    Only the first and last ``sample_bytes`` bytes are read.  The unsampled
    middle of a file is never scanned for strings or deserialized as a payload.
    """

    _validate_sample_bytes(sample_bytes)
    file_path = Path(path)
    head, tail = _read_head_tail(file_path, sample_bytes)
    return RawProbe(
        magic=_find_magic(head),
        bytes_sampled=len(head) + len(tail),
        strings=_extract_strings((head, tail)),
    )


__all__ = ["probe_file"]
