"""Small, format-neutral contracts for bounded preview extraction.

The backend-specific extractors are deliberately kept out of this module.  A
preview backend only needs to provide ordered sensor timestamps and mark
frames that are safe to decode; this module then selects the first usable
sensor-time interval without making assumptions about nominal FPS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from operator import index as _index
from pathlib import Path
from typing import Sequence

from .models import Diagnostic


@dataclass(frozen=True, slots=True)
class FrameStamp:
    """One frame's original sensor timestamp and decode validity."""

    timestamp_ns: int
    valid: bool


@dataclass(frozen=True, slots=True)
class PreviewArtifact:
    """Immutable manifest record for one verified preview product."""

    kind: str
    path: str
    source: str
    encoding: str
    frame_count: int
    start_ns: int
    end_ns: int
    sha256: str

    def __post_init__(self) -> None:
        _require_text(self.kind, "kind")
        _require_text(self.path, "path")
        _require_text(self.source, "source")
        _require_text(self.encoding, "encoding")
        _require_nonnegative_int(self.frame_count, "frame_count")
        _require_int(self.start_ns, "start_ns")
        _require_int(self.end_ns, "end_ns")
        if self.end_ns < self.start_ns:
            raise ValueError("end_ns must be greater than or equal to start_ns")
        _require_text(self.sha256, "sha256")


@dataclass(frozen=True, slots=True)
class PreviewManifest:
    """Immutable summary of a bounded, source-safe preview extraction."""

    run_id: str
    source_path: str
    backend: str
    window_start_ns: int
    window_end_ns: int
    duration_s: float
    artifacts: tuple[PreviewArtifact, ...]
    skipped_frames: int
    diagnostics: tuple[Diagnostic, ...]
    pre_sha256: str
    post_sha256: str
    timestamp_skew_ns: tuple[int, ...] = ()
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        _require_text(self.source_path, "source_path")
        _require_text(self.backend, "backend")
        _require_int(self.window_start_ns, "window_start_ns")
        _require_int(self.window_end_ns, "window_end_ns")
        if self.window_end_ns < self.window_start_ns:
            raise ValueError("window_end_ns must be greater than or equal to window_start_ns")
        if isinstance(self.duration_s, bool) or not isinstance(self.duration_s, (int, float)):
            raise TypeError("duration_s must be a real number")
        if not math.isfinite(float(self.duration_s)) or self.duration_s <= 0:
            raise ValueError("duration_s must be finite and positive")
        if not isinstance(self.artifacts, tuple) or not all(
            isinstance(artifact, PreviewArtifact) for artifact in self.artifacts
        ):
            raise TypeError("artifacts must be a tuple of PreviewArtifact")
        _require_nonnegative_int(self.skipped_frames, "skipped_frames")
        if not isinstance(self.diagnostics, tuple) or not all(
            isinstance(diagnostic, Diagnostic) for diagnostic in self.diagnostics
        ):
            raise TypeError("diagnostics must be a tuple of Diagnostic")
        _require_text(self.pre_sha256, "pre_sha256")
        _require_text(self.post_sha256, "post_sha256")
        if not isinstance(self.timestamp_skew_ns, tuple):
            raise TypeError("timestamp_skew_ns must be a tuple")
        for index, value in enumerate(self.timestamp_skew_ns):
            _require_int(value, f"timestamp_skew_ns[{index}]")
        if not isinstance(self.metadata, dict):
            raise TypeError("metadata must be a mapping")


def _require_text(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_int(value: object, field_name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be an integer")
    try:
        converted = _index(value)
    except TypeError as exc:
        raise TypeError(f"{field_name} must be an integer") from exc
    if not isinstance(value, int):
        # ``operator.index`` accepts NumPy integer scalars, but the public
        # contract remains an int.  Converting is useful to callers while
        # retaining a deterministic integer comparison below.
        converted = int(converted)
    return converted


def _require_nonnegative_int(value: object, field_name: str) -> int:
    converted = _require_int(value, field_name)
    if converted < 0:
        raise ValueError(f"{field_name} must be non-negative")
    return converted


def _duration_to_ns(duration_s: float) -> int:
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        raise TypeError("duration_s must be a real number")
    if not math.isfinite(float(duration_s)) or duration_s <= 0:
        raise ValueError("duration_s must be finite and positive")
    duration_ns = int(round(float(duration_s) * 1_000_000_000))
    if duration_ns <= 0:
        raise ValueError("duration_s is too small to represent in nanoseconds")
    return duration_ns


def select_continuous_window(
    frames: Sequence[FrameStamp],
    duration_s: float,
    max_gap_ns: int,
) -> tuple[int, int]:
    """Return inclusive indices for the first usable sensor-time window.

    Timestamps are validated globally before selection, including timestamps
    on invalid frames.  Invalid frames and gaps larger than ``max_gap_ns``
    terminate a candidate segment.  As soon as a segment's *end* reaches the
    requested duration, the start is advanced as far as possible while still
    retaining the duration; this yields a deterministic, exact-duration
    suffix at the earliest possible end rather than blindly taking a prefix.
    """

    duration_ns = _duration_to_ns(duration_s)
    if isinstance(max_gap_ns, bool):
        raise TypeError("max_gap_ns must be an integer")
    try:
        max_gap_ns = int(_index(max_gap_ns))
    except TypeError as exc:
        raise TypeError("max_gap_ns must be an integer") from exc
    if max_gap_ns <= 0:
        raise ValueError("max_gap_ns must be positive")

    if not isinstance(frames, Sequence):
        raise TypeError("frames must be a sequence of FrameStamp")
    if not frames:
        raise ValueError("no continuous valid window found")

    timestamps: list[int] = []
    for position, frame in enumerate(frames):
        if not isinstance(frame, FrameStamp):
            raise TypeError(f"frames[{position}] must be a FrameStamp")
        try:
            timestamp = int(_index(frame.timestamp_ns))
        except TypeError as exc:
            raise TypeError(f"frames[{position}].timestamp_ns must be an integer") from exc
        if isinstance(frame.timestamp_ns, bool):
            raise TypeError(f"frames[{position}].timestamp_ns must be an integer")
        if not isinstance(frame.valid, bool):
            raise TypeError(f"frames[{position}].valid must be bool")
        if timestamps and timestamp <= timestamps[-1]:
            raise ValueError("frame timestamps must be strictly increasing")
        timestamps.append(timestamp)

    candidate_start: int | None = None
    previous_valid_index: int | None = None
    for index, frame in enumerate(frames):
        timestamp = timestamps[index]
        if not frame.valid:
            candidate_start = None
            previous_valid_index = None
            continue

        if candidate_start is None:
            candidate_start = index
        elif previous_valid_index is None:
            # The preceding frame was invalid, so this is the first frame of
            # a fresh candidate regardless of the timestamp gap.
            candidate_start = index
        else:
            gap_ns = timestamp - timestamps[previous_valid_index]
            if gap_ns > max_gap_ns:
                candidate_start = index

        previous_valid_index = index
        if timestamp - timestamps[candidate_start] < duration_ns:
            continue

        window_start = candidate_start
        while (
            window_start + 1 <= index
            and frames[window_start + 1].valid
            and timestamp - timestamps[window_start + 1] >= duration_ns
        ):
            window_start += 1
        return window_start, index

    raise ValueError("no continuous valid window found")


def artifact_sha256(path: Path) -> str:
    """Return a SHA-256 digest for one artifact path."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_artifact(artifact: PreviewArtifact, base_dir: Path | None = None) -> None:
    """Validate a manifest artifact's path and recorded digest.

    Artifact dataclasses intentionally remain serializable without touching
    disk.  Callers that are about to publish a manifest can use this helper to
    enforce existence, containment, and SHA-256 agreement.
    """

    if not isinstance(artifact, PreviewArtifact):
        raise TypeError("artifact must be a PreviewArtifact")
    path = Path(artifact.path)
    if base_dir is not None:
        root = Path(base_dir).resolve()
        candidate = path if path.is_absolute() else root / path
        resolved = candidate.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError("artifact path escapes base_dir") from exc
        path = resolved
    if not path.is_file():
        raise FileNotFoundError(path)
    digest = artifact_sha256(path)
    if digest != artifact.sha256:
        raise ValueError(f"artifact SHA-256 mismatch for {path}")


__all__ = [
    "FrameStamp",
    "PreviewArtifact",
    "PreviewManifest",
    "artifact_sha256",
    "select_continuous_window",
    "validate_artifact",
]
