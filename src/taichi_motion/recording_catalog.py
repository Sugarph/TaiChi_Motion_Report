"""Read-only structural cataloging and duplicate detection for recordings.

The catalog deliberately stops at bounded byte evidence and ROS structural
metadata.  Message payloads are never deserialized here; frame sampling and
all model work belong to later experiment stages.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from .classify import classify as classify_bag
from .fingerprint import FileFingerprint, fingerprint_file, verify_unchanged
from .inspection import inspect_ros1
from .models import (
    ConnectionInfo,
    Diagnostic,
    DetectionDecision,
    FormatKind,
    RawProbe,
)
from .raw_probe import probe_file
from .recording_config import RecordingRegistry, RecordingSpec
from .run_paths import allocate_run_dir


@dataclass(frozen=True, slots=True)
class StructuralObservation:
    """Normalized metadata gathered without decoding image or sensor payloads."""

    detected_format: str = "unknown"
    confidence: str = "low"
    reasons: tuple[str, ...] = ()
    connections: tuple[ConnectionInfo, ...] = ()
    start_ns: int | None = None
    end_ns: int | None = None
    duration_s: float | None = None
    message_count: int | None = None
    diagnostics: tuple[Diagnostic, ...] = ()
    probe: RawProbe | None = None
    classification: DetectionDecision | None = None
    timing: object | None = None
    ros: object | None = None
    status: str | None = None


StructuralInspector = Callable[[Path], StructuralObservation]


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """One recording's immutable fingerprint and structural catalog row."""

    recording_id: str
    source_bag: Path
    expected_sha256: str | None
    role: str
    enabled: bool
    notes: str
    fingerprint: FileFingerprint | None = None
    fingerprint_before: FileFingerprint | None = None
    fingerprint_after: FileFingerprint | None = None
    structural: StructuralObservation | None = None
    status: str = "error"
    diagnostics: tuple[Diagnostic, ...] = ()
    duplicate_group: str | None = None

    def __post_init__(self) -> None:
        # ``fingerprint`` was the original public field.  Keep it as an
        # after-read compatibility alias while retaining genuinely separate
        # before/after captures for provenance.
        if self.fingerprint_after is None and self.fingerprint is not None:
            object.__setattr__(self, "fingerprint_after", self.fingerprint)
        if self.fingerprint is None and self.fingerprint_after is not None:
            object.__setattr__(self, "fingerprint", self.fingerprint_after)
        if self.fingerprint_before is None and self.fingerprint is not None:
            object.__setattr__(self, "fingerprint_before", self.fingerprint)

    @classmethod
    def disabled(cls, spec: RecordingSpec) -> CatalogEntry:
        """Build a listed-but-unread row for a disabled registry entry."""

        return cls(
            recording_id=spec.recording_id,
            source_bag=spec.source_bag,
            expected_sha256=spec.expected_sha256,
            role=spec.role,
            enabled=False,
            notes=spec.notes,
            status="disabled",
        )

    @property
    def source(self) -> Path:
        """Compatibility alias used by downstream manifest readers."""

        return self.source_bag

    @property
    def structural_observation(self) -> StructuralObservation | None:
        """Explicit alias for callers that use the interface name verbatim."""

        return self.structural

    @property
    def sha256(self) -> str | None:
        return self.fingerprint.sha256 if self.fingerprint is not None else None

    @property
    def duration_s(self) -> float | None:
        return self.structural.duration_s if self.structural is not None else None


@dataclass(frozen=True, slots=True)
class CatalogResult:
    """Published catalog rows and the run-local report locations."""

    run_id: str
    entries: tuple[CatalogEntry, ...]
    generation_token: str = ""
    json_path: Path | None = None
    markdown_path: Path | None = None
    # Parsed canonical reports retain their exact normalized payload so the
    # generation token remains verifiable even when optional backend objects
    # cannot be reconstructed from JSON.
    canonical_payload: Mapping[str, object] | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        # The token is a content digest, never caller-provided randomness.  The
        # helper is defined below and is available by the time results are
        # constructed at runtime.
        object.__setattr__(self, "generation_token", _generation_token(self))

    @property
    def report_generation(self) -> str:
        """Alias matching the existing inspection report vocabulary."""

        return self.generation_token

    @property
    def report_json(self) -> Path | None:
        return self.json_path

    @property
    def report_markdown(self) -> Path | None:
        return self.markdown_path


def _diagnostic_value(value: object, name: str, default: object = None) -> object:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _normalize_diagnostics(values: object) -> tuple[Diagnostic, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        values = (values,)
    try:
        iterator = iter(values)  # type: ignore[arg-type]
    except TypeError:
        iterator = iter((values,))
    diagnostics: list[Diagnostic] = []
    for value in iterator:
        if isinstance(value, Diagnostic):
            diagnostic = value
        else:
            diagnostic = Diagnostic(
                code=str(_diagnostic_value(value, "code", "structural_observation")),
                severity=str(_diagnostic_value(value, "severity", "warning")),
                message=str(_diagnostic_value(value, "message", value)),
                backend=_optional_str(_diagnostic_value(value, "backend")),
                source=_optional_str(_diagnostic_value(value, "source")),
                timestamp_ns=_optional_int(_diagnostic_value(value, "timestamp_ns")),
            )
        if diagnostic not in diagnostics:
            diagnostics.append(diagnostic)
    return tuple(diagnostics)


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _timing_values(timing: object | None) -> tuple[int | None, int | None, float | None, int | None]:
    if timing is None:
        return None, None, None, None
    start = _optional_int(_diagnostic_value(timing, "start_ns"))
    end = _optional_int(_diagnostic_value(timing, "end_ns"))
    duration_value = _diagnostic_value(timing, "duration_s")
    try:
        duration = float(duration_value) if duration_value is not None else None
    except (TypeError, ValueError, OverflowError):
        duration = None
    count = _optional_int(_diagnostic_value(timing, "message_count"))
    return start, end, duration, count


def _observation_from_ros(
    probe: RawProbe,
    decision: DetectionDecision,
    ros_result: object | None,
    diagnostics: tuple[Diagnostic, ...],
) -> StructuralObservation:
    connections = tuple(_diagnostic_value(ros_result, "connections", ()) or ())
    timing = _diagnostic_value(ros_result, "timing")
    start_ns, end_ns, duration_s, message_count = _timing_values(timing)
    return StructuralObservation(
        detected_format=decision.kind.value,
        confidence=decision.confidence,
        reasons=decision.reasons,
        connections=connections,
        start_ns=start_ns,
        end_ns=end_ns,
        duration_s=duration_s,
        message_count=message_count,
        diagnostics=diagnostics,
        probe=probe,
        classification=decision,
        timing=timing,
        ros=ros_result,
    )


def inspect_recording_structure(path: Path) -> StructuralObservation:
    """Collect bounded probe and ROS connection/timing metadata for ``path``."""

    source = Path(path)
    raw_probe = probe_file(source)
    diagnostics: list[Diagnostic] = []
    ros_result: object | None = None
    connections: tuple[ConnectionInfo, ...] = ()

    # A ROS1 header is the structural gate used by the reviewed backend.  No
    # image payloads are deserialized by inspect_ros1.
    if raw_probe.magic == "#ROSBAG V2.0":
        try:
            ros_result = inspect_ros1(source)
        except Exception as exc:
            diagnostics.append(
                Diagnostic(
                    "backend_failed",
                    "error",
                    f"ROS structural inspection failed: {exc}",
                    "rosbags",
                    str(source),
                )
            )
        else:
            connections = tuple(_diagnostic_value(ros_result, "connections", ()) or ())
            diagnostics.extend(_normalize_diagnostics(_diagnostic_value(ros_result, "diagnostics", ())))

    final_decision = classify_bag(raw_probe, connections)
    if final_decision.kind is FormatKind.UNKNOWN:
        diagnostics.append(
            Diagnostic(
                "unsupported_format",
                "error",
                "bounded evidence did not establish a supported recording format",
                "catalog",
                str(source),
            )
        )
    elif final_decision.kind is FormatKind.ROS1_CONTAINER:
        diagnostics.append(
            Diagnostic(
                "ambiguous_format",
                "warning",
                "ROS1 container ancestry was observed without topic/type evidence",
                "catalog",
                str(source),
            )
        )
    observation = _observation_from_ros(raw_probe, final_decision, ros_result, tuple(diagnostics))
    if not connections and observation.connections:
        return observation
    return observation


def _status_for_observation(
    observation: StructuralObservation, diagnostics: tuple[Diagnostic, ...]
) -> str:
    if observation.status in {"complete", "incomplete", "error", "disabled"}:
        return observation.status
    codes = {diagnostic.code.lower() for diagnostic in diagnostics}
    messages = {diagnostic.message.lower() for diagnostic in diagnostics}
    if any(
        "truncat" in value or "incomplete" in value
        for value in (*codes, *messages)
    ):
        return "incomplete"
    if "message_stream_failed" in codes:
        # The ROS reader retains all connection/timing observations collected
        # before a stream exception; classify that partial inventory as
        # incomplete instead of presenting it as a clean recording.
        return "incomplete"
    if any(diagnostic.severity.lower() == "error" for diagnostic in diagnostics):
        return "error"
    return "complete"


def _catalog_one(spec: RecordingSpec, inspector: StructuralInspector) -> CatalogEntry:
    before = fingerprint_file(spec.source_bag)
    expected_sha256 = (
        spec.expected_sha256.lower() if spec.expected_sha256 is not None else None
    )
    if expected_sha256 is not None and before.sha256 != expected_sha256:
        error = ValueError(
            f"expected_sha256 mismatch for {spec.recording_id}: "
            f"expected {spec.expected_sha256}, observed {before.sha256}"
        )
        error.source_before = before  # type: ignore[attr-defined]
        raise error

    observation: object | None = None
    inspector_error: Exception | None = None
    try:
        observation = inspector(spec.source_bag)
    except Exception as exc:
        inspector_error = exc

    after: FileFingerprint | None = None
    post_error: Exception | None = None
    try:
        # The post-read capture is mandatory even when the inspector failed or
        # returned the wrong object shape.  This is the source-integrity gate.
        after = fingerprint_file(spec.source_bag)
    except Exception as exc:
        post_error = exc

    if after is not None:
        mismatch = _source_fingerprint_mismatch(spec, before, after)
        if mismatch is not None:
            if inspector_error is not None:
                mismatch_message = (
                    f"{mismatch.message}; primary inspector error: "
                    f"{type(inspector_error).__name__}: {inspector_error}"
                )
                mismatch = Diagnostic(
                    mismatch.code,
                    mismatch.severity,
                    mismatch_message,
                    mismatch.backend,
                    mismatch.source,
                    mismatch.timestamp_ns,
                )
            error = RuntimeError(mismatch.message)
            error.source_before = before  # type: ignore[attr-defined]
            error.source_after = after  # type: ignore[attr-defined]
            error.diagnostics = (mismatch,)  # type: ignore[attr-defined]
            if inspector_error is not None:
                error.primary_error = inspector_error  # type: ignore[attr-defined]
            raise error from inspector_error

    if post_error is not None:
        if inspector_error is not None:
            error = RuntimeError(
                f"could not fingerprint source after inspector failure for "
                f"{spec.recording_id}: {post_error}; primary inspector error: "
                f"{type(inspector_error).__name__}: {inspector_error}"
            )
            error.source_before = before  # type: ignore[attr-defined]
            error.primary_error = inspector_error  # type: ignore[attr-defined]
            raise error from inspector_error
        post_error.source_before = before  # type: ignore[attr-defined]
        raise post_error

    if inspector_error is not None:
        inspector_error.source_before = before  # type: ignore[attr-defined]
        inspector_error.source_after = after  # type: ignore[attr-defined]
        raise inspector_error
    if not isinstance(observation, StructuralObservation):
        error = TypeError("structural inspector must return StructuralObservation")
        error.source_before = before  # type: ignore[attr-defined]
        error.source_after = after  # type: ignore[attr-defined]
        raise error

    diagnostics = _normalize_diagnostics(observation.diagnostics)
    assert after is not None

    return CatalogEntry(
        recording_id=spec.recording_id,
        source_bag=spec.source_bag,
        expected_sha256=spec.expected_sha256,
        role=spec.role,
        enabled=True,
        notes=spec.notes,
        fingerprint=after,
        fingerprint_before=before,
        fingerprint_after=after,
        structural=observation,
        status=_status_for_observation(observation, diagnostics),
        diagnostics=diagnostics,
    )


def _source_fingerprint_mismatch(
    spec: RecordingSpec,
    before: FileFingerprint,
    after: FileFingerprint | None,
) -> Diagnostic | None:
    if after is None:
        return None
    try:
        verify_unchanged(before, after)
    except RuntimeError as exc:
        return Diagnostic(
            "source_fingerprint_mismatch",
            "error",
            f"source fingerprint changed for {spec.recording_id}: "
            f"before sha256={before.sha256}, size_bytes={before.size_bytes}; "
            f"after sha256={after.sha256}, size_bytes={after.size_bytes}; {exc}",
            "catalog",
            str(spec.source_bag),
        )
    return None


def _assign_duplicate_groups(entries: list[CatalogEntry]) -> list[CatalogEntry]:
    by_hash: dict[str, list[int]] = {}
    for index, entry in enumerate(entries):
        if entry.enabled and entry.fingerprint is not None:
            by_hash.setdefault(entry.fingerprint.sha256, []).append(index)
    for digest, indexes in by_hash.items():
        if len(indexes) < 2:
            continue
        group = f"sha256:{digest}"
        for index in indexes:
            entries[index] = _replace_duplicate_group(entries[index], group)
    return entries


def _replace_duplicate_group(entry: CatalogEntry, group: str) -> CatalogEntry:
    from dataclasses import replace

    return replace(entry, duplicate_group=group)


def _json_value(value: object) -> object:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "value") and not hasattr(value, "__dataclass_fields__"):
        enum_value = getattr(value, "value")
        if isinstance(enum_value, (str, int, float, bool)) or enum_value is None:
            return enum_value
    fields = getattr(value, "__dataclass_fields__", None)
    if fields is not None:
        return {name: _json_value(getattr(value, name)) for name in fields}
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    attributes = {
        name: _json_value(getattr(value, name))
        for name in (
            "connections",
            "timing",
            "diagnostics",
            "start_ns",
            "end_ns",
            "duration_s",
            "message_count",
        )
        if hasattr(value, name)
    }
    return attributes if attributes else str(value)


def catalog_entry_to_dict(entry: CatalogEntry) -> dict[str, object]:
    """Serialize one catalog row using stable, JSON-compatible fields."""

    return {
        "recording_id": entry.recording_id,
        "source_bag": str(entry.source_bag),
        "expected_sha256": entry.expected_sha256,
        "role": entry.role,
        "enabled": entry.enabled,
        "notes": entry.notes,
        "status": entry.status,
        "duplicate_group": entry.duplicate_group,
        "fingerprint": _json_value(entry.fingerprint),
        "fingerprint_before": _json_value(entry.fingerprint_before),
        "fingerprint_after": _json_value(entry.fingerprint_after),
        "structural": _json_value(entry.structural),
        "diagnostics": _json_value(entry.diagnostics),
    }


def _canonical_result_payload(result: CatalogResult) -> dict[str, object]:
    if result.canonical_payload is not None:
        return dict(result.canonical_payload)
    return {
        "schema_version": 1,
        "run_id": result.run_id,
        "entries": [catalog_entry_to_dict(entry) for entry in result.entries],
    }


def _generation_token(result: CatalogResult) -> str:
    """Derive a stable pair token without including the token recursively."""

    payload = json.dumps(
        _canonical_result_payload(result),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _with_generation_token(result: CatalogResult) -> CatalogResult:
    from dataclasses import replace

    return replace(result, generation_token=_generation_token(result))


def catalog_result_to_dict(result: CatalogResult) -> dict[str, object]:
    """Serialize a catalog result for report publication or downstream stages."""

    generation = _generation_token(result)
    return {
        **_canonical_result_payload(result),
        "generation_token": generation,
        "report_generation": generation,
    }


def _markdown_report(result: CatalogResult) -> str:
    generation = _generation_token(result)
    lines = [
        "# Recording catalog",
        "",
        f"- Run ID: `{result.run_id}`",
        f"- Generation token: `{generation}`",
        "",
        "| Recording | Status | Role | SHA256 | Duplicate group |",
        "| --- | --- | --- | --- | --- |",
    ]
    for entry in result.entries:
        digest = entry.sha256 or "unavailable"
        duplicate = entry.duplicate_group or "none"
        lines.append(
            f"| `{entry.recording_id}` | `{entry.status}` | `{entry.role}` | "
            f"`{digest}` | `{duplicate}` |"
        )
    lines.extend(("", "Structural metadata is read-only; image payloads are not deserialized.", ""))
    return "\n".join(lines)


def _write_exclusive(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _prepare_catalog_temp(path: Path, content: str) -> Path:
    """Prepare a flushed, same-directory temporary for pair publication."""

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


def _restore_catalog_target(
    path: Path,
    existed: bool,
    original: bytes | None,
    temporary: Path | None,
) -> None:
    """Remove only a final proven to share this transaction's inode."""

    # The initial existence snapshot may be stale: a pre-existing target can
    # disappear before this transaction claims the path.  Live inode identity
    # is the authority for rollback ownership.
    if temporary is None or not path.exists():
        return
    try:
        owned = os.path.samefile(str(temporary), str(path))
    except OSError:
        return
    if not owned:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _claim_catalog_temp(temporary: Path, destination: Path) -> None:
    """Atomically claim an absent final path without replacing a collision."""

    try:
        # A same-directory hard link is an atomic no-overwrite claim on native
        # Windows and POSIX filesystems.  Unlike ``Path.replace`` it fails when
        # another writer already owns the destination.
        os.link(str(temporary), str(destination))
    except FileExistsError as exc:
        raise FileExistsError(
            f"catalog report path collision: {destination}"
        ) from exc


def _publish_catalog_pair(run_dir: Path, result: CatalogResult) -> tuple[Path, Path]:
    return _publish_catalog_paths(run_dir / "catalog.json", run_dir / "catalog.md", result)


def _publish_catalog_paths(
    json_path: Path, markdown_path: Path, result: CatalogResult
) -> tuple[Path, Path]:
    """Publish one matching JSON/Markdown pair without overwriting claims."""

    payload = json.dumps(catalog_result_to_dict(result), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    markdown = _markdown_report(result)
    return publish_text_pair(json_path, payload, markdown_path, markdown)


def publish_text_pair(
    json_path: Path,
    json_text: str,
    markdown_path: Path,
    markdown_text: str,
) -> tuple[Path, Path]:
    """Publish two text projections with collision-safe pair ownership."""

    json_path = Path(json_path)
    markdown_path = Path(markdown_path)
    original_json_exists = json_path.exists()
    original_markdown_exists = markdown_path.exists()
    original_json = json_path.read_bytes() if original_json_exists else None
    original_markdown = markdown_path.read_bytes() if original_markdown_exists else None
    json_temporary: Path | None = None
    markdown_temporary: Path | None = None
    try:
        # Prepare both files before claiming either canonical target.  Each
        # hard-link claim is atomic and no-overwrite.  Keep both temporary
        # links alive through the claim/rollback window so inode identity can
        # prove ownership before any rollback unlink.
        json_temporary = _prepare_catalog_temp(json_path, json_text)
        markdown_temporary = _prepare_catalog_temp(markdown_path, markdown_text)
        try:
            _claim_catalog_temp(json_temporary, json_path)
            _claim_catalog_temp(markdown_temporary, markdown_path)
        except Exception:
            _restore_catalog_target(
                json_path, original_json_exists, original_json, json_temporary
            )
            _restore_catalog_target(
                markdown_path,
                original_markdown_exists,
                original_markdown,
                markdown_temporary,
            )
            raise
    finally:
        for temporary in (json_temporary, markdown_temporary):
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return json_path, markdown_path


def publish_catalog_reports(
    result: CatalogResult, json_path: Path, markdown_path: Path
) -> tuple[Path, Path]:
    """Publish canonical catalog projections as one collision-safe pair.

    Canonical reports are intentionally no-overwrite destinations.  A caller
    that needs a fresh report must choose a fresh output root or explicitly
    remove a reviewed prior pair before starting a new transaction.
    """

    return _publish_catalog_paths(Path(json_path), Path(markdown_path), result)


def _fingerprint_from_dict(value: object) -> FileFingerprint | None:
    if not isinstance(value, Mapping):
        return None
    required = ("path", "size_bytes", "created_utc", "modified_utc", "sha256")
    if any(key not in value for key in required):
        return None
    try:
        return FileFingerprint(
            path=str(value["path"]),
            size_bytes=int(value["size_bytes"]),
            created_utc=str(value["created_utc"]),
            modified_utc=str(value["modified_utc"]),
            sha256=str(value["sha256"]),
        )
    except (TypeError, ValueError):
        return None


def _structural_from_dict(value: object) -> StructuralObservation | None:
    if not isinstance(value, Mapping):
        return None
    connections: list[ConnectionInfo] = []
    for item in value.get("connections", ()) or ():
        if not isinstance(item, Mapping):
            continue
        try:
            connections.append(
                ConnectionInfo(
                    topic=str(item.get("topic", "")),
                    msgtype=str(item.get("msgtype", "")),
                    count=int(item.get("count", 0)),
                    start_ns=_optional_int(item.get("start_ns")),
                    end_ns=_optional_int(item.get("end_ns")),
                    rate_hz=(
                        float(item["rate_hz"])
                        if item.get("rate_hz") is not None
                        else None
                    ),
                )
            )
        except (TypeError, ValueError, OverflowError):
            continue
    diagnostics = _normalize_diagnostics(value.get("diagnostics", ()))
    probe_value = value.get("probe")
    probe: RawProbe | None = None
    if isinstance(probe_value, Mapping):
        probe = RawProbe(
            magic=probe_value.get("magic") if isinstance(probe_value.get("magic"), str) else None,
            bytes_sampled=int(probe_value.get("bytes_sampled", 0)),
            strings=tuple(str(item) for item in (probe_value.get("strings", ()) or ())),
        )
    classification: DetectionDecision | None = None
    classification_value = value.get("classification")
    if isinstance(classification_value, Mapping):
        try:
            classification = DetectionDecision(
                kind=FormatKind(str(classification_value.get("kind", "unknown"))),
                confidence=str(classification_value.get("confidence", "low")),
                reasons=tuple(str(item) for item in (classification_value.get("reasons", ()) or ())),
                conflicts=tuple(str(item) for item in (classification_value.get("conflicts", ()) or ())),
            )
        except ValueError:
            classification = None

    def namespace(value: object) -> object:
        if isinstance(value, Mapping):
            return SimpleNamespace(**{str(key): namespace(item) for key, item in value.items()})
        if isinstance(value, list):
            return tuple(namespace(item) for item in value)
        return value

    return StructuralObservation(
        detected_format=str(value.get("detected_format", "unknown")),
        confidence=str(value.get("confidence", "low")),
        reasons=tuple(str(item) for item in (value.get("reasons", ()) or ())),
        connections=tuple(connections),
        start_ns=_optional_int(value.get("start_ns")),
        end_ns=_optional_int(value.get("end_ns")),
        duration_s=(
            float(value["duration_s"])
            if value.get("duration_s") is not None
            else None
        ),
        message_count=_optional_int(value.get("message_count")),
        diagnostics=diagnostics,
        probe=probe,
        classification=classification,
        timing=namespace(value.get("timing")) if value.get("timing") is not None else None,
        ros=namespace(value.get("ros")) if value.get("ros") is not None else None,
        status=str(value["status"]) if value.get("status") is not None else None,
    )


def catalog_result_from_dict(value: object, *, json_path: Path | None = None) -> CatalogResult:
    """Rehydrate a catalog report while preserving its canonical token.

    The normalized payload is retained verbatim for token projection.  The
    typed entry projection reconstructs all fields consumed by sampling, while
    opaque backend fields remain available through the canonical payload.
    """

    if not isinstance(value, Mapping):
        raise ValueError("catalog report must be a JSON object")
    if value.get("schema_version") != 1:
        raise ValueError("catalog report schema_version is unsupported")
    stored_generation = value.get("generation_token")
    if (
        not isinstance(stored_generation, str)
        or len(stored_generation) != 64
        or value.get("report_generation") != stored_generation
    ):
        raise ValueError("catalog report generation token is missing or inconsistent")
    raw_entries = value.get("entries")
    if not isinstance(raw_entries, (list, tuple)):
        raise ValueError("catalog report entries must be a list")
    entries: list[CatalogEntry] = []
    for raw in raw_entries:
        if not isinstance(raw, Mapping):
            raise ValueError("catalog report entry must be an object")
        recording_id = str(raw.get("recording_id", "")).strip()
        source = raw.get("source_bag")
        if not recording_id or not isinstance(source, str) or not source:
            raise ValueError("catalog report entry lacks recording_id or source_bag")
        entries.append(
            CatalogEntry(
                recording_id=recording_id,
                source_bag=Path(source),
                expected_sha256=(
                    str(raw["expected_sha256"])
                    if raw.get("expected_sha256") is not None
                    else None
                ),
                role=str(raw.get("role", "unknown")),
                enabled=bool(raw.get("enabled", False)),
                notes=str(raw.get("notes", "")),
                fingerprint=_fingerprint_from_dict(raw.get("fingerprint")),
                fingerprint_before=_fingerprint_from_dict(raw.get("fingerprint_before")),
                fingerprint_after=_fingerprint_from_dict(raw.get("fingerprint_after")),
                structural=_structural_from_dict(raw.get("structural")),
                status=str(raw.get("status", "error")),
                diagnostics=_normalize_diagnostics(raw.get("diagnostics", ())),
                duplicate_group=(
                    str(raw["duplicate_group"])
                    if raw.get("duplicate_group") is not None
                    else None
                ),
            )
        )
    canonical_payload: dict[str, object] = {
        "schema_version": 1,
        "run_id": str(value.get("run_id", "catalog")),
        "entries": raw_entries,
    }
    expected_generation = hashlib.sha256(
        json.dumps(
            canonical_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if expected_generation != stored_generation:
        raise ValueError("catalog report generation token integrity check failed")
    return CatalogResult(
        run_id=str(value.get("run_id", "catalog")),
        entries=tuple(entries),
        generation_token=stored_generation,
        json_path=Path(json_path) if json_path is not None else None,
        canonical_payload=canonical_payload,
    )


def _write_catalog_failure(run_dir: Path, error: BaseException | None) -> None:
    if error is None:
        error = RuntimeError("catalog failed without an exception object")
    payload = {
        "run_id": run_dir.name,
        "error_type": type(error).__name__,
        "error": str(error),
    }
    for attribute, key in (
        ("source_before", "source_before"),
        ("source_after", "source_after"),
    ):
        value = getattr(error, attribute, None)
        if value is not None:
            payload[key] = _json_value(value)
    diagnostics = getattr(error, "diagnostics", None)
    if diagnostics is not None:
        payload["diagnostics"] = _json_value(diagnostics)
    failure_path = run_dir / "catalog_failure.json"
    try:
        _write_exclusive(
            failure_path,
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
    except FileExistsError:
        # Preserve the first failure evidence if an exception path is entered
        # more than once; never overwrite run-local evidence.
        return


def catalog_recordings(
    registry: RecordingRegistry,
    *,
    inspector: StructuralInspector = inspect_recording_structure,
    now: datetime | None = None,
) -> CatalogResult:
    """Catalog all registry rows transactionally under a unique run directory."""

    run_dir = allocate_run_dir(registry.catalog_root, "catalog", now)
    entries: list[CatalogEntry] = []
    try:
        for spec in sorted(registry.recordings, key=lambda item: item.recording_id):
            entries.append(
                _catalog_one(spec, inspector)
                if spec.enabled
                else CatalogEntry.disabled(spec)
            )
        entries = _assign_duplicate_groups(entries)
        result = _with_generation_token(CatalogResult(
            run_id=run_dir.name,
            entries=tuple(entries),
        ))
        json_path, markdown_path = _publish_catalog_pair(run_dir, result)
        return CatalogResult(
            run_id=result.run_id,
            entries=result.entries,
            generation_token=result.generation_token,
            json_path=json_path,
            markdown_path=markdown_path,
        )
    except Exception:
        _write_catalog_failure(run_dir, sys.exc_info()[1])
        raise


__all__ = [
    "CatalogEntry",
    "CatalogResult",
    "StructuralInspector",
    "StructuralObservation",
    "catalog_entry_to_dict",
    "catalog_recordings",
    "catalog_result_from_dict",
    "catalog_result_to_dict",
    "classify_bag",
    "inspect_recording_structure",
    "publish_catalog_reports",
    "publish_text_pair",
]
