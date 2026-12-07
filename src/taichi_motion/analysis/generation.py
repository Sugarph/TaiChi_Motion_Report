"""Shared publication helpers for the post-representation experiments.

Experiment 1 publishes through its own bespoke transaction module.  Experiments
2 and 3 need the same guarantees -- a canonical JSON payload, a Markdown
projection, hashed artifacts, and an identity that is the true hash of the
semantic content -- without inheriting the representation-specific schema.

The identity rule here is deliberately simple and stated once: the generation
token is the SHA-256 of the canonical encoding of the ``semantic`` block alone.
Operational fields (wall-clock times, PID, paths) and the artifact hash list are
recorded but excluded from the identity, so re-running the same analysis over
the same inputs on another machine reproduces the same token.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
import csv
import hashlib
import json
import os
import shutil

__all__ = [
    "TableSpec",
    "canonical_json_bytes",
    "file_sha256",
    "publish_generation",
    "semantic_token",
    "write_table",
]


class TableSpec:
    """One published CSV table: a role, a filename, columns, and rows."""

    __slots__ = ("role", "filename", "columns", "rows", "unit_note")

    def __init__(
        self,
        role: str,
        filename: str,
        columns: Sequence[str],
        rows: Sequence[Sequence[object]],
        *,
        unit_note: str = "",
    ) -> None:
        if not role or not filename:
            raise ValueError("table role and filename must be non-empty")
        self.role = role
        self.filename = filename
        self.columns = tuple(str(name) for name in columns)
        self.rows = tuple(tuple(row) for row in rows)
        self.unit_note = unit_note
        width = len(self.columns)
        for index, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError(f"{role} row {index} has {len(row)} values, expected {width}")


def canonical_json_bytes(payload: Mapping[str, object]) -> bytes:
    """Encode one canonical JSON body with no terminal newline."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def semantic_token(semantic: Mapping[str, object]) -> str:
    """Return the SHA-256 identity of one semantic payload."""

    return hashlib.sha256(canonical_json_bytes(semantic)).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_table(path: Path, table: TableSpec) -> None:
    """Write one CSV table with LF endings so its hash is checkout-stable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=",", lineterminator="\n")
        writer.writerow(table.columns)
        for row in table.rows:
            writer.writerow(row)


def _markdown(title: str, token: str, scope: str, semantic: Mapping[str, object]) -> bytes:
    lines = [
        f"# {title}",
        "",
        f"- Generation token: `{token}`",
        f"- Scope: {scope}",
        "",
        "## Semantic payload",
        "",
        "```json",
        canonical_json_bytes(semantic).decode("ascii"),
        "```",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def publish_generation(
    *,
    report_root: Path,
    run_id: str,
    title: str,
    scope: str,
    semantic: Mapping[str, object],
    tables: Sequence[TableSpec],
    figures: Mapping[str, bytes] = {},
    started_utc: str,
    runtime_duration_seconds: float,
) -> tuple[Path, str]:
    """Publish one generation atomically and return its root and token.

    The generation is assembled in a sibling temporary directory and renamed
    into place, so an interrupted run never leaves a half-written generation
    that later readers would treat as canonical.
    """

    root = Path(report_root) / "generations"
    root.mkdir(parents=True, exist_ok=True)
    final = root / run_id
    if final.exists():
        raise FileExistsError(f"generation already exists: {final}")
    staging = root / f".{run_id}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    try:
        token = semantic_token(semantic)
        (staging / "tables").mkdir()
        for table in tables:
            write_table(staging / "tables" / table.filename, table)
        if figures:
            (staging / "plots").mkdir()
            for name, blob in sorted(figures.items()):
                (staging / "plots" / name).write_bytes(blob)

        markdown = _markdown(title, token, scope, semantic)
        (staging / "experiment.md").write_bytes(markdown)

        artifacts = []
        for path in sorted(staging.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(staging).as_posix()
            artifacts.append(
                {
                    "byte_count": path.stat().st_size,
                    "relative_path": relative,
                    "sha256": file_sha256(path),
                }
            )

        payload = {
            "artifacts": artifacts,
            "generation_token": token,
            "operational": {
                "pid": os.getpid(),
                "publication_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "run_id": run_id,
                "runtime_duration_seconds": round(float(runtime_duration_seconds), 6),
                "transaction_started_utc": started_utc,
            },
            "semantic": dict(semantic),
        }
        (staging / "experiment.json").write_bytes(canonical_json_bytes(payload) + b"\n")
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return final, token
