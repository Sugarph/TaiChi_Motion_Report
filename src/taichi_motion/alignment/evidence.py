"""Read published upstream generations without rewriting any of them.

Experiments 5 to 8 consume Experiments 2 and 3 as immutable evidence.  This
module opens one published generation directory, re-derives its identity from
the semantic block it carries, and refuses to hand back its tables if the two
disagree.  That check is the whole point: a generation whose token no longer
matches its own content is not evidence, and silently analysing it would
attach a real experiment to an unverifiable input.

Nothing here writes.  The published generations stay byte-identical.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import csv
import json

from ..analysis.generation import file_sha256, semantic_token

__all__ = [
    "PublishedGeneration",
    "read_generation",
    "read_table",
]


@dataclass(frozen=True)
class PublishedGeneration:
    """One verified upstream generation and the tables it published."""

    root: Path
    run_id: str
    generation_token: str
    semantic: Mapping[str, object]

    @property
    def tables_root(self) -> Path:
        return self.root / "tables"

    def table(self, filename: str) -> list[dict[str, str]]:
        return read_table(self.tables_root / filename)


def read_generation(root: Path, *, verify_artifacts: bool = True) -> PublishedGeneration:
    """Open one published generation and verify it still matches its token."""

    root = Path(root).resolve()
    report = root / "experiment.json"
    if not report.is_file():
        raise ValueError(f"generation report is missing: {report}")
    payload = json.loads(report.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("generation report is malformed")

    semantic = payload.get("semantic")
    declared = payload.get("generation_token")
    if not isinstance(semantic, dict) or not isinstance(declared, str):
        raise ValueError("generation report is missing its semantic identity")
    recomputed = semantic_token(semantic)
    if recomputed != declared:
        raise ValueError(
            f"generation token mismatch in {root.name}: "
            f"declared {declared}, recomputed {recomputed}"
        )

    if verify_artifacts:
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, list):
            raise ValueError("generation report is missing its artifact list")
        for entry in artifacts:
            if not isinstance(entry, dict):
                raise ValueError("generation artifact entry is malformed")
            relative = entry.get("relative_path")
            expected = entry.get("sha256")
            if not isinstance(relative, str) or not isinstance(expected, str):
                raise ValueError("generation artifact entry is malformed")
            path = root / relative
            if not path.is_file():
                raise ValueError(f"published artifact is missing: {relative}")
            if file_sha256(path) != expected:
                raise ValueError(f"published artifact hash changed: {relative}")

    operational = payload.get("operational")
    run_id = root.name
    if isinstance(operational, dict) and isinstance(operational.get("run_id"), str):
        run_id = str(operational["run_id"])
    return PublishedGeneration(
        root=root,
        run_id=run_id,
        generation_token=declared,
        semantic=semantic,
    )


def read_table(path: Path) -> list[dict[str, str]]:
    """Read one published CSV table as a list of string-valued rows."""

    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def latest_generation(report_root: Path, suffix: str) -> Path:
    """Return the newest generation directory under ``report_root``.

    Run identifiers are UTC timestamps with a fixed-width layout, so their
    lexical order is their chronological order.
    """

    generations = Path(report_root) / "generations"
    if not generations.is_dir():
        raise ValueError(f"no generations directory beneath {report_root}")
    candidates: Sequence[Path] = sorted(
        entry
        for entry in generations.iterdir()
        if entry.is_dir() and entry.name.endswith(suffix) and not entry.name.startswith(".")
    )
    if not candidates:
        raise ValueError(f"no {suffix} generation beneath {report_root}")
    return candidates[-1]
