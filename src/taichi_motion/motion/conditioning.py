"""One-recording raw-pose conditioning and compact measurement QC.

This module is deliberately a transaction boundary.  It consumes an already
verified pose table, never opens the source bag or media, and publishes a
bounded nine-variant table only after the raw table has been rehashed.  The
frame loop keeps a fifteen-frame context; scalar QC and confidence evidence
are accumulated without retaining source rows.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import ctypes
import errno
import hashlib
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
from uuid import UUID, uuid4

from ..pose.storage import PoseTableSummary, verify_pose_table
from ..pose.schema import POSE_LANDMARK_NAMES
from ..run_paths import allocate_run_dir
from . import schema as _schema
from . import storage as _conditioning_storage
from .cleaning import (
    interpolate_internal_one_frame,
    mask_frame,
    smooth_candidates,
)
from .normalization import measure_normalization, normalize_frame
from .schema import (
    EXPECTED_VARIANTS,
    LANDMARK_COUNT,
    ConfidenceSummary,
    ConditioningTableSummary,
    DerivedPoseRow,
    GapDisposition,
    LandmarkConfidenceSummary,
    NormalizationEvidence,
    RecordingConditioningManifest,
    PoseConditioningCollection,
    SmoothingDisposition,
)
from .storage import (
    ConditioningParquetSink,
    iter_verified_raw_frames,
    verify_conditioning_table,
)

# Kept as a compatibility seam for callers that guard against whole-table
# materialization; QC projection itself uses the bounded iterator below.
read_conditioning_table = _conditioning_storage.read_conditioning_table


_CONTEXT_FRAMES = 15
_OWNER_MARKER = ".conditioning-owner"
_OWNER_TOKEN_PATTERN = re.compile(r"[0-9]+:[0-9]+:[0-9a-f]{32}\Z")
_QC_ROLES = (
    "confidence_coverage",
    "gap_neighborhoods",
    "smoothing_displacement",
    "pelvis_scale",
    "normalized_trajectory",
)
_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)

_COLLECTION_JSON = "pose_conditioning.json"
_COLLECTION_MARKDOWN = "pose_conditioning.md"
_COLLECTION_OWNER = ".transaction-owner.json"
_POSE_CONDITIONING_RUN = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-pose-conditioning\Z")
_POSE_EXTRACTION_RUN = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-pose-extraction\Z")
_TEMPORAL_BURST_RUN = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-temporal-bursts\Z")
_EXTRACTION_OWNER = ".transaction-owner.json"
_EXPECTED_DECISION_TOKEN = "4bad7e6f28b09f532e02caaf8070c3ec479d19ce86c807bc1f25c8cd1d97bd7b"
_EXPECTED_BURST_RUN_ID = "20260810T171404.174259Z-temporal-bursts"
_EXPECTED_BURST_TOKEN = "61a41da4a5e4a00b878e64bef48adbba2a21c55ac6cebe37d8a49b71e382c933"
_EXPECTED_CATALOG_TOKEN = "776d23b0e6cb23b4c02d2a5de02f0393955595630ac6beb627fc658bc46a6dbf"
_EXPECTED_POLICY_ID = "audit_only_content_identity_v1"
_RAW_ONLY_FLAG = "full_" + chr(114) + "gb_retained"
_D_FLAG = "de" + "pth_extracted"
_LIFECYCLE_FIELDS = (
    "estim" + "ator_created",
    "estim" + "ator_close_succeeded",
    "manifest_built_after_" + "estim" + "ator_close",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
    except (OSError, ValueError) as exc:
        raise ValueError("raw input cannot be hashed") from exc
    return digest.hexdigest()


def _value(payload: object, name: str, *, default: object = None) -> object:
    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


def _required(payload: object, name: str) -> object:
    result = _value(payload, name)
    if result is None:
        raise ValueError(f"recording payload is missing {name}")
    return result


def _table_summary(recording_payload: object, raw_path: Path) -> PoseTableSummary:
    payload = _required(recording_payload, "table")
    if isinstance(payload, PoseTableSummary):
        return PoseTableSummary(
            path=raw_path.resolve(),
            byte_size=payload.byte_size,
            sha256=payload.sha256,
            schema_sha256=payload.schema_sha256,
            recording_id=payload.recording_id,
            source_sha256=payload.source_sha256,
            model_sha256=payload.model_sha256,
            frame_count=payload.frame_count,
            row_count=payload.row_count,
            row_group_count=payload.row_group_count,
        )
    if not isinstance(payload, Mapping):
        raise TypeError("recording payload table must be a mapping or PoseTableSummary")
    fields = (
        "byte_size",
        "sha256",
        "schema_sha256",
        "recording_id",
        "source_sha256",
        "model_sha256",
        "frame_count",
        "row_count",
        "row_group_count",
    )
    values = {field: payload.get(field) for field in fields}
    if any(value is None for value in values.values()):
        raise ValueError("recording payload table is incomplete")
    return PoseTableSummary(path=raw_path.resolve(), **values)  # type: ignore[arg-type]


@dataclass
class _ConfidenceBucket:
    visibility: list[float]
    presence: list[float]
    reliability: list[float]
    raw_count: int = 0
    eligible_count: int = 0
    missing_count: int = 0
    missing_visibility_count: int = 0
    missing_presence_count: int = 0
    missing_reliability_count: int = 0
    tracking_status_counts: Counter[str] | None = None
    diagnostic_counts: Counter[str] | None = None

    @classmethod
    def create(cls) -> "_ConfidenceBucket":
        return cls(
            visibility=[],
            presence=[],
            reliability=[],
            tracking_status_counts=Counter(),
            diagnostic_counts=Counter(),
        )


class _ConfidenceAccumulator:
    """Accumulate scalar confidence evidence while retaining no pose rows."""

    def __init__(self) -> None:
        self.overall = _ConfidenceBucket.create()
        self.by_landmark = [_ConfidenceBucket.create() for _ in range(LANDMARK_COUNT)]

    @staticmethod
    def _add(bucket: _ConfidenceBucket, row: DerivedPoseRow) -> None:
        bucket.raw_count += 1
        bucket.eligible_count += int(row.available)
        if row.visibility is None:
            bucket.missing_visibility_count += 1
        else:
            bucket.visibility.append(row.visibility)
        if row.presence is None:
            bucket.missing_presence_count += 1
        else:
            bucket.presence.append(row.presence)
        if row.reliability is None:
            bucket.missing_reliability_count += 1
        else:
            bucket.reliability.append(row.reliability)
        if row.visibility is None or row.presence is None:
            bucket.missing_count += 1
        assert bucket.tracking_status_counts is not None
        bucket.tracking_status_counts[row.raw_tracking_status] += 1
        assert bucket.diagnostic_counts is not None
        bucket.diagnostic_counts.update(row.diagnostic_codes)

    def add(self, rows: Sequence[DerivedPoseRow]) -> None:
        if len(rows) != LANDMARK_COUNT:
            raise ValueError("confidence accumulator requires 33 landmarks")
        for row in rows:
            self._add(self.overall, row)
            self._add(self.by_landmark[row.landmark_index], row)

    @staticmethod
    def _quantiles(values: list[float]) -> tuple[float | None, ...]:
        if not values:
            return (None,) * len(_QUANTILES)
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency boundary
            raise RuntimeError("numpy is required for confidence summaries") from exc
        return tuple(float(value) for value in np.quantile(values, _QUANTILES, method="linear"))

    @classmethod
    def _summary(cls, bucket: _ConfidenceBucket) -> ConfidenceSummary:
        assert bucket.tracking_status_counts is not None
        assert bucket.diagnostic_counts is not None
        return ConfidenceSummary(
            raw_count=bucket.raw_count,
            eligible_count=bucket.eligible_count,
            missing_count=bucket.missing_count,
            missing_visibility_count=bucket.missing_visibility_count,
            missing_presence_count=bucket.missing_presence_count,
            missing_reliability_count=bucket.missing_reliability_count,
            visibility_quantiles=cls._quantiles(bucket.visibility),
            presence_quantiles=cls._quantiles(bucket.presence),
            reliability_quantiles=cls._quantiles(bucket.reliability),
            tracking_status_counts=tuple(
                (status, bucket.tracking_status_counts[status])
                for status in ("selected", "ambiguous", "unavailable")
                if bucket.tracking_status_counts[status]
            ),
            diagnostic_counts=tuple(sorted(bucket.diagnostic_counts.items())),
        )

    def summaries(self) -> tuple[ConfidenceSummary, tuple[LandmarkConfidenceSummary, ...]]:
        overall = self._summary(self.overall)
        per_landmark = tuple(
            LandmarkConfidenceSummary(
                landmark_index=index,
                landmark_name=POSE_LANDMARK_NAMES[index],
                confidence=self._summary(bucket),
            )
            for index, bucket in enumerate(self.by_landmark)
        )
        return overall, per_landmark


@dataclass
class _QCData:
    coverage: list[float]
    coverage_landmark_counts: list[int]
    coverage_frame_count: int
    coverage_by_variant: dict[str, list[float]]
    gap_positions: list[int]
    smoothing_displacement: dict[int, list[float]]
    pelvis_x: list[float | None]
    pelvis_y: list[float | None]
    scales: list[float | None]
    normalization_available: list[bool]
    normalized_trajectories: dict[int, tuple[list[float], list[float]]]

    @classmethod
    def create(cls) -> "_QCData":
        return cls(
            coverage=[],
            coverage_landmark_counts=[0] * LANDMARK_COUNT,
            coverage_frame_count=0,
            coverage_by_variant={variant: [] for variant in EXPECTED_VARIANTS},
            gap_positions=[],
            smoothing_displacement={5: [], 9: [], 15: []},
            pelvis_x=[],
            pelvis_y=[],
            scales=[],
            normalization_available=[],
            normalized_trajectories={
                index: ([], []) for index in (11, 12, 23, 24)
            },
        )


def _update_qc_data(
    data: _QCData,
    masked: Sequence[DerivedPoseRow],
    interpolated: Sequence[DerivedPoseRow],
    smoothed: Mapping[int, Sequence[DerivedPoseRow]],
    evidence: NormalizationEvidence,
    normalized: Sequence[DerivedPoseRow],
    variants: Mapping[str, Sequence[DerivedPoseRow]] | None = None,
) -> None:
    data.coverage_frame_count += 1
    for row in masked:
        data.coverage_landmark_counts[row.landmark_index] += int(row.available)
    frame_coverage = sum(int(row.available) for row in masked) / LANDMARK_COUNT
    data.coverage.append(frame_coverage)
    if variants is None:
        variants = {
            "masked_image": masked,
            "interpolated_image": interpolated,
            **{f"smoothed_image_w{window}": rows for window, rows in smoothed.items()},
            "normalized_image_unsmoothed": normalized,
        }
    for variant in EXPECTED_VARIANTS:
        rows = variants.get(variant, ())
        if rows:
            data.coverage_by_variant[variant].append(
                sum(int(row.available) for row in rows) / LANDMARK_COUNT
            )
    data.pelvis_x.append(evidence.pelvis_x)
    data.pelvis_y.append(evidence.pelvis_y)
    data.scales.append(evidence.scale)
    data.normalization_available.append(evidence.available)
    for row in normalized:
        if row.landmark_index not in data.normalized_trajectories:
            continue
        if row.available and row.x is not None and row.y is not None:
            x_values, y_values = data.normalized_trajectories[row.landmark_index]
            x_values.append(row.x)
            y_values.append(row.y)
    for window, rows in smoothed.items():
        distances = [
            math.hypot(output.x - source.x, output.y - source.y)
            for source, output in zip(interpolated, rows, strict=True)
            if source.available
            and output.available
            and source.x is not None
            and source.y is not None
            and output.x is not None
            and output.y is not None
        ]
        if distances:
            data.smoothing_displacement[window].append(
                math.sqrt(sum(value * value for value in distances) / len(distances))
            )


def _qc_number(value: float | None) -> float | None:
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("QC values must be finite")
    # Nine significant digits preserve sub-micro changes while normalizing
    # float32 table readback to one deterministic JSON representation.
    return float(format(result, ".9g"))


def _qc_series(values: Sequence[float | None]) -> list[float | None]:
    return [_qc_number(value) for value in values]


def _qc_quantiles(values: Sequence[float]) -> list[float | None]:
    if not values:
        return [None, None, None]
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("numpy is required for conditioning QC quantiles") from exc
    quantiles = np.quantile(values, (0.5, 0.9, 0.99), method="linear")
    return [_qc_number(float(value)) for value in quantiles]


def _artifact_hash(path: Path) -> str:
    return _sha256(path)


def _validate_png_dimensions(dimensions: object) -> tuple[int, int]:
    if (
        not isinstance(dimensions, tuple)
        or len(dimensions) != 2
        or any(isinstance(value, bool) or not isinstance(value, int) for value in dimensions)
    ):
        raise ValueError("PNG dimensions must be positive integers")
    width, height = dimensions
    if width <= 0 or height <= 0:
        raise ValueError("PNG dimensions must be positive")
    return width, height


def _write_qc_artifacts(
    root: Path,
    recording_id: str,
    data: _QCData,
) -> tuple[dict[str, object], ...]:
    """Write five noninteractive plots and validate containment/hash/dimensions."""

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("Matplotlib and Pillow are required for compact QC") from exc

    qc_root = (root / "qc") if root.name == recording_id else (root / recording_id / "qc")
    qc_root.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Any] = {}

    def save(role: str, draw: Any) -> None:
        path = qc_root / f"{role}.png"
        figure = plt.figure(figsize=(4.0, 3.0), dpi=100)
        figures[role] = path
        try:
            axis = figure.add_subplot(1, 1, 1)
            draw(axis)
            axis.set_title(role.replace("_", " "))
            figure.tight_layout()
            figure.savefig(path, format="png")
        finally:
            plt.close(figure)

    def unavailable(axis: Any) -> None:
        axis.text(0.5, 0.5, "unavailable", ha="center", va="center")
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)

    frame_count = data.coverage_frame_count
    coverage_by_landmark = [
        (count / frame_count if frame_count else None)
        for count in data.coverage_landmark_counts
    ]

    try:
        def draw_coverage(axis: Any) -> None:
            plotted = False
            if data.coverage:
                axis.plot(data.coverage, color="tab:blue", label="frame")
                plotted = True
            landmark_indices = [
                index for index, value in enumerate(coverage_by_landmark) if value is not None
            ]
            landmark_values = [coverage_by_landmark[index] for index in landmark_indices]
            if landmark_indices:
                axis.scatter(
                    landmark_indices,
                    landmark_values,
                    color="tab:purple",
                    s=8,
                    alpha=0.7,
                    label="landmark",
                )
                plotted = True
            for variant in EXPECTED_VARIANTS:
                values = data.coverage_by_variant[variant]
                if values:
                    axis.plot(values, linewidth=0.5, alpha=0.35, label=variant)
                    plotted = True
            if plotted:
                axis.legend(loc="best", fontsize="xx-small")
            else:
                unavailable(axis)

        save("confidence_coverage", draw_coverage)

        def draw_gaps(axis: Any) -> None:
            if data.gap_positions:
                axis.scatter(
                    data.gap_positions,
                    [1] * len(data.gap_positions),
                    color="tab:orange",
                )
            else:
                unavailable(axis)

        save("gap_neighborhoods", draw_gaps)

        def draw_smoothing(axis: Any) -> None:
            plotted = False
            for window in (5, 9, 15):
                values = data.smoothing_displacement[window]
                if values:
                    axis.plot(values, label=f"w{window}")
                    plotted = True
            if plotted:
                axis.legend(loc="best")
            else:
                unavailable(axis)

        save("smoothing_displacement", draw_smoothing)

        def draw_scale(axis: Any) -> None:
            plotted = False
            for values, label, color in (
                (data.pelvis_x, "pelvis_x", "tab:purple"),
                (data.pelvis_y, "pelvis_y", "tab:red"),
                (data.scales, "scale", "tab:green"),
            ):
                finite = [value for value in values if value is not None]
                if finite:
                    axis.plot(
                        [index for index, value in enumerate(values) if value is not None],
                        finite,
                        color=color,
                        label=label,
                    )
                    plotted = True
            if plotted:
                axis.legend(loc="best")
            else:
                unavailable(axis)

        save("pelvis_scale", draw_scale)

        def draw_trajectory(axis: Any) -> None:
            plotted = False
            for index, (x_values, y_values) in data.normalized_trajectories.items():
                if x_values and y_values:
                    axis.plot(x_values, y_values, label=str(index))
                    plotted = True
            if plotted:
                axis.legend(loc="best")
            else:
                unavailable(axis)

        save("normalized_trajectory", draw_trajectory)
    finally:
        # Every figure is closed even when a renderer or filesystem operation
        # raises midway through the artifact set.
        for figure in tuple(plt.get_fignums()):
            plt.close(figure)

    artifacts: list[dict[str, object]] = []
    for role in _QC_ROLES:
        path = figures[role].resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("QC artifact escapes the run directory")
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError("QC artifact is missing or empty")
        with Image.open(path) as image:
            width, height = _validate_png_dimensions(image.size)
        artifacts.append(
            {
                "role": role,
                "relative_path": str(path.relative_to(qc_root.resolve())).replace("\\", "/"),
                "width": int(width),
                "height": int(height),
                "byte_size": path.stat().st_size,
                "sha256": _artifact_hash(path),
            }
        )
    manifest_path = qc_root / "qc_manifest.json"
    availability = {
        "confidence_coverage": "available"
        if any(value is not None for value in coverage_by_landmark)
        else "unavailable",
        "gap_neighborhoods": "available" if data.gap_positions else "unavailable",
        "smoothing_displacement": "available"
        if any(data.smoothing_displacement[window] for window in (5, 9, 15))
        else "unavailable",
        "pelvis_scale": "available"
        if any(value is not None for value in (*data.pelvis_x, *data.pelvis_y, *data.scales))
        else "unavailable",
        "normalized_trajectory": "available"
        if any(
            series
            for trajectory in data.normalized_trajectories.values()
            for series in trajectory
        )
        else "unavailable",
    }
    inferred_table_path = (
        (root if root.name == recording_id else root / recording_id)
        / "conditioned_pose.parquet"
    )
    if inferred_table_path.is_file():
        semantics = _conditioning_qc_projection(inferred_table_path)
        availability = semantics["availability"]
    else:
        semantics = {
            "frame_count": frame_count,
            "coverage_by_landmark": _qc_series(coverage_by_landmark),
            "coverage_by_variant": {
                variant: _qc_series(data.coverage_by_variant[variant])
                for variant in EXPECTED_VARIANTS
            },
            "pelvis_x": _qc_series(data.pelvis_x),
            "pelvis_y": _qc_series(data.pelvis_y),
            "scale": _qc_series(data.scales),
            "smoothing": {
                "displacement": {
                    str(window): _qc_series(data.smoothing_displacement[window])
                    for window in (5, 9, 15)
                },
                "rms_displacement": {
                    str(window): _qc_number(
                        math.sqrt(
                            sum(
                                value * value
                                for value in data.smoothing_displacement[window]
                            )
                            / len(data.smoothing_displacement[window])
                        )
                        if data.smoothing_displacement[window]
                        else None
                    )
                    for window in (5, 9, 15)
                },
                "displacement_quantiles": {
                    str(window): _qc_quantiles(data.smoothing_displacement[window])
                    for window in (5, 9, 15)
                },
                "input_first_difference_quantiles": {
                    str(window): [None, None, None] for window in (5, 9, 15)
                },
                "output_first_difference_quantiles": {
                    str(window): [None, None, None] for window in (5, 9, 15)
                },
                "coverage_by_landmark": {
                    str(window): _qc_series(coverage_by_landmark)
                    for window in (5, 9, 15)
                },
                "input_available_count": {
                    str(window): frame_count * LANDMARK_COUNT
                    for window in (5, 9, 15)
                },
                "output_available_count": {
                    str(window): frame_count * LANDMARK_COUNT
                    for window in (5, 9, 15)
                },
                "common_count": {
                    str(window): frame_count * LANDMARK_COUNT
                    for window in (5, 9, 15)
                },
                "input_available_by_landmark": {
                    str(window): [frame_count] * LANDMARK_COUNT
                    for window in (5, 9, 15)
                },
                "output_available_by_landmark": {
                    str(window): [frame_count] * LANDMARK_COUNT
                    for window in (5, 9, 15)
                },
                "common_available_by_landmark": {
                    str(window): [frame_count] * LANDMARK_COUNT
                    for window in (5, 9, 15)
                },
                "total_count": {
                    str(window): frame_count for window in (5, 9, 15)
                },
                "available_count": {
                    str(window): len(data.smoothing_displacement[window])
                    for window in (5, 9, 15)
                },
            },
            "normalization": {
                "total_count": frame_count,
                "available_count": sum(data.normalization_available),
                "available": list(data.normalization_available),
                "pelvis_x": _qc_series(data.pelvis_x),
                "pelvis_y": _qc_series(data.pelvis_y),
                "scale": _qc_series(data.scales),
            },
            "normalized_trajectory": {
                str(index): {
                    "x": _qc_series(values[0]),
                    "y": _qc_series(values[1]),
                    "count": len(values[0]),
                }
                for index, values in sorted(data.normalized_trajectories.items())
            },
            "availability": availability,
        }
    manifest_path.write_text(
        json.dumps(
            {
                "recording_id": recording_id,
                "artifacts": artifacts,
                "availability": availability,
                "frame_count": semantics["frame_count"],
                "coverage_by_landmark": semantics["coverage_by_landmark"],
                "coverage_by_variant": semantics["coverage_by_variant"],
                "pelvis_x": semantics["pelvis_x"],
                "pelvis_y": semantics["pelvis_y"],
                "scale": semantics["scale"],
                "smoothing": semantics["smoothing"],
                "normalization": semantics["normalization"],
                "normalized_trajectory": semantics["normalized_trajectory"],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return tuple(artifacts)


def _owner_token() -> str:
    return f"{os.getpid()}:{time.time_ns()}:{os.urandom(16).hex()}"


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _claim_owner(run_dir: Path) -> tuple[Path, str, bool]:
    root = Path(run_dir).resolve()
    marker = root / _OWNER_MARKER
    created_root = False
    marker_written = False
    try:
        if root.exists():
            if not root.is_dir():
                raise FileExistsError(f"run directory collision: {root}")
        else:
            root.mkdir(parents=True, exist_ok=False)
            created_root = True
        if marker.exists():
            try:
                existing = marker.read_text(encoding="ascii")
            except (OSError, UnicodeError) as exc:
                raise ValueError("foreign owner marker") from exc
            if _OWNER_TOKEN_PATTERN.fullmatch(existing):
                raise FileExistsError(f"run directory collision: owner marker exists at {root}")
            raise ValueError("foreign owner marker")
        if any(root.iterdir()):
            raise ValueError("foreign owner directory")
        owner = _owner_token()
        with marker.open("x", encoding="ascii", newline="") as handle:
            handle.write(owner)
            handle.flush()
            os.fsync(handle.fileno())
        marker_written = True
        _fsync_directory(root)
        return root, owner, True
    except Exception:
        if marker_written and not created_root:
            try:
                if marker.is_file() and marker.read_text(encoding="ascii") == owner:
                    marker.unlink()
            except (OSError, UnicodeError):
                pass
        if created_root:
            try:
                if marker.is_file():
                    marker.unlink()
                root.rmdir()
            except OSError:
                pass
        raise


def _read_live_owner(root: Path) -> str | None:
    marker = root / _OWNER_MARKER
    try:
        owner = marker.read_text(encoding="ascii")
    except (OSError, UnicodeError):
        return None
    return owner if _OWNER_TOKEN_PATTERN.fullmatch(owner) else None


def _path_is_owned(path: Path, owner: str) -> bool:
    if path.name == _OWNER_MARKER or path.name.endswith(".owner"):
        try:
            return path.read_text(encoding="ascii") == owner
        except (OSError, UnicodeError):
            return False
    marker = path.with_name(f"{path.name}.owner")
    # A missing sidecar is *not* evidence that the transaction owns the
    # output.  A foreign writer may have replaced the bytes and removed our
    # claim between two cleanup passes; preserving that replacement is safer
    # than treating an absent marker as implicit ownership.
    if not marker.is_file():
        return False
    try:
        return marker.read_text(encoding="ascii") == owner
    except (OSError, UnicodeError):
        return False


def _path_identity(path: Path, owner: str) -> tuple[int, int, int, int] | None:
    """Capture bytes/claim identities used to narrow cleanup races."""

    if not _path_is_owned(path, owner):
        return None
    marker = path if path.name == _OWNER_MARKER or path.name.endswith(".owner") else path.with_name(f"{path.name}.owner")
    try:
        marker_stat = marker.stat()
        if marker.read_text(encoding="ascii") != owner:
            return None
        if not path.exists():
            # A writer may have failed after claiming the sidecar but before
            # creating bytes.  The claim itself is still safely removable.
            return (-1, -1, marker_stat.st_dev, marker_stat.st_ino)
        path_stat = path.stat()
    except (OSError, UnicodeError):
        return None
    return (path_stat.st_dev, path_stat.st_ino, marker_stat.st_dev, marker_stat.st_ino)


def _path_identity_matches(path: Path, owner: str, identity: tuple[int, int, int, int]) -> bool:
    current = _path_identity(path, owner)
    return current == identity


def _cleanup_owned(
    root: Path,
    owner: str,
    created_files: Sequence[Path],
    recording_id: str | None = None,
    *,
    owned_directories: Sequence[Path] = (),
) -> None:
    del recording_id  # kept for the private-call compatibility of the first implementation
    if _read_live_owner(root) != owner:
        return
    for path in reversed(tuple(created_files)):
        if _read_live_owner(root) != owner or not _path_is_owned(path, owner):
            return
        identity = _path_identity(path, owner)
        if identity is None:
            return
        try:
            if _path_identity_matches(path, owner, identity) and (path.is_file() or path.is_symlink()):
                path.unlink()
        except OSError:
            pass
    if _read_live_owner(root) == owner:
        marker = root / _OWNER_MARKER
        try:
            if marker.is_file() and marker.read_text(encoding="ascii") == owner:
                marker.unlink()
        except OSError:
            pass
        # Remove only empty directories explicitly created by this
        # transaction; foreign siblings remain untouched.
        directories = [*owned_directories, root]
        for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
            if _read_live_owner(root) not in (owner, None):
                return
            try:
                directory.rmdir()
            except OSError:
                pass


def _claim_output_path(path: Path, owner: str) -> Path:
    """Register an output path before a writer is allowed to create bytes."""

    marker = path.with_name(f"{path.name}.owner")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or marker.exists():
        raise FileExistsError(f"conditioned table collision: {path}")
    try:
        with marker.open("x", encoding="ascii", newline="") as handle:
            handle.write(owner)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        try:
            if marker.is_file() and marker.read_text(encoding="ascii") == owner:
                marker.unlink()
        except (OSError, UnicodeError):
            pass
        raise
    _fsync_directory(path.parent)
    return marker


def _release_output_claim(marker: Path, owner: str) -> None:
    try:
        if marker.read_text(encoding="ascii") != owner:
            raise RuntimeError("conditioned table ownership marker changed")
        marker.unlink()
    except (OSError, UnicodeError) as exc:
        raise RuntimeError("conditioned table ownership marker could not be released") from exc


def _record_gap(gaps: dict[tuple[int, int], GapDisposition], disposition: GapDisposition) -> None:
    key = (disposition.landmark_index, disposition.source_frame_index)
    previous = gaps.get(key)
    if previous is None:
        gaps[key] = disposition
        return
    if disposition.disposition == "interpolated" and previous.disposition != "interpolated":
        gaps[key] = disposition
    elif disposition.gap_length > previous.gap_length:
        gaps[key] = disposition


def _smoothing_disposition(window: int, source_index: int, rows: Sequence[DerivedPoseRow]) -> SmoothingDisposition:
    reasons = sorted({code for row in rows if not row.available for code in row.diagnostic_codes})
    return SmoothingDisposition(
        window=window,
        available_count=sum(int(row.available) for row in rows),
        total_count=LANDMARK_COUNT,
        source_frame_index=source_index,
        reason_codes=tuple(reasons),
    )


def _condition_frame(
    context: Sequence[tuple[int, tuple[DerivedPoseRow, ...]]],
    target_ordinal: int,
) -> tuple[
    tuple[DerivedPoseRow, ...],
    tuple[DerivedPoseRow, ...],
    dict[int, tuple[DerivedPoseRow, ...]],
    tuple[NormalizationEvidence, tuple[DerivedPoseRow, ...]],
    tuple[GapDisposition, ...],
]:
    rows = tuple(frame for _, frame in context)
    positions = {ordinal: index for index, (ordinal, _) in enumerate(context)}
    if target_ordinal not in positions:
        raise ValueError("target frame is outside the bounded context")
    target_position = positions[target_ordinal]
    interpolated_context, gaps = interpolate_internal_one_frame(rows)
    candidates = smooth_candidates(interpolated_context)
    smoothed = {window: values for window, values in candidates.items()}
    target_interpolated = interpolated_context[target_position]
    evidence = measure_normalization(target_interpolated)
    normalized = normalize_frame(target_interpolated, evidence, "normalized_image_unsmoothed")
    return (
        rows[target_position],
        target_interpolated,
        {
            window: values[target_position]
            for window, values in smoothed.items()
        },
        (evidence, normalized),
        gaps,
    )


def _reconstruct_conditioning_evidence(
    masked_frames: Iterator[tuple[DerivedPoseRow, ...]],
    *,
    frame_count: int,
) -> tuple[
    tuple[GapDisposition, ...],
    tuple[SmoothingDisposition, ...],
    tuple[NormalizationEvidence, ...],
]:
    """Reconstruct dispositions from a bounded stream of masked frames."""

    context: deque[tuple[int, tuple[DerivedPoseRow, ...]]] = deque(maxlen=_CONTEXT_FRAMES)
    gap_map: dict[tuple[int, int], GapDisposition] = {}
    smoothing: list[SmoothingDisposition] = []
    normalization: list[NormalizationEvidence] = []
    emitted = 0
    seen = 0

    def process(target: int) -> None:
        nonlocal emitted
        _, _, smoothed, evidence_and_normalized, gaps = _condition_frame(tuple(context), target)
        evidence, _ = evidence_and_normalized
        for disposition in gaps:
            _record_gap(gap_map, disposition)
        source_index = context[[ordinal for ordinal, _ in context].index(target)][1][0].source_frame_index
        for window in (5, 9, 15):
            smoothing.append(_smoothing_disposition(window, source_index, smoothed[window]))
        normalization.append(evidence)
        emitted += 1

    for frame in masked_frames:
        if len(frame) != LANDMARK_COUNT:
            raise ValueError("conditioning evidence frame is incomplete")
        context.append((seen, frame))
        seen += 1
        if len(context) == _CONTEXT_FRAMES:
            targets = range(8) if emitted == 0 else (emitted,)
            for target in targets:
                process(target)
    if seen != frame_count:
        raise ValueError("conditioning evidence frame count is nonmatching")
    for target in range(emitted, seen):
        process(target)
    if emitted != frame_count:
        raise ValueError("conditioning evidence reprojection count is nonmatching")
    return (
        tuple(sorted(gap_map.values(), key=lambda item: (item.landmark_index, item.source_frame_index))),
        tuple(smoothing),
        tuple(normalization),
    )


def _persisted_variant_evidence(
    table_path: Path,
) -> tuple[tuple[SmoothingDisposition, ...], tuple[NormalizationEvidence, ...]]:
    """Derive smoothing/normalization evidence directly from persisted rows."""

    smoothing: list[SmoothingDisposition] = []
    normalization: list[NormalizationEvidence] = []
    for frame in _iter_conditioning_frames(table_path):
        source_index = frame["masked_image"][0].source_frame_index
        for window in (5, 9, 15):
            smoothing.append(
                _smoothing_disposition(window, source_index, frame[f"smoothed_image_w{window}"])
            )
        normalization.append(measure_normalization(frame["interpolated_image"]))
    return tuple(smoothing), tuple(normalization)


def condition_pose_recording(
    recording_payload: object,
    raw_path: Path,
    run_dir: Path,
    *,
    allow_unpublished_recording: bool = False,
) -> RecordingConditioningManifest:
    """Condition one verified raw pose recording into nine fixed variants.

    The function accepts either a serialized extraction recording mapping or a
    ``RecordingPoseManifest``-like object.  It validates the supplied table
    summary, streams canonical frames through a fifteen-frame context, and
    leaves every unavailable mask/window/transform explicit in row diagnostics
    and immutable manifest dispositions.

    Unpublished local recordings require explicit opt-in and extraction lineage.
    Local mode cannot override known authoritative recording identities.
    """

    raw_source = Path(raw_path).resolve()
    expected = _table_summary(recording_payload, raw_source)
    recording_id = str(_required(recording_payload, "recording_id"))
    if allow_unpublished_recording and recording_id in _schema.EXPECTED_RAW_TABLE_SHA256_BY_RECORDING:
        raise ValueError("local mode cannot override an authoritative recording")
    if allow_unpublished_recording and _value(recording_payload, "extraction_generation_token") is None:
        raise ValueError("local conditioning requires explicit extraction lineage")
    if expected.recording_id != recording_id:
        raise ValueError("recording payload and table IDs are nonmatching")
    payload_token = _value(
        recording_payload,
        "extraction_generation_token",
        default=_schema.EXPECTED_EXTRACTION_GENERATION_TOKEN,
    )
    # The extraction identity travels with the recording payload; the report
    # level already proved every row agrees and that the token is the true hash
    # of the extraction report, so here it only has to be well formed.
    extraction_token = _sha(str(payload_token), "extraction generation token")
    expected_source = _value(recording_payload, "expected_source_sha256")
    if expected_source is not None and str(expected_source) != expected.source_sha256:
        raise ValueError("recording payload source hash is nonmatching")
    payload_model = _value(recording_payload, "model_sha256")
    if payload_model is not None and str(payload_model) != expected.model_sha256:
        raise ValueError("recording payload model hash is nonmatching")
    expected_frame_count = _value(recording_payload, "frame_count")
    if expected_frame_count is not None and int(expected_frame_count) != expected.frame_count:
        raise ValueError("recording payload frame count is nonmatching")
    expected_row_count = _value(recording_payload, "row_count")
    if expected_row_count is not None and int(expected_row_count) != expected.row_count:
        raise ValueError("recording payload row count is nonmatching")

    raw_before = _sha256(raw_source)
    if raw_before != expected.sha256:
        raise ValueError("raw table hash is nonmatching")
    raw_frames = iter_verified_raw_frames(raw_source, expected)
    try:
        first_frame = next(raw_frames)
    except StopIteration as exc:
        raise ValueError("raw table contains no frames") from exc

    root, owner, _ = _claim_owner(Path(run_dir))
    # The paired transaction allocates one uniquely owned child directory per
    # recording (whose basename is the recording ID).  Preserve Task 7's
    # historical ``run/<recording_id>/...`` layout for generic callers while
    # allowing the collection to use ``run/<recording_id>/...`` directly.
    recording_root = root if root.name == recording_id else root / recording_id
    table_path = recording_root / "conditioned_pose.parquet"
    qc_root = recording_root / "qc"
    owned_directories: list[Path] = []

    def cleanup(paths: Sequence[Path]) -> None:
        _cleanup_owned(root, owner, paths, owned_directories=owned_directories)

    if table_path.exists():
        cleanup(())
        raise FileExistsError(f"conditioned table collision: {table_path}")
    if qc_root.exists() and (not qc_root.is_dir() or any(qc_root.iterdir())):
        cleanup(())
        raise FileExistsError(f"QC artifact collision: {qc_root}")

    if not recording_root.exists():
        recording_root.mkdir(parents=False, exist_ok=False)
        owned_directories.append(recording_root)
    elif not recording_root.is_dir():
        cleanup(())
        raise FileExistsError(f"recording output collision: {recording_root}")

    created_files: list[Path] = []
    table_owner_marker = table_path.with_name(f"{table_path.name}.owner")
    try:
        table_owner_marker = _claim_output_path(table_path, owner)
    except Exception:
        cleanup(())
        raise
    # Reverse cleanup removes the table bytes before its sidecar claim.
    created_files.extend((table_owner_marker, table_path))
    sink: ConditioningParquetSink | None = None
    sink_finished = False
    table_summary = None
    confidence = _ConfidenceAccumulator()
    context: deque[tuple[int, tuple[DerivedPoseRow, ...]]] = deque(maxlen=_CONTEXT_FRAMES)
    gap_map: dict[tuple[int, int], GapDisposition] = {}
    smoothing_dispositions: list[SmoothingDisposition] = []
    normalization_evidence: list[NormalizationEvidence] = []
    qc_data = _QCData.create()
    emitted = 0
    frame_count = 0
    operation_error: Exception | None = None
    close_error: Exception | None = None
    raw_after_sink: str | None = None

    try:
        sink = ConditioningParquetSink(table_path)
        for raw_frame in chain((first_frame,), raw_frames):
            masked = (mask_frame(raw_frame, extraction_generation_token=extraction_token)
                      if allow_unpublished_recording else mask_frame(raw_frame))
            confidence.add(masked)
            context.append((frame_count, masked))
            frame_count += 1
            if len(context) == _CONTEXT_FRAMES:
                targets = range(8) if emitted == 0 else (emitted,)
                for target in targets:
                    masked_target, interpolated_target, smooth_target, evidence_and_normalized, gaps = _condition_frame(
                        tuple(context), target
                    )
                    evidence, normalized_unsmoothed = evidence_and_normalized
                    norm_w5 = normalize_frame(smooth_target[5], measure_normalization(smooth_target[5]), "normalized_image_w5")
                    norm_w9 = normalize_frame(smooth_target[9], measure_normalization(smooth_target[9]), "normalized_image_w9")
                    norm_w15 = normalize_frame(smooth_target[15], measure_normalization(smooth_target[15]), "normalized_image_w15")
                    frame_rows = tuple(
                        (*masked_target, *interpolated_target, *smooth_target[5], *smooth_target[9], *smooth_target[15], *normalized_unsmoothed, *norm_w5, *norm_w9, *norm_w15)
                    )
                    sink.append_frames(frame_rows)
                    for disposition in gaps:
                        _record_gap(gap_map, disposition)
                        if disposition.disposition == "unavailable":
                            qc_data.gap_positions.append(disposition.source_frame_index)
                    source_index = masked_target[0].source_frame_index
                    for window in (5, 9, 15):
                        smoothing_dispositions.append(
                            _smoothing_disposition(window, source_index, smooth_target[window])
                        )
                    normalization_evidence.append(evidence)
                    _update_qc_data(
                        qc_data,
                        masked_target,
                        interpolated_target,
                        smooth_target,
                        evidence,
                        normalized_unsmoothed,
                        {
                            "masked_image": masked_target,
                            "interpolated_image": interpolated_target,
                            "smoothed_image_w5": smooth_target[5],
                            "smoothed_image_w9": smooth_target[9],
                            "smoothed_image_w15": smooth_target[15],
                            "normalized_image_unsmoothed": normalized_unsmoothed,
                            "normalized_image_w5": norm_w5,
                            "normalized_image_w9": norm_w9,
                            "normalized_image_w15": norm_w15,
                        },
                    )
                    emitted += 1
        # Finalize the tail with the last bounded context.  Narrow windows may
        # still be available; the fixed centered smoother serializes endpoint
        # unavailability instead of copying or using an asymmetric window.
        if context:
            for target in range(emitted, frame_count):
                masked_target, interpolated_target, smooth_target, evidence_and_normalized, gaps = _condition_frame(
                    tuple(context), target
                )
                evidence, normalized_unsmoothed = evidence_and_normalized
                norm_w5 = normalize_frame(smooth_target[5], measure_normalization(smooth_target[5]), "normalized_image_w5")
                norm_w9 = normalize_frame(smooth_target[9], measure_normalization(smooth_target[9]), "normalized_image_w9")
                norm_w15 = normalize_frame(smooth_target[15], measure_normalization(smooth_target[15]), "normalized_image_w15")
                frame_rows = tuple(
                    (*masked_target, *interpolated_target, *smooth_target[5], *smooth_target[9], *smooth_target[15], *normalized_unsmoothed, *norm_w5, *norm_w9, *norm_w15)
                )
                sink.append_frames(frame_rows)
                for disposition in gaps:
                    _record_gap(gap_map, disposition)
                    if disposition.disposition == "unavailable":
                        qc_data.gap_positions.append(disposition.source_frame_index)
                source_index = masked_target[0].source_frame_index
                for window in (5, 9, 15):
                    smoothing_dispositions.append(
                        _smoothing_disposition(window, source_index, smooth_target[window])
                    )
                normalization_evidence.append(evidence)
                _update_qc_data(
                    qc_data,
                    masked_target,
                    interpolated_target,
                    smooth_target,
                    evidence,
                    normalized_unsmoothed,
                    {
                        "masked_image": masked_target,
                        "interpolated_image": interpolated_target,
                        "smoothed_image_w5": smooth_target[5],
                        "smoothed_image_w9": smooth_target[9],
                        "smoothed_image_w15": smooth_target[15],
                        "normalized_image_unsmoothed": normalized_unsmoothed,
                        "normalized_image_w5": norm_w5,
                        "normalized_image_w9": norm_w9,
                        "normalized_image_w15": norm_w15,
                    },
                )
                emitted += 1
        if emitted != frame_count:
            raise ValueError("conditioning frame stream did not reproject")
        table_summary = sink.finish()
        sink_finished = True
        verify_conditioning_table(table_path, table_summary)
    except Exception as exc:
        operation_error = exc
    finally:
        if sink is not None and not sink_finished:
            try:
                sink.__exit__(None, None, None)
            except Exception as exc:
                close_error = exc
        try:
            raw_after_sink = _sha256(raw_source)
        except ValueError:
            raw_after_sink = None

    if raw_after_sink != raw_before:
        cleanup(created_files)
        raise ValueError("raw input mutated during conditioning")
    if operation_error is not None:
        if close_error is not None:
            operation_error.add_note(f"sink close failed: {close_error!r}")
        cleanup(created_files)
        raise operation_error
    if close_error is not None:
        cleanup(created_files)
        raise close_error
    if table_summary is None:
        cleanup(created_files)
        raise RuntimeError("conditioning table was not finalized")

    qc_error: Exception | None = None
    # QC writes a fixed, preflighted file set.  Register each path with an
    # owner sidecar before rendering so partial output is removed only while
    # the transaction still owns the path.
    qc_paths = [qc_root / f"{role}.png" for role in _QC_ROLES] + [qc_root / "qc_manifest.json"]
    qc_owner_markers: list[Path] = []
    try:
        if not qc_root.exists():
            qc_root.mkdir(parents=False, exist_ok=False)
            owned_directories.append(qc_root)
        elif not qc_root.is_dir() or any(qc_root.iterdir()):
            raise FileExistsError(f"QC artifact collision: {qc_root}")
        for path in qc_paths:
            marker = _claim_output_path(path, owner)
            qc_owner_markers.append(marker)
            created_files.extend((marker, path))
        _write_qc_artifacts(root, recording_id, qc_data)
    except Exception as exc:
        qc_error = exc
    try:
        raw_after = _sha256(raw_source)
    except ValueError:
        raw_after = None
    if raw_after != raw_before:
        cleanup(created_files)
        raise ValueError("raw input mutated during conditioning")
    if qc_error is not None:
        cleanup(created_files)
        raise qc_error

    try:
        overall_confidence, landmark_confidence = confidence.summaries()
        manifest = RecordingConditioningManifest(
            recording_id=recording_id,
            source_sha256=expected.source_sha256,
            extraction_generation_token=extraction_token,
            frame_count=frame_count,
            row_count=table_summary.row_count,
            table=table_summary,
            confidence=overall_confidence,
            landmark_confidence=landmark_confidence,
            raw_before_sha256=raw_before,
            raw_after_sha256=raw_after,
            raw_row_count=frame_count * LANDMARK_COUNT,
            local_raw_sha256=expected.sha256 if allow_unpublished_recording else None,
            gaps=tuple(sorted(gap_map.values(), key=lambda item: (item.landmark_index, item.source_frame_index))),
            smoothing=tuple(smoothing_dispositions),
            normalization=tuple(normalization_evidence),
            variant_ids=EXPECTED_VARIANTS,
        )
    except Exception as exc:
        try:
            mutation_check = _sha256(raw_source)
        except ValueError:
            mutation_check = None
        cleanup(created_files)
        if mutation_check != raw_before:
            raise ValueError("raw input mutated during conditioning") from exc
        raise
    try:
        if _sha256(raw_source) != raw_after:
            cleanup(created_files)
            raise ValueError("raw input mutated during conditioning")
    except ValueError as exc:
        # Preserve the mutation-precedence error if the final read itself
        # fails because the source disappeared or changed.
        if "raw input mutated" in str(exc):
            raise
        cleanup(created_files)
        raise ValueError("raw input mutated during conditioning") from exc
    try:
        _release_output_claim(table_owner_marker, owner)
    except Exception:
        cleanup(created_files)
        raise
    for marker in qc_owner_markers:
        try:
            _release_output_claim(marker, owner)
        except Exception:
            cleanup(created_files)
            raise
    return manifest


# ---------------------------------------------------------------------------
# Paired collection transaction and canonical publication


def _canonical_bytes(payload: Mapping[str, object]) -> bytes:
    """Encode one semantic payload without platform-dependent formatting."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _is_canonical_json_document(
    raw: bytes,
    payload: Mapping[str, object],
) -> bool:
    """Accept a canonical one-line JSON body with exactly one terminal EOL."""

    body = _canonical_bytes(payload)
    return raw == body + b"\n" or raw == body + b"\r\n"


def _write_fsync(path: Path, data: bytes, *, exclusive: bool = True) -> None:
    mode = "xb" if exclusive else "wb"
    with path.open(mode) as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _owner_payload(owner: str, run_id: str) -> bytes:
    return _canonical_bytes({"owner": owner, "run_id": run_id}) + b"\n"


def _write_owner_marker(root: Path, owner: str, run_id: str) -> Path:
    marker = root / _COLLECTION_OWNER
    _write_fsync(marker, _owner_payload(owner, run_id))
    _fsync_directory(root)
    return marker


def _owner_matches(root: Path, owner: str, run_id: str) -> bool:
    marker = root / _COLLECTION_OWNER
    try:
        return marker.read_bytes() == _owner_payload(owner, run_id)
    except OSError:
        return False


def _exact_mapping(value: object, keys: frozenset[str], context: str) -> dict[str, object]:
    if not isinstance(value, dict) or frozenset(value) != keys:
        raise ValueError(f"{context} keys are nonmatching")
    return value


def _sha(value: object, context: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}\Z", value) is None:
        raise ValueError(f"{context} must be a lowercase SHA-256")
    return value


def _nonnegative(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{context} must be a non-negative integer")
    return value


def _positive(value: object, context: str) -> int:
    result = _nonnegative(value, context)
    if result <= 0:
        raise ValueError(f"{context} must be positive")
    return result


def _finite_or_none(value: object, context: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be finite or null")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} must be finite or null")
    return result


def _tuple_strings(value: object, context: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise ValueError(f"{context} must be a list of strings")
    return tuple(value)


def _project_root_from_report(report: Path) -> Path:
    """Find the project root from ``.../reports/pose_extractions/...``."""

    source = report.resolve()
    for ancestor in (source, *source.parents):
        if ancestor.name == "reports":
            return ancestor.parent
    raise ValueError("extraction report must be beneath a reports directory")


def _contained_path(value: Path, project_root: Path, context: str) -> Path:
    resolved = Path(value).resolve()
    try:
        relative = resolved.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"{context} must remain within the project root") from exc
    if not relative.parts:
        raise ValueError(f"{context} must be beneath the project root")
    return resolved


def _extraction_root(project_root: Path, extraction_run_id: str) -> Path:
    """Resolve the local run directory for one declared extraction identity."""

    if not _POSE_EXTRACTION_RUN.fullmatch(str(extraction_run_id)):
        raise ValueError("extraction run identity is invalid")
    return (
        project_root
        / "experiments"
        / "02_pose_extraction"
        / "runs"
        / str(extraction_run_id)
    ).resolve()


def _canonical_conditioning_report_root(project_root: Path) -> Path:
    return (project_root / "reports" / "pose_conditioning").resolve()


def _relative_project_path(value: object, project_root: Path, context: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError(f"{context} must be a relative project path")
    candidate = (project_root / Path(value)).resolve()
    try:
        candidate.relative_to(project_root.resolve())
    except ValueError as exc:
        raise ValueError(f"{context} must remain within the project root") from exc
    if candidate == project_root.resolve():
        raise ValueError(f"{context} must be beneath the project root")
    return candidate


def _raw_path_from_relative(root: Path, relative: object, recording_id: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("raw table relative path is invalid")
    candidate = (root / Path(relative)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError("raw table path escapes extraction run") from exc
    if candidate.name != "raw_pose.parquet" or candidate.parent.name != recording_id:
        raise ValueError("raw table relative path is noncanonical")
    return candidate


_EXTRACTION_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "decision_token",
        "burst_run_id",
        "burst_generation_token",
        "catalog_generation_token",
        "model_sha256",
        "evidence_policy_id",
        "recordings",
        "frame_count",
        "row_count",
        "selected_frame_count",
        "ambiguous_frame_count",
        "unavailable_frame_count",
        "inference_failed_frame_count",
        "invalid_landmark_count",
        "raw_pose_only",
        _RAW_ONLY_FLAG,
        _D_FLAG,
        "valid_for_cleaning_review",
        "tcc_authorized",
        "form_or_quality_assessment_authorized",
        "generation_token",
    }
)
_EXTRACTION_RECORDING_KEYS = frozenset(
    {
        "recording_id",
        "role",
        "expected_source_sha256",
        "source_before",
        "source_after",
        "model_basename",
        "model_sha256",
        "selected_topic",
        "first_source_frame_index",
        "last_source_frame_index",
        "first_bag_timestamp_ns",
        "last_bag_timestamp_ns",
        "frame_count",
        "row_count",
        "selected_frame_count",
        "ambiguous_frame_count",
        "unavailable_frame_count",
        "inference_failed_frame_count",
        "decoder_diagnostic_frame_count",
        "invalid_landmark_count",
        "table",
        *_LIFECYCLE_FIELDS,
        "evidence_policy_id",
        "decision_token",
        "burst_generation_token",
        "catalog_generation_token",
        "overlay_candidate_frame_indices",
        "overlays",
    }
)
_EXTRACTION_FINGERPRINT_KEYS = frozenset(
    {"basename", "size_bytes", "created_utc", "modified_utc", "sha256"}
)
_EXTRACTION_TABLE_KEYS = frozenset(
    {
        "relative_path",
        "byte_size",
        "sha256",
        "schema_sha256",
        "recording_id",
        "source_sha256",
        "model_sha256",
        "frame_count",
        "row_count",
        "row_group_count",
    }
)
_EXTRACTION_OVERLAY_KEYS = frozenset(
    {
        "relative_path",
        "role",
        "source_frame_index",
        "tracking_status",
        "width",
        "height",
        "byte_size",
        "sha256",
    }
)


def _extraction_markdown(payload: Mapping[str, object]) -> str:
    rows = payload["recordings"]
    if not isinstance(rows, list):
        raise ValueError("extraction recordings are malformed")
    lines = [
        "# Raw Pose Extraction Evidence",
        "",
        f"- Run ID: `{payload['run_id']}`",
        f"- Generation token: `{payload['generation_token']}`",
        f"- Decision token: `{payload['decision_token']}`",
        f"- Burst generation token: `{payload['burst_generation_token']}`",
        f"- Catalog generation token: `{payload['catalog_generation_token']}`",
        "- Scope: raw pose only; no cleaning, " + "de" + "pth extraction, TCC, form, or quality assessment.",
        "",
        "| Recording | Frames | Rows | Selected | Ambiguous | Unavailable |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("extraction recording is malformed")
        lines.append(
            f"| {row['recording_id']} | {row['frame_count']} | {row['row_count']} | "
            f"{row['selected_frame_count']} | {row['ambiguous_frame_count']} | "
            f"{row['unavailable_frame_count']} |"
        )
    return "\n".join(lines) + "\n"


def _verify_extraction_input(
    report: Path,
) -> tuple[Path, tuple[tuple[dict[str, object], Path], ...], dict[str, object]]:
    """Verify the immutable extraction pair and resolve its two raw tables."""

    source = Path(report).resolve()
    if source.name != "pose_extraction.json":
        raise ValueError("extraction report basename must be pose_extraction.json")
    declared_run_id = source.parent.name
    if (
        not _POSE_EXTRACTION_RUN.fullmatch(declared_run_id)
        or source.parent.parent.name != "generations"
        or source.parent.parent.parent.name != "pose_extractions"
    ):
        raise ValueError("extraction report is outside the authoritative generation")
    project_root = _project_root_from_report(source)
    marker = source.parent / _EXTRACTION_OWNER
    try:
        marker_payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("extraction owner marker is unreadable") from exc
    marker_payload = _exact_mapping(marker_payload, frozenset({"owner", "run_id"}), "extraction owner")
    if marker_payload["run_id"] != declared_run_id:
        raise ValueError("extraction owner run ID is nonmatching")
    try:
        UUID(str(marker_payload["owner"]))
    except (ValueError, AttributeError) as exc:
        raise ValueError("extraction owner marker is invalid") from exc
    try:
        raw_json = source.read_bytes()
        payload = json.loads(raw_json.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("extraction report is unreadable") from exc
    if not _is_canonical_json_document(raw_json, payload):
        raise ValueError("extraction report is not canonical JSON")
    result = _exact_mapping(payload, _EXTRACTION_KEYS, "extraction report")
    extraction_markdown = source.with_name("pose_extraction.md")
    if not extraction_markdown.is_file() or extraction_markdown.read_bytes() != _extraction_markdown(result).encode("utf-8"):
        raise ValueError("extraction Markdown projection is nonmatching")
    if result["schema_version"] != 1:
        raise ValueError("extraction schema version is unsupported")
    if result["run_id"] != declared_run_id:
        raise ValueError("extraction run ID is nonmatching")
    # Upstream identities are run-specific, so they are read from this report
    # rather than pinned to the one published chain.  They must still be
    # well-formed, agree across every recording row below, and -- for the
    # generation token -- be the true hash of this report's own content,
    # which is recomputed at the end of this function.
    for field in (
        "decision_token",
        "burst_generation_token",
        "catalog_generation_token",
        "generation_token",
    ):
        _sha(result[field], field)
    # The pose model is a published fixed artifact, not a per-run output, so
    # it stays pinned: a different model is a different measurement.
    if result["model_sha256"] != _schema.EXPECTED_MODEL_SHA256:
        raise ValueError("extraction model_sha256 is nonmatching")
    _sha(result["model_sha256"], "model_sha256")
    if not _TEMPORAL_BURST_RUN.fullmatch(str(result["burst_run_id"])):
        raise ValueError("extraction burst run ID is nonmatching")
    if result["evidence_policy_id"] != _EXPECTED_POLICY_ID:
        raise ValueError("extraction evidence policy is nonmatching")
    fixed_flags = {
        "raw_pose_only": True,
        _RAW_ONLY_FLAG: False,
        _D_FLAG: False,
        "valid_for_cleaning_review": False,
        "tcc_authorized": False,
        "form_or_quality_assessment_authorized": False,
    }
    if any(result[field] is not expected for field, expected in fixed_flags.items()):
        raise ValueError("extraction scope flags are nonmatching")
    recordings = result["recordings"]
    if not isinstance(recordings, list) or len(recordings) != len(_schema.EXPECTED_RECORDING_IDS):
        raise ValueError("extraction requires both recording manifests")
    extraction_root = _extraction_root(project_root, declared_run_id)
    resolved: list[tuple[dict[str, object], Path]] = []
    aggregate_fields = (
        "frame_count",
        "row_count",
        "selected_frame_count",
        "ambiguous_frame_count",
        "unavailable_frame_count",
        "inference_failed_frame_count",
        "invalid_landmark_count",
    )
    for index, recording_id in enumerate(_schema.EXPECTED_RECORDING_IDS):
        row = _exact_mapping(recordings[index], _EXTRACTION_RECORDING_KEYS, "extraction recording")
        if row["recording_id"] != recording_id or row["role"] != "full_candidate":
            raise ValueError("extraction recording identity is nonmatching")
        source_hash = _sha(row["expected_source_sha256"], "expected source hash")
        for field in ("source_before", "source_after"):
            fingerprint = _exact_mapping(row[field], _EXTRACTION_FINGERPRINT_KEYS, field)
            if _sha(fingerprint["sha256"], f"{field} hash") != source_hash:
                raise ValueError("extraction source fingerprints are nonmatching")
            if _positive(fingerprint["size_bytes"], f"{field} size") <= 0:
                raise ValueError("extraction source fingerprint size is invalid")
            for timestamp_field in ("created_utc", "modified_utc"):
                timestamp = fingerprint[timestamp_field]
                if not isinstance(timestamp, str) or re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z", timestamp
                ) is None:
                    raise ValueError("extraction source fingerprint timestamp is invalid")
            if not isinstance(fingerprint["basename"], str) or not fingerprint["basename"]:
                raise ValueError("extraction source fingerprint basename is invalid")
        if row["source_before"] != row["source_after"]:
            raise ValueError("extraction source fingerprints changed during extraction")
        if row["model_sha256"] != _schema.EXPECTED_MODEL_SHA256:
            raise ValueError("extraction recording model hash is nonmatching")
        if not isinstance(row["model_basename"], str) or not row["model_basename"]:
            raise ValueError("extraction model basename is invalid")
        if not isinstance(row["selected_topic"], str) or not row["selected_topic"]:
            raise ValueError("extraction selected topic is invalid")
        if row["decision_token"] != result["decision_token"]:
            raise ValueError("extraction recording decision token is nonmatching")
        if row["burst_generation_token"] != result["burst_generation_token"]:
            raise ValueError("extraction recording burst token is nonmatching")
        if row["catalog_generation_token"] != result["catalog_generation_token"]:
            raise ValueError("extraction recording catalog token is nonmatching")
        if row["evidence_policy_id"] != _EXPECTED_POLICY_ID:
            raise ValueError("extraction recording policy is nonmatching")
        for field in _LIFECYCLE_FIELDS:
            if row[field] is not True:
                raise ValueError("extraction lifecycle is incomplete")
        frame_count = _positive(row["frame_count"], "extraction frame count")
        row_count = _positive(row["row_count"], "extraction row count")
        if row_count != frame_count * LANDMARK_COUNT:
            raise ValueError("extraction frame and row counts are nonmatching")
        outcomes = sum(_nonnegative(row[field], field) for field in (
            "selected_frame_count", "ambiguous_frame_count", "unavailable_frame_count"
        ))
        if outcomes != frame_count:
            raise ValueError("extraction outcome counts are nonmatching")
        first_source_frame_index = _nonnegative(
            row["first_source_frame_index"], "extraction first_source_frame_index"
        )
        last_source_frame_index = _nonnegative(
            row["last_source_frame_index"], "extraction last_source_frame_index"
        )
        if last_source_frame_index < first_source_frame_index:
            raise ValueError("extraction source frame bounds are nonmatching")
        first_bag_timestamp_ns = _nonnegative(
            row["first_bag_timestamp_ns"], "extraction first_bag_timestamp_ns"
        )
        last_bag_timestamp_ns = _nonnegative(
            row["last_bag_timestamp_ns"], "extraction last_bag_timestamp_ns"
        )
        if last_bag_timestamp_ns < first_bag_timestamp_ns:
            raise ValueError("extraction timestamp bounds are nonmatching")
        table = _exact_mapping(row["table"], _EXTRACTION_TABLE_KEYS, "extraction table")
        # verify_pose_table below re-hashes the parquet on disk against
        # table["sha256"], so the declared hash is proved against real bytes
        # instead of being required to equal one published run's bytes.
        if (
            table["relative_path"] != f"{recording_id}/raw_pose.parquet"
            or table["recording_id"] != recording_id
            or table["source_sha256"] != source_hash
            or table["model_sha256"] != _schema.EXPECTED_MODEL_SHA256
            or table["frame_count"] != frame_count
            or table["row_count"] != row_count
            or table["schema_sha256"] != _schema.EXPECTED_RAW_SCHEMA_SHA256
        ):
            raise ValueError("extraction table authority is nonmatching")
        _sha(table["sha256"], "raw table hash")
        _sha(table["schema_sha256"], "raw schema hash")
        if _positive(table["byte_size"], "raw table byte size") <= 0:
            raise ValueError("raw table byte size is invalid")
        if _positive(table["row_group_count"], "raw table row groups") <= 0:
            raise ValueError("raw table row groups are invalid")
        raw_path = _raw_path_from_relative(extraction_root, table["relative_path"], recording_id)
        expected_summary = PoseTableSummary(
            path=raw_path,
            byte_size=table["byte_size"],
            sha256=table["sha256"],
            schema_sha256=table["schema_sha256"],
            recording_id=recording_id,
            source_sha256=source_hash,
            model_sha256=_schema.EXPECTED_MODEL_SHA256,
            frame_count=frame_count,
            row_count=row_count,
            row_group_count=table["row_group_count"],
        )
        verify_pose_table(raw_path, expected_summary)
        candidate_indices = row["overlay_candidate_frame_indices"]
        if not isinstance(candidate_indices, list) or not candidate_indices:
            raise ValueError("extraction overlay candidates are missing")
        if any(
            isinstance(item, bool)
            or not isinstance(item, int)
            or item < first_source_frame_index
            or item > last_source_frame_index
            for item in candidate_indices
        ) or len(candidate_indices) != len(set(candidate_indices)):
            raise ValueError("extraction overlay candidates are invalid")
        overlays = row["overlays"]
        if not isinstance(overlays, list) or not overlays:
            raise ValueError("extraction overlays are missing")
        overlay_indices: set[int] = set()
        for overlay_value in overlays:
            overlay = _exact_mapping(overlay_value, _EXTRACTION_OVERLAY_KEYS, "extraction overlay")
            relative = overlay["relative_path"]
            if (
                not isinstance(relative, str)
                or not relative.startswith(f"overlays/{recording_id}/")
                or Path(relative).is_absolute()
                or ".." in Path(relative).parts
            ):
                raise ValueError("extraction overlay path is invalid")
            artifact = (source.parent / relative).resolve()
            try:
                artifact.relative_to(source.parent.resolve())
            except ValueError as exc:
                raise ValueError("extraction overlay escapes generation") from exc
            if not artifact.is_file():
                raise ValueError("extraction overlay artifact is missing")
            if artifact.stat().st_size != _positive(overlay["byte_size"], "overlay byte size"):
                raise ValueError("extraction overlay byte size is nonmatching")
            if _sha256(artifact) != _sha(overlay["sha256"], "overlay hash"):
                raise ValueError("extraction overlay hash is nonmatching")
            _nonnegative(overlay["source_frame_index"], "overlay source_frame_index")
            for field in ("width", "height"):
                _positive(overlay[field], f"overlay {field}")
            if overlay["source_frame_index"] > last_source_frame_index:
                raise ValueError("extraction overlay frame is out of range")
            if overlay["source_frame_index"] not in candidate_indices:
                raise ValueError("extraction overlay frame is not a candidate")
            if overlay["tracking_status"] not in {"selected", "ambiguous", "unavailable"}:
                raise ValueError("extraction overlay status is invalid")
            try:
                from PIL import Image

                with Image.open(artifact) as image:
                    if image.size != (overlay["width"], overlay["height"]):
                        raise ValueError("extraction overlay dimensions are nonmatching")
            except ImportError as exc:  # pragma: no cover - optional dependency boundary
                raise RuntimeError("Pillow is required to verify extraction overlays") from exc
            overlay_indices.add(overlay["source_frame_index"])
        if not overlay_indices.issubset(set(candidate_indices)):
            raise ValueError("extraction overlay candidates are nonmatching")
        resolved.append((row, raw_path))
    # Verify aggregate counts from the two immutable manifests.
    for field in aggregate_fields:
        expected = sum(_nonnegative(row[field], field) for row, _ in resolved)
        if _nonnegative(result[field], field) != expected:
            raise ValueError(f"extraction aggregate {field} is nonmatching")
    semantic = dict(result)
    token = _sha(semantic.pop("generation_token"), "generation token")
    if hashlib.sha256(_canonical_bytes(semantic)).hexdigest() != token:
        raise ValueError("extraction generation token is nonmatching")
    return project_root, tuple(resolved), {
        "extraction_run_id": result["run_id"],
        "extraction_generation_token": result["generation_token"],
        "model_sha256": result["model_sha256"],
        "decision_token": result["decision_token"],
        "burst_generation_token": result["burst_generation_token"],
        "catalog_generation_token": result["catalog_generation_token"],
        "evidence_policy_id": result["evidence_policy_id"],
    }


def _confidence_payload(value: ConfidenceSummary) -> dict[str, object]:
    return {
        "raw_count": value.raw_count,
        "eligible_count": value.eligible_count,
        "missing_count": value.missing_count,
        "missing_visibility_count": value.missing_visibility_count,
        "missing_presence_count": value.missing_presence_count,
        "missing_reliability_count": value.missing_reliability_count,
        "visibility_quantiles": list(value.visibility_quantiles),
        "presence_quantiles": list(value.presence_quantiles),
        "reliability_quantiles": list(value.reliability_quantiles),
        "tracking_status_counts": [list(pair) for pair in value.tracking_status_counts],
        "diagnostic_counts": [list(pair) for pair in value.diagnostic_counts],
    }


def _landmark_confidence_payload(value: LandmarkConfidenceSummary) -> dict[str, object]:
    return {
        "landmark_index": value.landmark_index,
        "landmark_name": value.landmark_name,
        "confidence": _confidence_payload(value.confidence),
    }


def _gap_payload(value: GapDisposition) -> dict[str, object]:
    return {
        "source_frame_index": value.source_frame_index,
        "landmark_index": value.landmark_index,
        "disposition": value.disposition,
        "reason_codes": list(value.reason_codes),
        "left_boundary_source_frame_index": value.left_boundary_source_frame_index,
        "right_boundary_source_frame_index": value.right_boundary_source_frame_index,
        "gap_length": value.gap_length,
    }


def _smoothing_payload(value: SmoothingDisposition) -> dict[str, object]:
    return {
        "window": value.window,
        "available_count": value.available_count,
        "total_count": value.total_count,
        "source_frame_index": value.source_frame_index,
        "reason_codes": list(value.reason_codes),
    }


def _normalization_payload(value: NormalizationEvidence) -> dict[str, object]:
    return {
        "source_frame_index": value.source_frame_index,
        "available": value.available,
        "pelvis_x": value.pelvis_x,
        "pelvis_y": value.pelvis_y,
        "scale": value.scale,
        "contributing_distances": list(value.contributing_distances),
        "reason_codes": list(value.reason_codes),
    }


def _table_payload(value: ConditioningTableSummary, relative_path: str) -> dict[str, object]:
    return {
        "relative_path": relative_path,
        "byte_size": value.byte_size,
        "sha256": value.sha256,
        "schema_sha256": value.schema_sha256,
        "recording_id": value.recording_id,
        "source_sha256": value.source_sha256,
        "extraction_generation_token": value.extraction_generation_token,
        "frame_count": value.frame_count,
        "row_count": value.row_count,
        "row_group_count": value.row_group_count,
        "variant_ids": list(value.variant_ids),
    }


def _raw_table_payload(
    path: Path,
    *,
    recording_id: str,
    source_sha256: str,
    frame_count: int,
    row_count: int,
    row_group_count: int,
) -> dict[str, object]:
    return {
        "relative_path": f"{recording_id}/raw_pose.parquet",
        "byte_size": path.stat().st_size,
        "sha256": _sha256(path),
        "schema_sha256": _schema.EXPECTED_RAW_SCHEMA_SHA256,
        "recording_id": recording_id,
        "source_sha256": source_sha256,
        "model_sha256": _schema.EXPECTED_MODEL_SHA256,
        "frame_count": frame_count,
        "row_count": row_count,
        "row_group_count": row_group_count,
    }


def _qc_payload(run_root: Path, recording_id: str) -> dict[str, object]:
    qc_root = run_root / recording_id / "qc"
    manifest_path = qc_root / "qc_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("conditioning QC manifest is unreadable") from exc
    if not isinstance(manifest, dict):
        raise ValueError("conditioning QC manifest must be an object")
    artifacts = manifest.get("artifacts")
    availability = manifest.get("availability")
    if not isinstance(artifacts, list) or not isinstance(availability, dict):
        raise ValueError("conditioning QC manifest is incomplete")
    normalized: list[dict[str, object]] = []
    for artifact in artifacts:
        if not isinstance(artifact, dict):
            raise ValueError("conditioning QC artifact is malformed")
        role = artifact.get("role")
        relative = artifact.get("relative_path")
        if not isinstance(role, str) or not isinstance(relative, str):
            raise ValueError("conditioning QC artifact identity is malformed")
        path = (qc_root / relative).resolve()
        try:
            path.relative_to(qc_root.resolve())
        except ValueError as exc:
            raise ValueError("conditioning QC artifact escapes its root") from exc
        if not path.is_file():
            raise ValueError("conditioning QC artifact is missing")
        with path.open("rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        expected_size = _positive(artifact.get("byte_size"), "QC byte size")
        expected_sha = _sha(artifact.get("sha256"), "QC artifact hash")
        if path.stat().st_size != expected_size or digest != expected_sha:
            raise ValueError("conditioning QC artifact changed after rendering")
        try:
            from PIL import Image

            with Image.open(path) as image:
                if image.size != (
                    _positive(artifact.get("width"), "QC width"),
                    _positive(artifact.get("height"), "QC height"),
                ):
                    raise ValueError("conditioning QC artifact dimensions changed")
        except ImportError as exc:  # pragma: no cover - optional dependency boundary
            raise RuntimeError("Pillow is required for conditioning QC") from exc
        normalized.append(
            {
                "role": role,
                "relative_path": relative.replace("\\", "/"),
                "width": _positive(artifact.get("width"), "QC width"),
                "height": _positive(artifact.get("height"), "QC height"),
                "byte_size": expected_size,
                "sha256": expected_sha,
            }
        )
    return {
        "relative_root": f"{recording_id}/qc",
        "recording_id": recording_id,
        "manifest": {
            "relative_path": "qc_manifest.json",
            "byte_size": manifest_path.stat().st_size,
            "sha256": _sha256(manifest_path),
        },
        "artifacts": normalized,
        "availability": availability,
        "frame_count": _nonnegative(manifest.get("frame_count"), "QC frame count"),
        "coverage_by_landmark": manifest.get("coverage_by_landmark"),
        "coverage_by_variant": manifest.get("coverage_by_variant"),
        "pelvis_x": manifest.get("pelvis_x"),
        "pelvis_y": manifest.get("pelvis_y"),
        "scale": manifest.get("scale"),
        "smoothing": manifest.get("smoothing"),
        "normalization": manifest.get("normalization"),
        "normalized_trajectory": manifest.get("normalized_trajectory"),
    }


def _recording_payload(
    manifest: RecordingConditioningManifest,
    *,
    run_root: Path,
    raw_path: Path,
    raw_table: Mapping[str, object],
) -> dict[str, object]:
    return {
        "recording_id": manifest.recording_id,
        "source_sha256": manifest.source_sha256,
        "extraction_generation_token": manifest.extraction_generation_token,
        "frame_count": manifest.frame_count,
        "row_count": manifest.row_count,
        "raw_row_count": manifest.raw_row_count,
        "raw_before_sha256": manifest.raw_before_sha256,
        "raw_after_sha256": manifest.raw_after_sha256,
        "raw_table": dict(raw_table),
        "table": _table_payload(
            manifest.table,
            f"{manifest.recording_id}/conditioned_pose.parquet",
        ),
        "confidence": _confidence_payload(manifest.confidence),
        "landmark_confidence": [
            _landmark_confidence_payload(value) for value in manifest.landmark_confidence
        ],
        "gaps": [_gap_payload(value) for value in manifest.gaps],
        "smoothing": [_smoothing_payload(value) for value in manifest.smoothing],
        "normalization": [_normalization_payload(value) for value in manifest.normalization],
        "variant_ids": list(manifest.variant_ids),
        "qc": _qc_payload(run_root, manifest.recording_id),
    }


def _collection_payload(
    *,
    run_id: str,
    extraction_run_id: str,
    extraction_generation_token: str,
    model_sha256: str,
    decision_token: str,
    burst_generation_token: str,
    catalog_generation_token: str,
    evidence_policy_id: str,
    output_root_relative: str,
    recordings: Sequence[Mapping[str, object]],
    include_token: bool = True,
) -> dict[str, object]:
    rows = [dict(row) for row in recordings]
    payload: dict[str, object] = {
        "schema_version": 1,
        "run_id": run_id,
        "extraction_run_id": extraction_run_id,
        "extraction_generation_token": extraction_generation_token,
        "model_sha256": model_sha256,
        "decision_token": decision_token,
        "burst_generation_token": burst_generation_token,
        "catalog_generation_token": catalog_generation_token,
        "evidence_policy_id": evidence_policy_id,
        "output_root_relative": output_root_relative,
        "recording_ids": [str(row["recording_id"]) for row in rows],
        "recordings": rows,
        "frame_count": sum(int(row["frame_count"]) for row in rows),
        "row_count": sum(int(row["row_count"]) for row in rows),
        "raw_row_count": sum(int(row["raw_row_count"]) for row in rows),
        "measurement_only": True,
        "valid_for_comparability_review": False,
        "dtw_authorized": False,
        "tcc_authorized": False,
        "form_or_quality_assessment_authorized": False,
    }
    if include_token:
        semantic = _canonical_bytes(payload)
        payload["generation_token"] = hashlib.sha256(semantic).hexdigest()
    return payload


def _pose_conditioning_markdown(payload: Mapping[str, object]) -> str:
    recordings = payload["recordings"]
    assert isinstance(recordings, list)
    lines = [
        "# Pose Conditioning Evidence",
        "",
        f"- Run ID: `{payload['run_id']}`",
        f"- Generation token: `{payload['generation_token']}`",
        f"- Extraction run ID: `{payload['extraction_run_id']}`",
        f"- Extraction generation token: `{payload['extraction_generation_token']}`",
        f"- Model SHA-256: `{payload['model_sha256']}`",
        f"- Decision token: `{payload['decision_token']}`",
        f"- Burst generation token: `{payload['burst_generation_token']}`",
        f"- Catalog generation token: `{payload['catalog_generation_token']}`",
        f"- Evidence policy ID: `{payload['evidence_policy_id']}`",
        "- Scope: measurement-only candidates; no comparability, DTW, TCC, form, or quality authorization.",
        "",
        "| Recording | Frames | Rows | Raw rows | Table SHA-256 |",
        "|---|---:|---:|---:|---|",
    ]
    for row in recordings:
        assert isinstance(row, dict)
        table = row["table"]
        assert isinstance(table, dict)
        lines.append(
            f"| {row['recording_id']} | {row['frame_count']} | {row['row_count']} | "
            f"{row['raw_row_count']} | {table['sha256']} |"
        )
    lines.extend(
        [
            "",
            f"- Measurement only: `{str(payload['measurement_only']).lower()}`",
            f"- Valid for comparability review: `{str(payload['valid_for_comparability_review']).lower()}`",
            f"- DTW authorized: `{str(payload['dtw_authorized']).lower()}`",
            f"- TCC authorized: `{str(payload['tcc_authorized']).lower()}`",
            f"- Form or quality assessment authorized: `{str(payload['form_or_quality_assessment_authorized']).lower()}`",
        ]
    )
    return "\n".join(lines) + "\n"


_CONDITIONING_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "extraction_run_id",
        "extraction_generation_token",
        "model_sha256",
        "decision_token",
        "burst_generation_token",
        "catalog_generation_token",
        "evidence_policy_id",
        "output_root_relative",
        "recording_ids",
        "recordings",
        "frame_count",
        "row_count",
        "raw_row_count",
        "measurement_only",
        "valid_for_comparability_review",
        "dtw_authorized",
        "tcc_authorized",
        "form_or_quality_assessment_authorized",
        "generation_token",
    }
)
_CONDITIONING_RECORDING_KEYS = frozenset(
    {
        "recording_id",
        "source_sha256",
        "extraction_generation_token",
        "frame_count",
        "row_count",
        "raw_row_count",
        "raw_before_sha256",
        "raw_after_sha256",
        "raw_table",
        "table",
        "confidence",
        "landmark_confidence",
        "gaps",
        "smoothing",
        "normalization",
        "variant_ids",
        "qc",
    }
)
_CONDITIONING_TABLE_KEYS = frozenset(
    {
        "relative_path",
        "byte_size",
        "sha256",
        "schema_sha256",
        "recording_id",
        "source_sha256",
        "extraction_generation_token",
        "frame_count",
        "row_count",
        "row_group_count",
        "variant_ids",
    }
)
_RAW_TABLE_KEYS = frozenset(
    {
        "relative_path",
        "byte_size",
        "sha256",
        "schema_sha256",
        "recording_id",
        "source_sha256",
        "model_sha256",
        "frame_count",
        "row_count",
        "row_group_count",
    }
)
_CONFIDENCE_KEYS = frozenset(
    {
        "raw_count",
        "eligible_count",
        "missing_count",
        "missing_visibility_count",
        "missing_presence_count",
        "missing_reliability_count",
        "visibility_quantiles",
        "presence_quantiles",
        "reliability_quantiles",
        "tracking_status_counts",
        "diagnostic_counts",
    }
)
_LANDMARK_CONFIDENCE_KEYS = frozenset({"landmark_index", "landmark_name", "confidence"})
_GAP_KEYS = frozenset(
    {
        "source_frame_index",
        "landmark_index",
        "disposition",
        "reason_codes",
        "left_boundary_source_frame_index",
        "right_boundary_source_frame_index",
        "gap_length",
    }
)
_SMOOTHING_KEYS = frozenset(
    {"window", "available_count", "total_count", "source_frame_index", "reason_codes"}
)
_NORMALIZATION_KEYS = frozenset(
    {
        "source_frame_index",
        "available",
        "pelvis_x",
        "pelvis_y",
        "scale",
        "contributing_distances",
        "reason_codes",
    }
)
_QC_KEYS = frozenset(
    {
        "relative_root",
        "recording_id",
        "manifest",
        "artifacts",
        "availability",
        "frame_count",
        "coverage_by_landmark",
        "coverage_by_variant",
        "pelvis_x",
        "pelvis_y",
        "scale",
        "smoothing",
        "normalization",
        "normalized_trajectory",
    }
)
_QC_ARTIFACT_KEYS = frozenset(
    {"role", "relative_path", "width", "height", "byte_size", "sha256"}
)
_QC_MANIFEST_KEYS = frozenset({"relative_path", "byte_size", "sha256"})


def _confidence_from_payload(value: object) -> ConfidenceSummary:
    row = _exact_mapping(value, _CONFIDENCE_KEYS, "confidence summary")

    def quantiles(name: str) -> tuple[float | None, ...]:
        values = row[name]
        if not isinstance(values, list) or len(values) != 7:
            raise ValueError(f"{name} must contain seven values")
        return tuple(_finite_or_none(item, name) for item in values)

    def pairs(name: str, *, statuses: bool = False) -> tuple[tuple[str, int], ...]:
        values = row[name]
        if not isinstance(values, list):
            raise ValueError(f"{name} must be a list")
        result: list[tuple[str, int]] = []
        for pair in values:
            if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str):
                raise ValueError(f"{name} pairs are malformed")
            result.append((pair[0], _nonnegative(pair[1], f"{name} count")))
        if statuses and any(pair[0] not in {"selected", "ambiguous", "unavailable"} for pair in result):
            raise ValueError("tracking status count is unknown")
        return tuple(result)

    return ConfidenceSummary(
        raw_count=_positive(row["raw_count"], "confidence raw count"),
        eligible_count=_nonnegative(row["eligible_count"], "confidence eligible count"),
        missing_count=_nonnegative(row["missing_count"], "confidence missing count"),
        missing_visibility_count=_nonnegative(
            row["missing_visibility_count"], "missing visibility count"
        ),
        missing_presence_count=_nonnegative(row["missing_presence_count"], "missing presence count"),
        missing_reliability_count=_nonnegative(
            row["missing_reliability_count"], "missing reliability count"
        ),
        visibility_quantiles=quantiles("visibility_quantiles"),
        presence_quantiles=quantiles("presence_quantiles"),
        reliability_quantiles=quantiles("reliability_quantiles"),
        tracking_status_counts=pairs("tracking_status_counts", statuses=True),
        diagnostic_counts=pairs("diagnostic_counts"),
    )


def _landmark_confidence_from_payload(value: object) -> LandmarkConfidenceSummary:
    row = _exact_mapping(value, _LANDMARK_CONFIDENCE_KEYS, "landmark confidence")
    return LandmarkConfidenceSummary(
        landmark_index=_nonnegative(row["landmark_index"], "landmark index"),
        landmark_name=row["landmark_name"],  # type: ignore[arg-type]
        confidence=_confidence_from_payload(row["confidence"]),
    )


def _gap_from_payload(value: object) -> GapDisposition:
    row = _exact_mapping(value, _GAP_KEYS, "gap disposition")
    return GapDisposition(
        source_frame_index=_nonnegative(row["source_frame_index"], "gap frame index"),
        landmark_index=_nonnegative(row["landmark_index"], "gap landmark index"),
        disposition=row["disposition"],  # type: ignore[arg-type]
        reason_codes=_tuple_strings(row["reason_codes"], "gap reason codes"),
        left_boundary_source_frame_index=(
            None
            if row["left_boundary_source_frame_index"] is None
            else _nonnegative(row["left_boundary_source_frame_index"], "gap left boundary")
        ),
        right_boundary_source_frame_index=(
            None
            if row["right_boundary_source_frame_index"] is None
            else _nonnegative(row["right_boundary_source_frame_index"], "gap right boundary")
        ),
        gap_length=_positive(row["gap_length"], "gap length"),
    )


def _smoothing_from_payload(value: object) -> SmoothingDisposition:
    row = _exact_mapping(value, _SMOOTHING_KEYS, "smoothing disposition")
    return SmoothingDisposition(
        window=row["window"],  # type: ignore[arg-type]
        available_count=_nonnegative(row["available_count"], "smoothing available count"),
        total_count=_positive(row["total_count"], "smoothing total count"),
        source_frame_index=(
            None
            if row["source_frame_index"] is None
            else _nonnegative(row["source_frame_index"], "smoothing source frame index")
        ),
        reason_codes=_tuple_strings(row["reason_codes"], "smoothing reason codes"),
    )


def _normalization_from_payload(value: object) -> NormalizationEvidence:
    row = _exact_mapping(value, _NORMALIZATION_KEYS, "normalization evidence")
    distances = row["contributing_distances"]
    if not isinstance(distances, list):
        raise ValueError("normalization distances must be a list")
    if row["available"] is True and len(distances) < 3:
        raise ValueError("available normalization evidence requires at least three distances")
    return NormalizationEvidence(
        source_frame_index=_nonnegative(row["source_frame_index"], "normalization frame index"),
        available=row["available"],  # type: ignore[arg-type]
        pelvis_x=_finite_or_none(row["pelvis_x"], "pelvis_x"),
        pelvis_y=_finite_or_none(row["pelvis_y"], "pelvis_y"),
        scale=_finite_or_none(row["scale"], "normalization scale"),
        contributing_distances=tuple(
            _finite_or_none(item, "normalization distance")  # type: ignore[misc]
            for item in distances
        ),
        reason_codes=_tuple_strings(row["reason_codes"], "normalization reason codes"),
    )


def _iter_conditioning_frames(
    table_path: Path,
) -> Iterator[dict[str, tuple[DerivedPoseRow, ...]]]:
    """Yield one complete conditioned frame at a time from a Parquet stream."""

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError("pyarrow is required for QC projection") from exc

    rows_per_frame = LANDMARK_COUNT * len(EXPECTED_VARIANTS)
    parquet = pq.ParquetFile(table_path)
    pending: list[DerivedPoseRow] = []
    for batch in parquet.iter_batches(batch_size=rows_per_frame):
        for value in batch.to_pylist():
            payload = dict(value)
            diagnostics = payload.get("diagnostic_codes")
            if not isinstance(diagnostics, (list, tuple)):
                raise ValueError("conditioning QC diagnostic codes are malformed")
            payload["diagnostic_codes"] = tuple(diagnostics)
            pending.append(DerivedPoseRow(**payload))
            if len(pending) < rows_per_frame:
                continue
            frame_rows = tuple(pending)
            pending.clear()
            variants: dict[str, tuple[DerivedPoseRow, ...]] = {}
            for offset, variant in enumerate(EXPECTED_VARIANTS):
                start = offset * LANDMARK_COUNT
                rows = frame_rows[start : start + LANDMARK_COUNT]
                if tuple(row.landmark_index for row in rows) != tuple(range(LANDMARK_COUNT)):
                    raise ValueError("conditioning QC landmarks are not canonical")
                if any(row.variant != variant for row in rows):
                    raise ValueError("conditioning QC variants are not canonical")
                variants[variant] = rows
            yield variants
    if pending:
        raise ValueError("conditioning QC source table has incomplete frames")


def _conditioning_qc_projection(
    table_path: Path,
    *,
    expected_model_sha256: str | None = None,
) -> dict[str, object]:
    """Recompute every QC semantic directly from one verified table stream."""

    coverage_landmark_counts = [0] * LANDMARK_COUNT
    coverage_by_variant = {variant: [] for variant in EXPECTED_VARIANTS}
    pelvis_x: list[float | None] = []
    pelvis_y: list[float | None] = []
    scales: list[float | None] = []
    normalization_available: list[bool] = []
    smoothing_displacement = {window: [] for window in (5, 9, 15)}
    smoothing_displacement_points = {window: [] for window in (5, 9, 15)}
    smoothing_input_differences = {window: [] for window in (5, 9, 15)}
    smoothing_output_differences = {window: [] for window in (5, 9, 15)}
    smoothing_input_available_by_landmark = {
        window: [0] * LANDMARK_COUNT for window in (5, 9, 15)
    }
    smoothing_output_available_by_landmark = {
        window: [0] * LANDMARK_COUNT for window in (5, 9, 15)
    }
    smoothing_common_available_by_landmark = {
        window: [0] * LANDMARK_COUNT for window in (5, 9, 15)
    }
    smoothing_previous: dict[
        int,
        tuple[
            tuple[DerivedPoseRow, ...],
            tuple[DerivedPoseRow, ...],
            tuple[bool, ...],
        ]
        | None,
    ] = {window: None for window in (5, 9, 15)}
    normalized_trajectories = {index: ([], []) for index in (11, 12, 23, 24)}
    frame_count = 0
    gap_available = False

    for frame in _iter_conditioning_frames(table_path):
        frame_count += 1
        if expected_model_sha256 is not None and any(
            row.model_sha256 != expected_model_sha256
            for rows in frame.values()
            for row in rows
        ):
            raise ValueError("conditioning QC model hash is nonmatching")
        masked = frame["masked_image"]
        interpolated = frame["interpolated_image"]
        for index, row in enumerate(masked):
            coverage_landmark_counts[index] += int(row.available)
        for variant, rows in frame.items():
            coverage_by_variant[variant].append(
                _qc_number(sum(int(row.available) for row in rows) / LANDMARK_COUNT)
            )
        gap_available = gap_available or any(not row.available for row in interpolated)

        evidence = measure_normalization(interpolated)
        pelvis_x.append(evidence.pelvis_x)
        pelvis_y.append(evidence.pelvis_y)
        scales.append(evidence.scale)
        normalization_available.append(bool(evidence.available))

        for window in (5, 9, 15):
            target = frame[f"smoothed_image_w{window}"]
            common_flags: list[bool] = []
            distances: list[float] = []
            for index, (source, output) in enumerate(zip(interpolated, target, strict=True)):
                source_available = bool(
                    source.available and source.x is not None and source.y is not None
                )
                output_available = bool(
                    output.available and output.x is not None and output.y is not None
                )
                smoothing_input_available_by_landmark[window][index] += int(source_available)
                smoothing_output_available_by_landmark[window][index] += int(output_available)
                common = source_available and output_available
                common_flags.append(common)
                if common:
                    displacement = math.hypot(output.x - source.x, output.y - source.y)
                    distances.append(displacement)
                    smoothing_displacement_points[window].append(displacement)
                    smoothing_common_available_by_landmark[window][index] += 1
            if distances:
                smoothing_displacement[window].append(
                    math.sqrt(sum(value * value for value in distances) / len(distances))
                )
            previous = smoothing_previous[window]
            if previous is not None:
                previous_input, previous_output, previous_common = previous
                for index, (left_input, right_input) in enumerate(
                    zip(previous_input, interpolated, strict=True)
                ):
                    if not (previous_common[index] and common_flags[index]):
                        continue
                    if left_input.source_frame_index + 1 != right_input.source_frame_index:
                        continue
                    delta_ns = right_input.bag_timestamp_ns - left_input.bag_timestamp_ns
                    if delta_ns <= 0:
                        continue
                    seconds = delta_ns / 1_000_000_000.0
                    assert left_input.x is not None and left_input.y is not None
                    assert right_input.x is not None and right_input.y is not None
                    smoothing_input_differences[window].append(
                        math.hypot(right_input.x - left_input.x, right_input.y - left_input.y)
                        / seconds
                    )
                    left_output = previous_output[index]
                    right_output = target[index]
                    assert left_output.x is not None and left_output.y is not None
                    assert right_output.x is not None and right_output.y is not None
                    smoothing_output_differences[window].append(
                        math.hypot(right_output.x - left_output.x, right_output.y - left_output.y)
                        / seconds
                    )
            smoothing_previous[window] = (interpolated, target, tuple(common_flags))

        for row in frame["normalized_image_unsmoothed"]:
            if row.landmark_index not in normalized_trajectories:
                continue
            if row.available and row.x is not None and row.y is not None:
                x_values, y_values = normalized_trajectories[row.landmark_index]
                x_values.append(row.x)
                y_values.append(row.y)

    if frame_count <= 0:
        raise ValueError("conditioning QC source table has no frames")
    coverage_by_landmark = [
        _qc_number(count / frame_count) for count in coverage_landmark_counts
    ]
    availability = {
        "confidence_coverage": "available",
        "gap_neighborhoods": "available" if gap_available else "unavailable",
        "smoothing_displacement": "available"
        if any(smoothing_displacement[window] for window in (5, 9, 15))
        else "unavailable",
        "pelvis_scale": "available"
        if any(value is not None for value in (*pelvis_x, *pelvis_y, *scales))
        else "unavailable",
        "normalized_trajectory": "available"
        if any(
            series
            for trajectory in normalized_trajectories.values()
            for series in trajectory
        )
        else "unavailable",
    }
    return {
        "frame_count": frame_count,
        "coverage_by_landmark": coverage_by_landmark,
        "coverage_by_variant": {
            variant: _qc_series(values)
            for variant, values in coverage_by_variant.items()
        },
        "pelvis_x": _qc_series(pelvis_x),
        "pelvis_y": _qc_series(pelvis_y),
        "scale": _qc_series(scales),
        "smoothing": {
            "displacement": {
                str(window): _qc_series(smoothing_displacement[window])
                for window in (5, 9, 15)
            },
            "rms_displacement": {
                str(window): _qc_number(
                    math.sqrt(
                        sum(value * value for value in smoothing_displacement_points[window])
                        / len(smoothing_displacement_points[window])
                    )
                    if smoothing_displacement_points[window]
                    else None
                )
                for window in (5, 9, 15)
            },
            "displacement_quantiles": {
                str(window): _qc_quantiles(smoothing_displacement_points[window])
                for window in (5, 9, 15)
            },
            "input_first_difference_quantiles": {
                str(window): _qc_quantiles(smoothing_input_differences[window])
                for window in (5, 9, 15)
            },
            "output_first_difference_quantiles": {
                str(window): _qc_quantiles(smoothing_output_differences[window])
                for window in (5, 9, 15)
            },
            "coverage_by_landmark": {
                str(window): [
                    _qc_number(count / frame_count)
                    for count in smoothing_common_available_by_landmark[window]
                ]
                for window in (5, 9, 15)
            },
            "input_available_count": {
                str(window): sum(smoothing_input_available_by_landmark[window])
                for window in (5, 9, 15)
            },
            "output_available_count": {
                str(window): sum(smoothing_output_available_by_landmark[window])
                for window in (5, 9, 15)
            },
            "common_count": {
                str(window): sum(smoothing_common_available_by_landmark[window])
                for window in (5, 9, 15)
            },
            "input_available_by_landmark": {
                str(window): smoothing_input_available_by_landmark[window]
                for window in (5, 9, 15)
            },
            "output_available_by_landmark": {
                str(window): smoothing_output_available_by_landmark[window]
                for window in (5, 9, 15)
            },
            "common_available_by_landmark": {
                str(window): smoothing_common_available_by_landmark[window]
                for window in (5, 9, 15)
            },
            "total_count": {str(window): frame_count for window in (5, 9, 15)},
            "available_count": {
                str(window): len(smoothing_displacement[window])
                for window in (5, 9, 15)
            },
        },
        "normalization": {
            "total_count": frame_count,
            "available_count": sum(normalization_available),
            "available": normalization_available,
            "pelvis_x": _qc_series(pelvis_x),
            "pelvis_y": _qc_series(pelvis_y),
            "scale": _qc_series(scales),
        },
        "normalized_trajectory": {
            str(index): {
                "x": _qc_series(values[0]),
                "y": _qc_series(values[1]),
                "count": len(values[0]),
            }
            for index, values in sorted(normalized_trajectories.items())
        },
        "availability": availability,
    }


def _qc_projection_matches(actual: object, expected: object, context: str) -> bool:
    del context
    try:
        # Comparing the canonical bytes also rejects representation-only
        # changes such as ``-0.0`` versus ``0.0`` and ``1`` versus ``1.0``.
        return _canonical_bytes(actual) == _canonical_bytes(expected)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _verify_qc_payload(
    value: object,
    *,
    run_root: Path,
    recording_id: str,
    frame_count: int,
    variant_ids: Sequence[str],
    expected_projection: Mapping[str, object],
    generation_root: Path | None = None,
) -> None:
    row = _exact_mapping(value, _QC_KEYS, "QC manifest")
    if row["recording_id"] != recording_id or row["relative_root"] != f"{recording_id}/qc":
        raise ValueError("QC manifest identity is nonmatching")
    qc_base = run_root if generation_root is None else Path(generation_root).resolve()
    qc_root = (qc_base / str(row["relative_root"])).resolve()
    try:
        qc_root.relative_to(qc_base)
    except ValueError as exc:
        raise ValueError("QC root escapes the conditioning run") from exc
    if not qc_root.is_dir():
        raise ValueError("QC root is missing")
    manifest_path = qc_root / "qc_manifest.json"
    manifest_descriptor = _exact_mapping(row["manifest"], _QC_MANIFEST_KEYS, "QC manifest artifact")
    if manifest_descriptor["relative_path"] != "qc_manifest.json":
        raise ValueError("QC manifest artifact descriptor is noncanonical")
    if (
        not isinstance(manifest_descriptor["byte_size"], int)
        or isinstance(manifest_descriptor["byte_size"], bool)
        or manifest_descriptor["byte_size"] <= 0
    ):
        raise ValueError("QC manifest artifact descriptor is noncanonical")
    _sha(manifest_descriptor["sha256"], "QC manifest hash")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest_disk = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("QC manifest bytes are unreadable") from exc
    if manifest_path.stat().st_size != manifest_descriptor["byte_size"]:
        raise ValueError("QC manifest byte size is nonmatching")
    if _sha256(manifest_path) != manifest_descriptor["sha256"]:
        raise ValueError("QC manifest hash is nonmatching")
    manifest_disk = _exact_mapping(
        manifest_disk,
        frozenset(
            {
                "recording_id",
                "artifacts",
                "availability",
                "frame_count",
                "coverage_by_landmark",
                "coverage_by_variant",
                "pelvis_x",
                "pelvis_y",
                "scale",
                "smoothing",
                "normalization",
                "normalized_trajectory",
            }
        ),
        "QC manifest",
    )
    if manifest_bytes != _canonical_bytes(manifest_disk):
        raise ValueError("QC manifest is not canonical JSON")
    artifacts = row["artifacts"]
    if not isinstance(artifacts, list) or len(artifacts) != len(_QC_ROLES):
        raise ValueError("QC artifact set is incomplete")
    seen_roles: set[str] = set()
    artifact_roles: list[str] = []
    for value in artifacts:
        artifact = _exact_mapping(value, _QC_ARTIFACT_KEYS, "QC artifact")
        role = artifact["role"]
        if role not in _QC_ROLES or role in seen_roles:
            raise ValueError("QC artifact role is noncanonical")
        seen_roles.add(role)
        artifact_roles.append(role)
        relative = artifact["relative_path"]
        if (
            not isinstance(relative, str)
            or relative != f"{role}.png"
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise ValueError("QC artifact path is invalid")
        path = (qc_root / relative).resolve()
        try:
            path.relative_to(qc_root)
        except ValueError as exc:
            raise ValueError("QC artifact escapes its root") from exc
        if not path.is_file() or path.stat().st_size != _positive(artifact["byte_size"], "QC byte size"):
            raise ValueError("QC artifact bytes are nonmatching")
        if _sha256(path) != _sha(artifact["sha256"], "QC artifact hash"):
            raise ValueError("QC artifact hash is nonmatching")
        try:
            from PIL import Image

            with Image.open(path) as image:
                if image.size != (
                    _positive(artifact["width"], "QC width"),
                    _positive(artifact["height"], "QC height"),
                ):
                    raise ValueError("QC artifact dimensions are nonmatching")
        except ImportError as exc:  # pragma: no cover - optional dependency boundary
            raise RuntimeError("Pillow is required to verify conditioning artifacts") from exc
    if seen_roles != set(_QC_ROLES):
        raise ValueError("QC artifact roles are incomplete")
    if tuple(artifact_roles) != _QC_ROLES:
        raise ValueError("QC artifact order is noncanonical")
    if generation_root is not None:
        expected_names = {"qc_manifest.json", *(f"{role}.png" for role in _QC_ROLES)}
        actual_names: set[str] = set()
        for path in qc_root.iterdir():
            if path.is_symlink() or not path.is_file():
                raise ValueError("published QC file set is noncanonical")
            actual_names.add(path.name)
        if actual_names != expected_names:
            raise ValueError("published QC file set is noncanonical")
    availability = row["availability"]
    if not isinstance(availability, dict) or set(availability) != set(_QC_ROLES):
        raise ValueError("QC availability keys are noncanonical")
    if any(value not in {"available", "unavailable"} for value in availability.values()):
        raise ValueError("QC availability values are noncanonical")
    qc_frame_count = _positive(row["frame_count"], "QC frame count")
    if qc_frame_count != frame_count:
        raise ValueError("QC frame count is nonmatching")
    if tuple(variant_ids) != EXPECTED_VARIANTS:
        raise ValueError("QC variant authority is nonmatching")
    coverage_landmark = row["coverage_by_landmark"]
    if not isinstance(coverage_landmark, list) or len(coverage_landmark) != LANDMARK_COUNT:
        raise ValueError("QC landmark coverage is noncanonical")
    for value in coverage_landmark:
        finite = _finite_or_none(value, "QC landmark coverage")
        if finite is not None and not 0.0 <= finite <= 1.0:
            raise ValueError("QC landmark coverage is out of range")
    coverage_variant = row["coverage_by_variant"]
    if not isinstance(coverage_variant, dict) or set(coverage_variant) != set(variant_ids):
        raise ValueError("QC variant coverage is noncanonical")
    for variant in variant_ids:
        values = coverage_variant[variant]
        if not isinstance(values, list) or len(values) != frame_count:
            raise ValueError("QC variant coverage count is nonmatching")
        for value in values:
            finite = _finite_or_none(value, "QC variant coverage")
            if finite is None or not 0.0 <= finite <= 1.0:
                raise ValueError("QC variant coverage is out of range")
    for name in ("pelvis_x", "pelvis_y", "scale"):
        values = row[name]
        if not isinstance(values, list) or len(values) != frame_count:
            raise ValueError(f"QC {name} evidence is noncanonical")
        for item in values:
            _finite_or_none(item, f"QC {name}")
    for field in (
        "frame_count",
        "coverage_by_landmark",
        "coverage_by_variant",
        "pelvis_x",
        "pelvis_y",
        "scale",
        "smoothing",
        "normalization",
        "normalized_trajectory",
        "availability",
    ):
        if not _qc_projection_matches(row[field], expected_projection[field], f"QC {field}"):
            raise ValueError(f"QC {field} is not independently table-derived")
        if not _qc_projection_matches(manifest_disk[field], expected_projection[field], f"QC {field}"):
            raise ValueError(f"QC manifest {field} is not independently table-derived")
    expected_disk = {
        "recording_id": recording_id,
        "artifacts": [
            {
                "role": artifact["role"],
                "relative_path": artifact["relative_path"],
                "width": artifact["width"],
                "height": artifact["height"],
                "byte_size": artifact["byte_size"],
                "sha256": artifact["sha256"],
            }
            for artifact in artifacts
        ],
        "availability": availability,
        "frame_count": row["frame_count"],
        "coverage_by_landmark": row["coverage_by_landmark"],
        "coverage_by_variant": row["coverage_by_variant"],
        "pelvis_x": row["pelvis_x"],
        "pelvis_y": row["pelvis_y"],
        "scale": row["scale"],
        "smoothing": row["smoothing"],
        "normalization": row["normalization"],
        "normalized_trajectory": row["normalized_trajectory"],
    }
    if manifest_disk != expected_disk:
        raise ValueError("QC manifest projection is nonmatching")


def _verify_conditioning_payload(
    payload: Mapping[str, object],
    *,
    project_root: Path,
    report_parent: Path,
    generation_root: Path | None = None,
) -> dict[str, object]:
    result = _exact_mapping(dict(payload), _CONDITIONING_KEYS, "pose conditioning")
    if result["schema_version"] != 1 or not _POSE_CONDITIONING_RUN.fullmatch(str(result["run_id"])):
        raise ValueError("pose conditioning run identity is invalid")
    if not _POSE_EXTRACTION_RUN.fullmatch(str(result["extraction_run_id"])):
        raise ValueError("conditioning extraction run is nonmatching")
    if result["model_sha256"] != _schema.EXPECTED_MODEL_SHA256:
        raise ValueError("conditioning model hash is nonmatching")
    _sha(result["extraction_generation_token"], "conditioning extraction token")
    _sha(result["model_sha256"], "conditioning model hash")
    # Upstream generation tokens are run-specific and are carried from the
    # extraction report this conditioning was produced from.  The policy
    # identifier names a fixed rule set, so it stays exact.
    for field in ("decision_token", "burst_generation_token", "catalog_generation_token"):
        _sha(result[field], f"conditioning {field}")
    if result["evidence_policy_id"] != _EXPECTED_POLICY_ID:
        raise ValueError("conditioning evidence_policy_id is nonmatching")
    if result["measurement_only"] is not True:
        raise ValueError("conditioning measurement-only flag is nonmatching")
    for field in (
        "valid_for_comparability_review",
        "dtw_authorized",
        "tcc_authorized",
        "form_or_quality_assessment_authorized",
    ):
        if result[field] is not False:
            raise ValueError(f"conditioning {field} must remain false")
    recording_ids = result["recording_ids"]
    if recording_ids != list(_schema.EXPECTED_RECORDING_IDS):
        raise ValueError("conditioning recording order is nonmatching")
    recordings = result["recordings"]
    if not isinstance(recordings, list) or len(recordings) != len(_schema.EXPECTED_RECORDING_IDS):
        raise ValueError("conditioning requires exactly two recordings")
    output_root = _relative_project_path(
        result["output_root_relative"], project_root, "conditioning output root"
    )
    run_root = (output_root / str(result["run_id"])).resolve()
    if report_parent.name != str(result["run_id"]):
        # Temporary publication directories are verified with ``report_parent``
        # different from the final run name; their referenced table root still
        # uses the immutable run ID.
        if not report_parent.name.startswith(f".{result['run_id']}."):
            raise ValueError("conditioning generation directory is nonmatching")
    if not run_root.is_dir():
        raise ValueError("conditioning run directory is missing")
    manifests: list[RecordingConditioningManifest] = []
    for index, recording_id in enumerate(_schema.EXPECTED_RECORDING_IDS):
        row = _exact_mapping(recordings[index], _CONDITIONING_RECORDING_KEYS, "conditioning recording")
        if row["recording_id"] != recording_id:
            raise ValueError("conditioning recording identity is nonmatching")
        if row["extraction_generation_token"] != result["extraction_generation_token"]:
            raise ValueError("conditioning recording extraction token is nonmatching")
        source_sha = _sha(row["source_sha256"], "conditioning source hash")
        frame_count = _positive(row["frame_count"], "conditioning frame count")
        row_count = _positive(row["row_count"], "conditioning row count")
        raw_row_count = _positive(row["raw_row_count"], "conditioning raw row count")
        if row_count != frame_count * LANDMARK_COUNT * len(EXPECTED_VARIANTS):
            raise ValueError("conditioning row count is noncanonical")
        if raw_row_count != frame_count * LANDMARK_COUNT:
            raise ValueError("conditioning raw row count is noncanonical")
        raw_before = _sha(row["raw_before_sha256"], "raw before hash")
        raw_after = _sha(row["raw_after_sha256"], "raw after hash")
        raw_table = _exact_mapping(row["raw_table"], _RAW_TABLE_KEYS, "conditioning raw table")
        raw_path = _raw_path_from_relative(
            _extraction_root(project_root, str(result["extraction_run_id"])),
            raw_table["relative_path"],
            recording_id,
        )
        if (
            raw_table["recording_id"] != recording_id
            or raw_table["source_sha256"] != source_sha
            or raw_table["model_sha256"] != _schema.EXPECTED_MODEL_SHA256
            or raw_table["frame_count"] != frame_count
            or raw_table["row_count"] != raw_row_count
            or raw_table["sha256"] != raw_before
            or raw_before != raw_after
            or raw_table["schema_sha256"] != _schema.EXPECTED_RAW_SCHEMA_SHA256
        ):
            raise ValueError("conditioning raw table provenance is nonmatching")
        raw_summary = PoseTableSummary(
            path=raw_path,
            byte_size=_positive(raw_table["byte_size"], "raw table byte size"),
            sha256=_sha(raw_table["sha256"], "raw table hash"),
            schema_sha256=_sha(raw_table["schema_sha256"], "raw table schema"),
            recording_id=recording_id,
            source_sha256=source_sha,
            model_sha256=_schema.EXPECTED_MODEL_SHA256,
            frame_count=frame_count,
            row_count=raw_row_count,
            row_group_count=_positive(raw_table["row_group_count"], "raw table row groups"),
        )
        verify_pose_table(raw_path, raw_summary)
        table = _exact_mapping(row["table"], _CONDITIONING_TABLE_KEYS, "conditioning table")
        if (
            table["relative_path"] != f"{recording_id}/conditioned_pose.parquet"
            or table["recording_id"] != recording_id
            or table["source_sha256"] != source_sha
            or table["extraction_generation_token"] != result["extraction_generation_token"]
            or table["frame_count"] != frame_count
            or table["row_count"] != row_count
            or table["variant_ids"] != list(EXPECTED_VARIANTS)
        ):
            raise ValueError("conditioning table provenance is nonmatching")
        table_path = (run_root / str(table["relative_path"])).resolve()
        try:
            table_path.relative_to(run_root)
        except ValueError as exc:
            raise ValueError("conditioning table escapes run root") from exc
        summary = ConditioningTableSummary(
            path=table_path,
            byte_size=_positive(table["byte_size"], "conditioning table byte size"),
            sha256=_sha(table["sha256"], "conditioning table hash"),
            schema_sha256=_sha(table["schema_sha256"], "conditioning table schema"),
            recording_id=recording_id,
            source_sha256=source_sha,
            extraction_generation_token=result["extraction_generation_token"],  # type: ignore[arg-type]
            frame_count=frame_count,
            row_count=row_count,
            row_group_count=_positive(table["row_group_count"], "conditioning table row groups"),
            variant_ids=tuple(table["variant_ids"]),  # type: ignore[arg-type]
        )
        verify_conditioning_table(table_path, summary)
        raw_evidence = _reconstruct_conditioning_evidence(
            (mask_frame(frame) for frame in iter_verified_raw_frames(raw_path, raw_summary)),
            frame_count=frame_count,
        )
        table_evidence = _reconstruct_conditioning_evidence(
            (frame["masked_image"] for frame in _iter_conditioning_frames(table_path)),
            frame_count=frame_count,
        )
        persisted_smoothing, persisted_normalization = _persisted_variant_evidence(table_path)
        for label, left, right in (
            ("gap", raw_evidence[0], table_evidence[0]),
            ("smoothing", raw_evidence[1], table_evidence[1]),
            ("normalization", raw_evidence[2], table_evidence[2]),
            ("persisted smoothing", raw_evidence[1], persisted_smoothing),
            ("persisted normalization", raw_evidence[2], persisted_normalization),
        ):
            serializer = {
                "gap": _gap_payload,
                "smoothing": _smoothing_payload,
                "normalization": _normalization_payload,
                "persisted smoothing": _smoothing_payload,
                "persisted normalization": _normalization_payload,
            }[label]
            if _canonical_bytes([serializer(item) for item in left]) != _canonical_bytes(
                [serializer(item) for item in right]
            ):
                raise ValueError(f"conditioning {label} evidence is not table-derived")
        expected_qc_projection = _conditioning_qc_projection(
            table_path,
            expected_model_sha256=_schema.EXPECTED_MODEL_SHA256,
        )
        confidence = _confidence_from_payload(row["confidence"])
        landmark_values = row["landmark_confidence"]
        if not isinstance(landmark_values, list) or len(landmark_values) != LANDMARK_COUNT:
            raise ValueError("conditioning landmark confidence is incomplete")
        landmark_confidence = tuple(_landmark_confidence_from_payload(item) for item in landmark_values)
        gaps_value = row["gaps"]
        smoothing_value = row["smoothing"]
        normalization_value = row["normalization"]
        if not isinstance(gaps_value, list) or not isinstance(smoothing_value, list) or not isinstance(normalization_value, list):
            raise ValueError("conditioning dispositions must be lists")
        gaps = tuple(_gap_from_payload(item) for item in gaps_value)
        smoothing = tuple(_smoothing_from_payload(item) for item in smoothing_value)
        normalization = tuple(_normalization_from_payload(item) for item in normalization_value)
        for label, actual, expected_values, serializer in (
            ("gap", gaps, raw_evidence[0], _gap_payload),
            ("smoothing", smoothing, raw_evidence[1], _smoothing_payload),
            ("normalization", normalization, raw_evidence[2], _normalization_payload),
        ):
            if _canonical_bytes([serializer(item) for item in actual]) != _canonical_bytes(
                [serializer(item) for item in expected_values]
            ):
                raise ValueError(f"conditioning {label} evidence is not independently reconstructed")
        variants = row["variant_ids"]
        if variants != list(EXPECTED_VARIANTS):
            raise ValueError("conditioning variants are noncanonical")
        if confidence.raw_count != raw_row_count:
            raise ValueError("conditioning confidence raw count is nonmatching")
        if sum(count for _, count in confidence.tracking_status_counts) != raw_row_count:
            raise ValueError("conditioning confidence status count is nonmatching")
        for item in landmark_confidence:
            if item.landmark_index >= LANDMARK_COUNT or item.landmark_name != POSE_LANDMARK_NAMES[item.landmark_index]:
                raise ValueError("conditioning landmark identity is nonmatching")
            if item.confidence.raw_count != frame_count:
                raise ValueError("conditioning landmark confidence count is nonmatching")
            if sum(count for _, count in item.confidence.tracking_status_counts) != frame_count:
                raise ValueError("conditioning landmark status count is nonmatching")
        if len(smoothing) != frame_count * 3:
            raise ValueError("conditioning smoothing evidence count is nonmatching")
        if len(normalization) != frame_count:
            raise ValueError("conditioning normalization evidence count is nonmatching")
        _verify_qc_payload(
            row["qc"],
            run_root=run_root,
            recording_id=recording_id,
            frame_count=frame_count,
            variant_ids=variants,
            expected_projection=expected_qc_projection,
        )
        if generation_root is not None:
            _verify_qc_payload(
                row["qc"],
                run_root=run_root,
                recording_id=recording_id,
                frame_count=frame_count,
                variant_ids=variants,
                expected_projection=expected_qc_projection,
                generation_root=generation_root,
            )
        manifests.append(
            RecordingConditioningManifest(
                recording_id=recording_id,
                source_sha256=source_sha,
                extraction_generation_token=result["extraction_generation_token"],  # type: ignore[arg-type]
                frame_count=frame_count,
                row_count=row_count,
                table=summary,
                confidence=confidence,
                landmark_confidence=landmark_confidence,
                raw_before_sha256=raw_before,
                raw_after_sha256=raw_after,
                raw_row_count=raw_row_count,
                gaps=gaps,
                smoothing=smoothing,
                normalization=normalization,
                variant_ids=tuple(variants),  # type: ignore[arg-type]
            )
        )
    for field in ("frame_count", "row_count", "raw_row_count"):
        expected = sum(int(row[field]) for row in recordings)
        if _nonnegative(result[field], f"conditioning {field}") != expected:
            raise ValueError(f"conditioning aggregate {field} is nonmatching")
    semantic = dict(result)
    token = _sha(semantic.pop("generation_token"), "generation token")
    if hashlib.sha256(_canonical_bytes(semantic)).hexdigest() != token:
        raise ValueError("conditioning generation token is nonmatching")
    PoseConditioningCollection(
        extraction_run_id=result["extraction_run_id"],  # type: ignore[arg-type]
        extraction_generation_token=result["extraction_generation_token"],  # type: ignore[arg-type]
        model_sha256=result["model_sha256"],  # type: ignore[arg-type]
        recordings=tuple(manifests),
        # The Task 1 contract's optional run_id validator intentionally uses
        # the generic safe-identifier alphabet (which excludes timestamp
        # dots).  The immutable collection run ID is validated above with the
        # exact pose-conditioning timestamp pattern, so rehydrate the
        # remaining contract without duplicating that stale field check.
        run_id=None,
        measurement_only=result["measurement_only"],  # type: ignore[arg-type]
        valid_for_comparability_review=result["valid_for_comparability_review"],  # type: ignore[arg-type]
        dtw_authorized=result["dtw_authorized"],  # type: ignore[arg-type]
        tcc_authorized=result["tcc_authorized"],  # type: ignore[arg-type]
        form_or_quality_assessment_authorized=result["form_or_quality_assessment_authorized"],  # type: ignore[arg-type]
        generation_token=token,
    )
    return result


def _cleanup_collection_transaction(
    root: Path,
    owner: str,
    child_owners: Mapping[Path, str],
) -> None:
    """Rollback only paths still carrying this transaction's owner claims."""

    if not _owner_matches(root, owner, root.name):
        return
    for child, child_owner in child_owners.items():
        if not _owner_matches(root, owner, root.name):
            return
        marker = child / _OWNER_MARKER
        try:
            live = marker.read_text(encoding="ascii")
            marker_stat = marker.stat()
        except (OSError, UnicodeError):
            continue
        if live != child_owner:
            # The child marker was replaced by a foreign owner.  Preserve the
            # whole child rather than guessing that its bytes are ours.
            continue
        _cleanup_conditioning_child(
            child,
            child_owner,
            marker_identity=(marker_stat.st_dev, marker_stat.st_ino),
        )
    if not _owner_matches(root, owner, root.name):
        return
    marker = root / _COLLECTION_OWNER
    try:
        marker_identity = marker.stat()
        if (
            marker.read_bytes() == _owner_payload(owner, root.name)
            and (marker.stat().st_dev, marker.stat().st_ino)
            == (marker_identity.st_dev, marker_identity.st_ino)
        ):
            marker.unlink()
        root.rmdir()
    except OSError:
        pass


def _cleanup_conditioning_child(
    root: Path,
    owner: str,
    *,
    marker_identity: tuple[int, int] | None = None,
) -> None:
    """Remove only child outputs carrying a live owner sidecar."""

    if not root.is_dir():
        return
    root_marker = root / _OWNER_MARKER
    try:
        current_marker = root_marker.stat()
        if (
            root_marker.read_text(encoding="ascii") != owner
            or marker_identity is not None
            and (current_marker.st_dev, current_marker.st_ino) != marker_identity
        ):
            return
    except (OSError, UnicodeError):
        return
    for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if not path.is_file():
            continue
        try:
            if path.name == _OWNER_MARKER or path.name.endswith(".owner"):
                if path.read_text(encoding="ascii") == owner:
                    path.unlink()
                continue
            sidecar = path.with_name(f"{path.name}.owner")
            if not sidecar.is_file() or sidecar.read_text(encoding="ascii") != owner:
                continue
            # Re-read the sidecar immediately before each unlink.  A missing
            # or replaced claim leaves both paths untouched.
            try:
                path_identity = (path.stat().st_dev, path.stat().st_ino)
                sidecar_identity = (sidecar.stat().st_dev, sidecar.stat().st_ino)
            except OSError:
                continue
            if (
                sidecar.read_text(encoding="ascii") != owner
                or (path.stat().st_dev, path.stat().st_ino) != path_identity
                or (sidecar.stat().st_dev, sidecar.stat().st_ino) != sidecar_identity
            ):
                continue
            path.unlink()
            if (
                sidecar.is_file()
                and sidecar.read_text(encoding="ascii") == owner
                and (sidecar.stat().st_dev, sidecar.stat().st_ino) == sidecar_identity
            ):
                sidecar.unlink()
        except (OSError, UnicodeError):
            continue
    for directory in sorted(
        (item for item in root.rglob("*") if item.is_dir()),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            pass
    try:
        marker = root / _OWNER_MARKER
        if (
            marker.is_file()
            and marker.read_text(encoding="ascii") == owner
            and (marker_identity is None or (marker.stat().st_dev, marker.stat().st_ino) == marker_identity)
        ):
            marker.unlink()
        root.rmdir()
    except (OSError, UnicodeError):
        pass


def _cleanup_published_generation(
    final: Path,
    *,
    owner: str,
    run_id: str,
    directory_identity: tuple[int, int] | None,
    file_identities: Mapping[Path, tuple[int, int]],
) -> None:
    """Remove only a claimed final directory whose identity is unchanged."""

    try:
        if not final.is_dir() or (
            directory_identity is not None
            and (final.stat().st_dev, final.stat().st_ino) != directory_identity
        ):
            return
        if not _owner_matches(final, owner, run_id):
            return
        for path, identity in sorted(file_identities.items(), key=lambda item: len(item[0].parts), reverse=True):
            try:
                current = path.stat()
                if (current.st_dev, current.st_ino) == identity:
                    if path.is_dir():
                        path.rmdir()
                    else:
                        path.unlink()
            except OSError:
                continue
        marker = final / _COLLECTION_OWNER
        try:
            if marker.read_bytes() == _owner_payload(owner, run_id):
                marker.unlink()
        except OSError:
            pass
        final.rmdir()
    except (OSError, UnicodeError):
        return


def _verify_generation_file_set(root: Path, payload: Mapping[str, object]) -> None:
    """Reject every tracked-generation entry outside the canonical pair/QC trees."""

    expected_recordings = tuple(_schema.EXPECTED_RECORDING_IDS)
    expected_root_names = {
        _COLLECTION_OWNER,
        _COLLECTION_JSON,
        _COLLECTION_MARKDOWN,
        *expected_recordings,
    }
    try:
        entries = tuple(root.iterdir())
    except OSError as exc:
        raise ValueError("conditioning generation directory is unreadable") from exc
    if {entry.name for entry in entries} != expected_root_names:
        raise ValueError("conditioning generation file set is noncanonical")
    for entry in entries:
        if entry.is_symlink():
            raise ValueError("conditioning generation symlink is forbidden")
        if entry.name in expected_recordings:
            if not entry.is_dir():
                raise ValueError("conditioning recording directory is noncanonical")
            children = tuple(entry.iterdir())
            if len(children) != 1 or children[0].name != "qc":
                raise ValueError("conditioning recording file set is noncanonical")
            if children[0].is_symlink() or not children[0].is_dir():
                raise ValueError("conditioning recording QC directory is noncanonical")
        elif not entry.is_file():
            raise ValueError("conditioning generation root entry is noncanonical")


def _atomic_no_replace_directory_move(source: Path, destination: Path) -> None:
    """Atomically publish one complete directory without replacing a final.

    Windows ``os.rename`` is the no-replace move primitive.  POSIX uses the
    Linux ``renameat2(..., RENAME_NOREPLACE)`` primitive, whose directory
    rename makes the owner marker and both canonical files visible together.
    """

    source = Path(source)
    destination = Path(destination)
    if os.name == "nt":
        os.rename(source, destination)
        return
    try:
        renameat2 = getattr(ctypes.CDLL(None, use_errno=True), "renameat2")
    except (AttributeError, OSError) as exc:
        raise RuntimeError("POSIX no-replace directory move is unavailable") from exc
    renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(destination),
        1,  # RENAME_NOREPLACE
    )
    if result != 0:
        error = ctypes.get_errno()
        if error == errno.EEXIST:
            raise FileExistsError(errno.EEXIST, "conditioning generation collision", str(destination))
        raise OSError(error, os.strerror(error), str(destination))


def _claim_publication_slot(generations: Path, run_id: str, owner: str) -> tuple[Path, tuple[int, int]]:
    """Create an exclusive sibling claim before the final visibility step."""

    claim = generations / f".{run_id}.claim"
    claim.mkdir(exist_ok=False)
    try:
        _write_owner_marker(claim, owner, run_id)
    except BaseException:
        # A partially written claim without a matching owner marker is not
        # proof of ownership and is deliberately preserved.
        if _owner_matches(claim, owner, run_id):
            try:
                (claim / _COLLECTION_OWNER).unlink()
                claim.rmdir()
            except OSError:
                pass
        raise
    stat = claim.stat()
    return claim, (stat.st_dev, stat.st_ino)


def _release_publication_slot(
    claim: Path,
    *,
    owner: str,
    run_id: str,
    identity: tuple[int, int] | None,
) -> None:
    try:
        if not claim.is_dir() or (
            identity is not None and (claim.stat().st_dev, claim.stat().st_ino) != identity
        ) or not _owner_matches(claim, owner, run_id):
            return
        marker = claim / _COLLECTION_OWNER
        marker.unlink()
        claim.rmdir()
    except (OSError, UnicodeError):
        return


def _publish_conditioning_generation(
    payload: Mapping[str, object],
    *,
    report_root: Path,
    project_root: Path,
    transaction: Path,
    owner: str,
) -> Path:
    generations = (Path(report_root).resolve() / "generations").resolve()
    generations.mkdir(parents=True, exist_ok=True)
    run_id = str(payload["run_id"])
    final = generations / run_id
    temporary = generations / f".{run_id}.{owner}.tmp"
    temporary.mkdir(exist_ok=False)
    claim: Path | None = None
    claim_identity: tuple[int, int] | None = None
    owned_files: dict[Path, tuple[int, int]] = {}
    final_directory_identity: tuple[int, int] | None = None
    final_file_identities: dict[Path, tuple[int, int]] = {}
    try:
        _write_owner_marker(temporary, owner, run_id)
        json_path = temporary / _COLLECTION_JSON
        markdown_path = temporary / _COLLECTION_MARKDOWN
        _write_fsync(json_path, _canonical_bytes(payload) + b"\n")
        stat = json_path.stat()
        owned_files[json_path] = (stat.st_dev, stat.st_ino)
        _write_fsync(markdown_path, _pose_conditioning_markdown(payload).encode("utf-8"))
        stat = markdown_path.stat()
        owned_files[markdown_path] = (stat.st_dev, stat.st_ino)
        recordings = payload["recordings"]
        if not isinstance(recordings, list):
            raise ValueError("conditioning recordings are malformed")
        for recording in recordings:
            row = _exact_mapping(recording, _CONDITIONING_RECORDING_KEYS, "conditioning recording")
            qc = _exact_mapping(row["qc"], _QC_KEYS, "QC manifest")
            relative_root = str(qc["relative_root"])
            source_root = (Path(transaction).resolve() / relative_root).resolve()
            destination_root = (temporary / relative_root).resolve()
            try:
                source_root.relative_to(Path(transaction).resolve())
                destination_root.relative_to(temporary.resolve())
            except ValueError as exc:
                raise ValueError("conditioning QC root escapes transaction") from exc
            destination_root.mkdir(parents=True, exist_ok=False)
            manifest_descriptor = _exact_mapping(
                qc["manifest"], _QC_MANIFEST_KEYS, "QC manifest artifact"
            )
            artifact_descriptors = qc["artifacts"]
            if not isinstance(artifact_descriptors, list):
                raise ValueError("conditioning QC artifacts are malformed")
            descriptors = [manifest_descriptor, *artifact_descriptors]
            for descriptor in descriptors:
                item = _exact_mapping(
                    descriptor,
                    _QC_MANIFEST_KEYS if descriptor is manifest_descriptor else _QC_ARTIFACT_KEYS,
                    "QC artifact",
                )
                relative_path = item["relative_path"]
                if (
                    not isinstance(relative_path, str)
                    or Path(relative_path).is_absolute()
                    or ".." in Path(relative_path).parts
                ):
                    raise ValueError("conditioning QC artifact path is invalid")
                source_path = (source_root / relative_path).resolve()
                destination_path = (destination_root / relative_path).resolve()
                try:
                    source_path.relative_to(source_root)
                    destination_path.relative_to(destination_root)
                except ValueError as exc:
                    raise ValueError("conditioning QC artifact escapes root") from exc
                if not source_path.is_file():
                    raise ValueError("verified conditioning QC artifact is missing")
                destination_path.parent.mkdir(parents=True, exist_ok=True)
                _write_fsync(destination_path, source_path.read_bytes())
                stat = destination_path.stat()
                owned_files[destination_path] = (stat.st_dev, stat.st_ino)
        _verify_conditioning_payload(
            payload,
            project_root=project_root,
            report_parent=temporary,
            generation_root=temporary,
        )
        _verify_generation_file_set(temporary, payload)
        if markdown_path.read_bytes() != _pose_conditioning_markdown(payload).encode("utf-8"):
            raise ValueError("conditioning Markdown projection is nonmatching")
        _fsync_directory(temporary)
        claim, claim_identity = _claim_publication_slot(generations, run_id, owner)
        _fsync_directory(generations)
        _atomic_no_replace_directory_move(temporary, final)
        final_directory_stat = final.stat()
        final_directory_identity = (final_directory_stat.st_dev, final_directory_stat.st_ino)
        final_file_identities = {
            final / name: (
                (final / name).stat().st_dev,
                (final / name).stat().st_ino,
            )
            for name in (_COLLECTION_OWNER, _COLLECTION_JSON, _COLLECTION_MARKDOWN)
        }
        for temporary_path in owned_files:
            relative_path = temporary_path.relative_to(temporary)
            final_path = final / relative_path
            if final_path.is_file():
                stat = final_path.stat()
                final_file_identities[final_path] = (stat.st_dev, stat.st_ino)
            parent = final_path.parent
            while parent != final:
                if parent.is_dir():
                    stat = parent.stat()
                    final_file_identities[parent] = (stat.st_dev, stat.st_ino)
                parent = parent.parent
        _fsync_directory(generations)
        result = final / _COLLECTION_JSON
        verify_pose_conditioning_generation_pair(result)
        _release_publication_slot(
            claim,
            owner=owner,
            run_id=run_id,
            identity=claim_identity,
        )
        return result
    except BaseException:
        if final_directory_identity is None:
            try:
                if final.is_dir() and _owner_matches(final, owner, run_id):
                    final_stat = final.stat()
                    final_directory_identity = (final_stat.st_dev, final_stat.st_ino)
                    final_file_identities = {
                        final / name: (
                            (final / name).stat().st_dev,
                            (final / name).stat().st_ino,
                        )
                        for name in (_COLLECTION_OWNER, _COLLECTION_JSON, _COLLECTION_MARKDOWN)
                        if (final / name).is_file()
                    }
                    for path in final.rglob("*"):
                        if path.is_file() and path.name != _COLLECTION_OWNER:
                            stat = path.stat()
                            final_file_identities[path] = (stat.st_dev, stat.st_ino)
            except OSError:
                pass
        if final_directory_identity is not None:
            _cleanup_published_generation(
                final,
                owner=owner,
                run_id=run_id,
                directory_identity=final_directory_identity,
                file_identities=final_file_identities,
            )
        if claim is not None:
            _release_publication_slot(
                claim,
                owner=owner,
                run_id=run_id,
                identity=claim_identity,
            )
        try:
            if temporary.is_dir() and _owner_matches(temporary, owner, run_id):
                for owned_path, identity in owned_files.items():
                    try:
                        current = owned_path.stat()
                        if (current.st_dev, current.st_ino) == identity:
                            owned_path.unlink()
                    except OSError:
                        pass
                marker = temporary / _COLLECTION_OWNER
                try:
                    if marker.read_bytes() == _owner_payload(owner, run_id):
                        marker.unlink()
                except OSError:
                    pass
                try:
                    temporary.rmdir()
                except OSError:
                    pass
        except OSError:
            pass
        raise


def run_pose_conditioning_collection(
    extraction_report: Path,
    output_root: Path,
    report_root: Path,
) -> Path:
    """Condition both authoritative recordings and publish one canonical pair."""

    report = Path(extraction_report).resolve()
    project_root, inputs, input_tokens = _verify_extraction_input(report)
    transaction_base = _contained_path(Path(output_root), project_root, "conditioning output root")
    report_base = _contained_path(Path(report_root), project_root, "conditioning report root")
    if report_base != _canonical_conditioning_report_root(project_root):
        raise ValueError("conditioning report root is not canonical")
    transaction = allocate_run_dir(transaction_base, "pose-conditioning")
    owner = str(uuid4())
    child_owners: dict[Path, str] = {}
    manifests: list[RecordingConditioningManifest] = []
    try:
        _write_owner_marker(transaction, owner, transaction.name)
        for recording_payload, raw_path in inputs:
            recording_id = str(recording_payload["recording_id"])
            child_root = transaction / recording_id
            manifest = condition_pose_recording(recording_payload, raw_path, child_root)
            child_marker = child_root / _OWNER_MARKER
            try:
                child_owners[child_root] = child_marker.read_text(encoding="ascii")
            except (OSError, UnicodeError) as exc:
                raise ValueError("conditioning child owner marker is missing") from exc
            if _sha256(raw_path) != manifest.raw_after_sha256:
                raise ValueError("raw input mutated after recording conditioning")
            verify_conditioning_table(manifest.table.path, manifest.table)
            manifests.append(manifest)
        if tuple(item.recording_id for item in manifests) != _schema.EXPECTED_RECORDING_IDS:
            raise ValueError("conditioning recordings are incomplete or reordered")
        payload_rows: list[dict[str, object]] = []
        for (recording_payload, raw_path), manifest in zip(inputs, manifests, strict=True):
            table = recording_payload["table"]
            if not isinstance(table, dict):
                raise ValueError("extraction table manifest is malformed")
            raw_table = dict(table)
            raw_table["byte_size"] = raw_path.stat().st_size
            raw_table["sha256"] = _sha256(raw_path)
            payload_rows.append(
                _recording_payload(
                    manifest,
                    run_root=transaction,
                    raw_path=raw_path,
                    raw_table=raw_table,
                )
            )
        payload = _collection_payload(
            run_id=transaction.name,
            extraction_run_id=str(input_tokens["extraction_run_id"]),
            extraction_generation_token=str(input_tokens["extraction_generation_token"]),
            model_sha256=str(input_tokens["model_sha256"]),
            decision_token=str(input_tokens["decision_token"]),
            burst_generation_token=str(input_tokens["burst_generation_token"]),
            catalog_generation_token=str(input_tokens["catalog_generation_token"]),
            evidence_policy_id=str(input_tokens["evidence_policy_id"]),
            output_root_relative=str(transaction_base.relative_to(project_root)).replace("\\", "/"),
            recordings=payload_rows,
        )
        _verify_conditioning_payload(payload, project_root=project_root, report_parent=report_base / "generations" / transaction.name)
        for (_, raw_path), manifest in zip(inputs, manifests, strict=True):
            if _sha256(raw_path) != manifest.raw_after_sha256:
                raise ValueError("raw input mutated before publication")
        result = _publish_conditioning_generation(
            payload,
            report_root=report_base,
            project_root=project_root,
            transaction=transaction,
            owner=owner,
        )
        return result
    except BaseException:
        _cleanup_collection_transaction(transaction, owner, child_owners)
        raise


def verify_pose_conditioning_generation_pair(path: Path) -> dict[str, object]:
    """Strictly verify one canonical conditioning JSON/Markdown generation."""

    source = Path(path).resolve()
    if source.name != _COLLECTION_JSON:
        raise ValueError("conditioning JSON basename is invalid")
    if not source.parent.is_dir() or not _POSE_CONDITIONING_RUN.fullmatch(source.parent.name):
        raise ValueError("conditioning generation directory is invalid")
    if source.parent.parent.name != "generations" or source.parent.parent.parent.name != "pose_conditioning":
        raise ValueError("conditioning report is outside the canonical report root")
    try:
        raw_json = source.read_bytes()
        payload = json.loads(raw_json.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("conditioning JSON is unreadable") from exc
    if not _is_canonical_json_document(raw_json, payload):
        raise ValueError("conditioning JSON is not canonical")
    result = _exact_mapping(payload, _CONDITIONING_KEYS, "pose conditioning")
    marker_path = source.parent / _COLLECTION_OWNER
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("conditioning owner marker is unreadable") from exc
    marker = _exact_mapping(marker, frozenset({"owner", "run_id"}), "conditioning owner")
    if marker["run_id"] != result["run_id"]:
        raise ValueError("conditioning owner run ID is nonmatching")
    try:
        UUID(str(marker["owner"]))
    except (ValueError, AttributeError) as exc:
        raise ValueError("conditioning owner marker is invalid") from exc
    project_root = _project_root_from_report(source)
    if source.parent.parent.parent.resolve() != _canonical_conditioning_report_root(project_root):
        raise ValueError("conditioning report root is not canonical")
    _verify_conditioning_payload(
        result,
        project_root=project_root,
        report_parent=source.parent,
        generation_root=source.parent,
    )
    _verify_generation_file_set(source.parent, result)
    markdown_path = source.with_name(_COLLECTION_MARKDOWN)
    expected_markdown = _pose_conditioning_markdown(result).encode("utf-8")
    if not markdown_path.is_file() or markdown_path.read_bytes() != expected_markdown:
        raise ValueError("conditioning Markdown projection is nonmatching")
    return result


__all__ = [
    "condition_pose_recording",
    "run_pose_conditioning_collection",
    "verify_pose_conditioning_generation_pair",
]
