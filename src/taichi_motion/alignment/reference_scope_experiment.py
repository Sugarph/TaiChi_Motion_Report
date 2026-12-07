"""Experiment 5 driver: propose comparison scopes, render them, publish."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import io
import json
import platform
import sys
import time

import numpy as np

from ..analysis.generation import publish_generation
from ..analysis.representation_experiment import verify_reproducible_code_state
from .evidence import PublishedGeneration, latest_generation, read_generation
from .reference_scope import (
    BOUNDARY_METHODS,
    ENERGY_CHANGE_QUANTILE,
    ENERGY_MINIMUM_FACTOR,
    ENERGY_REFRACTORY_SECONDS,
    ENERGY_SMOOTHING_SECONDS,
    FIXED_WINDOW_SECONDS,
    build_tables,
    intervals_of,
    propose_boundaries,
    read_experiment_three_candidates,
    read_experiment_two_signals,
    read_reviewed_events,
    summarise,
)

__all__ = ["reference_scope_cli", "run_reference_scope_experiment"]

_SCHEMA_VERSION = "reference_scope_v1"
_METHOD_VERSION = "non_learned_boundary_proposals_v1"
_SCOPE_RELATIVE = Path("docs/experiment_roadmap.md")
_FIGURE_DPI = 160


def _runtime_environment() -> dict[str, str]:
    import matplotlib

    return {
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def _figure_bytes(build) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = build(plt)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=_FIGURE_DPI, bbox_inches="tight")
    plt.close(figure)
    return buffer.getvalue()


_METHOD_COLOURS = {
    "A_whole_sequence": "#7f7f7f",
    "B_fixed_duration": "#ff7f0e",
    "C1_energy_minima": "#2ca02c",
    "C2_energy_change": "#d62728",
    "D_self_similarity": "#9467bd",
    "E_reviewed_events": "#1f77b4",
}


def _render(signals, proposals, candidates, reviewed) -> dict[str, bytes]:
    ordered = sorted(signals, key=lambda item: item.recording_id)
    method_ids = [method_id for method_id, _family, _text in BOUNDARY_METHODS]

    def timeline(plt):
        figure, axes = plt.subplots(
            len(ordered), 1, figsize=(15, 5.6 * len(ordered)), squeeze=False
        )
        for row, item in enumerate(ordered):
            axis = axes[row][0]
            seconds = item.seconds
            axis.plot(
                seconds,
                item.motion_energy,
                linewidth=0.6,
                color="#4472c4",
                alpha=0.85,
                label="motion energy (E2)",
            )
            median = item.median_energy
            if np.isfinite(median):
                axis.axhline(
                    median,
                    color="#4472c4",
                    linestyle=":",
                    linewidth=1.0,
                    label=f"median {median:.3f}",
                )
            top = float(np.nanmax(item.motion_energy)) if item.motion_energy.size else 1.0
            top = top if np.isfinite(top) and top > 0 else 1.0

            # Each method gets its own lane above the signal, so overlapping
            # proposals stay separable instead of stacking into one comb.
            for lane, boundaries in enumerate(proposals[item.recording_id]):
                height = top * (1.10 + 0.09 * lane)
                colour = _METHOD_COLOURS[boundaries.method_id]
                interior = [int(v) for v in boundaries.indices.tolist()]
                label = f"{boundaries.method_id} ({boundaries.status})"
                if interior:
                    axis.plot(
                        seconds[interior],
                        np.full(len(interior), height),
                        marker="|",
                        markersize=11,
                        linestyle="none",
                        color=colour,
                        label=label,
                    )
                else:
                    axis.plot([], [], marker="|", linestyle="none", color=colour, label=label)
            axis.set_ylim(bottom=-0.05 * top)
            axis.set_title(
                f"Boundary proposals over motion energy — {item.recording_id}  "
                f"(intervals carry no correspondence claim)"
            )
            axis.set_xlabel("seconds from first bag timestamp")
            axis.set_ylabel(f"{'pelvis_scale'}/s")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7, ncol=3, loc="upper left")
        figure.tight_layout()
        return figure

    def comparison(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 5.0), squeeze=False)
        width = 0.38
        positions = np.arange(len(method_ids), dtype=np.float64)
        for offset, item in enumerate(ordered):
            counts = []
            for method_id in method_ids:
                match = next(
                    b for b in proposals[item.recording_id] if b.method_id == method_id
                )
                counts.append(len(intervals_of(item, match)))
            axes[0][0].bar(
                positions + (offset - 0.5) * width,
                counts,
                width=width,
                label=item.recording_id,
            )
        axes[0][0].set_xticks(positions)
        axes[0][0].set_xticklabels(method_ids, rotation=30, ha="right", fontsize=8)
        axes[0][0].set_ylabel("proposed intervals")
        axes[0][0].set_title("Interval count by boundary method")
        axes[0][0].legend(fontsize=8)

        labels: list[str] = []
        series: list[np.ndarray] = []
        for method_id in method_ids:
            pooled: list[float] = []
            for item in ordered:
                match = next(
                    b for b in proposals[item.recording_id] if b.method_id == method_id
                )
                seconds = item.seconds
                pooled.extend(
                    float(seconds[stop] - seconds[start])
                    for start, stop in intervals_of(item, match)
                )
            if pooled:
                labels.append(method_id)
                series.append(np.asarray(pooled, dtype=np.float64))
        if series:
            axes[0][1].boxplot(series, tick_labels=labels)
        axes[0][1].set_ylabel("interval duration (s)")
        axes[0][1].set_title("Proposed interval durations (both recordings pooled)")
        axes[0][1].tick_params(axis="x", rotation=30, labelsize=8)
        for axis in (axes[0][0], axes[0][1]):
            axis.grid(True, linewidth=0.35, alpha=0.35, axis="y")
        figure.tight_layout()
        return figure

    def sensitivity(plt):
        from .reference_scope import (
            ENERGY_MINIMUM_FACTOR_SWEEP,
            ENERGY_REFRACTORY_SWEEP,
            FIXED_WINDOW_SWEEP,
            detect_energy_change,
            detect_energy_minima,
            fixed_windows,
        )

        figure, axes = plt.subplots(1, 3, figsize=(15, 4.2), squeeze=False)
        for item in ordered:
            axes[0][0].plot(
                FIXED_WINDOW_SWEEP,
                [len(intervals_of(item, fixed_windows(item, window_seconds=w)))
                 for w in FIXED_WINDOW_SWEEP],
                marker="o",
                label=item.recording_id,
            )
            axes[0][1].plot(
                ENERGY_MINIMUM_FACTOR_SWEEP,
                [len(intervals_of(item, detect_energy_minima(item, minimum_factor=f)))
                 for f in ENERGY_MINIMUM_FACTOR_SWEEP],
                marker="o",
                label=item.recording_id,
            )
            axes[0][2].plot(
                ENERGY_REFRACTORY_SWEEP,
                [len(intervals_of(item, detect_energy_change(item, refractory_seconds=r)))
                 for r in ENERGY_REFRACTORY_SWEEP],
                marker="o",
                label=item.recording_id,
            )
        for axis, title, xlabel, primary in (
            (axes[0][0], "B: fixed window", "window seconds", FIXED_WINDOW_SECONDS),
            (axes[0][1], "C1: energy minima", "minimum factor", ENERGY_MINIMUM_FACTOR),
            (axes[0][2], "C2: energy change", "refractory seconds", ENERGY_REFRACTORY_SECONDS),
        ):
            axis.axvline(primary, color="#333333", linestyle="--", linewidth=0.9)
            axis.set_title(f"{title} (dashed = frozen primary)")
            axis.set_xlabel(xlabel)
            axis.set_ylabel("interval count")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7)
        figure.tight_layout()
        return figure

    def overlay(plt):
        figure, axes = plt.subplots(
            len(ordered), 1, figsize=(15, 4.2 * len(ordered)), squeeze=False
        )
        for row, item in enumerate(ordered):
            axis = axes[row][0]
            seconds = item.seconds
            axis.plot(seconds, item.motion_energy, linewidth=0.6, color="#4472c4")
            median = item.median_energy
            if np.isfinite(median):
                axis.axhline(median, color="#4472c4", linestyle=":", linewidth=1.0)
            first = item.timestamps_ns[0] if item.timestamps_ns.size else 0
            for rank, candidate in enumerate(candidates.get(item.recording_id, ()), start=1):
                for which, colour in (("first", "#9467bd"), ("second", "#e377c2")):
                    start = (int(candidate[f"{which}_start_ns"]) - first) / 1e9
                    stop = (int(candidate[f"{which}_end_ns"]) - first) / 1e9
                    axis.axvspan(start, stop, color=colour, alpha=0.22)
                    axis.text(
                        start,
                        axis.get_ylim()[1] * 0.95,
                        f"#{rank}",
                        fontsize=6,
                        color=colour,
                    )
            axis.set_title(
                f"Experiment 3 candidate intervals over motion energy — {item.recording_id} "
                f"(candidates, not accepted repetitions)"
            )
            axis.set_xlabel("seconds from first bag timestamp")
            axis.set_ylabel("pelvis_scale/s")
            axis.grid(True, linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    return {
        "01_timeline_boundaries.png": _figure_bytes(timeline),
        "02_boundary_method_comparison.png": _figure_bytes(comparison),
        "03_parameter_sensitivity.png": _figure_bytes(sensitivity),
        "04_experiment_three_overlay.png": _figure_bytes(overlay),
    }


def run_reference_scope_experiment(
    motion_features_generation: Path,
    self_similarity_generation: Path,
    report_root: Path,
    *,
    project_root: Path | None = None,
    require_clean_code: bool = True,
) -> tuple[Path, str]:
    """Run Experiment 5 over the published Experiment 2 and 3 generations."""

    started = time.monotonic()
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    features_root = Path(motion_features_generation).resolve()
    root = (
        Path(project_root).resolve()
        if project_root is not None
        else next(
            ancestor.parent
            for ancestor in (features_root, *features_root.parents)
            if ancestor.name == "reports"
        )
    )

    producing_commit = "unverified"
    if require_clean_code:
        producing_commit = verify_reproducible_code_state(root, root / _SCOPE_RELATIVE)

    features: PublishedGeneration = read_generation(features_root)
    similarity: PublishedGeneration = read_generation(Path(self_similarity_generation))

    signals = read_experiment_two_signals(features)
    candidates = read_experiment_three_candidates(similarity)
    reviewed = read_reviewed_events(root)

    proposals = {
        recording_id: propose_boundaries(item, candidates.get(recording_id, ()), reviewed)
        for recording_id, item in signals.items()
    }

    ordered = sorted(signals.values(), key=lambda item: item.recording_id)
    tables = build_tables(ordered, proposals, reviewed)
    figures = _render(ordered, proposals, candidates, reviewed)

    semantic = {
        "authorization": {
            "boundary_proposal_only": True,
            "cross_recording_correspondence_authorized": False,
            "phase_labels_authorized": False,
            "form_or_quality_assessment_authorized": False,
        },
        "configuration": {
            "energy_change_quantile": ENERGY_CHANGE_QUANTILE,
            "energy_minimum_factor": ENERGY_MINIMUM_FACTOR,
            "energy_refractory_seconds": ENERGY_REFRACTORY_SECONDS,
            "energy_smoothing_seconds": ENERGY_SMOOTHING_SECONDS,
            "fixed_window_seconds": FIXED_WINDOW_SECONDS,
            "method_ids": [method_id for method_id, _f, _d in BOUNDARY_METHODS],
            "method_version": _METHOD_VERSION,
            "parameters_frozen_before_inspection": True,
            "schema_version": _SCHEMA_VERSION,
        },
        "input": {
            "motion_features_generation_token": features.generation_token,
            "motion_features_run_id": features.run_id,
            "recording_ids": sorted(signals),
            "self_similarity_generation_token": similarity.generation_token,
            "self_similarity_run_id": similarity.run_id,
        },
        "limitations": [
            "boundaries_are_proposals_not_accepted_phases",
            "equal_ordinal_intervals_are_not_correspondence",
            "no_semantic_movement_names",
            "human_key_event_review_pending" if reviewed.status != "present" else "human_reviewed",
        ],
        "producing_commit": producing_commit,
        "reviewed_events": {
            "contract_path": "config/reviewed_key_events.csv",
            "event_count": len(reviewed.rows),
            "status": reviewed.status,
        },
        "runtime_environment": _runtime_environment(),
        "summary": summarise(ordered, proposals),
        "tables": {
            table.role: {
                "columns": list(table.columns),
                "filename": table.filename,
                "row_count": len(table.rows),
            }
            for table in tables
        },
    }

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-reference-scope"
    return publish_generation(
        report_root=Path(report_root),
        run_id=run_id,
        title="Reference Scope and Non-Learned Boundaries (Experiment 5)",
        scope=(
            "boundary and scope proposals over two accepted reference recordings; "
            "no correspondence, no phase labels, no quality assessment."
        ),
        semantic=semantic,
        tables=tables,
        figures=figures,
        started_utc=started_utc,
        runtime_duration_seconds=time.monotonic() - started,
    )


def reference_scope_cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-reference-scope")
    parser.add_argument("--motion-features-generation", type=Path, default=None)
    parser.add_argument("--self-similarity-generation", type=Path, default=None)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--report-root", type=Path, default=Path("reports/reference_scope"))
    parser.add_argument("--allow-dirty-code", action="store_true")
    arguments = parser.parse_args(argv)

    root = arguments.project_root.resolve()
    features = arguments.motion_features_generation or latest_generation(
        root / "reports" / "motion_features", "-motion-features"
    )
    similarity = arguments.self_similarity_generation or latest_generation(
        root / "reports" / "self_similarity", "-self-similarity"
    )

    try:
        path, token = run_reference_scope_experiment(
            features,
            similarity,
            arguments.report_root,
            project_root=root,
            require_clean_code=not arguments.allow_dirty_code,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "event": "reference_scope_failed",
                    "error": str(error),
                    "error_type": type(error).__name__,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "event": "reference_scope_complete",
                "generation_token": token,
                "report_path": str(path / "experiment.json"),
                "run_id": path.name,
            },
            sort_keys=True,
        )
    )
    return 0
