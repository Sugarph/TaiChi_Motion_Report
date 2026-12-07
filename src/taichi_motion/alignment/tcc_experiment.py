"""Experiment 7 driver: fit TCC over several seeds, match, compare, publish.

The comparison this experiment exists to make is B0/B1/B2 against T0/T1.  For
it to mean anything, the transparent baselines are recomputed here on the
**same 5 Hz grid the encoder was trained on**, rather than borrowed from
Experiment 6's 10 Hz publication.  Comparing a 5 Hz learned path against a
10 Hz classical path would confound the representation with the sampling rate,
and the learned side would get the benefit of the doubt.

The encoder's temporal context is fixed in seconds, and its convolution
dilations are in samples, so running it at a different rate would silently
change how much of the performance each frame can see.  That is the reason the
grid, rather than the model, is what gets matched between the two sides.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import io
import json
import platform
import sys
import time

import numpy as np

from ..analysis.generation import TableSpec, publish_generation
from ..analysis.motion_features import SELECTED_VARIANT
from ..analysis.representation_authority import accept_conditioning_authority
from ..analysis.representation_experiment import verify_reproducible_code_state
from .baselines import (
    BAND_FRACTION,
    DTW_POLICY,
    AlignmentPath,
    constrained_dtw,
    equal_percentage_path,
    method_agreement,
    nearest_neighbour_path,
    path_diagnostics,
)
from .features import (
    FEATURE_VERSION,
    SequenceFeatures,
    build_sequence_features,
    masked_distance_matrix,
)
from .tcc import TCC_CONFIG, TccConfig, collapse_diagnostics, encoder_input, train_tcc

__all__ = ["run_tcc_experiment", "tcc_experiment_cli"]

_SCHEMA_VERSION = "tcc_feasibility_v1"
_METHOD_VERSION = "pose_tcc_cycle_back_regression_v1"
_SCOPE_RELATIVE = Path("docs/experiment_roadmap.md")
_FIGURE_DPI = 160

_BASELINE_IDS = ("B0_equal_percentage", "B1_feature_nearest_neighbour", "B2_constrained_dtw")


def _runtime_environment() -> dict[str, str]:
    import matplotlib
    import torch

    return {
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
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


def _as_sequence(source: SequenceFeatures, embeddings: np.ndarray) -> SequenceFeatures:
    """Wrap embeddings so the frozen DTW policy applies to them unchanged."""

    return SequenceFeatures(
        recording_id=source.recording_id,
        feature_version="tcc_embedding",
        grid_positions=source.grid_positions,
        source_frames=source.source_frames,
        timestamps_ns=source.timestamps_ns,
        values=embeddings,
        support=np.ones_like(embeddings, dtype=bool),
        labels=tuple(f"z{i}" for i in range(embeddings.shape[1])),
        coordinate_space="tcc_embedding",
    )


def _match_embeddings(
    reference: SequenceFeatures,
    query: SequenceFeatures,
    embedded_reference: np.ndarray,
    embedded_query: np.ndarray,
) -> tuple[list[AlignmentPath], np.ndarray]:
    """T0 and T1 over one seed's embeddings, under the same DTW policy as B2."""

    left = _as_sequence(reference, embedded_reference)
    right = _as_sequence(query, embedded_query)
    distance, _counts = masked_distance_matrix(left, right)
    nearest = nearest_neighbour_path(left, right, distance)
    warped = constrained_dtw(left, right, distance, method_id="T1_tcc_dtw")
    nearest = AlignmentPath(
        method_id="T0_tcc_nearest_neighbour",
        reference_id=nearest.reference_id,
        query_id=nearest.query_id,
        reference_indices=nearest.reference_indices,
        query_indices=nearest.query_indices,
        cost_along_path=nearest.cost_along_path,
        total_cost=nearest.total_cost,
        notes="no monotonicity constraint",
    )
    return [nearest, warped], distance


def run_tcc_experiment(
    conditioning_report: Path,
    report_root: Path,
    *,
    config: TccConfig = TCC_CONFIG,
    variant: str = SELECTED_VARIANT,
    require_clean_code: bool = True,
    checkpoint_root: Path | None = None,
    log=None,
) -> tuple[Path, str]:
    """Run Experiment 7: fit, match, compare against the transparent baselines."""

    import torch

    started = time.monotonic()
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    report = Path(conditioning_report).resolve()
    project_root = next(
        ancestor.parent for ancestor in (report, *report.parents) if ancestor.name == "reports"
    )

    producing_commit = "unverified"
    if require_clean_code:
        producing_commit = verify_reproducible_code_state(
            project_root, project_root / _SCOPE_RELATIVE
        )

    authority = accept_conditioning_authority(report, project_root)
    sequences = [
        build_sequence_features(
            item.recording_id, item.table_path, variant=variant, hz=config.sample_hz
        )
        for item in authority.recordings
    ]
    if len(sequences) != 2:
        raise ValueError("Experiment 7 studies exactly two complete recordings")
    sequences.sort(key=lambda item: item.recording_id)
    reference, query = sequences

    # Transparent baselines recomputed on the encoder's own grid.
    baseline_distance, _counts = masked_distance_matrix(reference, query)
    baseline_paths = [
        equal_percentage_path(reference, query, baseline_distance),
        nearest_neighbour_path(reference, query, baseline_distance),
        constrained_dtw(reference, query, baseline_distance),
    ]

    inputs = [
        (item.recording_id, encoder_input(item.values, item.support)) for item in sequences
    ]

    runs = []
    seed_paths: dict[int, list[AlignmentPath]] = {}
    for seed in config.seeds:
        if log is not None:
            log(f"--- seed {seed} ---")
        run = train_tcc(inputs, seed=seed, config=config, log=log)
        runs.append(run)
        paths, _distance = _match_embeddings(
            reference,
            query,
            run.embeddings[reference.recording_id],
            run.embeddings[query.recording_id],
        )
        seed_paths[seed] = paths
        if checkpoint_root is not None:
            root = Path(checkpoint_root)
            root.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                root / f"tcc_embeddings_seed{seed}.npz",
                **{name: values for name, values in run.embeddings.items()},
            )

    figures = _render(reference, query, baseline_paths, runs, seed_paths, config)
    tables = _build_tables(reference, query, baseline_paths, runs, seed_paths, config)

    device = runs[0].device if runs else "cpu"
    semantic = {
        "authorization": {
            "tcc_authorized": True,
            "authorized_by": "project owner session instruction, 2026-09-10",
            "upstream_conditioning_declares_tcc_authorized": False,
            "form_or_quality_assessment_authorized": False,
            "scoring_authorized": False,
            "note": (
                "a TCC embedding distance is a correspondence measure and is never "
                "used here as an action-quality score"
            ),
        },
        "configuration": dict(config.as_mapping())
        | {
            "band_fraction": BAND_FRACTION,
            "dtw_policy": DTW_POLICY,
            "encoder_excluded_inputs": [
                "recording_identity",
                "absolute_timestamp",
                "absolute_progress_fraction",
            ],
            "feature_version": FEATURE_VERSION,
            "method_version": _METHOD_VERSION,
            "parameters_frozen_before_comparison": True,
            "representation_variant": variant,
            "schema_version": _SCHEMA_VERSION,
        },
        "evaluation_status": {
            "regime": "transductive_two_sequence_feasibility",
            "generalization_claimed": False,
            "semantic_correspondence_validation": "pending_human_anchor_review",
        },
        "input": {
            "conditioning_generation_token": authority.generation_token,
            "recording_ids": [item.recording_id for item in sequences],
        },
        "limitations": [
            "two_sequences_only",
            "both_sequences_seen_during_fitting",
            "adjacent_frames_are_not_independent_demonstrations",
            "no_held_out_generalization_evidence",
            "no_human_correspondence_anchors_exist",
        ],
        "producing_commit": producing_commit,
        "runtime": {
            "device": device,
            "seed_seconds": {str(run.seed): round(run.seconds, 3) for run in runs},
            "torch_threads": int(torch.get_num_threads()),
        },
        "runtime_environment": _runtime_environment(),
        "summary": _summary(reference, query, baseline_paths, runs, seed_paths),
        "tables": {
            table.role: {
                "columns": list(table.columns),
                "filename": table.filename,
                "row_count": len(table.rows),
            }
            for table in tables
        },
    }

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-tcc-feasibility"
    return publish_generation(
        report_root=Path(report_root),
        run_id=run_id,
        title="Pose-Based Temporal Cycle-Consistency Feasibility (Experiment 7)",
        scope=(
            "transductive two-sequence TCC feasibility study over two accepted "
            "reference recordings, compared against transparent baselines on the "
            "same grid; no generalization claim, no scoring, no quality assessment."
        ),
        semantic=semantic,
        tables=tables,
        figures=figures,
        started_utc=started_utc,
        runtime_duration_seconds=time.monotonic() - started,
    )


def _summary(reference, query, baseline_paths, runs, seed_paths) -> dict[str, object]:
    methods: dict[str, object] = {}
    for path in baseline_paths:
        diagnostics = path_diagnostics(path, reference, query)
        methods[path.method_id] = {
            name: (round(value, 6) if np.isfinite(value) else None)
            for name, value in sorted(diagnostics.items())
        }
    for seed, paths in seed_paths.items():
        for path in paths:
            diagnostics = path_diagnostics(path, reference, query)
            methods[f"{path.method_id}@seed{seed}"] = {
                name: (round(value, 6) if np.isfinite(value) else None)
                for name, value in sorted(diagnostics.items())
            }
    return {
        "grid_points": {
            reference.recording_id: int(len(reference)),
            query.recording_id: int(len(query)),
        },
        "methods": methods,
        "training": {
            str(run.seed): {
                "final_loss": round(run.final_loss, 6),
                "final_cycle_error": round(run.final_cycle_error, 6),
                "seconds": round(run.seconds, 3),
            }
            for run in runs
        },
    }


def _build_tables(reference, query, baseline_paths, runs, seed_paths, config):
    training_rows: list[tuple[object, ...]] = []
    for run in runs:
        stride = max(len(run.losses) // 300, 1)
        for step in range(0, len(run.losses), stride):
            training_rows.append(
                (
                    run.seed,
                    step,
                    f"{run.losses[step]:.9f}",
                    f"{run.cycle_errors[step]:.9f}",
                    f"{run.forward_entropies[step]:.9f}",
                    f"{run.variances[step]:.12f}",
                )
            )

    collapse_rows: list[tuple[object, ...]] = []
    for run in runs:
        for recording_id, embeddings in sorted(run.embeddings.items()):
            for name, value in sorted(collapse_diagnostics(embeddings).items()):
                collapse_rows.append(
                    (
                        run.seed,
                        recording_id,
                        name,
                        f"{value:.9f}" if np.isfinite(value) else "",
                    )
                )

    comparison_rows: list[tuple[object, ...]] = []
    mapping_rows: list[tuple[object, ...]] = []
    reference_seconds = reference.seconds

    def _record(path: AlignmentPath, label: str, seed: object) -> None:
        diagnostics = path_diagnostics(path, reference, query)
        for name, value in sorted(diagnostics.items()):
            comparison_rows.append(
                (
                    label,
                    seed,
                    name,
                    f"{value:.9f}" if np.isfinite(value) else "",
                )
            )
        _times, mapped = path.mapped_query_time(reference, query)
        for index in range(mapped.size):
            value = mapped[index]
            mapping_rows.append(
                (
                    label,
                    seed,
                    int(reference.source_frames[index]),
                    int(reference.timestamps_ns[index]),
                    f"{reference_seconds[index]:.6f}",
                    f"{value:.6f}" if np.isfinite(value) else "",
                )
            )

    for path in baseline_paths:
        _record(path, path.method_id, "")
    for seed, paths in sorted(seed_paths.items()):
        for path in paths:
            _record(path, path.method_id, seed)

    # Seed sensitivity: how far apart do two seeds place the same reference
    # moment?  A method whose answer moves by seconds between seeds is not
    # delivering a stable correspondence, whatever its loss curve looks like.
    seed_rows: list[tuple[object, ...]] = []
    for method_id in ("T0_tcc_nearest_neighbour", "T1_tcc_dtw"):
        mapped_by_seed = {}
        for seed, paths in seed_paths.items():
            path = next(p for p in paths if p.method_id == method_id)
            mapped_by_seed[seed] = path.mapped_query_time(reference, query)[1]
        seeds = sorted(mapped_by_seed)
        for index, first in enumerate(seeds):
            for second in seeds[index + 1 :]:
                difference = np.abs(mapped_by_seed[first] - mapped_by_seed[second])
                finite = difference[np.isfinite(difference)]
                seed_rows.append(
                    (
                        method_id,
                        first,
                        second,
                        f"{float(finite.mean()):.6f}" if finite.size else "",
                        f"{float(np.median(finite)):.6f}" if finite.size else "",
                        f"{float(finite.max()):.6f}" if finite.size else "",
                    )
                )

    agreement_rows: list[tuple[object, ...]] = []
    best_seed = min(runs, key=lambda run: run.final_cycle_error).seed if runs else None
    if best_seed is not None:
        combined = list(baseline_paths) + list(seed_paths[best_seed])
        for first, second, mean, maximum in method_agreement(combined, reference, query):
            agreement_rows.append(
                (
                    best_seed,
                    first,
                    second,
                    f"{mean:.6f}" if np.isfinite(mean) else "",
                    f"{maximum:.6f}" if np.isfinite(maximum) else "",
                )
            )

    configuration_rows = [(key, json.dumps(value)) for key, value in sorted(config.as_mapping().items())]
    configuration_rows.extend(
        [
            ("dtw_policy", DTW_POLICY),
            ("feature_version", FEATURE_VERSION),
            ("regime", "transductive_two_sequence_feasibility"),
            ("generalization_claimed", "false"),
            ("semantic_correspondence_validation", "pending_human_anchor_review"),
            ("best_seed_by_final_cycle_error", str(best_seed)),
        ]
    )

    return (
        TableSpec(
            "configuration", "configuration.csv", ("setting_id", "value"), configuration_rows
        ),
        TableSpec(
            "training_history",
            "training_history.csv",
            ("seed", "step", "loss", "cycle_error", "forward_entropy", "mean_variance"),
            training_rows,
        ),
        TableSpec(
            "collapse_diagnostics",
            "collapse_diagnostics.csv",
            ("seed", "recording_id", "metric_id", "value"),
            collapse_rows,
        ),
        TableSpec(
            "method_comparison",
            "method_comparison.csv",
            ("method_id", "seed", "metric_id", "value"),
            comparison_rows,
        ),
        TableSpec(
            "matched_times",
            "matched_times.csv",
            (
                "method_id",
                "seed",
                "reference_source_frame",
                "reference_bag_timestamp_ns",
                "reference_elapsed_seconds",
                "mapped_query_elapsed_seconds",
            ),
            mapping_rows,
        ),
        TableSpec(
            "seed_sensitivity",
            "seed_sensitivity.csv",
            (
                "method_id",
                "seed_a",
                "seed_b",
                "mean_absolute_difference_seconds",
                "median_absolute_difference_seconds",
                "max_absolute_difference_seconds",
            ),
            seed_rows,
        ),
        TableSpec(
            "method_agreement",
            "method_agreement.csv",
            (
                "seed",
                "method_a",
                "method_b",
                "mean_absolute_difference_seconds",
                "max_absolute_difference_seconds",
            ),
            agreement_rows,
        ),
    )


_STYLE = {
    "B0_equal_percentage": ("#7f7f7f", "--"),
    "B1_feature_nearest_neighbour": ("#ff7f0e", ":"),
    "B2_constrained_dtw": ("#1f77b4", "-"),
    "T0_tcc_nearest_neighbour": ("#d62728", ":"),
    "T1_tcc_dtw": ("#2ca02c", "-"),
}


def _render(reference, query, baseline_paths, runs, seed_paths, config) -> dict[str, bytes]:
    best_seed = min(runs, key=lambda run: run.final_cycle_error).seed if runs else None

    def training(plt):
        figure, axes = plt.subplots(1, 3, figsize=(16, 4.4), squeeze=False)
        for run in runs:
            axes[0][0].plot(run.losses, linewidth=0.8, label=f"seed {run.seed}")
            axes[0][1].plot(run.cycle_errors, linewidth=0.8, label=f"seed {run.seed}")
            axes[0][2].plot(run.forward_entropies, linewidth=0.8, label=f"seed {run.seed}")
        for axis, title, ylabel in (
            (axes[0][0], "Cycle-back regression loss", "loss"),
            (axes[0][1], "Cycle-back temporal error (normalised position)", "RMS error"),
            (axes[0][2], "Forward match entropy", "nats"),
        ):
            axis.set_title(title)
            axis.set_xlabel("optimisation step")
            axis.set_ylabel(ylabel)
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def comparison(plt):
        figure, axes = plt.subplots(2, 1, figsize=(14, 9.5), squeeze=False)
        query_span = query.seconds[-1]
        for path in baseline_paths:
            colour, style = _STYLE[path.method_id]
            times, mapped = path.mapped_query_time(reference, query)
            axes[0][0].plot(times, mapped, linewidth=1.1, linestyle=style, color=colour,
                            label=path.method_id)
            axes[1][0].plot(times, mapped - times / times[-1] * query_span, linewidth=1.0,
                            linestyle=style, color=colour, label=path.method_id)
        if best_seed is not None:
            for path in seed_paths[best_seed]:
                colour, style = _STYLE[path.method_id]
                times, mapped = path.mapped_query_time(reference, query)
                label = f"{path.method_id} (seed {best_seed})"
                axes[0][0].plot(times, mapped, linewidth=1.1, linestyle=style, color=colour,
                                label=label)
                axes[1][0].plot(times, mapped - times / times[-1] * query_span, linewidth=1.0,
                                linestyle=style, color=colour, label=label)
        axes[0][0].set_title("Mapped query time — transparent baselines and TCC on one grid")
        axes[0][0].set_ylabel("mapped query elapsed seconds")
        axes[1][0].axhline(0.0, color="#333333", linewidth=0.8)
        axes[1][0].set_title("Departure from equal-percentage time")
        axes[1][0].set_ylabel("seconds")
        for axis in (axes[0][0], axes[1][0]):
            axis.set_xlabel("reference elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7, ncol=2)
        figure.tight_layout()
        return figure

    def seeds(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 4.6), squeeze=False)
        for method_index, method_id in enumerate(
            ("T0_tcc_nearest_neighbour", "T1_tcc_dtw")
        ):
            axis = axes[0][method_index]
            for seed, paths in sorted(seed_paths.items()):
                path = next(p for p in paths if p.method_id == method_id)
                times, mapped = path.mapped_query_time(reference, query)
                axis.plot(times, mapped, linewidth=0.9, label=f"seed {seed}")
            axis.plot(
                reference.seconds,
                reference.seconds / reference.seconds[-1] * query.seconds[-1],
                linewidth=0.9,
                linestyle="--",
                color="#333333",
                label="equal percentage",
            )
            axis.set_title(f"{method_id} across seeds")
            axis.set_xlabel("reference elapsed seconds")
            axis.set_ylabel("mapped query elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def embedding(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 5.4), squeeze=False)
        if best_seed is not None:
            run = next(r for r in runs if r.seed == best_seed)
            stacked = np.concatenate(
                [run.embeddings[reference.recording_id], run.embeddings[query.recording_id]]
            )
            centred = stacked - stacked.mean(axis=0, keepdims=True)
            _u, _s, vectors = np.linalg.svd(centred, full_matrices=False)
            for item, colour in (
                (reference.recording_id, "#1f77b4"),
                (query.recording_id, "#d62728"),
            ):
                projected = (run.embeddings[item] - stacked.mean(axis=0)) @ vectors[:2].T
                seconds = (reference if item == reference.recording_id else query).seconds
                scatter = axes[0][0].scatter(
                    projected[:, 0], projected[:, 1], c=seconds, s=6, cmap="viridis"
                )
                axes[0][0].plot(projected[:, 0], projected[:, 1], linewidth=0.4, color=colour,
                                alpha=0.5, label=item)
            figure.colorbar(scatter, ax=axes[0][0], label="elapsed seconds")
            axes[0][0].set_title(f"Embedding, first two principal directions (seed {best_seed})")
            axes[0][0].legend(fontsize=8)

            for run in runs:
                for item in (reference.recording_id, query.recording_id):
                    diagnostics = collapse_diagnostics(run.embeddings[item])
                    axes[0][1].bar(
                        f"s{run.seed}\n{item[-6:]}",
                        diagnostics["participation_ratio"],
                        color="#4472c4",
                    )
            axes[0][1].set_title("Embedding participation ratio (effective dimensions)")
            axes[0][1].set_ylabel("participation ratio")
            axes[0][1].axhline(1.0, color="#d62728", linestyle="--", linewidth=1.0,
                               label="collapse floor")
            axes[0][1].tick_params(axis="x", labelsize=7)
            axes[0][1].legend(fontsize=8)
        figure.tight_layout()
        return figure

    return {
        "01_training_curves.png": _figure_bytes(training),
        "02_method_comparison.png": _figure_bytes(comparison),
        "03_seed_sensitivity.png": _figure_bytes(seeds),
        "04_embedding_diagnostics.png": _figure_bytes(embedding),
    }


def tcc_experiment_cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-tcc-feasibility")
    parser.add_argument("--conditioning-report", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, default=Path("reports/tcc_feasibility"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("outputs/tcc_checkpoints"))
    parser.add_argument("--variant", default=SELECTED_VARIANT)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--allow-dirty-code", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    config = TCC_CONFIG
    if arguments.steps is not None:
        config = TccConfig(steps=arguments.steps)

    def log(message: str) -> None:
        if not arguments.quiet:
            print(message, file=sys.stderr, flush=True)

    try:
        path, token = run_tcc_experiment(
            arguments.conditioning_report,
            arguments.report_root,
            config=config,
            variant=arguments.variant,
            require_clean_code=not arguments.allow_dirty_code,
            checkpoint_root=arguments.checkpoint_root,
            log=log,
        )
    except Exception as error:
        print(
            json.dumps(
                {
                    "event": "tcc_feasibility_failed",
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
                "event": "tcc_feasibility_complete",
                "generation_token": token,
                "report_path": str(path / "experiment.json"),
                "run_id": path.name,
            },
            sort_keys=True,
        )
    )
    return 0
