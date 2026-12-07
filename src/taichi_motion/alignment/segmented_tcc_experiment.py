"""Experiment 7B driver: condition correspondence on segmentation, then compare.

Nothing here trains anything.  Experiment 7's encoder is loaded from its
published embeddings, identity-checked against its published mapping, and then
held completely fixed while the temporal search scope is varied across the six
published segmentation policies.  That is the whole experiment: one variable,
five matching methods, two directions, three seeds, two stages.

The six conditions are not symmetric in intent and the code does not pretend
they are.  ``S3_energy_change`` is the selected operational policy and is the
thing under test; ``S0_whole_sequence`` is the control it must beat;
``S5_kernel_angles`` is the finer alternative; ``S1`` and ``S4`` are controls for
arbitrary duration reduction and for over-segmentation.  Which contrasts get
reported was fixed in the design note before any of them was computed, so a
flattering-looking comparison cannot be promoted after the fact.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from .baselines import AlignmentPath, path_diagnostics
from .evidence import latest_generation, read_generation
from .features import (
    FEATURE_VERSION,
    SequenceFeatures,
    build_sequence_features,
    fill_unsupported,
    masked_distance_matrix,
)
from .reference_scope import read_experiment_two_signals
from .segmented_tcc import (
    AMBIGUITY_TEMPERATURE,
    CONDITION_ROLES,
    EDGE_SECONDS,
    LOCAL_DTW_POLICY,
    PILOT_SEGMENT_RULE,
    PRIMARY_SEED_RULE,
    SCAFFOLD_METHOD_ID,
    SCOPE_MARGIN_SECONDS,
    SEGMENTATION_POLICY_DECISION,
    TCC_SEEDS,
    CoarseScaffold,
    LocalCorrespondence,
    PublishedSegmentation,
    ScopeAssociation,
    ambiguity_profile,
    associate_scopes,
    association_cardinalities,
    cycle_back_error,
    embedded_sequence,
    join_diagnostics,
    local_constrained_dtw,
    local_nearest_neighbour,
    local_normalized_time,
    normalized_time_scaffold,
    read_published_segmentation,
    read_scaffold,
    stitch,
    verify_explicit_baseline_identity,
    verify_tcc_checkpoint_identity,
)
from .tcc import TCC_CONFIG, collapse_diagnostics

__all__ = [
    "CONDITIONS",
    "CONTRASTS",
    "PILOT_STAGE",
    "FULL_STAGE",
    "aggregate_segment_metrics",
    "build_semantic_skeleton",
    "edge_interior_split",
    "rank_correlation",
    "round_trip_error",
    "run_segmented_tcc_experiment",
    "segmented_tcc_cli",
]

_SCHEMA_VERSION = "segmentation_conditioned_tcc_v1"
_METHOD_VERSION = "segmentation_conditioned_correspondence_v1"
_SCOPE_RELATIVE = Path("docs/experiment_roadmap.md")
_FIGURE_DPI = 160

CONDITIONS: tuple[str, ...] = tuple(CONDITION_ROLES)

#: Contrasts declared before execution.  ``role`` records why each exists so a
#: reader cannot mistake a control for a candidate policy.
CONTRASTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "primary_S0_vs_S3",
        "S0_whole_sequence",
        "S3_energy_change",
        "does the selected segmentation improve correspondence over whole sequence",
    ),
    (
        "granularity_S3_vs_S5",
        "S3_energy_change",
        "S5_kernel_angles",
        "is finer segmentation beneficial beyond S3",
    ),
    (
        "diagnostic_S2_vs_S3",
        "S2_energy_minima",
        "S3_energy_change",
        "does quiet-state segmentation behave differently from movement-change",
    ),
    (
        "control_S0_vs_S1",
        "S0_whole_sequence",
        "S1_fixed_duration",
        "does arbitrary duration reduction alone help",
    ),
    (
        "control_S3_vs_S4",
        "S3_energy_change",
        "S4_pelt_angles",
        "what does over-segmentation do to correspondence",
    ),
)

PILOT_STAGE = "pilot_30s"
FULL_STAGE = "full_sequence"

_EXPLICIT_METHODS = (
    "B0_local_normalized_time",
    "B1_local_feature_nn",
    "B2_local_feature_dtw",
)
_TCC_METHODS = ("T0_local_tcc_nn", "T1_local_tcc_dtw")

#: Metrics carried into the contrast table.  Fixed here, not chosen later.
_CONTRAST_METRICS: tuple[tuple[str, str, str], ...] = (
    ("ambiguity_tcc_embedding", "temporal_ambiguity_seconds_mean", "lower_is_less_ambiguous"),
    (
        "ambiguity_tcc_embedding",
        "ambiguity_fraction_of_scope_mean",
        "scope_relative_control_for_the_absolute_figure",
    ),
    ("ambiguity_tcc_embedding", "effective_candidates_mean", "lower_is_less_ambiguous"),
    ("ambiguity_tcc_embedding", "match_entropy_nats_mean", "scope_size_dependent"),
    ("tcc_cycle_back", "cycle_back_error_seconds_mean", "lower_is_more_self_consistent"),
    ("T1_local_tcc_dtw", "local_slope_iqr", "lower_is_smoother"),
    ("T1_local_tcc_dtw", "non_monotonic_step_fraction", "lower_is_more_ordered"),
    ("T1_local_tcc_dtw", "query_coverage_fraction", "higher_is_more_complete"),
    ("T1_local_tcc_dtw", "join_excess_seconds_mean_abs", "lower_is_better_stitched"),
    ("T1_local_tcc_dtw", "round_trip_mean_seconds", "lower_is_more_consistent"),
    ("T1_local_tcc_dtw", "seed_mean_absolute_difference_seconds", "lower_is_more_stable"),
    ("T0_local_tcc_nn", "non_monotonic_step_fraction", "lower_is_more_ordered"),
    ("T0_local_tcc_nn", "query_coverage_fraction", "higher_is_more_complete"),
    ("B2_local_feature_dtw", "local_slope_iqr", "lower_is_smoother"),
    ("ambiguity_explicit_feature", "temporal_ambiguity_seconds_mean", "lower_is_less_ambiguous"),
)


# ---------------------------------------------------------------------------
# Small numeric helpers (unit-tested directly)
# ---------------------------------------------------------------------------


def aggregate_segment_metrics(
    rows: Sequence[Mapping[str, object]], key: str
) -> dict[str, object]:
    """Median, p90 and the single worst segment for one per-segment metric."""

    values: list[tuple[float, int]] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        number = float(value)
        if np.isfinite(number):
            values.append((number, int(row["segment_ordinal"])))
    if not values:
        return {
            "median": float("nan"),
            "p90": float("nan"),
            "worst": float("nan"),
            "worst_segment_ordinal": -1,
            "count": 0,
        }
    numbers = np.asarray([value for value, _ordinal in values])
    worst_index = int(np.argmax(numbers))
    return {
        "median": float(np.median(numbers)),
        "p90": float(np.quantile(numbers, 0.90)),
        "worst": float(numbers[worst_index]),
        "worst_segment_ordinal": values[worst_index][1],
        "count": len(values),
    }


def edge_interior_split(
    seconds: np.ndarray, start: float, end: float, *, edge: float = EDGE_SECONDS
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for the frozen edge band and the interval interior."""

    seconds = np.asarray(seconds, dtype=np.float64)
    near_edge = (seconds < start + edge - 1e-9) | (seconds > end - edge + 1e-9)
    return near_edge, ~near_edge


def round_trip_error(
    forward_reference: np.ndarray,
    forward_mapped: np.ndarray,
    reverse_reference: np.ndarray,
    reverse_mapped: np.ndarray,
) -> dict[str, float]:
    """A to B to A error, by composing two independently produced mappings."""

    forward_ok = np.isfinite(forward_mapped)
    reverse_ok = np.isfinite(reverse_mapped)
    if forward_ok.sum() < 2 or reverse_ok.sum() < 2:
        return {"mean_seconds": float("nan"), "median_seconds": float("nan"),
                "max_seconds": float("nan"), "compared_points": 0.0}
    returned = np.interp(
        forward_mapped[forward_ok],
        reverse_reference[reverse_ok],
        reverse_mapped[reverse_ok],
        left=np.nan,
        right=np.nan,
    )
    error = np.abs(returned - forward_reference[forward_ok])
    finite = error[np.isfinite(error)]
    if finite.size == 0:
        return {"mean_seconds": float("nan"), "median_seconds": float("nan"),
                "max_seconds": float("nan"), "compared_points": 0.0}
    return {
        "mean_seconds": float(finite.mean()),
        "median_seconds": float(np.median(finite)),
        "max_seconds": float(finite.max()),
        "compared_points": float(finite.size),
    }


def rank_correlation(first: Sequence[float], second: Sequence[float]) -> float:
    """Spearman rank correlation, used only descriptively."""

    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    usable = np.isfinite(a) & np.isfinite(b)
    if usable.sum() < 3:
        return float("nan")
    a, b = a[usable], b[usable]

    def ranks(values: np.ndarray) -> np.ndarray:
        order = values.argsort(kind="stable")
        out = np.empty(values.size, dtype=np.float64)
        out[order] = np.arange(values.size, dtype=np.float64)
        # Average ties so a plateau does not create a spurious ordering.
        unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        for index, count in enumerate(counts):
            if count > 1:
                out[inverse == index] = out[inverse == index].mean()
        return out

    ra, rb = ranks(a), ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denominator = float(np.sqrt((ra**2).sum() * (rb**2).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else float("nan")


def _safe_mean(values: np.ndarray) -> float:
    """Mean over the finite entries, or NaN when there are none.

    ``np.nanmean`` of an all-NaN slice warns and returns NaN; a grid point with
    no supported feature dimension is a real, reportable state, so it is handled
    rather than warned about.
    """

    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    return float(finite.mean()) if finite.size else float("nan")


def _stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {f"{prefix}_{name}": float("nan") for name in ("mean", "median", "p90", "max")}
    return {
        f"{prefix}_mean": float(finite.mean()),
        f"{prefix}_median": float(np.median(finite)),
        f"{prefix}_p90": float(np.quantile(finite, 0.90)),
        f"{prefix}_max": float(finite.max()),
    }


# ---------------------------------------------------------------------------
# Semantic skeleton (unit-tested so the claim boundaries cannot be dropped)
# ---------------------------------------------------------------------------


def build_semantic_skeleton() -> dict[str, object]:
    """The parts of the published payload that state what E7B does not prove."""

    return {
        "authorization": {
            "tcc_authorized": True,
            "authorized_by": "project owner session instruction, 2026-09-20",
            "segmentation_conditioning_authorized": True,
            "retraining_authorized": False,
            "scoring_authorized": False,
            "form_or_quality_assessment_authorized": False,
            "note": (
                "a TCC embedding distance is a correspondence measure; no quality "
                "score, rank, class or severity is computed anywhere in this "
                "experiment"
            ),
        },
        "claim_boundaries": [
            "segmentation_scope_is_not_a_semantic_phase",
            "segment_association_is_not_semantic_correspondence",
            "lower_tcc_loss_is_not_better_tai_chi",
            "lower_embedding_distance_is_not_quality",
            "smoother_path_is_not_automatically_more_correct",
            "lower_ambiguity_is_not_correctness",
            "coarse_scaffold_is_not_ground_truth",
            "equal_segment_counts_are_not_correspondence",
        ],
        "limitations": [
            "two_sequences_only",
            "both_sequences_were_seen_when_the_frozen_encoder_was_fitted",
            "no_human_correspondence_anchors_exist",
            "no_semantic_correspondence_labels_are_used_or_produced",
            "coarse_scope_association_derives_from_a_published_dtw_scaffold",
            "raw_match_entropy_falls_mechanically_as_the_search_scope_shrinks",
            "normalized_cycle_error_is_not_comparable_across_segmentation_policies",
            "no_held_out_generalization_evidence",
        ],
        "evaluation_status": {
            "regime": "transductive_two_sequence_scope_conditioning_study",
            "generalization_claimed": False,
            "semantic_correspondence_validation": "pending_human_anchor_review",
            "review_packet_status": "for_later_visual_review",
        },
    }


# ---------------------------------------------------------------------------
# One (stage, direction, condition) evaluation
# ---------------------------------------------------------------------------


@dataclass
class ConditionResult:
    """Everything one condition produced in one direction of one stage."""

    stage: str
    direction_id: str
    condition_id: str
    scaffold_id: str
    associations: tuple[ScopeAssociation, ...]
    locals_by_method: dict[tuple[str, str], tuple[LocalCorrespondence, ...]]
    mapped_by_method: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]
    metrics: dict[tuple[str, str], dict[str, float]]
    segment_rows: list[dict[str, object]]
    infeasible_scopes: int


def _mapped_series(
    path: AlignmentPath, reference: SequenceFeatures, query: SequenceFeatures
) -> tuple[np.ndarray, np.ndarray]:
    return path.mapped_query_time(reference, query)


def _evaluate_condition(
    *,
    stage: str,
    condition_id: str,
    segmentation: PublishedSegmentation,
    reference: SequenceFeatures,
    query: SequenceFeatures,
    scaffold: CoarseScaffold,
    explicit_distance: np.ndarray,
    explicit_penalty: float,
    tcc_distance: Mapping[int, np.ndarray],
    tcc_penalty: Mapping[int, float],
    tcc_embeddings: Mapping[int, tuple[np.ndarray, np.ndarray]],
    energy: Mapping[str, tuple[np.ndarray, np.ndarray]],
    reference_ordinals: Sequence[int] | None = None,
) -> ConditionResult:
    associations = associate_scopes(
        segmentation,
        reference,
        query,
        scaffold,
        condition_id,
        reference_ordinals=reference_ordinals,
    )
    direction_id = f"{reference.recording_id}->{query.recording_id}"
    reference_seconds = reference.seconds
    query_seconds = query.seconds

    locals_by_method: dict[tuple[str, str], list[LocalCorrespondence]] = {}
    segment_rows: list[dict[str, object]] = []
    infeasible = 0

    energy_frames, energy_values = energy.get(
        reference.recording_id, (np.zeros(0, dtype=np.int64), np.zeros(0))
    )

    for association in associations:
        if not association.feasible:
            infeasible += 1

        row: dict[str, object] = {
            "stage": stage,
            "direction_id": direction_id,
            "condition_id": condition_id,
            "segment_ordinal": association.reference_ordinal,
            "reference_start_seconds": association.reference_start_seconds,
            "reference_end_seconds": association.reference_end_seconds,
            "reference_duration_seconds": association.reference_duration_seconds,
            "query_scope_duration_seconds": association.query_duration_seconds,
            "reference_points": int(association.reference_indices.size),
            "query_candidate_points": int(association.query_indices.size),
            "associated_query_segments": len(association.query_ordinals),
            "cardinality": association.cardinality,
            "feasible": int(association.feasible),
        }

        window = reference_seconds[association.reference_indices]
        if energy_frames.size:
            take = np.searchsorted(
                energy_frames, reference.source_frames[association.reference_indices]
            ).clip(0, energy_frames.size - 1)
            local_energy = energy_values[take]
            finite = local_energy[np.isfinite(local_energy)]
            row["local_motion_energy_median"] = (
                float(np.median(finite)) if finite.size else float("nan")
            )
        else:
            row["local_motion_energy_median"] = float("nan")

        edge_mask, interior_mask = edge_interior_split(
            window, association.reference_start_seconds, association.reference_end_seconds
        )

        explicit_profile = ambiguity_profile(association, explicit_distance, query_seconds)
        row["explicit_temporal_ambiguity_seconds_mean"] = _safe_mean(
            explicit_profile.temporal_ambiguity_seconds
        )
        row["explicit_ambiguity_fraction_of_scope_mean"] = _safe_mean(
            explicit_profile.ambiguity_fraction_of_scope
        )
        row["unsupported_reference_points"] = explicit_profile.unsupported_reference_points

        tcc_temporal: list[float] = []
        tcc_fraction: list[float] = []
        tcc_effective: list[float] = []
        tcc_entropy: list[float] = []
        tcc_normalized: list[float] = []
        tcc_cycle: list[float] = []
        tcc_cycle_normalized: list[float] = []
        edge_ambiguity: list[float] = []
        interior_ambiguity: list[float] = []
        for seed in sorted(tcc_distance):
            profile = ambiguity_profile(association, tcc_distance[seed], query_seconds)
            tcc_temporal.append(_safe_mean(profile.temporal_ambiguity_seconds))
            tcc_fraction.append(_safe_mean(profile.ambiguity_fraction_of_scope))
            tcc_effective.append(_safe_mean(profile.effective_candidates))
            tcc_entropy.append(_safe_mean(profile.entropy_nats))
            tcc_normalized.append(_safe_mean(profile.normalized_entropy))
            if edge_mask.any():
                edge_ambiguity.append(
                    _safe_mean(profile.temporal_ambiguity_seconds[edge_mask])
                )
            if interior_mask.any():
                interior_ambiguity.append(
                    _safe_mean(profile.temporal_ambiguity_seconds[interior_mask])
                )
            z_reference, z_query = tcc_embeddings[seed]
            stats = cycle_back_error(association, z_reference, z_query, reference_seconds)
            tcc_cycle.append(stats.get("cycle_back_error_seconds", float("nan")))
            tcc_cycle_normalized.append(
                stats.get("cycle_back_error_normalized_position", float("nan"))
            )

        row["tcc_temporal_ambiguity_seconds_mean"] = float(np.mean(tcc_temporal))
        row["tcc_ambiguity_fraction_of_scope_mean"] = float(np.mean(tcc_fraction))
        row["tcc_effective_candidates_mean"] = float(np.mean(tcc_effective))
        row["tcc_match_entropy_nats_mean"] = float(np.mean(tcc_entropy))
        row["tcc_normalized_match_entropy_mean"] = float(np.mean(tcc_normalized))
        row["tcc_cycle_back_error_seconds_mean"] = float(np.mean(tcc_cycle))
        row["tcc_cycle_back_error_normalized_mean"] = float(np.mean(tcc_cycle_normalized))
        row["tcc_edge_temporal_ambiguity_seconds_mean"] = (
            float(np.mean(edge_ambiguity)) if edge_ambiguity else float("nan")
        )
        row["tcc_interior_temporal_ambiguity_seconds_mean"] = (
            float(np.mean(interior_ambiguity)) if interior_ambiguity else float("nan")
        )

        # Local paths, per method and per seed for the TCC family.
        produced: dict[tuple[str, str], LocalCorrespondence] = {}
        produced[("B0_local_normalized_time", "")] = local_normalized_time(
            association, reference, query
        )
        produced[("B1_local_feature_nn", "")] = local_nearest_neighbour(
            association, explicit_distance, method_id="B1_local_feature_nn"
        )
        if association.feasible:
            produced[("B2_local_feature_dtw", "")] = local_constrained_dtw(
                association,
                explicit_distance,
                method_id="B2_local_feature_dtw",
                penalty=explicit_penalty,
            )
        for seed in sorted(tcc_distance):
            produced[("T0_local_tcc_nn", str(seed))] = local_nearest_neighbour(
                association, tcc_distance[seed], method_id="T0_local_tcc_nn"
            )
            if association.feasible:
                produced[("T1_local_tcc_dtw", str(seed))] = local_constrained_dtw(
                    association,
                    tcc_distance[seed],
                    method_id="T1_local_tcc_dtw",
                    penalty=tcc_penalty[seed],
                )
        for key, value in produced.items():
            if value.escapes(association):
                raise ValueError(
                    f"local correspondence escaped its declared scope: {key} "
                    f"{condition_id} segment {association.reference_ordinal}"
                )
            locals_by_method.setdefault(key, []).append(value)

        # Per-segment local structure for the primary learned method.
        primary = produced.get(("T1_local_tcc_dtw", str(TCC_SEEDS[0])))
        if primary is not None:
            q_times = query_seconds[primary.query_indices]
            r_times = reference_seconds[primary.reference_indices]
            span = r_times[-1] - r_times[0]
            row["t1_local_slope"] = (
                float((q_times[-1] - q_times[0]) / span) if span > 0 else float("nan")
            )
            row["t1_non_monotonic_step_fraction"] = (
                float(np.mean(np.diff(primary.query_indices) < 0))
                if primary.query_indices.size > 1
                else 0.0
            )
        else:
            row["t1_local_slope"] = float("nan")
            row["t1_non_monotonic_step_fraction"] = float("nan")

        segment_rows.append(row)

    # Stitch, then measure the global object the policy actually produces.
    metrics: dict[tuple[str, str], dict[str, float]] = {}
    mapped_by_method: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    final_locals: dict[tuple[str, str], tuple[LocalCorrespondence, ...]] = {}
    for key, items in locals_by_method.items():
        method_id, seed = key
        path = stitch(items, reference, query, method_id=method_id)
        diagnostics = path_diagnostics(path, reference, query)
        diagnostics.pop("total_cost", None)
        diagnostics.pop("mean_cost", None)
        diagnostics.pop("median_cost", None)
        diagnostics.pop("p95_cost", None)
        diagnostics.pop("unsupported_cells_on_path", None)
        joins = join_diagnostics(items, reference, query)
        combined = dict(diagnostics) | joins.summary()
        combined["segments_evaluated"] = float(len(items))
        combined["infeasible_scopes"] = float(infeasible)
        metrics[key] = combined
        mapped_by_method[key] = _mapped_series(path, reference, query)
        final_locals[key] = tuple(items)

    # Scope-level aggregates that belong to the condition, not to a method.
    cardinalities = association_cardinalities(associations)
    scope_metrics = {
        "segment_count": float(len(associations)),
        "association_one_to_one": float(cardinalities["one_to_one"]),
        "association_one_to_many": float(cardinalities["one_to_many"]),
        "association_many_to_one": float(cardinalities["many_to_one"]),
        "infeasible_scopes": float(infeasible),
        "reference_duration_seconds_median": float(
            np.median([item.reference_duration_seconds for item in associations])
        ),
        "query_scope_duration_seconds_median": float(
            np.median([item.query_duration_seconds for item in associations])
        ),
        "query_candidate_points_median": float(
            np.median([item.query_indices.size for item in associations])
        ),
    }
    metrics[("scope", "")] = scope_metrics

    for label, column in (
        ("ambiguity_tcc_embedding", "tcc_temporal_ambiguity_seconds_mean"),
        ("ambiguity_explicit_feature", "explicit_temporal_ambiguity_seconds_mean"),
    ):
        values = np.asarray([row[column] for row in segment_rows], dtype=np.float64)
        entry = _stats(values, "temporal_ambiguity_seconds")
        entry |= _stats(
            np.asarray(
                [
                    row[
                        "tcc_ambiguity_fraction_of_scope_mean"
                        if label == "ambiguity_tcc_embedding"
                        else "explicit_ambiguity_fraction_of_scope_mean"
                    ]
                    for row in segment_rows
                ],
                dtype=np.float64,
            ),
            "ambiguity_fraction_of_scope",
        )
        if label == "ambiguity_tcc_embedding":
            entry["unsupported_reference_points"] = float(
                sum(int(row["unsupported_reference_points"]) for row in segment_rows)
            )
            entry |= _stats(
                np.asarray([row["tcc_effective_candidates_mean"] for row in segment_rows]),
                "effective_candidates",
            )
            entry |= _stats(
                np.asarray([row["tcc_match_entropy_nats_mean"] for row in segment_rows]),
                "match_entropy_nats",
            )
            entry |= _stats(
                np.asarray(
                    [row["tcc_normalized_match_entropy_mean"] for row in segment_rows]
                ),
                "normalized_match_entropy",
            )
            entry["edge_temporal_ambiguity_seconds_mean"] = _safe_mean(
                np.asarray(
                    [row["tcc_edge_temporal_ambiguity_seconds_mean"] for row in segment_rows],
                    dtype=np.float64,
                )
            )
            entry["interior_temporal_ambiguity_seconds_mean"] = _safe_mean(
                np.asarray(
                    [row["tcc_interior_temporal_ambiguity_seconds_mean"] for row in segment_rows],
                    dtype=np.float64,
                )
            )
            entry["duration_vs_ambiguity_rank_correlation"] = rank_correlation(
                [row["reference_duration_seconds"] for row in segment_rows],
                [row[column] for row in segment_rows],
            )
            entry["energy_vs_ambiguity_rank_correlation"] = rank_correlation(
                [row["local_motion_energy_median"] for row in segment_rows],
                [row[column] for row in segment_rows],
            )
        summary = aggregate_segment_metrics(
            [dict(row, _v=row[column]) for row in segment_rows], "_v"
        )
        entry["worst_segment_value"] = float(summary["worst"])
        entry["worst_segment_ordinal"] = float(summary["worst_segment_ordinal"])
        metrics[(label, "")] = entry

    cycle_values = np.asarray(
        [row["tcc_cycle_back_error_seconds_mean"] for row in segment_rows], dtype=np.float64
    )
    cycle_entry = _stats(cycle_values, "cycle_back_error_seconds")
    cycle_entry |= _stats(
        np.asarray([row["tcc_cycle_back_error_normalized_mean"] for row in segment_rows]),
        "cycle_back_error_normalized_position",
    )
    cycle_summary = aggregate_segment_metrics(
        [dict(row, _v=row["tcc_cycle_back_error_seconds_mean"]) for row in segment_rows], "_v"
    )
    cycle_entry["worst_segment_value"] = float(cycle_summary["worst"])
    cycle_entry["worst_segment_ordinal"] = float(cycle_summary["worst_segment_ordinal"])
    metrics[("tcc_cycle_back", "")] = cycle_entry

    return ConditionResult(
        stage=stage,
        direction_id=direction_id,
        condition_id=condition_id,
        scaffold_id=scaffold.scaffold_id,
        associations=associations,
        locals_by_method=final_locals,
        mapped_by_method=mapped_by_method,
        metrics=metrics,
        segment_rows=segment_rows,
        infeasible_scopes=infeasible,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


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


def _pilot_ordinals(
    segmentation: PublishedSegmentation,
    recording_id: str,
    condition_id: str,
    start: float,
    end: float,
) -> tuple[int, ...]:
    """Reference intervals selected by the frozen pilot rule."""

    intervals = segmentation.for_recording(recording_id, condition_id)
    chosen = tuple(
        item.ordinal for item in intervals if start <= item.midpoint_seconds <= end
    )
    if chosen:
        return chosen
    # A whole-sequence interval has its midpoint far outside a 30 s window; the
    # window still has to be evaluated under S0, so the covering interval is
    # used and this fallback is recorded rather than silently applied.
    return tuple(item.ordinal for item in intervals if item.overlaps(start, end))


def run_segmented_tcc_experiment(
    conditioning_report: Path,
    report_root: Path,
    *,
    segmentation_generation: Path | None = None,
    baseline_generation: Path | None = None,
    tcc_generation: Path | None = None,
    motion_features_generation: Path | None = None,
    checkpoint_root: Path = Path("outputs/tcc_checkpoints"),
    variant: str = SELECTED_VARIANT,
    require_clean_code: bool = True,
    conditions: Sequence[str] = CONDITIONS,
    log=None,
) -> tuple[Path, str]:
    """Run Experiment 7B end to end and publish one generation."""

    started = time.monotonic()
    started_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    report = Path(conditioning_report).resolve()
    project_root = next(
        ancestor.parent for ancestor in (report, *report.parents) if ancestor.name == "reports"
    )

    def note(message: str) -> None:
        if log is not None:
            log(message)

    producing_commit = "unverified"
    if require_clean_code:
        producing_commit = verify_reproducible_code_state(
            project_root, project_root / _SCOPE_RELATIVE
        )

    segmentation_root = Path(
        segmentation_generation
        or latest_generation(project_root / "reports/segmentation_comparison", "-segmentation-comparison")
    )
    baseline_root = Path(
        baseline_generation
        or latest_generation(project_root / "reports/alignment_baseline", "-alignment-baseline")
    )
    tcc_root = Path(
        tcc_generation
        or latest_generation(project_root / "reports/tcc_feasibility", "-tcc-feasibility")
    )
    features_root = Path(
        motion_features_generation
        or latest_generation(project_root / "reports/motion_features", "-motion-features")
    )

    note("verifying upstream generations")
    segmentation_published = read_generation(segmentation_root)
    baseline_published = read_generation(baseline_root)
    tcc_published = read_generation(tcc_root)
    features_published = read_generation(features_root)
    segmentation = read_published_segmentation(segmentation_published)

    authority = accept_conditioning_authority(report, project_root)
    sequences = sorted(
        (
            build_sequence_features(
                item.recording_id, item.table_path, variant=variant, hz=TCC_CONFIG.sample_hz
            )
            for item in authority.recordings
        ),
        key=lambda item: item.recording_id,
    )
    if len(sequences) != 2:
        raise ValueError("Experiment 7B studies exactly two complete recordings")
    primary, secondary = sequences

    note("verifying E7 checkpoint identity")
    identities = verify_tcc_checkpoint_identity(
        checkpoint_root, tcc_published, primary, secondary
    )

    energy_signals = read_experiment_two_signals(features_published)
    energy = {
        key: (value.source_frames, value.motion_energy) for key, value in energy_signals.items()
    }

    # One explicit distance matrix and one per seed, computed once in the
    # A -> B orientation and transposed for the reverse direction.
    explicit_distance, _counts = masked_distance_matrix(primary, secondary)
    _filled, explicit_penalty = fill_unsupported(explicit_distance)
    note("verifying the explicit-feature path against E7's published B2")
    baseline_identity = verify_explicit_baseline_identity(
        tcc_published, primary, secondary, explicit_distance
    )
    tcc_distance: dict[int, np.ndarray] = {}
    tcc_penalty: dict[int, float] = {}
    tcc_embeddings: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for identity in identities:
        left = embedded_sequence(primary, identity.embeddings[primary.recording_id])
        right = embedded_sequence(secondary, identity.embeddings[secondary.recording_id])
        distance, _ = masked_distance_matrix(left, right)
        tcc_distance[identity.seed] = distance
        _f, penalty = fill_unsupported(distance)
        tcc_penalty[identity.seed] = penalty
        tcc_embeddings[identity.seed] = (left.values, right.values)

    pilot_semantic = dict(segmentation_published.semantic.get("example_window", {}))
    pilot_start = float(pilot_semantic.get("start_seconds", 0.0))
    pilot_end = float(pilot_semantic.get("end_seconds", 30.0))
    pilot_recording = str(pilot_semantic.get("recording_id", primary.recording_id))
    if pilot_recording != primary.recording_id:
        raise ValueError(
            "the published E5B example window belongs to "
            f"{pilot_recording}, not the first recording in authority order"
        )

    scaffolds = {
        (primary.recording_id, secondary.recording_id): read_scaffold(
            baseline_published,
            reference_id=primary.recording_id,
            query_id=secondary.recording_id,
        ),
        (secondary.recording_id, primary.recording_id): read_scaffold(
            baseline_published,
            reference_id=secondary.recording_id,
            query_id=primary.recording_id,
        ),
    }

    results: list[ConditionResult] = []

    def evaluate(stage: str, forward: bool, condition_id: str, scaffold, ordinals):
        reference, query = (primary, secondary) if forward else (secondary, primary)
        if forward:
            distances = explicit_distance
            seeds = tcc_distance
            embeddings = tcc_embeddings
        else:
            distances = explicit_distance.T
            seeds = {seed: value.T for seed, value in tcc_distance.items()}
            embeddings = {
                seed: (value[1], value[0]) for seed, value in tcc_embeddings.items()
            }
        return _evaluate_condition(
            stage=stage,
            condition_id=condition_id,
            segmentation=segmentation,
            reference=reference,
            query=query,
            scaffold=scaffold,
            explicit_distance=distances,
            explicit_penalty=explicit_penalty,
            tcc_distance=seeds,
            tcc_penalty=tcc_penalty,
            tcc_embeddings=embeddings,
            energy=energy,
            reference_ordinals=ordinals,
        )

    # ---- Stage A: the 30 s pilot -----------------------------------------
    note(f"stage A: pilot {pilot_start:.6f}-{pilot_end:.6f} s of {pilot_recording}")
    for condition_id in conditions:
        ordinals = _pilot_ordinals(
            segmentation, primary.recording_id, condition_id, pilot_start, pilot_end
        )
        results.append(
            evaluate(
                PILOT_STAGE,
                True,
                condition_id,
                scaffolds[(primary.recording_id, secondary.recording_id)],
                ordinals,
            )
        )
        note(f"  pilot {condition_id}: {len(ordinals)} reference intervals")

    # ---- Stage A': scaffold sensitivity, pilot only ----------------------
    naive_scaffold = normalized_time_scaffold(primary, secondary)
    scaffold_results: list[ConditionResult] = []
    for condition_id in conditions:
        ordinals = _pilot_ordinals(
            segmentation, primary.recording_id, condition_id, pilot_start, pilot_end
        )
        scaffold_results.append(
            evaluate(PILOT_STAGE, True, condition_id, naive_scaffold, ordinals)
        )
    note("stage A': normalized-time scaffold sensitivity done")

    # ---- Stage B: the full sequences, both directions --------------------
    for condition_id in conditions:
        for forward in (True, False):
            reference = primary if forward else secondary
            query = secondary if forward else primary
            scaffold = scaffolds[(reference.recording_id, query.recording_id)]
            note(f"stage B: {condition_id} {reference.recording_id}->{query.recording_id}")
            results.append(evaluate(FULL_STAGE, forward, condition_id, scaffold, None))

    note("building tables")
    tables = _build_tables(
        results=results,
        scaffold_results=scaffold_results,
        primary=primary,
        secondary=secondary,
        identities=identities,
        segmentation=segmentation,
        pilot_window=(pilot_start, pilot_end),
        explicit_penalty=explicit_penalty,
        tcc_penalty=tcc_penalty,
        baseline_identity=baseline_identity,
    )
    note("rendering figures")
    figures = _render(results, scaffold_results, primary, secondary)

    semantic = build_semantic_skeleton()
    semantic |= {
        "configuration": {
            "ambiguity_temperature": AMBIGUITY_TEMPERATURE,
            "conditions": list(conditions),
            "condition_roles": dict(CONDITION_ROLES),
            "contrasts": [
                {"contrast_id": name, "condition_a": a, "condition_b": b, "question": q}
                for name, a, b, q in CONTRASTS
            ],
            "edge_seconds": EDGE_SECONDS,
            "explicit_unsupported_penalty": round(explicit_penalty, 9),
            "feature_version": FEATURE_VERSION,
            "grid_hz": TCC_CONFIG.sample_hz,
            "local_dtw_policy": LOCAL_DTW_POLICY,
            "method_ids": list(_EXPLICIT_METHODS + _TCC_METHODS),
            "method_version": _METHOD_VERSION,
            "parameters_frozen_before_outcome_inspection": True,
            "pilot_segment_rule": PILOT_SEGMENT_RULE,
            "pilot_window_seconds": [round(pilot_start, 6), round(pilot_end, 6)],
            "primary_seed_rule": PRIMARY_SEED_RULE,
            "representation_variant": variant,
            "retrained_encoder": False,
            "scaffold_method_id": SCAFFOLD_METHOD_ID,
            "schema_version": _SCHEMA_VERSION,
            "scope_margin_seconds": SCOPE_MARGIN_SECONDS,
            "seeds": list(TCC_SEEDS),
            "segmentation_policy_decision": dict(SEGMENTATION_POLICY_DECISION),
            "tcc_unsupported_penalty": {
                str(seed): round(value, 9) for seed, value in sorted(tcc_penalty.items())
            },
        },
        "input": {
            "conditioning_generation_token": authority.generation_token,
            "e2_motion_features_generation": features_published.run_id,
            "e2_motion_features_token": features_published.generation_token,
            "e5b_segmentation_generation": segmentation_published.run_id,
            "e5b_segmentation_token": segmentation_published.generation_token,
            "e6_scaffold_generation": baseline_published.run_id,
            "e6_scaffold_token": baseline_published.generation_token,
            "e7_tcc_generation": tcc_published.run_id,
            "e7_tcc_token": tcc_published.generation_token,
            "e7_explicit_baseline_identity": {
                "compared_points": int(baseline_identity["compared_points"]),
                "max_deviation_seconds": float(
                    f"{baseline_identity['max_deviation_seconds']:.12g}"
                ),
                "method_id": "B2_constrained_dtw",
                "note": (
                    "recomputed under E7's exact anchored and banded whole-sequence "
                    "policy; also serves as the S0-under-E7-policy integrity check"
                ),
            },
            "e7_checkpoint_identity": [
                {
                    "compared_points": item.compared_points,
                    "max_deviation_seconds": float(f"{item.max_deviation_seconds:.12g}"),
                    "relative_path": item.path.name,
                    "seed": item.seed,
                    "sha256": item.sha256,
                }
                for item in identities
            ],
            "recording_ids": [primary.recording_id, secondary.recording_id],
        },
        "producing_commit": producing_commit,
        "runtime_environment": _runtime_environment(),
        "summary": _summary(results, scaffold_results),
        "tables": {
            table.role: {
                "columns": list(table.columns),
                "filename": table.filename,
                "row_count": len(table.rows),
            }
            for table in tables
        },
    }

    run_id = (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + "-segmentation-conditioned-tcc"
    )
    return publish_generation(
        report_root=Path(report_root),
        run_id=run_id,
        title="Segmentation-Conditioned TCC Correspondence (Experiment 7B)",
        scope=(
            "segmentation-conditioned temporal correspondence between two accepted "
            "reference recordings, using Experiment 7's frozen TCC encoder and "
            "Experiment 5B's published intervals; the only variable is the temporal "
            "search scope. No retraining, no scoring, no quality assessment, and no "
            "semantic correspondence claim."
        ),
        semantic=semantic,
        tables=tables,
        figures=figures,
        started_utc=started_utc,
        runtime_duration_seconds=time.monotonic() - started,
    )


def _summary(
    results: Sequence[ConditionResult], scaffold_results: Sequence[ConditionResult]
) -> dict[str, object]:
    out: dict[str, object] = {}
    for result in results:
        key = f"{result.stage}|{result.direction_id}|{result.condition_id}"
        entry: dict[str, object] = {}
        for (method_id, seed), metrics in sorted(result.metrics.items()):
            label = method_id if not seed else f"{method_id}@seed{seed}"
            entry[label] = {
                name: (round(value, 6) if np.isfinite(value) else None)
                for name, value in sorted(metrics.items())
            }
        out[key] = entry
    out["scaffold_sensitivity_pilot"] = {
        result.condition_id: {
            name: (round(value, 6) if np.isfinite(value) else None)
            for name, value in sorted(result.metrics[("ambiguity_tcc_embedding", "")].items())
        }
        for result in scaffold_results
    }
    return out


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _number(value: float) -> str:
    return f"{value:.9f}" if np.isfinite(value) else ""


def _build_tables(
    *,
    results: Sequence[ConditionResult],
    scaffold_results: Sequence[ConditionResult],
    primary: SequenceFeatures,
    secondary: SequenceFeatures,
    identities,
    segmentation: PublishedSegmentation,
    pilot_window: tuple[float, float],
    explicit_penalty: float,
    tcc_penalty: Mapping[int, float],
    baseline_identity: Mapping[str, float],
) -> tuple[TableSpec, ...]:
    by_key = {(item.stage, item.direction_id, item.condition_id): item for item in results}
    forward = f"{primary.recording_id}->{secondary.recording_id}"
    reverse = f"{secondary.recording_id}->{primary.recording_id}"

    # ---- round trip and seed sensitivity, computed from stitched maps ----
    round_trip: dict[tuple[str, str, str, str], dict[str, float]] = {}
    seed_rows: list[tuple[object, ...]] = []
    seed_summary: dict[tuple[str, str, str, str], float] = {}
    for (stage, direction, condition), result in by_key.items():
        if direction != forward:
            continue
        mirror = by_key.get((stage, reverse, condition))
        for (method_id, seed), (reference_seconds, mapped) in result.mapped_by_method.items():
            if method_id == "scope":
                continue
            if mirror is None:
                continue
            back = mirror.mapped_by_method.get((method_id, seed))
            if back is None:
                continue
            round_trip[(stage, direction, condition, f"{method_id}|{seed}")] = round_trip_error(
                reference_seconds, mapped, back[0], back[1]
            )
        for method_id in _TCC_METHODS:
            series = {
                seed: result.mapped_by_method[(method_id, seed)][1]
                for (name, seed) in result.mapped_by_method
                if name == method_id
            }
            seeds = sorted(series)
            differences: list[float] = []
            for index, first in enumerate(seeds):
                for second in seeds[index + 1 :]:
                    delta = np.abs(series[first] - series[second])
                    finite = delta[np.isfinite(delta)]
                    if finite.size == 0:
                        continue
                    differences.append(float(finite.mean()))
                    seed_rows.append(
                        (
                            stage,
                            direction,
                            condition,
                            method_id,
                            first,
                            second,
                            _number(float(finite.mean())),
                            _number(float(np.median(finite))),
                            _number(float(finite.max())),
                        )
                    )
            if differences:
                seed_summary[(stage, direction, condition, method_id)] = float(
                    np.mean(differences)
                )

    # ---- condition summary ----------------------------------------------
    condition_rows: list[tuple[object, ...]] = []
    for (stage, direction, condition), result in sorted(by_key.items()):
        for (method_id, seed), metrics in sorted(result.metrics.items()):
            for name, value in sorted(metrics.items()):
                condition_rows.append(
                    (stage, direction, condition, method_id, seed, name, _number(value))
                )
        # Seed-mean rows for the TCC family, per the declared primary rule.
        for method_id in _TCC_METHODS:
            per_seed = [
                metrics
                for (name, seed), metrics in result.metrics.items()
                if name == method_id and seed
            ]
            if not per_seed:
                continue
            names = sorted(set().union(*(set(item) for item in per_seed)))
            for name in names:
                values = np.asarray(
                    [item.get(name, np.nan) for item in per_seed], dtype=np.float64
                )
                condition_rows.append(
                    (
                        stage,
                        direction,
                        condition,
                        method_id,
                        "mean",
                        name,
                        _number(_safe_mean(values)),
                    )
                )
            key = (stage, direction, condition, method_id)
            if key in seed_summary:
                condition_rows.append(
                    (
                        stage,
                        direction,
                        condition,
                        method_id,
                        "mean",
                        "seed_mean_absolute_difference_seconds",
                        _number(seed_summary[key]),
                    )
                )
        for (s, d, c, label), stats in round_trip.items():
            if (s, d, c) != (stage, direction, condition):
                continue
            method_id, seed = label.split("|", 1)
            for name, value in sorted(stats.items()):
                condition_rows.append(
                    (
                        stage,
                        direction,
                        condition,
                        method_id,
                        seed,
                        f"round_trip_{name}",
                        _number(value),
                    )
                )
        for method_id in _TCC_METHODS:
            values = [
                stats["mean_seconds"]
                for (s, d, c, label), stats in round_trip.items()
                if (s, d, c) == (stage, direction, condition)
                and label.split("|", 1)[0] == method_id
            ]
            if values:
                condition_rows.append(
                    (
                        stage,
                        direction,
                        condition,
                        method_id,
                        "mean",
                        "round_trip_mean_seconds",
                        _number(_safe_mean(np.asarray(values, dtype=np.float64))),
                    )
                )

    # ---- per-segment metrics --------------------------------------------
    segment_columns = (
        "stage",
        "direction_id",
        "condition_id",
        "segment_ordinal",
        "reference_start_seconds",
        "reference_end_seconds",
        "reference_duration_seconds",
        "query_scope_duration_seconds",
        "reference_points",
        "query_candidate_points",
        "associated_query_segments",
        "cardinality",
        "feasible",
        "local_motion_energy_median",
        "tcc_temporal_ambiguity_seconds_mean",
        "tcc_ambiguity_fraction_of_scope_mean",
        "tcc_effective_candidates_mean",
        "tcc_match_entropy_nats_mean",
        "tcc_normalized_match_entropy_mean",
        "tcc_cycle_back_error_seconds_mean",
        "tcc_cycle_back_error_normalized_mean",
        "tcc_edge_temporal_ambiguity_seconds_mean",
        "tcc_interior_temporal_ambiguity_seconds_mean",
        "explicit_temporal_ambiguity_seconds_mean",
        "explicit_ambiguity_fraction_of_scope_mean",
        "unsupported_reference_points",
        "t1_local_slope",
        "t1_non_monotonic_step_fraction",
    )
    segment_rows: list[tuple[object, ...]] = []
    for result in results:
        for row in result.segment_rows:
            segment_rows.append(
                tuple(
                    row[name]
                    if isinstance(row[name], (str, int))
                    else _number(float(row[name]))
                    for name in segment_columns
                )
            )

    # ---- scope associations ---------------------------------------------
    association_rows: list[tuple[object, ...]] = []
    for result in results:
        for item in result.associations:
            association_rows.append(
                (
                    result.stage,
                    result.direction_id,
                    result.condition_id,
                    result.scaffold_id,
                    item.reference_ordinal,
                    _number(item.reference_start_seconds),
                    _number(item.reference_end_seconds),
                    _number(item.mapped_low_seconds),
                    _number(item.mapped_high_seconds),
                    "|".join(str(value) for value in item.query_ordinals),
                    len(item.query_ordinals),
                    item.cardinality,
                    _number(item.query_start_seconds),
                    _number(item.query_end_seconds),
                    int(item.reference_indices.size),
                    int(item.query_indices.size),
                    int(item.feasible),
                    "no_correspondence_claim",
                )
            )

    # ---- stitched mappings ----------------------------------------------
    mapping_rows: list[tuple[object, ...]] = []
    for result in results:
        reference = primary if result.direction_id == forward else secondary
        for (method_id, seed), (times, mapped) in sorted(result.mapped_by_method.items()):
            if method_id == "scope":
                continue
            if result.stage == FULL_STAGE and seed not in ("", str(TCC_SEEDS[0])):
                continue  # keep the published table to a reviewable size
            for index in range(times.size):
                if not np.isfinite(mapped[index]) and result.stage == FULL_STAGE:
                    continue
                mapping_rows.append(
                    (
                        result.stage,
                        result.direction_id,
                        result.condition_id,
                        method_id,
                        seed,
                        int(reference.source_frames[index]),
                        int(reference.timestamps_ns[index]),
                        f"{times[index]:.6f}",
                        f"{mapped[index]:.6f}" if np.isfinite(mapped[index]) else "",
                    )
                )

    # ---- contrasts -------------------------------------------------------
    lookup: dict[tuple[str, str, str, str, str, str], float] = {}
    for stage, direction, condition, method_id, seed, name, value in condition_rows:
        if value:
            lookup[(stage, direction, condition, method_id, seed, name)] = float(value)

    contrast_rows: list[tuple[object, ...]] = []
    for stage in (PILOT_STAGE, FULL_STAGE):
        directions = [forward] if stage == PILOT_STAGE else [forward, reverse]
        for direction in directions:
            for contrast_id, condition_a, condition_b, question in CONTRASTS:
                for method_id, metric, orientation in _CONTRAST_METRICS:
                    seed = "mean" if method_id in _TCC_METHODS else ""
                    a = lookup.get((stage, direction, condition_a, method_id, seed, metric))
                    b = lookup.get((stage, direction, condition_b, method_id, seed, metric))
                    if a is None or b is None:
                        continue
                    difference = b - a
                    relative = difference / a if a != 0 else float("nan")
                    contrast_rows.append(
                        (
                            stage,
                            direction,
                            contrast_id,
                            question,
                            method_id,
                            metric,
                            orientation,
                            condition_a,
                            _number(a),
                            condition_b,
                            _number(b),
                            _number(difference),
                            _number(relative),
                        )
                    )

    # ---- boundary effects ------------------------------------------------
    boundary_rows: list[tuple[object, ...]] = []
    for result in results:
        entry = result.metrics[("ambiguity_tcc_embedding", "")]
        for region, name in (
            ("edge", "edge_temporal_ambiguity_seconds_mean"),
            ("interior", "interior_temporal_ambiguity_seconds_mean"),
        ):
            boundary_rows.append(
                (
                    result.stage,
                    result.direction_id,
                    result.condition_id,
                    "ambiguity_tcc_embedding",
                    region,
                    "temporal_ambiguity_seconds_mean",
                    _number(entry.get(name, float("nan"))),
                )
            )
        # T1 against local B2: learned-versus-explicit disagreement by region.
        t1 = result.mapped_by_method.get(("T1_local_tcc_dtw", str(TCC_SEEDS[0])))
        b2 = result.mapped_by_method.get(("B2_local_feature_dtw", ""))
        if t1 is None or b2 is None:
            continue
        times = t1[0]
        delta = np.abs(t1[1] - b2[1])
        edge_mask = np.zeros(times.size, dtype=bool)
        for item in result.associations:
            local_edge, _interior = edge_interior_split(
                times, item.reference_start_seconds, item.reference_end_seconds
            )
            inside = (times >= item.reference_start_seconds - 1e-9) & (
                times <= item.reference_end_seconds + 1e-9
            )
            edge_mask |= local_edge & inside
        for region, mask in (("edge", edge_mask), ("interior", ~edge_mask)):
            values = delta[mask & np.isfinite(delta)]
            boundary_rows.append(
                (
                    result.stage,
                    result.direction_id,
                    result.condition_id,
                    "T1_vs_local_B2_disagreement",
                    region,
                    "mean_absolute_difference_seconds",
                    _number(float(values.mean()) if values.size else float("nan")),
                )
            )

    # ---- scaffold sensitivity -------------------------------------------
    scaffold_rows: list[tuple[object, ...]] = []
    published_pilot = {
        item.condition_id: item for item in results if item.stage == PILOT_STAGE
    }
    for alternative in scaffold_results:
        baseline = published_pilot.get(alternative.condition_id)
        if baseline is None:
            continue
        for label in ("ambiguity_tcc_embedding", "tcc_cycle_back"):
            for name in sorted(alternative.metrics[(label, "")]):
                a = baseline.metrics[(label, "")].get(name, float("nan"))
                b = alternative.metrics[(label, "")].get(name, float("nan"))
                scaffold_rows.append(
                    (
                        alternative.condition_id,
                        label,
                        name,
                        _number(a),
                        _number(b),
                        _number(b - a),
                    )
                )
        counts_a = association_cardinalities(baseline.associations)
        counts_b = association_cardinalities(alternative.associations)
        for name in sorted(counts_a):
            scaffold_rows.append(
                (
                    alternative.condition_id,
                    "association",
                    name,
                    str(counts_a[name]),
                    str(counts_b[name]),
                    str(counts_b[name] - counts_a[name]),
                )
            )

    # ---- correspondence change against the whole-sequence control -------
    # The single most direct reading of "did segmentation do anything":
    # how many reference points actually got a different answer, and by how
    # much.  A policy can cut every ambiguity statistic and still leave the
    # correspondence untouched, and only this table shows that.
    change_rows: list[tuple[object, ...]] = []
    for stage in (PILOT_STAGE, FULL_STAGE):
        directions = [forward] if stage == PILOT_STAGE else [forward, reverse]
        for direction in directions:
            control = by_key.get((stage, direction, "S0_whole_sequence"))
            if control is None:
                continue
            for condition in sorted({item.condition_id for item in results}):
                if condition == "S0_whole_sequence":
                    continue
                result = by_key.get((stage, direction, condition))
                if result is None:
                    continue
                for key, (_times, mapped) in sorted(result.mapped_by_method.items()):
                    if key[0] == "scope" or key not in control.mapped_by_method:
                        continue
                    base = control.mapped_by_method[key][1]
                    both = np.isfinite(base) & np.isfinite(mapped)
                    if not both.any():
                        continue
                    delta = np.abs(base[both] - mapped[both])
                    moved = delta > 1e-9
                    for metric, value in (
                        ("compared_points", float(int(both.sum()))),
                        ("changed_points", float(int(moved.sum()))),
                        ("changed_fraction", float(moved.mean())),
                        ("mean_absolute_change_seconds", float(delta.mean())),
                        ("max_absolute_change_seconds", float(delta.max())),
                    ):
                        change_rows.append(
                            (stage, direction, condition, key[0], key[1], metric, _number(value))
                        )

    # ---- pilot versus full ----------------------------------------------
    pilot_vs_full_rows: list[tuple[object, ...]] = []
    for condition in sorted({item.condition_id for item in results}):
        for method_id, metric, _orientation in _CONTRAST_METRICS:
            seed = "mean" if method_id in _TCC_METHODS else ""
            a = lookup.get((PILOT_STAGE, forward, condition, method_id, seed, metric))
            b = lookup.get((FULL_STAGE, forward, condition, method_id, seed, metric))
            if a is None or b is None:
                continue
            pilot_vs_full_rows.append(
                (condition, method_id, metric, _number(a), _number(b), _number(b - a))
            )

    # ---- review packet ---------------------------------------------------
    review_rows = _review_packet(results, primary, secondary, pilot_window)

    # ---- checkpoint identity and collapse diagnostics -------------------
    identity_rows: list[tuple[object, ...]] = [
        (
            item.seed,
            item.path.name,
            item.sha256,
            _number(item.max_deviation_seconds),
            item.compared_points,
            "reproduces_published_e7_t0_and_t1_mapping",
        )
        for item in identities
    ]
    # The whole-sequence explicit path under E7's exact anchored, banded policy.
    # This is also the S0-under-E7-policy technical-integrity check.
    identity_rows.append(
        (
            "",
            "recomputed_explicit_feature_whole_sequence_b2",
            "",
            _number(float(baseline_identity["max_deviation_seconds"])),
            int(baseline_identity["compared_points"]),
            "reproduces_published_e7_b2_mapping_under_e7_anchored_banded_policy",
        )
    )
    collapse_rows: list[tuple[object, ...]] = []
    for item in identities:
        for recording_id, embeddings in sorted(item.embeddings.items()):
            for name, value in sorted(collapse_diagnostics(embeddings).items()):
                collapse_rows.append((item.seed, recording_id, name, _number(value)))

    configuration_rows = [
        ("ambiguity_temperature", str(AMBIGUITY_TEMPERATURE)),
        ("conditions", "|".join(CONDITIONS)),
        ("edge_seconds", str(EDGE_SECONDS)),
        ("explicit_unsupported_penalty", _number(explicit_penalty)),
        ("feature_version", FEATURE_VERSION),
        ("grid_hz", str(TCC_CONFIG.sample_hz)),
        ("local_dtw_policy", LOCAL_DTW_POLICY),
        ("method_version", _METHOD_VERSION),
        ("pilot_segment_rule", PILOT_SEGMENT_RULE),
        ("pilot_window_seconds", f"{pilot_window[0]:.6f}|{pilot_window[1]:.6f}"),
        ("primary_seed_rule", PRIMARY_SEED_RULE),
        ("retrained_encoder", "false"),
        ("scaffold_method_id", SCAFFOLD_METHOD_ID),
        ("schema_version", _SCHEMA_VERSION),
        ("scope_margin_seconds", str(SCOPE_MARGIN_SECONDS)),
        ("seeds", "|".join(str(seed) for seed in TCC_SEEDS)),
        ("segmentation_primary_policy", SEGMENTATION_POLICY_DECISION["primary"]),
        ("segmentation_supporting_policy", SEGMENTATION_POLICY_DECISION["supporting"]),
        ("segmentation_diagnostic_policy", SEGMENTATION_POLICY_DECISION["diagnostic"]),
        ("segmentation_not_primary_policy", SEGMENTATION_POLICY_DECISION["not_primary"]),
        ("tcc_unsupported_penalty", "|".join(
            f"{seed}:{value:.9f}" for seed, value in sorted(tcc_penalty.items())
        )),
        ("quality_score_computed", "false"),
        ("semantic_correspondence_validation", "pending_human_anchor_review"),
    ]
    for name, role in CONDITION_ROLES.items():
        configuration_rows.append((f"condition_role:{name}", role))
    for contrast_id, condition_a, condition_b, question in CONTRASTS:
        configuration_rows.append((f"contrast:{contrast_id}", f"{condition_a}|{condition_b}|{question}"))
    for recording_id, method_id in sorted(segmentation.intervals):
        configuration_rows.append(
            (
                f"published_segment_count:{recording_id}:{method_id}",
                str(len(segmentation.intervals[(recording_id, method_id)])),
            )
        )

    return (
        TableSpec("configuration", "configuration.csv", ("setting_id", "value"), configuration_rows),
        TableSpec(
            "condition_summary",
            "condition_summary.csv",
            ("stage", "direction_id", "condition_id", "method_id", "seed", "metric_id", "value"),
            condition_rows,
        ),
        TableSpec("segment_metrics", "segment_metrics.csv", segment_columns, segment_rows),
        TableSpec(
            "scope_associations",
            "scope_associations.csv",
            (
                "stage",
                "direction_id",
                "condition_id",
                "scaffold_id",
                "reference_ordinal",
                "reference_start_seconds",
                "reference_end_seconds",
                "scaffold_mapped_low_seconds",
                "scaffold_mapped_high_seconds",
                "associated_query_ordinals",
                "associated_query_segment_count",
                "cardinality",
                "query_scope_start_seconds",
                "query_scope_end_seconds",
                "reference_grid_points",
                "query_candidate_points",
                "step_pattern_feasible",
                "claim",
            ),
            association_rows,
        ),
        TableSpec(
            "stitched_mappings",
            "stitched_mappings.csv",
            (
                "stage",
                "direction_id",
                "condition_id",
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
            "contrast_summary",
            "contrast_summary.csv",
            (
                "stage",
                "direction_id",
                "contrast_id",
                "question",
                "method_id",
                "metric_id",
                "orientation",
                "condition_a",
                "value_a",
                "condition_b",
                "value_b",
                "difference_b_minus_a",
                "relative_change",
            ),
            contrast_rows,
        ),
        TableSpec(
            "boundary_effects",
            "boundary_effects.csv",
            ("stage", "direction_id", "condition_id", "measure_id", "region", "metric_id", "value"),
            boundary_rows,
        ),
        TableSpec(
            "seed_sensitivity",
            "seed_sensitivity.csv",
            (
                "stage",
                "direction_id",
                "condition_id",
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
            "scaffold_sensitivity",
            "scaffold_sensitivity.csv",
            (
                "condition_id",
                "measure_id",
                "metric_id",
                "published_b2_scaffold",
                "normalized_time_scaffold",
                "difference",
            ),
            scaffold_rows,
        ),
        TableSpec(
            "correspondence_change_vs_control",
            "correspondence_change_vs_control.csv",
            ("stage", "direction_id", "condition_id", "method_id", "seed", "metric_id", "value"),
            change_rows,
        ),
        TableSpec(
            "pilot_versus_full",
            "pilot_versus_full.csv",
            ("condition_id", "method_id", "metric_id", "pilot_value", "full_value", "difference"),
            pilot_vs_full_rows,
        ),
        TableSpec(
            "review_packet",
            "review_packet.csv",
            (
                "example_id",
                "selection_rule",
                "reference_elapsed_seconds",
                "reference_source_frame",
                "condition_id",
                "method_id",
                "mapped_query_elapsed_seconds",
                "mapped_query_source_frame",
                "status",
            ),
            review_rows,
        ),
        TableSpec(
            "checkpoint_identity",
            "checkpoint_identity.csv",
            ("seed", "checkpoint", "sha256", "max_deviation_seconds", "compared_points", "verdict"),
            identity_rows,
        ),
        TableSpec(
            "collapse_diagnostics",
            "collapse_diagnostics.csv",
            ("seed", "recording_id", "metric_id", "value"),
            collapse_rows,
        ),
    )


def _review_packet(
    results: Sequence[ConditionResult],
    primary: SequenceFeatures,
    secondary: SequenceFeatures,
    pilot_window: tuple[float, float],
) -> list[tuple[object, ...]]:
    """Fixed source times for later human inspection, method-independent.

    The times are the published S3 boundaries inside the pilot window plus a
    fixed 5 s lattice.  Neither depends on which condition or method produced a
    nicer-looking result, which is the only way the packet can later function as
    evidence rather than as illustration.
    """

    forward = f"{primary.recording_id}->{secondary.recording_id}"
    pilot = {
        item.condition_id: item
        for item in results
        if item.stage == PILOT_STAGE and item.direction_id == forward
    }
    start, end = pilot_window
    times: list[tuple[str, float, str]] = []
    s3 = pilot.get("S3_energy_change")
    if s3 is not None:
        for item in s3.associations:
            if start <= item.reference_start_seconds <= end:
                times.append(
                    (f"s3_boundary_{item.reference_ordinal}", item.reference_start_seconds,
                     "published S3 interval start inside the pilot window")
                )
    lattice = np.arange(start, end + 1e-9, 5.0)
    for index, value in enumerate(lattice):
        times.append((f"lattice_{index}", float(value), "fixed 5 s lattice from the window start"))

    reference_seconds = primary.seconds
    query_seconds = secondary.seconds
    rows: list[tuple[object, ...]] = []
    wanted = (
        ("S0_whole_sequence", "T1_local_tcc_dtw"),
        ("S3_energy_change", "T1_local_tcc_dtw"),
        ("S5_kernel_angles", "T1_local_tcc_dtw"),
        ("S3_energy_change", "B2_local_feature_dtw"),
    )
    for example_id, time_value, rule in sorted(times, key=lambda item: item[1]):
        index = int(np.argmin(np.abs(reference_seconds - time_value)))
        for condition_id, method_id in wanted:
            result = pilot.get(condition_id)
            if result is None:
                continue
            seed = str(TCC_SEEDS[0]) if method_id in _TCC_METHODS else ""
            series = result.mapped_by_method.get((method_id, seed))
            if series is None:
                continue
            mapped = series[1][index]
            if not np.isfinite(mapped):
                rows.append(
                    (
                        example_id,
                        rule,
                        f"{reference_seconds[index]:.6f}",
                        int(primary.source_frames[index]),
                        condition_id,
                        method_id,
                        "",
                        "",
                        "for_later_visual_review",
                    )
                )
                continue
            query_index = int(np.argmin(np.abs(query_seconds - mapped)))
            rows.append(
                (
                    example_id,
                    rule,
                    f"{reference_seconds[index]:.6f}",
                    int(primary.source_frames[index]),
                    condition_id,
                    method_id,
                    f"{mapped:.6f}",
                    int(secondary.source_frames[query_index]),
                    "for_later_visual_review",
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_CONDITION_COLOURS = {
    "S0_whole_sequence": "#7f7f7f",
    "S1_fixed_duration": "#ff7f0e",
    "S2_energy_minima": "#2ca02c",
    "S3_energy_change": "#d62728",
    "S4_pelt_angles": "#1f77b4",
    "S5_kernel_angles": "#9467bd",
}


def _render(
    results: Sequence[ConditionResult],
    scaffold_results: Sequence[ConditionResult],
    primary: SequenceFeatures,
    secondary: SequenceFeatures,
) -> dict[str, bytes]:
    forward = f"{primary.recording_id}->{secondary.recording_id}"
    pilot = {
        item.condition_id: item
        for item in results
        if item.stage == PILOT_STAGE and item.direction_id == forward
    }
    full = {
        item.condition_id: item
        for item in results
        if item.stage == FULL_STAGE and item.direction_id == forward
    }
    seed = str(TCC_SEEDS[0])

    def pilot_correspondence(plt):
        figure, axes = plt.subplots(2, 1, figsize=(13, 8.5), squeeze=False)
        for condition_id in ("S0_whole_sequence", "S3_energy_change", "S5_kernel_angles"):
            result = pilot.get(condition_id)
            if result is None:
                continue
            times, mapped = result.mapped_by_method[("T1_local_tcc_dtw", seed)]
            keep = np.isfinite(mapped)
            axes[0][0].plot(
                times[keep], mapped[keep], linewidth=1.3,
                color=_CONDITION_COLOURS[condition_id], label=f"{condition_id} T1",
            )
        b2 = pilot.get("S3_energy_change")
        if b2 is not None:
            times, mapped = b2.mapped_by_method[("B2_local_feature_dtw", "")]
            keep = np.isfinite(mapped)
            axes[0][0].plot(
                times[keep], mapped[keep], linewidth=1.1, linestyle="--", color="#000000",
                label="S3 local B2 (explicit features)",
            )
        for item in pilot.get("S3_energy_change", pilot["S0_whole_sequence"]).associations:
            axes[0][0].axvline(
                item.reference_start_seconds, color="#d62728", linewidth=0.5, alpha=0.35
            )
        axes[0][0].set_title(
            "30 s pilot — mapped query time under three segmentation scopes "
            "(same frozen TCC encoder)"
        )
        axes[0][0].set_ylabel("mapped query elapsed seconds")

        for condition_id in ("S0_whole_sequence", "S3_energy_change", "S5_kernel_angles"):
            result = pilot.get(condition_id)
            if result is None:
                continue
            rows = result.segment_rows
            centres = [
                0.5 * (row["reference_start_seconds"] + row["reference_end_seconds"])
                for row in rows
            ]
            values = [row["tcc_temporal_ambiguity_seconds_mean"] for row in rows]
            axes[1][0].step(
                centres, values, where="mid", linewidth=1.3,
                color=_CONDITION_COLOURS[condition_id], label=condition_id, marker="o",
                markersize=3,
            )
        axes[1][0].set_title("30 s pilot — TCC local match ambiguity per interval")
        axes[1][0].set_ylabel("temporal ambiguity (s)")
        for axis in (axes[0][0], axes[1][0]):
            axis.set_xlabel("reference elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def ambiguity_by_policy(plt):
        figure, axes = plt.subplots(2, 2, figsize=(13, 8.6), squeeze=False)
        order = [name for name in CONDITIONS if name in full]
        for axis, column, title, ylabel in (
            (
                axes[0][0],
                "tcc_temporal_ambiguity_seconds_mean",
                "Temporal ambiguity — absolute (headline)",
                "seconds",
            ),
            (
                axes[0][1],
                "tcc_ambiguity_fraction_of_scope_mean",
                "Ambiguity / scope duration — the control for window size",
                "fraction of scope",
            ),
            (
                axes[1][0],
                "tcc_effective_candidates_mean",
                "Effective candidate count",
                "exp(entropy)",
            ),
            (
                axes[1][1],
                "tcc_match_entropy_nats_mean",
                "Raw match entropy — falls mechanically with scope size",
                "nats",
            ),
        ):
            data = [
                [row[column] for row in full[name].segment_rows if np.isfinite(row[column])]
                for name in order
            ]
            parts = axis.boxplot(data, tick_labels=[name[:2] for name in order], widths=0.6)
            for patch, name in zip(parts["medians"], order, strict=False):
                patch.set_color(_CONDITION_COLOURS[name])
                patch.set_linewidth(2.0)
            axis.set_title(title, fontsize=10)
            axis.set_ylabel(ylabel)
            axis.grid(True, axis="y", linewidth=0.35, alpha=0.35)
        figure.suptitle(
            "Full sequence — local match ambiguity by segmentation policy "
            "(frozen E7 encoder, mean over seeds 0-2)",
            fontsize=11,
        )
        figure.tight_layout()
        return figure

    def per_segment_cycle(plt):
        figure, axes = plt.subplots(1, 2, figsize=(15, 4.8), squeeze=False)
        order = [name for name in CONDITIONS if name in full]
        for axis, column, title, ylabel in (
            (
                axes[0][0],
                "tcc_cycle_back_error_seconds_mean",
                "Per-interval cycle-back temporal error",
                "seconds",
            ),
            (
                axes[0][1],
                "tcc_normalized_match_entropy_mean",
                "Normalised match entropy",
                "entropy / log(candidates)",
            ),
        ):
            for name in order:
                rows = full[name].segment_rows
                centres = [
                    0.5 * (row["reference_start_seconds"] + row["reference_end_seconds"])
                    for row in rows
                ]
                axis.plot(
                    centres,
                    [row[column] for row in rows],
                    linewidth=1.0,
                    marker="o",
                    markersize=2.5,
                    color=_CONDITION_COLOURS[name],
                    label=name,
                )
            axis.set_title(title, fontsize=10)
            axis.set_ylabel(ylabel)
            axis.set_xlabel("reference elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7)
        figure.tight_layout()
        return figure

    def stitched_mapping(plt):
        figure, axes = plt.subplots(2, 1, figsize=(14, 9.0), squeeze=False)
        uniform = None
        for name in CONDITIONS:
            result = full.get(name)
            if result is None:
                continue
            times, mapped = result.mapped_by_method[("T1_local_tcc_dtw", seed)]
            keep = np.isfinite(mapped)
            if uniform is None:
                uniform = times / times[-1] * secondary.seconds[-1]
            axes[0][0].plot(
                times[keep], mapped[keep], linewidth=1.0,
                color=_CONDITION_COLOURS[name], label=name,
            )
            axes[1][0].plot(
                times[keep], (mapped - uniform)[keep], linewidth=1.0,
                color=_CONDITION_COLOURS[name], label=name,
            )
        axes[0][0].set_title("Full sequence — stitched T1 correspondence by segmentation policy")
        axes[0][0].set_ylabel("mapped query elapsed seconds")
        axes[1][0].axhline(0.0, color="#333333", linewidth=0.8)
        axes[1][0].set_title("Departure from equal-percentage time")
        axes[1][0].set_ylabel("seconds")
        for axis in (axes[0][0], axes[1][0]):
            axis.set_xlabel("reference elapsed seconds")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=7, ncol=3)
        figure.tight_layout()
        return figure

    def joins(plt):
        figure, axes = plt.subplots(1, 2, figsize=(14, 4.6), squeeze=False)
        order = [name for name in CONDITIONS if name in full and name != "S0_whole_sequence"]
        for axis, key, title in (
            (axes[0][0], "join_excess_seconds", "Join discontinuity in excess of the reference gap"),
            (axes[0][1], "join_slope_change", "Local slope change across joins"),
        ):
            data = []
            for name in order:
                items = full[name].locals_by_method[("T1_local_tcc_dtw", seed)]
                diagnostics = join_diagnostics(items, primary, secondary)
                values = getattr(diagnostics, key)
                data.append(values[np.isfinite(values)])
            axis.boxplot(data, tick_labels=[name[:2] for name in order], widths=0.6)
            axis.axhline(0.0, color="#d62728", linewidth=0.8, linestyle="--")
            axis.set_title(title, fontsize=10)
            axis.set_ylabel("seconds" if "seconds" in key else "slope difference")
            axis.grid(True, axis="y", linewidth=0.35, alpha=0.35)
        figure.tight_layout()
        return figure

    def policy_table(plt):
        order = [name for name in CONDITIONS if name in full]
        rows = (
            ("ambiguity_tcc_embedding", "temporal_ambiguity_seconds_mean", "ambiguity (s)"),
            ("ambiguity_tcc_embedding", "effective_candidates_mean", "effective candidates"),
            ("tcc_cycle_back", "cycle_back_error_seconds_mean", "cycle-back error (s)"),
            ("T1_local_tcc_dtw", "local_slope_iqr", "T1 slope IQR"),
            ("T1_local_tcc_dtw", "query_coverage_fraction", "T1 query coverage"),
            ("T1_local_tcc_dtw", "join_excess_seconds_mean_abs", "T1 join excess (s)"),
            ("T0_local_tcc_nn", "non_monotonic_step_fraction", "T0 non-monotonic"),
        )
        matrix = np.full((len(rows), len(order)), np.nan)
        for column, name in enumerate(order):
            metrics = full[name].metrics
            for index, (method_id, metric, _label) in enumerate(rows):
                if method_id in _TCC_METHODS:
                    values = [
                        value.get(metric, np.nan)
                        for (m, s), value in metrics.items()
                        if m == method_id and s
                    ]
                    matrix[index, column] = (
                        _safe_mean(np.asarray(values, dtype=np.float64)) if values else np.nan
                    )
                else:
                    matrix[index, column] = metrics.get((method_id, ""), {}).get(metric, np.nan)

        figure, axis = plt.subplots(figsize=(9.5, 4.6))
        with np.errstate(invalid="ignore"):
            scaled = (matrix - np.nanmin(matrix, axis=1, keepdims=True)) / np.maximum(
                np.nanmax(matrix, axis=1, keepdims=True) - np.nanmin(matrix, axis=1, keepdims=True),
                1e-12,
            )
        axis.imshow(scaled, cmap="RdYlGn_r", aspect="auto", vmin=0.0, vmax=1.0)
        axis.set_xticks(range(len(order)), [name[:2] for name in order])
        axis.set_yticks(range(len(rows)), [label for _m, _k, label in rows], fontsize=9)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                if np.isfinite(value):
                    axis.text(
                        j, i, f"{value:.3g}", ha="center", va="center", fontsize=8,
                    )
        axis.set_title(
            "Full sequence — policy comparison (row-normalised shading; green = row minimum)",
            fontsize=10,
        )
        figure.tight_layout()
        return figure

    def s3_versus_s5(plt):
        figure, axes = plt.subplots(1, 2, figsize=(14, 4.6), squeeze=False)
        for axis, column, title in (
            (axes[0][0], "tcc_temporal_ambiguity_seconds_mean", "Temporal ambiguity per interval"),
            (axes[0][1], "tcc_cycle_back_error_seconds_mean", "Cycle-back error per interval"),
        ):
            for name in ("S3_energy_change", "S5_kernel_angles"):
                result = full.get(name)
                if result is None:
                    continue
                values = [row[column] for row in result.segment_rows]
                axis.hist(
                    values, bins=18, histtype="step", linewidth=1.6,
                    color=_CONDITION_COLOURS[name], label=f"{name} (n={len(values)})",
                )
                axis.axvline(
                    float(np.nanmedian(values)), color=_CONDITION_COLOURS[name],
                    linestyle="--", linewidth=1.0,
                )
            axis.set_title(title, fontsize=10)
            axis.set_xlabel("seconds")
            axis.set_ylabel("intervals")
            axis.grid(True, linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def seed_sensitivity(plt):
        figure, axis = plt.subplots(figsize=(11, 4.4))
        order = [name for name in CONDITIONS if name in full]
        width = 0.38
        positions = np.arange(len(order), dtype=np.float64)
        for offset, method_id, colour in (
            (-width / 2, "T0_local_tcc_nn", "#d62728"),
            (width / 2, "T1_local_tcc_dtw", "#2ca02c"),
        ):
            values = []
            for name in order:
                series = {
                    s: full[name].mapped_by_method[(m, s)][1]
                    for (m, s) in full[name].mapped_by_method
                    if m == method_id
                }
                seeds = sorted(series)
                deltas = []
                for index, first in enumerate(seeds):
                    for second in seeds[index + 1 :]:
                        delta = np.abs(series[first] - series[second])
                        finite = delta[np.isfinite(delta)]
                        if finite.size:
                            deltas.append(float(finite.mean()))
                values.append(float(np.mean(deltas)) if deltas else np.nan)
            axis.bar(positions + offset, values, width=width, color=colour, label=method_id)
        axis.set_xticks(positions, [name[:2] for name in order])
        axis.set_ylabel("mean |seed difference| (s)")
        axis.set_title("Seed sensitivity of the stitched mapping, by segmentation policy")
        axis.grid(True, axis="y", linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def duration_versus_ambiguity(plt):
        figure, axis = plt.subplots(figsize=(8.6, 5.2))
        for name in CONDITIONS:
            result = full.get(name)
            if result is None or name == "S0_whole_sequence":
                continue
            axis.scatter(
                [row["reference_duration_seconds"] for row in result.segment_rows],
                [row["tcc_temporal_ambiguity_seconds_mean"] for row in result.segment_rows],
                s=16, alpha=0.75, color=_CONDITION_COLOURS[name], label=name,
            )
        axis.set_xlabel("reference interval duration (s)")
        axis.set_ylabel("TCC temporal ambiguity (s)")
        axis.set_title("Interval duration against local match ambiguity")
        axis.grid(True, linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def association_counts(plt):
        figure, axis = plt.subplots(figsize=(10, 4.4))
        order = [name for name in CONDITIONS if name in full]
        positions = np.arange(len(order), dtype=np.float64)
        width = 0.27
        for offset, key, colour in (
            (-width, "association_one_to_one", "#4472c4"),
            (0.0, "association_one_to_many", "#ed7d31"),
            (width, "association_many_to_one", "#a5a5a5"),
        ):
            axis.bar(
                positions + offset,
                [full[name].metrics[("scope", "")][key] for name in order],
                width=width, color=colour, label=key.replace("association_", ""),
            )
        axis.set_xticks(positions, [name[:2] for name in order])
        axis.set_ylabel("scope associations")
        axis.set_title(
            "Scope-association cardinality by policy (association, not correspondence)"
        )
        axis.grid(True, axis="y", linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def scaffold_sensitivity(plt):
        figure, axis = plt.subplots(figsize=(10, 4.4))
        alternative = {item.condition_id: item for item in scaffold_results}
        order = [name for name in CONDITIONS if name in pilot and name in alternative]
        positions = np.arange(len(order), dtype=np.float64)
        width = 0.38
        for offset, source, colour, label in (
            (-width / 2, pilot, "#1f77b4", "published E6 B2 scaffold"),
            (width / 2, alternative, "#ff7f0e", "normalized-time scaffold"),
        ):
            axis.bar(
                positions + offset,
                [
                    source[name].metrics[("ambiguity_tcc_embedding", "")][
                        "temporal_ambiguity_seconds_mean"
                    ]
                    for name in order
                ],
                width=width, color=colour, label=label,
            )
        axis.set_xticks(positions, [name[:2] for name in order])
        axis.set_ylabel("temporal ambiguity (s)")
        axis.set_title("30 s pilot — scope-scaffold sensitivity of local match ambiguity")
        axis.grid(True, axis="y", linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=8)
        figure.tight_layout()
        return figure

    def correspondence_change(plt):
        figure, axes = plt.subplots(1, 2, figsize=(14, 4.8), squeeze=False)
        order = [name for name in CONDITIONS if name in full and name != "S0_whole_sequence"]
        control = full["S0_whole_sequence"]
        positions = np.arange(len(order), dtype=np.float64)
        width = 0.27
        specification = (
            (-width, ("T0_local_tcc_nn", seed), "#d62728", "T0 TCC nearest neighbour"),
            (0.0, ("T1_local_tcc_dtw", seed), "#2ca02c", "T1 TCC + local DTW"),
            (width, ("B2_local_feature_dtw", ""), "#1f77b4", "B2 explicit + local DTW"),
        )
        for offset, key, colour, label in specification:
            fractions, magnitudes = [], []
            for name in order:
                base = control.mapped_by_method[key][1]
                mapped = full[name].mapped_by_method[key][1]
                both = np.isfinite(base) & np.isfinite(mapped)
                delta = np.abs(base[both] - mapped[both])
                fractions.append(float((delta > 1e-9).mean()) * 100.0)
                magnitudes.append(float(delta.mean()))
            axes[0][0].bar(positions + offset, fractions, width=width, color=colour, label=label)
            axes[0][1].bar(positions + offset, magnitudes, width=width, color=colour, label=label)
        for axis, ylabel, title in (
            (
                axes[0][0],
                "% of reference points",
                "Reference points whose match changed at all",
            ),
            (
                axes[0][1],
                "mean |change| (s)",
                "Size of the change in the mapped query time",
            ),
        ):
            axis.set_xticks(positions, [name[:2] for name in order])
            axis.set_ylabel(ylabel)
            axis.set_title(title, fontsize=10)
            axis.grid(True, axis="y", linewidth=0.35, alpha=0.35)
            axis.legend(fontsize=8)
        axes[0][1].axhline(
            0.2, color="#7f7f7f", linestyle=":", linewidth=1.0,
        )
        axes[0][1].text(
            0.02, 0.2, " 5 Hz grid step (0.2 s)", fontsize=7, va="bottom",
            transform=axes[0][1].get_yaxis_transform(),
        )
        figure.suptitle(
            "Full sequence — what the segmentation actually changed, "
            "against the whole-sequence control",
            fontsize=11,
        )
        figure.tight_layout()
        return figure

    figures = {
        "01_pilot_correspondence_and_ambiguity.png": _figure_bytes(pilot_correspondence),
        "02_local_ambiguity_by_policy.png": _figure_bytes(ambiguity_by_policy),
        "03_per_segment_cycle_error_and_entropy.png": _figure_bytes(per_segment_cycle),
        "04_stitched_mapping_by_policy.png": _figure_bytes(stitched_mapping),
        "05_join_discontinuity_distribution.png": _figure_bytes(joins),
        "06_policy_comparison.png": _figure_bytes(policy_table),
        "07_s3_versus_s5_per_segment.png": _figure_bytes(s3_versus_s5),
        "08_seed_sensitivity.png": _figure_bytes(seed_sensitivity),
        "09_duration_versus_ambiguity.png": _figure_bytes(duration_versus_ambiguity),
        "10_scope_association_counts.png": _figure_bytes(association_counts),
        "11_scaffold_sensitivity.png": _figure_bytes(scaffold_sensitivity),
        "12_correspondence_change_vs_control.png": _figure_bytes(correspondence_change),
    }
    return figures


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def segmented_tcc_cli(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="analyze-segmentation-conditioned-tcc")
    parser.add_argument("--conditioning-report", type=Path, required=True)
    parser.add_argument(
        "--report-root", type=Path, default=Path("reports/segmentation_conditioned_tcc")
    )
    parser.add_argument("--segmentation-generation", type=Path, default=None)
    parser.add_argument("--baseline-generation", type=Path, default=None)
    parser.add_argument("--tcc-generation", type=Path, default=None)
    parser.add_argument("--motion-features-generation", type=Path, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("outputs/tcc_checkpoints"))
    parser.add_argument("--variant", default=SELECTED_VARIANT)
    parser.add_argument("--conditions", default="|".join(CONDITIONS))
    parser.add_argument("--allow-dirty-code", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    def log(message: str) -> None:
        if not arguments.quiet:
            print(message, file=sys.stderr, flush=True)

    try:
        path, token = run_segmented_tcc_experiment(
            arguments.conditioning_report,
            arguments.report_root,
            segmentation_generation=arguments.segmentation_generation,
            baseline_generation=arguments.baseline_generation,
            tcc_generation=arguments.tcc_generation,
            motion_features_generation=arguments.motion_features_generation,
            checkpoint_root=arguments.checkpoint_root,
            variant=arguments.variant,
            require_clean_code=not arguments.allow_dirty_code,
            conditions=tuple(arguments.conditions.split("|")),
            log=log,
        )
    except Exception as error:  # noqa: BLE001 - reported as structured JSON
        print(
            json.dumps(
                {
                    "event": "segmentation_conditioned_tcc_failed",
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
                "event": "segmentation_conditioned_tcc_complete",
                "generation_token": token,
                "report_path": str(path / "experiment.json"),
                "run_id": path.name,
            },
            sort_keys=True,
        )
    )
    return 0
