"""Opt-in S0–S5 evaluation and complete evidence export.

Historical mode preserves E7B association and solvers. Native mode uses exact
sequence domains, full-domain S0, no forced nearest samples, and missing-aware
scaffold interpolation. Both preserve raw paths and every seed/reference row.
This module does not train an encoder, generate truth, or change legacy E7B.
"""

from dataclasses import dataclass, replace
from pathlib import Path
import csv
import hashlib
import json
import platform
import numpy as np

from .features import SequenceFeatures, masked_distance_matrix, fill_unsupported
from .segmented_tcc import (
    PublishedSegmentation,
    CoarseScaffold,
    ScopeAssociation,
    LocalCorrespondence,
    METHOD_IDS,
    LOCAL_DTW_POLICY,
    associate_scopes,
    embedded_sequence,
    local_normalized_time,
    local_nearest_neighbour,
    local_constrained_dtw,
    stitch,
    join_diagnostics,
)
from .study_metrics import (
    TimingTruth,
    CHANGE_TOLERANCE_SECONDS,
    interpolate_supported,
    timing_metrics,
    mapping_change,
    supported_duration,
)

SCHEMA = "segmentation-alignment-study-v1"
MODES = ("historical", "native")


@dataclass(frozen=True)
class StudyScope:
    association: ScopeAssociation
    status: str
    scaffold_available_points: int


@dataclass
class StudyResult:
    reference: SequenceFeatures
    query: SequenceFeatures
    policy: str
    mode: str
    scopes: tuple[StudyScope, ...]
    paths: dict[tuple[str, str], tuple[LocalCorrespondence, ...]]
    maps: dict[tuple[str, str], np.ndarray]
    observed: dict[tuple[str, str], np.ndarray]
    metrics: dict[tuple[str, str], dict[str, float]]
    local_status: list[dict]
    truth: TimingTruth | None
    representation_hashes: dict[str, str]


def _validate_sequence(seq):
    if (
        not len(seq)
        or len(seq.timestamps_ns) != len(seq)
        or np.any(np.diff(seq.timestamps_ns) <= 0)
    ):
        raise ValueError("alignment requires a nonempty strictly increasing grid")
    if (
        seq.values.ndim != 2
        or seq.support.shape != seq.values.shape
        or len(seq.source_frames) != len(seq)
    ):
        raise ValueError("sequence values/support/frame identities disagree")
    if len(np.unique(seq.source_frames)) != len(seq):
        raise ValueError("source-frame identities must be unique")


def _native_intervals(segmentation, seq, policy):
    intervals = segmentation.for_recording(seq.recording_id, policy)
    if not intervals:
        return ()
    if (
        abs(intervals[0].start_seconds) > 1e-6
        or abs(intervals[-1].end_seconds - seq.duration_seconds) > 1e-6
    ):
        raise ValueError(
            "segmentation domain differs from native sequence; do not silently stretch it"
        )
    for i, item in enumerate(intervals):
        if (
            not np.isfinite([item.start_seconds, item.end_seconds]).all()
            or item.end_seconds < item.start_seconds
        ):
            raise ValueError("invalid segment interval")
        if i and (
            item.ordinal <= intervals[i - 1].ordinal
            or item.start_seconds != intervals[i - 1].end_seconds
        ):
            raise ValueError("native study requires an ordered contiguous partition")
    out = list(intervals)
    out[0] = replace(out[0], start_seconds=0.0)
    out[-1] = replace(out[-1], end_seconds=seq.duration_seconds)
    return tuple(out)


def make_scopes(
    segmentation: PublishedSegmentation,
    reference: SequenceFeatures,
    query: SequenceFeatures,
    scaffold: CoarseScaffold,
    policy,
    *,
    mode="native",
):
    if mode not in MODES:
        raise ValueError(f"unknown domain mode: {mode}")
    for seq in (reference, query):
        _validate_sequence(seq)
    if (scaffold.reference_id, scaffold.query_id) != (
        reference.recording_id,
        query.recording_id,
    ):
        raise ValueError("scaffold direction does not match recording identities")
    if mode == "historical":
        scopes = associate_scopes(segmentation, reference, query, scaffold, policy)
        return tuple(
            StudyScope(
                s,
                "missing_scaffold_full_query_fallback"
                if not np.isfinite(s.mapped_low_seconds)
                else "historical_scope",
                int(
                    np.isfinite(
                        scaffold.map_times(reference.seconds[s.reference_indices])
                    ).sum()
                ),
            )
            for s in scopes
        )
    ref_intervals = _native_intervals(segmentation, reference, policy)
    query_intervals = _native_intervals(segmentation, query, policy)
    if not ref_intervals or not query_intervals:
        return ()
    if policy == "S0_whole_sequence" and (
        len(ref_intervals) != 1 or len(query_intervals) != 1
    ):
        raise ValueError("S0 must have exactly one interval per recording")
    out = []
    for interval in ref_intervals:
        rows = np.flatnonzero(
            (reference.seconds >= interval.start_seconds - 1e-9)
            & (reference.seconds <= interval.end_seconds + 1e-9)
        )
        mapped = interpolate_supported(
            scaffold.reference_seconds, scaffold.mapped_seconds, reference.seconds[rows]
        )
        finite = mapped[np.isfinite(mapped)]
        mlo, mhi = (
            (float(finite.min()), float(finite.max()))
            if finite.size
            else (float("nan"), float("nan"))
        )
        if policy == "S0_whole_sequence":
            lo, hi, status = 0.0, query.duration_seconds, "whole_sequence_domain"
        elif not finite.size:
            lo, hi, status = (
                0.0,
                query.duration_seconds,
                "missing_scaffold_full_query_fallback",
            )
        else:
            lo, hi = max(0.0, mlo - 2.0), min(query.duration_seconds, mhi + 2.0)
            status = (
                "scaffold_scope"
                if len(finite) == len(rows)
                else "partial_scaffold_scope"
            )
        columns = np.flatnonzero(
            (query.seconds >= lo - 1e-9) & (query.seconds <= hi + 1e-9)
        )
        ordinals = tuple(s.ordinal for s in query_intervals if s.overlaps(lo, hi))
        association = ScopeAssociation(
            policy,
            reference.recording_id,
            query.recording_id,
            interval.ordinal,
            interval.start_seconds,
            interval.end_seconds,
            rows,
            mlo,
            mhi,
            ordinals,
            float(lo),
            float(hi),
            columns,
            scaffold.scaffold_id,
        )
        out.append(StudyScope(association, status, int(len(finite))))
    return tuple(out)


def _keys(seeds):
    return [
        (m, str(s)) for m in METHOD_IDS for s in (seeds if m.startswith("T") else ("",))
    ]


def evaluate_direction(
    reference,
    query,
    segmentation,
    scaffold,
    policy,
    *,
    embeddings=None,
    seeds=(0, 1, 2),
    mode="native",
    truth=None,
):
    """Run one policy/direction. Embeddings are full-sequence, frozen inputs.

    Requested missing seeds produce unavailable results, never fewer table rows.
    Truth is consumed only after scope construction and matching.
    """
    if reference.recording_id == query.recording_id:
        raise ValueError("direction requires distinct sequence identities")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate learned seed")
    embeddings = {} if embeddings is None else embeddings
    scopes = make_scopes(segmentation, reference, query, scaffold, policy, mode=mode)
    explicit, _ = masked_distance_matrix(reference, query)
    _, penalty = fill_unsupported(explicit)
    distances, penalties = {"": explicit}, {"": penalty}
    representation_hashes = {}
    for seed in seeds:
        if seed not in embeddings:
            continue
        a, b = (np.asarray(z, float) for z in embeddings[seed])
        if (
            a.ndim != 2
            or b.ndim != 2
            or a.shape[0] != len(reference)
            or b.shape[0] != len(query)
            or a.shape[1] != b.shape[1]
            or not a.shape[1]
        ):
            raise ValueError(
                "embeddings must match full grids and share a feature dimension"
            )
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(
                "frozen encoder output must be finite; observation masks are separate"
            )
        for seq, array in ((reference, a), (query, b)):
            representation_hashes[f"{seed}:{seq.recording_id}"] = hashlib.sha256(
                array.tobytes()
            ).hexdigest()
        distance, _ = masked_distance_matrix(
            embedded_sequence(reference, a), embedded_sequence(query, b)
        )
        distances[str(seed)] = distance
        _, penalties[str(seed)] = fill_unsupported(distance)
    paths, maps, observed, metrics, local_status = {}, {}, {}, {}, []
    for key in _keys(seeds):
        method, seed = key
        produced = []
        for scoped in scopes:
            s = scoped.association
            status = "available"
            if method.startswith("T") and seed not in distances:
                status = "missing_embeddings"
            elif not s.reference_indices.size:
                status = "empty_reference_scope"
            elif not s.query_indices.size:
                status = "empty_query_scope"
            elif (
                method in ("B2_local_feature_dtw", "T1_local_tcc_dtw")
                and not s.feasible
            ):
                status = "infeasible_path"
            local_status.append(
                dict(
                    method=method, seed=seed, segment=s.reference_ordinal, status=status
                )
            )
            if status != "available":
                continue
            if method == "B0_local_normalized_time":
                local = local_normalized_time(s, reference, query)
            elif method in ("B1_local_feature_nn", "T0_local_tcc_nn"):
                local = local_nearest_neighbour(s, distances[seed], method_id=method)
            else:
                local = local_constrained_dtw(
                    s, distances[seed], method_id=method, penalty=penalties[seed]
                )
            if local.escapes(s):
                raise ValueError("path escaped declared candidates")
            produced.append(local)
        if not scopes:
            local_status.append(
                dict(method=method, seed=seed, segment="", status="policy_unavailable")
            )
        paths[key] = tuple(produced)
        mapped = np.full(len(reference), np.nan)
        obs = np.zeros(len(reference), bool)
        if produced:
            _, mapped = stitch(
                produced, reference, query, method_id=method
            ).mapped_query_time(reference, query)
            obs = np.isfinite(mapped) & reference.usable
            for local in produced:
                r, q = local.reference_indices, local.query_indices
                good = (
                    reference.usable[r] & query.usable[q] & np.isfinite(explicit[r, q])
                )
                obs[np.unique(r[~good])] = False
            # Averaging multiple matches must not jump over an observation hole.
            obs &= np.isfinite(
                interpolate_supported(
                    query.seconds, query.seconds, mapped, query.usable
                )
            )
            joined = join_diagnostics(produced, reference, query)
            values = {
                "join_count": joined.join_count,
                "backward_joins": joined.backward_joins,
                "query_grid_occupancy": joined.query_coverage_fraction,
            }
        else:
            values = {"join_count": 0, "backward_joins": 0, "query_grid_occupancy": 0.0}
        values["backward_join_fraction"] = (
            values["backward_joins"] / values["join_count"]
            if values["join_count"]
            else float("nan")
        )
        values.update(
            reference_grid_points=len(reference),
            mapped_points=int(np.isfinite(mapped).sum()),
            observed_mapped_points=int(obs.sum()),
            observed_reference_duration_seconds=supported_duration(
                reference.seconds, obs
            ),
            reference_duration_seconds=reference.duration_seconds,
            scope_count=len(scopes),
            fallback_scope_count=sum(
                s.status == "missing_scaffold_full_query_fallback" for s in scopes
            ),
            unavailable_local_paths=sum(
                x["status"] != "available"
                for x in local_status
                if (x["method"], x["seed"]) == key
            ),
        )
        if truth is not None:
            values.update(timing_metrics(mapped, truth, obs))
            reachable = np.zeros(len(reference), bool)
            for scoped in scopes:
                s = scoped.association
                if not s.query_indices.size:
                    continue
                rows = s.reference_indices
                reachable[rows] |= (truth.upper[rows] >= s.query_start_seconds) & (
                    truth.lower[rows] <= s.query_end_seconds
                )
            values["truth_outside_scope_points"] = int((truth.valid & ~reachable).sum())
        else:
            missing_truth = TimingTruth.point(np.full(len(reference), np.nan))
            values.update(
                {
                    name: float("nan")
                    for name in timing_metrics(mapped, missing_truth, obs)
                }
            )
            values["truth_outside_scope_points"] = float("nan")
        maps[key], observed[key], metrics[key] = mapped, obs, values
    return StudyResult(
        reference,
        query,
        policy,
        mode,
        scopes,
        paths,
        maps,
        observed,
        metrics,
        local_status,
        truth,
        representation_hashes,
    )


def _identity(result):
    return dict(
        reference_id=result.reference.recording_id,
        query_id=result.query.recording_id,
        policy=result.policy,
        mode=result.mode,
    )


def _key(result):
    return (
        result.reference.recording_id,
        result.query.recording_id,
        result.policy,
        result.mode,
    )


def export_results(results, output, *, metadata):
    """Write a new complete packet; never replace an existing report directory."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    bykey = {_key(r): r for r in results}
    if len(bykey) != len(results) or not results:
        raise ValueError("nonempty unique result identities required")
    tables = {
        name: []
        for name in (
            "maps",
            "local_paths",
            "scopes",
            "scope_candidates",
            "local_status",
            "joins",
            "metrics",
        )
    }
    domains = {}
    representation_hashes = {}
    for result in results:
        for key, value in result.representation_hashes.items():
            if key in representation_hashes and representation_hashes[key] != value:
                raise ValueError(
                    "frozen embeddings changed between comparison conditions"
                )
            representation_hashes[key] = value
        a, b = result.reference, result.query
        identity = _identity(result)
        for seq in (a, b):
            record = dict(
                grid_points=len(seq),
                start_seconds=float(seq.seconds[0]),
                end_seconds=float(seq.seconds[-1]),
                first_timestamp_ns=int(seq.timestamps_ns[0]),
                last_timestamp_ns=int(seq.timestamps_ns[-1]),
                grid_timestamp_sha256=hashlib.sha256(
                    seq.timestamps_ns.tobytes()
                ).hexdigest(),
                feature_version=seq.feature_version,
                coordinate_space=seq.coordinate_space,
                labels=list(seq.labels),
                values_sha256=hashlib.sha256(seq.values.tobytes()).hexdigest(),
                support_sha256=hashlib.sha256(seq.support.tobytes()).hexdigest(),
                frames_sha256=hashlib.sha256(seq.source_frames.tobytes()).hexdigest(),
            )
            if seq.recording_id in domains and domains[seq.recording_id] != record:
                raise ValueError(
                    "recording identity reused with different grid or observations"
                )
            domains[seq.recording_id] = record
        for scoped in result.scopes:
            s = scoped.association
            tables["scopes"].append(
                identity
                | dict(
                    segment=s.reference_ordinal,
                    status=scoped.status,
                    reference_start_seconds=s.reference_start_seconds,
                    reference_end_seconds=s.reference_end_seconds,
                    query_start_seconds=s.query_start_seconds,
                    query_end_seconds=s.query_end_seconds,
                    reference_grid_points=len(s.reference_indices),
                    query_candidate_points=len(s.query_indices),
                    associated_query_ordinals="|".join(map(str, s.query_ordinals)),
                    scaffold_id=s.scaffold_id,
                    scaffold_available_points=scoped.scaffold_available_points,
                    step_pattern_feasible=s.feasible,
                )
            )
            for axis, indices, seq in (
                ("reference", s.reference_indices, a),
                ("query", s.query_indices, b),
            ):
                tables["scope_candidates"].extend(
                    identity
                    | dict(
                        segment=s.reference_ordinal,
                        axis=axis,
                        index=int(i),
                        seconds=float(seq.seconds[i]),
                    )
                    for i in indices
                )
        tables["local_status"].extend(identity | row for row in result.local_status)
        for key, mapped in result.maps.items():
            method, seed = key
            ids = identity | dict(method=method, seed=seed)
            for i, value in enumerate(mapped):
                truth = result.truth
                tables["maps"].append(
                    ids
                    | dict(
                        reference_index=i,
                        reference_source_frame=int(a.source_frames[i]),
                        reference_timestamp_ns=int(a.timestamps_ns[i]),
                        reference_seconds=float(a.seconds[i]),
                        mapped_query_seconds=float(value),
                        map_available=bool(np.isfinite(value)),
                        reference_observed=bool(a.usable[i]),
                        observation_supported=bool(result.observed[key][i]),
                        truth_valid=bool(truth.valid[i]) if truth else False,
                        truth_lower_seconds=float(truth.lower[i])
                        if truth
                        else float("nan"),
                        truth_upper_seconds=float(truth.upper[i])
                        if truth
                        else float("nan"),
                    )
                )
            previous = None
            for local in result.paths[key]:
                for step, (i, j) in enumerate(
                    zip(local.reference_indices, local.query_indices, strict=True)
                ):
                    tables["local_paths"].append(
                        ids
                        | dict(
                            segment=local.reference_ordinal,
                            path_step=step,
                            reference_index=int(i),
                            query_index=int(j),
                            reference_seconds=float(a.seconds[i]),
                            query_seconds=float(b.seconds[j]),
                            reference_source_frame=int(a.source_frames[i]),
                            query_source_frame=int(b.source_frames[j]),
                            reference_timestamp_ns=int(a.timestamps_ns[i]),
                            query_timestamp_ns=int(b.timestamps_ns[j]),
                            reference_observed=bool(a.usable[i]),
                            query_observed=bool(b.usable[j]),
                        )
                    )
                if previous is not None:
                    jump = float(
                        b.seconds[local.query_indices[0]]
                        - b.seconds[previous.query_indices[-1]]
                    )
                    gap = float(
                        a.seconds[local.reference_indices[0]]
                        - a.seconds[previous.reference_indices[-1]]
                    )
                    tables["joins"].append(
                        ids
                        | dict(
                            previous_segment=previous.reference_ordinal,
                            next_segment=local.reference_ordinal,
                            query_jump_seconds=jump,
                            reference_gap_seconds=gap,
                            join_excess_seconds=jump - gap,
                            backward=jump < 0,
                        )
                    )
                previous = local
            metrics = dict(result.metrics[key])
            reasons = {}
            mirror = bykey.get(
                (b.recording_id, a.recording_id, result.policy, result.mode)
            )
            if mirror is not None and key in mirror.maps:
                composed = interpolate_supported(
                    b.seconds, mirror.maps[key], mapped, mirror.observed[key]
                )
                valid = np.isfinite(composed) & result.observed[key]
                errors = np.abs(composed[valid] - a.seconds[valid])
                metrics["round_trip_points"] = int(valid.sum())
                metrics["round_trip_mean_seconds"] = (
                    float(errors.mean()) if errors.size else float("nan")
                )
                reasons["round_trip_mean_seconds"] = "no_supported_composition"
            else:
                metrics.update(
                    round_trip_points=0, round_trip_mean_seconds=float("nan")
                )
                reasons["round_trip_mean_seconds"] = "reverse_result_unavailable"
            baseline = bykey.get(
                (a.recording_id, b.recording_id, "S0_whole_sequence", result.mode)
            )
            if baseline is not None and key in baseline.maps:
                metrics.update(mapping_change(mapped, baseline.maps[key]))
            else:
                change = mapping_change(mapped, np.full(mapped.shape, np.nan))
                metrics.update(change)
                reasons.update({name: "S0_result_unavailable" for name in change})
            for metric, value in metrics.items():
                reason = ""
                if not np.isfinite(value):
                    if (
                        "truth" in metric
                        or metric.startswith(("timing", "within", "observed_timing"))
                    ) and result.truth is None:
                        reason = "truth_not_provided"
                    elif metric == "backward_join_fraction":
                        reason = "no_joins"
                    else:
                        reason = reasons.get(metric, "no_eligible_samples")
                tables["metrics"].append(
                    ids | dict(metric=metric, value=value, reason=reason)
                )
    # Build all tables before creating output, so validation errors leave no packet.
    output.mkdir(parents=True)
    empty_headers = {
        "local_paths": [
            "reference_id",
            "query_id",
            "policy",
            "mode",
            "method",
            "seed",
            "segment",
            "path_step",
            "reference_index",
            "query_index",
            "reference_seconds",
            "query_seconds",
            "reference_source_frame",
            "query_source_frame",
            "reference_timestamp_ns",
            "query_timestamp_ns",
            "reference_observed",
            "query_observed",
        ],
        "scopes": [
            "reference_id",
            "query_id",
            "policy",
            "mode",
            "segment",
            "status",
            "reference_start_seconds",
            "reference_end_seconds",
            "query_start_seconds",
            "query_end_seconds",
            "reference_grid_points",
            "query_candidate_points",
            "associated_query_ordinals",
            "scaffold_id",
            "scaffold_available_points",
            "step_pattern_feasible",
        ],
        "scope_candidates": [
            "reference_id",
            "query_id",
            "policy",
            "mode",
            "segment",
            "axis",
            "index",
            "seconds",
        ],
        "joins": [
            "reference_id",
            "query_id",
            "policy",
            "mode",
            "method",
            "seed",
            "previous_segment",
            "next_segment",
            "query_jump_seconds",
            "reference_gap_seconds",
            "join_excess_seconds",
            "backward",
        ],
    }
    for name, rows in tables.items():
        with (output / (name + ".csv")).open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0]) if rows else empty_headers[name],
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: ("" if isinstance(v, float) and not np.isfinite(v) else v)
                        for k, v in row.items()
                    }
                )
    manifest = dict(
        schema=SCHEMA,
        metadata=metadata,
        domains=domains,
        frozen_embedding_sha256=representation_hashes,
        local_dtw_policy=LOCAL_DTW_POLICY,
        change_tolerance_seconds=CHANGE_TOLERANCE_SECONDS,
        scope_margin_seconds=2.0,
        endpoint_inclusion="closed_local_intervals; native_outer_endpoints_exact; historical_verbatim",
        round_trip_support="both maps observation-supported; adjacent-sample interpolation; no extrapolation",
        numeric_export="Python float round-trip representation; missing numeric values blank with masks/reasons",
        runtime=dict(python=platform.python_version(), numpy=np.__version__),
        counts={name: len(rows) for name, rows in tables.items()},
        artifact_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(output.iterdir())
        },
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest
