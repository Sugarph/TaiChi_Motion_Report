"""Frozen native matrices, pose-level clocks and mechanism ablations.

Run development before reserved. Each complete case is an immutable local packet;
compact summaries are mirrored under reports, without bulk paths or model weights.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from taichi_motion.analysis.motion_features import read_variant_frames
from taichi_motion.analysis.representation_authority import (
    accept_conditioning_authority,
)
from taichi_motion.alignment.features import (
    masked_distance_matrix,
    build_sequence_features,
)
from taichi_motion.alignment.baselines import constrained_dtw
from taichi_motion.alignment.segmented_tcc import (
    CoarseScaffold,
    normalized_time_scaffold,
    PublishedSegmentation,
    SegmentInterval,
    embedded_sequence,
)
from taichi_motion.alignment.study import evaluate_direction, export_results
from taichi_motion.alignment.study_controls import (
    PoseClip,
    prepare_clip,
    transform_clip,
    clock_truth,
)
from taichi_motion.alignment.study_metrics import (
    timing_metrics,
    mapping_change,
    interpolate_supported,
)
from taichi_motion.alignment.tcc_checkpoint import load_frozen_encoder
from taichi_motion.segmentation.study import build_policy_bundle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/segmentation_alignment/native_20261021_v2"
REPORT = ROOT / "reports/segmentation_alignment/20261021_native_v2"
MODELS = ROOT / "outputs/segmentation_alignment/models_20261021"
P01 = ("20231124_1334", "20231124_1355")
P02 = ("20231124_1340", "20231124_1346")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {
                k: (
                    ""
                    if isinstance(v, (float, np.floating)) and not np.isfinite(v)
                    else v
                )
                for k, v in row.items()
            }
            for row in rows
        )


def read_clip(rid, path):
    print(f"Read poses {rid}", flush=True)
    frames, stamps, coords, _, space = read_variant_frames(
        path, variant="normalized_image_w9"
    )
    return PoseClip(rid, frames, stamps, coords, space)


def prepare(clip, models):
    start = time.perf_counter()
    seq, signal, angles = prepare_clip(clip)
    feature_seconds = time.perf_counter() - start
    start = time.perf_counter()
    embeddings = {seed: model.encode(seq) for seed, model in models.items()}
    return (seq, signal, angles, embeddings), dict(
        feature_seconds=feature_seconds, encoding_seconds=time.perf_counter() - start
    )


def extra_metrics(result, key):
    g = result.maps[key]
    t = result.reference.seconds
    q = result.query.seconds
    obs = result.observed[key]
    valid = obs[:-1] & obs[1:]
    delta = np.diff(g)
    dt = np.diff(t)
    step = delta[valid]
    forward = valid & (delta >= 0)
    intervals = sorted(zip(g[:-1][forward], g[1:][forward]))
    union = 0.0
    end = -np.inf
    for lo, hi in intervals:
        union += max(0.0, hi - max(lo, end))
        end = max(end, hi)
    hold = longest = 0.0
    for i in range(len(dt)):
        hold = hold + dt[i] if valid[i] and abs(delta[i]) <= 1e-6 else 0.0
        longest = max(longest, hold)
    boundaries = np.array(
        [s.association.reference_start_seconds for s in result.scopes[1:]]
    )
    near = (
        np.min(np.abs(t[:, None] - boundaries), axis=1) <= 1
        if len(boundaries)
        else np.zeros(len(t), bool)
    )
    raw_times = [q[path.query_indices] for path in result.paths[key]]
    raw_steps = np.diff(np.concatenate(raw_times)).tolist() if raw_times else []
    values = dict(
        stitched_backward_step_fraction=float(np.mean(step < -1e-6))
        if len(step)
        else np.nan,
        raw_backward_step_fraction=float(np.mean(np.array(raw_steps) < -1e-6))
        if raw_steps
        else np.nan,
        query_forward_union_seconds=union,
        query_forward_union_fraction=union / q[-1],
        longest_observed_hold_seconds=longest,
        slope_p05=float(np.quantile(delta[valid] / dt[valid], 0.05))
        if valid.any()
        else np.nan,
        slope_p95=float(np.quantile(delta[valid] / dt[valid], 0.95))
        if valid.any()
        else np.nan,
        boundary_points=int(near.sum()),
        interior_points=int((~near).sum()),
    )
    if result.truth is not None:
        err = np.maximum(np.maximum(result.truth.lower - g, g - result.truth.upper), 0)
        for name, mask in [("boundary", near), ("interior", ~near)]:
            selected = mask & result.truth.valid & np.isfinite(g)
            values[name + "_timing_mae_seconds"] = (
                float(err[selected].mean()) if selected.any() else np.nan
            )
    return values


def paired_policy_metrics(result, baseline, key):
    g, g0 = result.maps[key], baseline.maps[key]
    valid = (
        result.observed[key] & baseline.observed[key] & np.isfinite(g) & np.isfinite(g0)
    )
    truth = result.truth
    valid &= truth.valid if truth is not None else False
    out = dict(
        paired_S0_observed_truth_points=int(valid.sum()),
        paired_policy_timing_mae_seconds=np.nan,
        paired_S0_timing_mae_seconds=np.nan,
        paired_delta_timing_mae_seconds=np.nan,
    )
    if valid.any():
        e = np.maximum(
            np.maximum(truth.lower[valid] - g[valid], g[valid] - truth.upper[valid]), 0
        )
        e0 = np.maximum(
            np.maximum(truth.lower[valid] - g0[valid], g0[valid] - truth.upper[valid]),
            0,
        )
        out.update(
            paired_policy_timing_mae_seconds=float(e.mean()),
            paired_S0_timing_mae_seconds=float(e0.mean()),
            paired_delta_timing_mae_seconds=float((e - e0).mean()),
        )
    return out


def validate_reuse(compact, dest, prepared, models, source_hashes):
    complete = json.loads((compact / "complete.json").read_text())
    if complete["source_hashes"] != source_hashes:
        raise ValueError("completed case protocol differs; use a new generation")
    model_hashes = {str(k): v.manifest["weights_sha256"] for k, v in models.items()}
    if complete["model_hashes"] != model_hashes:
        raise ValueError("completed case model identity differs")
    for filename, expected in complete["artifact_hashes"].items():
        if sha(compact / filename) != expected:
            raise ValueError("completed summary integrity failure")
    if sha(dest / "legacy_global_paths.npz") != complete["bulk_global_sha256"]:
        raise ValueError("global path integrity failure")
    for group in ("primary", "normalized_scaffold"):
        folder = dest / group
        if not folder.exists():
            raise ValueError("completed packet missing required scaffold group")
        manifest = json.loads((folder / "manifest.json").read_text())
        if (
            manifest["metadata"]["source_hashes"] != source_hashes
            or manifest["metadata"]["model_hashes"] != model_hashes
        ):
            raise ValueError("completed manifest protocol/model identity differs")
        for filename, expected in manifest["artifact_sha256"].items():
            if sha(folder / filename) != expected:
                raise ValueError("completed bulk integrity failure")
        for p in prepared:
            seq = p[0]
            domain = manifest["domains"][seq.recording_id]
            for name, values in [
                ("values", seq.values),
                ("support", seq.support),
                ("frames", seq.source_frames),
                ("grid_timestamp", seq.timestamps_ns),
            ]:
                if (
                    hashlib.sha256(values.tobytes()).hexdigest()
                    != domain[name + "_sha256"]
                ):
                    raise ValueError("completed case input identity differs")
            if (
                list(seq.labels) != domain["labels"]
                or seq.coordinate_space != domain["coordinate_space"]
            ):
                raise ValueError("completed case feature schema differs")


def run_case(name, prepared, times, models, source_hashes, truths=None, ablations=True):
    dest = OUT / name
    compact = REPORT / name
    if dest.exists():
        if (compact / "complete.json").exists():
            validate_reuse(compact, dest, prepared, models, source_hashes)
            print(f"Already complete, identity verified: {name}", flush=True)
            return
        raise FileExistsError(f"incomplete packet {dest}; inspect before resuming")
    started = time.perf_counter()
    a, b = prepared
    start = time.perf_counter()
    bundle = build_policy_bundle(
        [a[1], b[1]], {a[0].recording_id: a[2], b[0].recording_id: b[2]}
    )
    seg_seconds = time.perf_counter() - start
    policies = list(bundle.segmentation.method_ids())
    intervals = dict(bundle.segmentation.intervals)
    if ablations:
        for base in ("S3_energy_change", "S5_hybrid_minima"):
            # Resolve by frozen policy prefix; spelling is retained in the manifest.
            base = next(p for p in policies if p.startswith(base[:2] + "_"))
            policy = "U" + base[:2] + "_count_matched"
            for p in prepared:
                s = p[0]
                n = len(bundle.segmentation.for_recording(s.recording_id, base))
                edges = np.linspace(0, s.duration_seconds, n + 1) if n else []
                intervals[s.recording_id, policy] = tuple(
                    SegmentInterval(s.recording_id, policy, i, float(lo), float(hi))
                    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))
                )
            policies.append(policy)
    segmentation = PublishedSegmentation(
        "native-frozen-v1", "native-frozen-v1", intervals
    )
    rows = []
    segment_rows = []
    global_rows = []
    global_maps = {}
    primary = []
    alternate = []
    timing = []
    for rid, policy in intervals:
        cuts = intervals[rid, policy]
        duration = [x.end_seconds - x.start_seconds for x in cuts]
        segment_rows.append(
            dict(
                case=name,
                recording=rid,
                policy=policy,
                count=len(cuts),
                status=bundle.status.get(
                    (rid, policy), "count_matched" if cuts else "unavailable"
                ),
                reason=bundle.reasons.get((rid, policy), ""),
                min_seconds=min(duration) if duration else np.nan,
                median_seconds=np.median(duration) if duration else np.nan,
                max_seconds=max(duration) if duration else np.nan,
            )
        )
    for direction, (r, s) in enumerate(((a, b), (b, a))):
        ref, query = r[0], s[0]
        truth = truths[direction] if truths else None
        start = time.perf_counter()
        distance, _ = masked_distance_matrix(ref, query)
        global_path = constrained_dtw(ref, query, distance)
        _, g = global_path.mapped_query_time(ref, query)
        scaffold = CoarseScaffold(
            "native_global_feature_dtw",
            ref.recording_id,
            query.recording_id,
            ref.seconds,
            g,
        )
        timing.append(
            dict(
                direction=direction,
                stage="scaffold",
                seconds=time.perf_counter() - start,
            )
        )
        embeddings = {seed: (r[3][seed], s[3][seed]) for seed in models}
        for method, seed in [("B2", "")] + [("T1", str(x)) for x in models]:
            start = time.perf_counter()
            if method == "B2":
                path = global_path
                mg = g
            else:
                er = embedded_sequence(ref, r[3][int(seed)])
                eq = embedded_sequence(query, s[3][int(seed)])
                dd, _ = masked_distance_matrix(er, eq)
                path = constrained_dtw(er, eq, dd, method_id="legacy_global_tcc_dtw")
                _, mg = path.mapped_query_time(ref, query)
            global_maps[f"{direction}_{method}_{seed}_map"] = mg
            global_maps[f"{direction}_{method}_{seed}_r"] = path.reference_indices
            global_maps[f"{direction}_{method}_{seed}_q"] = path.query_indices
            row = dict(
                case=name,
                direction=direction,
                method=method,
                seed=seed,
                seconds=time.perf_counter() - start,
            )
            if truth is not None:
                row.update(timing_metrics(mg, truth))
            global_rows.append(row)
        for scaffold_name, sc, selected, results in [
            ("primary", scaffold, policies, primary),
            (
                "normalized_scaffold",
                normalized_time_scaffold(ref, query),
                [p for p in policies if p.startswith(("S0_", "S3_", "S5_"))]
                if ablations
                else [],
                alternate,
            ),
        ]:
            for policy in selected:
                start = time.perf_counter()
                result = evaluate_direction(
                    ref,
                    query,
                    segmentation,
                    sc,
                    policy,
                    embeddings=embeddings,
                    truth=truth,
                )
                timing.append(
                    dict(
                        direction=direction,
                        stage=scaffold_name + "_" + policy,
                        seconds=time.perf_counter() - start,
                    )
                )
                results.append(result)
                print(
                    f"{name} direction={direction} {scaffold_name} {policy} ({time.perf_counter()-start:.1f}s)",
                    flush=True,
                )
    # Exact same-policy cross-method observation/truth support, per direction.
    for group, results in [("primary", primary), ("normalized_scaffold", alternate)]:
        lookup = {(r.reference.recording_id, r.policy): r for r in results}
        for result in results:
            s0 = next(
                r
                for r in results
                if r.reference.recording_id == result.reference.recording_id
                and r.policy.startswith("S0_")
            )
            common = np.logical_and.reduce(list(result.observed.values()))
            if result.truth is not None:
                common &= result.truth.valid
            else:
                common[:] = False
            for key, metrics in result.metrics.items():
                row = dict(
                    case=name,
                    scaffold=group,
                    reference=result.reference.recording_id,
                    query=result.query.recording_id,
                    policy=result.policy,
                    method=key[0],
                    seed=key[1],
                    **metrics,
                )
                row.update(mapping_change(result.maps[key], s0.maps[key]))
                row.update(extra_metrics(result, key))
                row.update(paired_policy_metrics(result, s0, key))
                row["within_policy_common_observed_truth_points"] = int(common.sum())
                g = result.maps[key]
                row["within_policy_common_observed_timing_mae_seconds"] = (
                    float(
                        np.maximum(
                            np.maximum(
                                result.truth.lower[common] - g[common],
                                g[common] - result.truth.upper[common],
                            ),
                            0,
                        ).mean()
                    )
                    if common.any()
                    else np.nan
                )
                peers = [
                    v for k, v in result.maps.items() if k[0] == key[0] and k != key
                ]
                diffs = [
                    np.abs(
                        g[np.isfinite(g) & np.isfinite(v)]
                        - v[np.isfinite(g) & np.isfinite(v)]
                    ).mean()
                    for v in peers
                    if (np.isfinite(g) & np.isfinite(v)).any()
                ]
                row["mean_other_seed_map_difference_seconds"] = (
                    float(np.mean(diffs)) if diffs else np.nan
                )
                reverse = lookup.get((result.query.recording_id, result.policy))
                back = interpolate_supported(
                    reverse.reference.seconds,
                    reverse.maps[key],
                    g,
                    reverse.observed[key],
                )
                usable = result.observed[key] & np.isfinite(back)
                row["roundtrip_supported_points"] = int(usable.sum())
                row["roundtrip_mae_seconds"] = (
                    float(
                        np.abs(back[usable] - result.reference.seconds[usable]).mean()
                    )
                    if usable.any()
                    else np.nan
                )
                rows.append(row)
    metadata = dict(
        case=name,
        source_hashes=source_hashes,
        model_hashes={k: v.manifest["weights_sha256"] for k, v in models.items()},
        regime="original-pair frozen full-sequence encoder",
        truth="known generated pose clock" if truths else "unavailable",
        preparation=times,
        segmentation_seconds=seg_seconds,
        solver="unchanged local E7B; exact native domains; 2s scope margin",
        noise="pose coordinates sigma .01, not old W1 feature-noise",
        runtime=timing,
    )
    export_results(primary, dest / "primary", metadata=metadata)
    if alternate:
        export_results(alternate, dest / "normalized_scaffold", metadata=metadata)
    np.savez_compressed(dest / "legacy_global_paths.npz", **global_maps)
    write_csv(compact / "cells.csv", rows)
    write_csv(compact / "segments.csv", segment_rows)
    write_csv(compact / "legacy_global.csv", global_rows)
    write_csv(compact / "runtime.csv", timing)
    for sub in ("primary", "normalized_scaffold"):
        if (dest / sub / "manifest.json").exists():
            (compact / (sub + "_manifest.json")).write_bytes(
                (dest / sub / "manifest.json").read_bytes()
            )
    metadata.update(
        wall_seconds=time.perf_counter() - started,
        cells=len(rows),
        maps=sum(len(r.maps) for r in primary + alternate),
        artifact_hashes={p.name: sha(p) for p in compact.glob("*.csv")},
        bulk_global_sha256=sha(dest / "legacy_global_paths.npz"),
    )
    try:
        import psutil

        metadata["process_peak_working_set_bytes"] = getattr(
            psutil.Process().memory_info(), "peak_wset", None
        )
    except ImportError:
        metadata["process_peak_working_set_bytes"] = None
    save_json(compact / "complete.json", metadata)
    print(
        f'COMPLETE {name}: {len(rows)} cells, {metadata["wall_seconds"]:.1f}s',
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["development", "reserved"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    models = {seed: load_frozen_encoder(MODELS / f"seed{seed}") for seed in (0, 1, 2)}
    sources = [
        Path(__file__),
        *(ROOT / "src/taichi_motion/alignment").glob("*.py"),
        *(ROOT / "src/taichi_motion/segmentation").glob("*.py"),
    ]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    if args.stage == "development":
        authority = accept_conditioning_authority(
            ROOT
            / "reports/pose_conditioning/generations/20260812T081953.293023Z-pose-conditioning/pose_conditioning.json",
            ROOT,
        )
        clips = [
            read_clip(x.recording_id, x.table_path)
            for x in sorted(authority.recordings, key=lambda x: x.recording_id)
        ]
        old = [prepare(c, models) for c in clips]
        run_case("old_native", [p[0] for p in old], [p[1] for p in old], models, hashes)
        clips = [
            read_clip(
                rid,
                ROOT
                / f"outputs/w1/20261016/{rid}/conditioning/{rid}/conditioned_pose.parquet",
            )
            for rid in P01
        ]
        prepared = [prepare(c, models) for c in clips]
        # Verify array adapter exactly matches existing feature builder, once per real P01 clip.
        for clip, p in zip(clips, prepared, strict=True):
            expected = build_sequence_features(
                clip.recording_id,
                ROOT
                / f"outputs/w1/20261016/{clip.recording_id}/conditioning/{clip.recording_id}/conditioned_pose.parquet",
                hz=5,
            )
            np.testing.assert_array_equal(expected.values, p[0][0].values)
        run_case(
            "P01_real",
            [p[0] for p in prepared],
            [p[1] for p in prepared],
            models,
            hashes,
        )
        for clip, p in zip(clips, prepared, strict=True):
            for family, seed in [
                (f, 20261016)
                for f in (
                    "identity",
                    "slower",
                    "nonuniform",
                    "padding",
                    "noise",
                    "missing",
                )
            ] + [("noise", 20261017), ("noise", 20261018)]:
                target = transform_clip(clip, family, noise_seed=seed)
                q, qt = prepare(target, models)
                truths = clock_truth(clip, target, p[0][0], q[0], family)
                name = f"{clip.recording_id}_{family}_{seed}"
                run_case(name, [p[0], q], [p[1], qt], models, hashes, truths=truths)
        assert hashes == {
            str(p.relative_to(ROOT)): sha(p) for p in sources
        }, "source changed during experiment"
        save_json(
            REPORT / "development_complete.json",
            dict(
                source_hashes=hashes,
                model_hashes={
                    str(k): v.manifest["weights_sha256"] for k, v in models.items()
                },
                cases=18,
                protocol="frozen before reserved preparation",
            ),
        )
    else:
        development = json.loads((REPORT / "development_complete.json").read_text())
        assert (
            development["source_hashes"] == hashes
        ), "protocol differs from completed development run"
        assert development["model_hashes"] == {
            str(k): v.manifest["weights_sha256"] for k, v in models.items()
        }, "frozen models differ"
        assert (
            REPORT / "development_verification.json"
        ).exists(), "independent development audit required"
        assert (
            REPORT / "P02_screening.json"
        ).exists(), "reserved visual/input screening required before scoring"
        clips = [
            read_clip(
                rid,
                ROOT
                / f"outputs/segmentation_alignment/P02/{rid}/conditioning/{rid}/conditioned_pose.parquet",
            )
            for rid in P02
        ]
        prepared = [prepare(c, models) for c in clips]
        run_case(
            "P02_reserved",
            [p[0] for p in prepared],
            [p[1] for p in prepared],
            models,
            hashes,
        )
        assert hashes == {str(p.relative_to(ROOT)): sha(p) for p in sources}
        save_json(
            REPORT / "reserved_complete.json", dict(source_hashes=hashes, cases=1)
        )


if __name__ == "__main__":
    main()
