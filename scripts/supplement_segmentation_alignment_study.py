"""Independently verify saved cells, common-support contrasts, scope ambiguity.

Reads completed packets only; cannot alter their maps or use truth in matching.
"""

import argparse
from pathlib import Path
import json
from types import SimpleNamespace
import time
import numpy as np
import csv
from collections import defaultdict
from scripts.run_segmentation_alignment_study import (
    ROOT,
    OUT,
    REPORT,
    MODELS,
    P01,
    P02,
    sha,
    read_clip,
    prepare,
    save_json,
    write_csv,
)
from taichi_motion.alignment.study_controls import transform_clip
from taichi_motion.alignment.tcc_checkpoint import load_frozen_encoder
from taichi_motion.alignment.features import masked_distance_matrix
from taichi_motion.alignment.segmented_tcc import embedded_sequence, ambiguity_profile
from taichi_motion.analysis.representation_authority import (
    accept_conditioning_authority,
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def grouped(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out


def numeric(rows, name):
    return np.array([float(r[name]) if r[name] else np.nan for r in rows])


def boolean(rows, name):
    return np.array([r[name] == "True" for r in rows], bool)


def verify_case(name, prepared, input_hashes):
    compact = REPORT / name
    dest = OUT / name
    complete = json.loads((compact / "complete.json").read_text())
    for filename, expected in complete["artifact_hashes"].items():
        assert sha(compact / filename) == expected
    assert sha(dest / "legacy_global_paths.npz") == complete["bulk_global_sha256"]
    cells = {
        (r["scaffold"], r["reference"], r["policy"], r["method"], r["seed"]): r
        for r in read_csv(compact / "cells.csv")
    }
    by_id = {p[0].recording_id: p for p in prepared}
    contrasts = []
    ambiguities = []
    joinrows = []
    checks = []
    for group in ("primary", "normalized_scaffold"):
        folder = dest / group
        if not folder.exists():
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        for filename, expected in manifest["artifact_sha256"].items():
            assert sha(folder / filename) == expected, filename
        for rid, p in by_id.items():
            seq = p[0]
            domain = manifest["domains"][rid]
            import hashlib

            assert (
                hashlib.sha256(seq.values.tobytes()).hexdigest()
                == domain["values_sha256"]
            )
            assert (
                hashlib.sha256(seq.support.tobytes()).hexdigest()
                == domain["support_sha256"]
            )
        maps = read_csv(folder / "maps.csv")
        assert len(maps) == manifest["counts"]["maps"]
        lookup = grouped(maps, ("reference_id", "policy", "method", "seed"))
        for (rid, policy, method, seed), data in lookup.items():
            data.sort(key=lambda r: int(r["reference_index"]))
            reference = by_id[rid][0]
            assert np.array_equal(
                numeric(data, "reference_index"), np.arange(len(reference))
            )
            g = numeric(data, "mapped_query_seconds")
            truth = boolean(data, "truth_valid")
            lo = numeric(data, "truth_lower_seconds")
            hi = numeric(data, "truth_upper_seconds")
            valid = truth & np.isfinite(g)
            saved = cells[group, rid, policy, method, seed]
            if truth.any():
                error = np.maximum(np.maximum(lo - g, g - hi), 0)
                expected = float(error[valid].mean()) if valid.any() else np.nan
                assert np.isclose(
                    expected,
                    float(saved["timing_mae_seconds"]),
                    atol=1e-10,
                    equal_nan=True,
                )
                assert valid.sum() == int(saved["available_truth_points"])
                assert np.isclose(
                    np.sum(valid & (error <= 0.5 + 1e-12)) / truth.sum(),
                    float(saved["within_0.5_all_truth"]),
                    atol=1e-12,
                )
            else:
                assert saved["timing_mae_seconds"] == ""
            s0 = lookup[rid, "S0_whole_sequence", method, seed]
            g0 = numeric(s0, "mapped_query_seconds")
            common = (
                truth
                & boolean(data, "observation_supported")
                & boolean(s0, "observation_supported")
                & np.isfinite(g)
                & np.isfinite(g0)
            )
            e = np.maximum(np.maximum(lo - g, g - hi), 0)
            e0 = np.maximum(np.maximum(lo - g0, g0 - hi), 0)
            delta = float((e[common] - e0[common]).mean()) if common.any() else np.nan
            assert int(saved["paired_S0_observed_truth_points"]) == int(common.sum())
            if common.any():
                assert np.isclose(
                    delta, float(saved["paired_delta_timing_mae_seconds"]), atol=1e-10
                )
            contrasts.append(
                dict(
                    case=name,
                    scaffold=group,
                    reference=rid,
                    policy=policy,
                    method=method,
                    seed=seed,
                    common_truth_observed_points=int(common.sum()),
                    policy_timing_mae_seconds=float(e[common].mean())
                    if common.any()
                    else np.nan,
                    S0_timing_mae_seconds=float(e0[common].mean())
                    if common.any()
                    else np.nan,
                    paired_delta_mae_seconds=delta,
                )
            )
            checks.append(
                dict(
                    case=name,
                    scaffold=group,
                    reference=rid,
                    policy=policy,
                    method=method,
                    seed=seed,
                    grid_rows=len(data),
                    truth_points=int(truth.sum()),
                    verified=True,
                )
            )
        for key, rows in grouped(
            read_csv(folder / "joins.csv"), ("reference_id", "policy", "method", "seed")
        ).items():
            values = np.abs(numeric(rows, "join_excess_seconds"))
            joinrows.append(
                dict(
                    case=name,
                    scaffold=group,
                    reference=key[0],
                    policy=key[1],
                    method=key[2],
                    seed=key[3],
                    joins=len(rows),
                    abs_join_excess_mean_seconds=float(values.mean()),
                    abs_join_excess_p95_seconds=float(np.quantile(values, 0.95)),
                    abs_join_excess_max_seconds=float(values.max()),
                )
            )
        candidates = read_csv(folder / "scope_candidates.csv")
        scopes = read_csv(folder / "scopes.csv")
        indices = {
            key: numeric(rows, "index").astype(int)
            for key, rows in grouped(
                candidates, ("reference_id", "policy", "segment", "axis")
            ).items()
        }
        for rid, p in by_id.items():
            q = next(v for k, v in by_id.items() if k != rid)
            ref, query = p[0], q[0]
            for representation, seed in [("explicit", "")] + [
                ("TCC", str(s)) for s in p[3]
            ]:
                if representation == "explicit":
                    rseq, qseq = ref, query
                else:
                    rseq, qseq = (
                        embedded_sequence(ref, p[3][int(seed)]),
                        embedded_sequence(query, q[3][int(seed)]),
                    )
                distance, _ = masked_distance_matrix(rseq, qseq)
                for row in scopes:
                    if row["reference_id"] != rid:
                        continue
                    key = (rid, row["policy"], row["segment"])
                    ri = indices.get(key + ("reference",), np.array([], int))
                    qi = indices.get(key + ("query",), np.array([], int))
                    if not len(ri) or not len(qi):
                        continue
                    association = SimpleNamespace(
                        reference_indices=ri,
                        query_indices=qi,
                        query_duration_seconds=float(row["query_end_seconds"])
                        - float(row["query_start_seconds"]),
                    )
                    profile = ambiguity_profile(association, distance, query.seconds)
                    ambiguities.append(
                        dict(
                            case=name,
                            scaffold=group,
                            reference=rid,
                            policy=row["policy"],
                            segment=row["segment"],
                            representation=representation,
                            seed=seed,
                            reference_points=len(ri),
                            scope_seconds=association.query_duration_seconds,
                            **profile.summary(),
                        )
                    )
    write_csv(compact / "paired_common_support.csv", contrasts)
    write_csv(compact / "scope_ambiguity.csv", ambiguities)
    write_csv(compact / "join_excess.csv", joinrows)
    write_csv(compact / "verification.csv", checks)
    save_json(
        compact / "supplement_complete.json",
        dict(
            input_hashes=input_hashes,
            verified_cells=len(checks),
            full_grid=True,
            artifact_hashes={
                p.name: sha(p)
                for p in [
                    compact / "paired_common_support.csv",
                    compact / "scope_ambiguity.csv",
                    compact / "join_excess.csv",
                    compact / "verification.csv",
                ]
            },
            ambiguity="existing E7B soft distance distribution at fixed temperature; conditional diagnostic, not calibrated confidence; scope rows can share boundary points",
        ),
    )
    print(f"VERIFIED {name}: {len(checks)} cells", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["development", "reserved"], required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(6)
    models = {s: load_frozen_encoder(MODELS / f"seed{s}") for s in (0, 1, 2)}
    inputs = {}
    clips = {}
    prepared = {}
    if args.stage == "development":
        authority = accept_conditioning_authority(
            ROOT
            / "reports/pose_conditioning/generations/20260812T081953.293023Z-pose-conditioning/pose_conditioning.json",
            ROOT,
        )
        paths = {x.recording_id: x.table_path for x in authority.recordings}
        paths.update(
            {
                rid: ROOT
                / f"outputs/w1/20261016/{rid}/conditioning/{rid}/conditioned_pose.parquet"
                for rid in P01
            }
        )
    else:
        paths = {
            rid: ROOT
            / f"outputs/segmentation_alignment/P02/{rid}/conditioning/{rid}/conditioned_pose.parquet"
            for rid in P02
        }
    for rid, path in paths.items():
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
        if rid.startswith("20231124"):
            manifest_path = path.parents[2] / "conditioning.json"
            manifest = json.loads(manifest_path.read_text())
            assert manifest["table"]["sha256"] == sha(path)
            inputs[manifest_path.relative_to(ROOT).as_posix()] = sha(manifest_path)
        clips[rid] = read_clip(rid, path)
        prepared[rid] = prepare(clips[rid], models)[0]
    if args.stage == "development":
        cases = [
            ("old_native", [prepared[x] for x in sorted(paths) if x not in P01]),
            ("P01_real", [prepared[x] for x in P01]),
        ]
        for rid in P01:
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
                target = transform_clip(clips[rid], family, noise_seed=seed)
                cases.append(
                    (
                        f"{rid}_{family}_{seed}",
                        [prepared[rid], prepare(target, models)[0]],
                    )
                )
    else:
        cases = [("P02_reserved", [prepared[x] for x in P02])]
    for name, p in cases:
        while not (REPORT / name / "complete.json").exists():
            time.sleep(5)
        if not (REPORT / name / "supplement_complete.json").exists():
            verify_case(name, p, inputs)
    assert all(sha(ROOT / path) == value for path, value in inputs.items())
    save_json(
        REPORT / (args.stage + "_verification.json"),
        dict(
            cases=len(cases),
            input_hashes=inputs,
            unchanged=True,
            script_sha256=sha(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
