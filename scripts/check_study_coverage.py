"""Verify reporting coverage against explicit query gaps in saved complete grids."""

import argparse
import csv
from collections import defaultdict
import numpy as np
from scripts.run_segmentation_alignment_study import (
    REPORT,
    OUT,
    sha,
    write_csv,
    save_json,
)
from scripts.study_report_metrics import supported_query_coverage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["development", "reserved"], required=True)
    args = parser.parse_args()
    names = [
        p.parent.name
        for p in REPORT.glob("*/complete.json")
        if (p.parent.name == "P02_reserved") == (args.stage == "reserved")
    ]
    assert len(names) == (18 if args.stage == "development" else 1)
    summary = []
    for name in sorted(names):
        rows = []
        hashes = {}
        for group in ("primary", "normalized_scaffold"):
            path = OUT / name / group / "maps.csv"
            hashes[group] = sha(path)
            with path.open(newline="") as f:
                data = list(csv.DictReader(f))
            grids = {}
            groups = defaultdict(list)
            for r in data:
                groups[r["reference_id"], r["policy"], r["method"], r["seed"]].append(r)
            for (rid, policy, method, seed), items in groups.items():
                if policy == "S0_whole_sequence" and method.startswith("B0"):
                    grids[rid] = (
                        np.array([float(r["reference_seconds"]) for r in items]),
                        np.array([r["reference_observed"] == "True" for r in items]),
                    )
            for (rid, policy, method, seed), items in groups.items():
                query = items[0]["query_id"]
                qt, usable = grids[query]
                mapped = np.array(
                    [
                        float(r["mapped_query_seconds"])
                        if r["mapped_query_seconds"]
                        else np.nan
                        for r in items
                    ]
                )
                observed = np.array(
                    [r["observation_supported"] == "True" for r in items]
                )
                rows.append(
                    dict(
                        case=name,
                        scaffold=group,
                        reference=rid,
                        query=query,
                        policy=policy,
                        method=method,
                        seed=seed,
                        **supported_query_coverage(mapped, observed, qt, usable),
                    )
                )
        assert len(rows) == 198
        write_csv(REPORT / name / "query_supported_coverage.csv", rows)
        save_json(
            REPORT / name / "coverage_manifest.json",
            dict(
                map_hashes=hashes,
                artifact_sha256=sha(REPORT / name / "query_supported_coverage.csv"),
                definition="union of forward mapped spans with observed reference endpoints intersected with adjacent-supported query-grid intervals; denominator is total query-grid supported duration",
            ),
        )
        summary.append(dict(case=name, cells=len(rows)))
    save_json(REPORT / (args.stage + "_coverage.json"), dict(cases=summary))


if __name__ == "__main__":
    main()
