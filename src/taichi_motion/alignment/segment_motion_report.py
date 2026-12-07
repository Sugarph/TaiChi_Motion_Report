"""Reproduce E8B findings/plots exclusively from the numerical generation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import subprocess

import numpy as np

from ..analysis.generation import file_sha256
from .evidence import read_generation
from .segment_motion_experiment import CONDITIONS, FEATURES


def worked_total(rows):
    w = np.array([float(r["common_weight_seconds"]) for r in rows])
    d = np.array([float(r["difference"]) for r in rows])
    contribution = np.array([float(r["weighted_contribution"]) for r in rows])
    expected = np.zeros(len(w))
    expected[w > 0] = w[w > 0] * d[w > 0]
    if not np.allclose(expected, contribution, atol=1e-12, rtol=1e-12):
        raise ValueError("worked contribution mismatch")
    numerator, denominator = float(contribution.sum()), float(w.sum())
    return (
        numerator,
        denominator,
        numerator / denominator if denominator else float("nan"),
    )


def verify_reconstruction(actual, expected):
    if not np.allclose(actual, expected, atol=1e-10, rtol=0):
        raise ValueError("full trace does not reconstruct interval summary")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, precision=6):
    if value is None or value == "":
        return "unavailable"
    return f"{float(value):.{precision}f}"


def md_table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    )


def render(generation, code_root):
    g = read_generation(generation)
    semantic = g.semantic
    out = g.root / "findings"
    out.mkdir(exist_ok=True)
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    glob = g.table("global_summary.csv")
    intervals = g.table("interval_summary.csv")
    policy = g.table("policy_sensitivity.csv")
    local = g.table("localized_sensitivity.csv")
    cases = [r for r in g.table("case_selection.csv") if r["cases"]]
    trace = g.table("sample_trace.csv")
    grouped = defaultdict(list)
    for r in trace:
        grouped[
            r["reference_id"], int(r["interval_ordinal"]), r["condition"], r["feature"]
        ].append(r)
    common = [r for r in intervals if r["support"].startswith("common")]
    globals_common = [r for r in glob if r["support"].startswith("common")]
    ids = semantic["recording_ids"]
    direction_names = {ids[0] + "->" + ids[1]: "A→B", ids[1] + "->" + ids[0]: "B→A"}
    lookup = {(r["direction"], r["feature"], r["condition"]): r for r in globals_common}
    ilookup = {
        (r["direction"], int(r["interval_ordinal"]), r["feature"], r["condition"]): r
        for r in common
    }
    print(
        "Verify exported calculations against every per-feature common summary",
        flush=True,
    )
    checked = 0
    for r in common:
        if r["feature"] not in FEATURES:
            continue
        rid = r["direction"].split("->")[0]
        rows = grouped[rid, int(r["interval_ordinal"]), r["condition"], r["feature"]]
        n, d, m = worked_total(rows)
        verify_reconstruction(
            [n, d, m],
            [
                float(r["weighted_numerator"]),
                float(r["supported_seconds"]),
                float(r["mean_absolute"]),
            ],
        )
        checked += 1
    case_manifest = []
    for case in cases:
        label, ordinal = case["cases"], int(case["ordinal"])
        selected = [
            r
            for r in trace
            if r["reference_id"] == ids[0] and int(r["interval_ordinal"]) == ordinal
        ]
        write_csv(out / f"case_{label}_full_interval.csv", selected)
        case_manifest.append(
            dict(
                case=label,
                interval_number=ordinal + 1,
                start=case["start"],
                end=case["end"],
                reference_id=ids[0],
                selection="upstream_energy_and_support; C historical-selected",
                curves=f"plots/case_{label}_*.png",
                samples=f"case_{label}_full_interval.csv",
                seed=0,
                playback="none; plots use actual reference and mapped query timestamps",
                rgb_status=(
                    f"available: media/case_{label}_rgb_contact_sheet.png"
                    if (out / f"media/case_{label}_rgb_contact_sheet.png").is_file()
                    else "pending inexpensive extraction; numerical completion independent of media"
                ),
                human_annotation_status="none",
            )
        )
    write_csv(out / "case_manifest.csv", case_manifest)
    worked_case = next(c for c in cases if c["cases"] == "B")
    worked_ordinal = int(worked_case["ordinal"])
    worked = [
        r
        for r in trace
        if r["reference_id"] == ids[0] and int(r["interval_ordinal"]) == worked_ordinal
    ]
    write_csv(out / "worked_calculation.csv", worked)
    calculation_lines, example_rows = [], []
    for feature in ["angle:right_elbow", "trajectory:right_wrist"]:
        results = {}
        for c in CONDITIONS:
            rows = grouped[ids[0], worked_ordinal, c, feature]
            n, d, mean = worked_total(rows)
            results[c] = mean
            calculation_lines.append(
                [feature, c, fmt(n, 12), fmt(d, 12), fmt(mean, 12)]
            )
            supported = [r for r in rows if float(r["common_weight_seconds"]) > 0]
            for r in supported[:2]:
                example_rows.append(
                    [
                        feature,
                        c,
                        r["source_frame"],
                        fmt(r["reference_seconds"]),
                        fmt(r["mapped_query_seconds"]),
                        r["query_lower_frame"] + "/" + r["query_upper_frame"],
                        fmt(r["interpolation_alpha"]),
                        fmt(r["reference_x"]),
                        fmt(r["query_x"]),
                        fmt(r["signed_residual_x"]),
                        fmt(r["difference"]),
                        fmt(r["common_weight_seconds"]),
                        fmt(r["weighted_contribution"]),
                    ]
                )
        calculation_lines.append(
            [feature, "C3−C0", "", "", fmt(results["C3"] - results["C0"], 12)]
        )
    # Derived rank movements are descriptive interval sensitivity, not performer ranks.
    ranks = []
    for direction in direction_names:
        for feature in FEATURES:
            orders = {}
            for c in CONDITIONS:
                rows = [
                    r
                    for r in common
                    if r["direction"] == direction
                    and r["feature"] == feature
                    and r["condition"] == c
                    and r["eligible"] == "True"
                ]
                rows.sort(
                    key=lambda r: (
                        -float(r["mean_absolute"]),
                        int(r["interval_ordinal"]),
                    )
                )
                orders[c] = {
                    int(r["interval_ordinal"]): i + 1 for i, r in enumerate(rows)
                }
            for ordinal in sorted(orders["C0"]):
                ranks.append(
                    dict(
                        direction=direction,
                        feature=feature,
                        interval_number=ordinal + 1,
                        C0_rank=orders["C0"][ordinal],
                        C3_rank=orders["C3"][ordinal],
                        C1_rank=orders["C1"][ordinal],
                        C3_minus_C0_rank=orders["C3"][ordinal] - orders["C0"][ordinal],
                    )
                )
    write_csv(out / "interval_rank_movement.csv", ranks)
    lines = [
        "# Experiment 8B — segment-level motion comparison and alignment sensitivity",
        "",
        "## 1. Question and status",
        "",
        "**Numerical comparison complete for all published full-sequence mappings: seed 0, "
        "C0/C3/C1, both directions, 22 fixed S3 intervals per recording. Downstream seed "
        "sensitivity is unavailable.** E7B exported full-sequence seed 0 only; seeds 1–2 "
        "exist as upstream summary statistics and pilot mappings, which cannot substitute "
        "for complete saved mappings. No missing upstream calculation was regenerated.",
        "",
        "Question: how much do whole-sequence and S3-conditioned TCC-DTW change projected "
        "posture and trajectory measurements over full S3 intervals? The observed global "
        "changes are small, with larger local changes. They measure sensitivity to saved "
        "correspondence, not alignment accuracy or technique quality.",
        "",
        "## 2. Inputs, conditions, methods and provenance",
        "",
        f"- E8B run: `{g.run_id}`; token: `{g.generation_token}`.",
        f'- Numerical producing commit: `{semantic["producing_commit"]}`.',
        f'- Frozen contract SHA-256: `{semantic["contract_sha256"]}`.',
        "- Representation: `normalized_image_w9`; A=`20240321_184704`, B=`20240321_185711`.",
        "- C0=`S0_whole_sequence`; C3=`S3_energy_change`; C1=`S1_fixed_duration` (15-second control).",
        "- Every map is E7B `T1_local_tcc_dtw`. E6 `B2_constrained_dtw` is the upstream scope "
        "scaffold; E7B `B2_local_feature_dtw` is a different method. Neither is an E8B condition.",
        "- Published E7B reference sample associations: 738 A / 730 B points; actual bag timestamps "
        "retained. E7B omitted A’s unavailable final map row; E7’s saved reference association "
        "restores this row with NaN query time, without inferring a match.",
        "",
        md_table(
            ["Input", "Run", "Token"],
            [
                [k, v["run_id"], "`" + v["token"] + "`"]
                for k, v in semantic["input"].items()
            ],
        ),
        "",
        "Ordered TCC-DTW uses contextual embedding costs to choose a sequence path under "
        "allowed steps (1,1), (1,2), (2,1). E7B local paths anchor reference endpoints and "
        "allow open query endpoints inside the declared scope. A framewise nearest-neighbour "
        "choice does not enforce that path constraint. Local paths can still jump at their "
        "joins; E8B records those jumps and never integrates across them. Embeddings were "
        "computed with temporal context (29-frame receptive field), which may extend beyond "
        "a reporting interval. This is not segment-isolated learning. A raw DTW cell path "
        "is not present in the published mapping CSV; its mapped-time projection is exported.",
        "",
        "## 3. Measurements, support and reproducible calculation",
        "",
        "The eight projected angles use unchanged E8 landmark triples: "
        + "; ".join(
            f"{n}: {a}–{b}–{c}"
            for n, a, b, c in __import__(
                "taichi_motion.analysis.motion_features", fromlist=["ANGLE_DEFINITIONS"]
            ).ANGLE_DEFINITIONS
        )
        + ". "
        "Angles are 2-D degrees, not anatomical 3-D angles. Wrist/ankle/elbow/knee trajectories "
        "retain pelvis-centred, torso-scaled x/y coordinates (`pelvis_scale` units), not centimetres. "
        "No aspect-ratio, normalization or geometry change was made. Root translation and limb lag are omitted.",
        "",
        "`angle_residual_c(t) = theta_R(t) - theta_Q(pi_c(t))`; "
        "`angle_difference_c(t) = abs(angle_residual_c(t))`.",
        "",
        "`position_residual_c(t) = p_R(t) - p_Q(pi_c(t))`; "
        "`trajectory_difference_c(t) = norm(position_residual_c(t), 2)`.",
        "",
        "`segment_mean_c = sum_i(w_i * difference_c(t_i)) / sum_i(w_i)`.",
        "",
        "Query features use E8’s native-series linear interpolation. `query_lower_frame`, "
        "`query_upper_frame` and `interpolation_alpha` expose the operation. E8 rejects native "
        "brackets wider than three median native frame intervals. Missing feature values and "
        "outside-range query times are unavailable. Reference-time integration additionally "
        "checks every traversed native sample in both recordings, so a hidden missing run "
        "between two supported grid endpoints cannot be bridged.",
        "",
        "Fixed intervals are half-open, with the final endpoint included at published "
        "six-decimal precision. Mapping scope membership separately follows E7B’s original "
        "native-time inclusive ±1 ns rule. On each valid adjacent edge inside one reporting "
        "interval, half its elapsed duration is assigned to each endpoint. Edge time is clipped "
        "to interval bounds. No edge crosses a gap, missing sample, backward map step or scope "
        "join. First/last unsupported tails receive no extrapolated duration; isolated samples "
        "have zero weight. Zero weighted contribution at such rows is an integration exclusion, "
        "not a zero residual. Missing residuals remain NaN.",
        "",
        "Policy comparisons intersect sample **and edge** support across C0/C3/C1 for seed 0, "
        "separately per feature and direction. Own coverage and extra common-support exclusions "
        "are retained. Headline eligibility is ≥80% duration coverage. Median, p95 and maximum "
        "are unweighted statistics over positive-duration samples. The maximum’s actual "
        "reference timestamp is exported. Whole-recording weights sum the same fixed intervals. "
        "Body summaries first intersect their four features and then average those four "
        "differences equally at each time; upper angles are elbows/shoulders, lower angles "
        "hips/knees, upper trajectories wrists/elbows, lower trajectories ankles/knees. "
        "Units are never pooled. Relative changes with baseline ≤1e-9 feature units are unavailable.",
        "",
        f'Worked example: **A S3 interval {worked_ordinal+1}, {worked_case["start"]}–{worked_case["end"]} s**. '
        '`findings/worked_calculation.csv` contains the complete interval for all 16 features '
        'and all three conditions, including source frames, original and query values, signed '
        'x/y residuals, validity reasons, common weights and full-precision contributions. '
        'The following are illustrative rows only; the totals below use every row in the interval.',
        "",
        md_table(
            [
                "Feature",
                "C",
                "R frame",
                "R sec",
                "Q sec",
                "Q bracket",
                "alpha",
                "R x",
                "Q x",
                "signed x",
                "difference",
                "w sec",
                "w×difference",
            ],
            example_rows,
        ),
        "",
        md_table(
            [
                "Feature",
                "Condition",
                "Full numerator",
                "Full denominator (s)",
                "Mean / paired delta",
            ],
            calculation_lines,
        ),
        "",
        f"Independent CSV reconstruction verified **{checked} interval-feature-condition means** "
        "against the numerical table (absolute tolerance 1e-10). For the paired C3−C0 result, "
        "both numerators use exactly the same reference-time weights.",
        "",
        "## 4. Full pair results",
        "",
        "All rows below are seed 0 and common support. Per-joint values remain in "
        "`tables/global_summary.csv`; own/common interval detail is in `tables/interval_summary.csv`.",
        "",
    ]
    rows = []
    for direction, label in direction_names.items():
        for feature in FEATURES + [
            "angle:upper",
            "angle:lower",
            "trajectory:upper",
            "trajectory:lower",
        ]:
            data = [lookup[direction, feature, c] for c in CONDITIONS]
            rows.append(
                [
                    label,
                    feature,
                    *[fmt(r["mean_absolute"]) for r in data],
                    fmt(float(data[0]["coverage"]) * 100, 3),
                ]
            )
    lines += [
        md_table(
            [
                "Direction",
                "Feature",
                "C0 mean",
                "C3 mean",
                "C1 mean",
                "Common coverage %",
            ],
            rows,
        ),
        "",
        "## 5. C3 versus C0 and fixed-window control",
        "",
    ]
    rows = []
    for r in policy:
        if r["interval_ordinal"] == "-1" and r["feature"] in [
            "angle:upper",
            "angle:lower",
            "trajectory:upper",
            "trajectory:lower",
        ]:
            rows.append(
                [
                    direction_names[r["direction"]],
                    r["feature"],
                    r["contrast"],
                    fmt(r["delta"]),
                    fmt(float(r["relative_change"]) * 100, 3),
                ]
            )
    lines += [
        md_table(
            [
                "Direction",
                "Feature",
                "Contrast",
                "Signed mean change",
                "Relative change %",
            ],
            rows,
        ),
        "",
        "Positive means the second policy gives a larger observed residual. C1 can give "
        "changes of comparable size without motion-energy boundaries; this control limits "
        "attribution to S3’s motion-derived structure. No test here establishes a better alignment.",
        "",
        "## 6. Interval/joint sensitivity, ranks and excluded support",
        "",
    ]
    for prefix in ["angle:", "trajectory:"]:
        subset = [
            r
            for r in policy
            if r["interval_ordinal"] != "-1"
            and r["feature"] in FEATURES
            and r["feature"].startswith(prefix)
            and r["contrast"] == "C3-C0"
            and r["eligible"] == "True"
        ]
        absolute = np.array([float(r["absolute_delta"]) for r in subset])
        lines += [
            f"{prefix[:-1]}: {len(subset)} eligible paired interval/joint observations. "
            f"Absolute C3−C0 mean-change distribution: median {np.median(absolute):.6f}, "
            f"p95 {np.quantile(absolute,.95):.6f}, max {absolute.max():.6f}. "
            "These quantiles weight each interval/joint equally, not by duration.",
            "",
        ]
        extreme = sorted(subset, key=lambda r: -float(r["absolute_delta"]))[:6]
        lines += [
            md_table(
                ["Direction", "Interval", "Feature", "C0", "C3", "C3−C0", "Coverage %"],
                [
                    [
                        direction_names[r["direction"]],
                        int(r["interval_ordinal"]) + 1,
                        r["feature"],
                        fmt(r["mean_a"]),
                        fmt(r["mean_b"]),
                        fmt(r["delta"]),
                        fmt(100 * float(r["coverage"]), 2),
                    ]
                    for r in extreme
                ],
            ),
            "",
        ]
    coverage_rows = []
    for direction, label in direction_names.items():
        for c in CONDITIONS:
            own = [
                r
                for r in glob
                if r["direction"] == direction
                and r["condition"] == c
                and r["support"] == "own"
                and r["feature"] in FEATURES
            ]
            matched = [
                r
                for r in globals_common
                if r["direction"] == direction
                and r["condition"] == c
                and r["feature"] in FEATURES
            ]
            coverage_rows.append(
                [
                    label,
                    c,
                    fmt(min(float(r["coverage"]) for r in own) * 100, 3),
                    fmt(min(float(r["coverage"]) for r in matched) * 100, 3),
                    fmt(
                        float(own[0]["supported_seconds"])
                        - float(matched[0]["supported_seconds"])
                    ),
                ]
            )
    lines += [
        md_table(
            [
                "Direction",
                "C",
                "Minimum own coverage %",
                "Minimum common coverage %",
                "Additional excluded s (left elbow)",
            ],
            coverage_rows,
        ),
        "",
    ]
    low = [
        r
        for r in common
        if r["condition"] == "C0"
        and r["feature"] == "angle:upper"
        and r["eligible"] != "True"
    ]
    lines += [
        "Low-coverage intervals (retained, excluded from headline extremes): "
        + (
            ", ".join(
                f'{direction_names[r["direction"]]} #{r["interval_number"]} ({100*float(r["coverage"]):.2f}%)'
                for r in low
            )
            if low
            else "none"
        )
        + ".",
        "",
        "Exact exclusion accounting is available as interval duration minus supported seconds, "
        "plus own-to-common excluded duration. Missing sample counts, blocked edge counts, "
        "mapped query spans and validity reasons are retained; boundary tails and scope-join "
        "cuts explain why duration coverage is lower than historical sample-count coverage.",
        "",
    ]
    # Quantify predeclared edge versus interior effects, without treating this as a causal test.
    locrows = []
    for kind in ["angle:", "trajectory:"]:
        for window in ["opening_edge", "interior", "closing_edge"]:
            selected = [
                r
                for r in local
                if r["contrast"] == "C3-C0"
                and r["window"] == window
                and r["feature"] in FEATURES
                and r["feature"].startswith(kind)
                and r["absolute_delta"]
            ]
            vals = [float(r["absolute_delta"]) for r in selected]
            locrows.append(
                [
                    kind[:-1],
                    window,
                    len(vals),
                    fmt(np.median(vals)),
                    fmt(np.quantile(vals, 0.95)),
                ]
            )
    lines += [
        md_table(
            [
                "Feature family",
                "Window",
                "Supported comparisons",
                "Median abs mean-change",
                "p95",
            ],
            locrows,
        ),
        "",
        "Localized windows are 0.5 s at either interval edge; interior excludes those bands. "
        "Only supported windows enter this descriptive table; their own coverage is in "
        "`localized_sensitivity.csv`. Window statistics do not imply independent observations.",
        "",
        "## 7. Three complete-motion cases",
        "",
    ]
    for case in cases:
        label, ordinal = case["cases"], int(case["ordinal"])
        rows = []
        for feature in [
            "angle:upper",
            "angle:lower",
            "trajectory:upper",
            "trajectory:lower",
            "trajectory:right_wrist",
        ]:
            vals = [
                ilookup[ids[0] + "->" + ids[1], ordinal, feature, c] for c in CONDITIONS
            ]
            rows.append(
                [
                    feature,
                    *[fmt(v["mean_absolute"]) for v in vals],
                    fmt(float(vals[0]["coverage"]) * 100, 2),
                ]
            )
        role = {
            "A": "Opening/quiet under within-recording E2 median",
            "B": "Ordinary active middle-third interval, duration-based selection",
            "C": "Historical diagnostic selected by preliminary E8",
        }[label]
        lines += [
            f'### Case {label}: interval {ordinal+1}, {case["start"]}–{case["end"]} s',
            "",
            role + '. '
            f'Interval median E2 energy {float(case["energy"]):.9f}; recording median '
            f'{float(case["threshold"]):.9f} pelvis_scale/s. Energy describes activity, not complexity.',
            "",
            md_table(["Feature", "C0", "C3", "C1", "Common coverage %"], rows),
            "",
            f"Complete curves: `findings/plots/case_{label}_angles.png`, "
            f"`case_{label}_trajectory_residuals.png`, `case_{label}_trajectory_coordinates.png`, "
            f"`case_{label}_mapping_support.png`. Source values and actual mapped query times: "
            f"`findings/case_{label}_full_interval.csv`. Query spans may cross multiple query "
            "S3 intervals; no equal-ordinal segment pairing is claimed.",
            "",
        ]
    hist = next(c for c in cases if c["cases"] == "C")
    hordinal = int(hist["ordinal"])
    hist_rows = []
    for c in CONDITIONS:
        r = ilookup[ids[0] + "->" + ids[1], hordinal, "trajectory:right_wrist", c]
        rank = next(
            x[c + "_rank"]
            for x in ranks
            if x["direction"] == ids[0] + "->" + ids[1]
            and x["feature"] == "trajectory:right_wrist"
            and x["interval_number"] == hordinal + 1
        )
        hist_rows.append(
            [
                c,
                fmt(r["mean_absolute"]),
                fmt(r["maximum"]),
                fmt(r["maximum_at_seconds"]),
                rank,
            ]
        )
    lines += [
        md_table(
            [
                "C",
                "Full-interval wrist mean",
                "Maximum",
                "Peak reference s",
                "Wrist interval rank",
            ],
            hist_rows,
        ),
        "",
        "Case C preserves the original historical selection status. The fixed 111.014–113.915 s "
        "inset and its condition contrasts are exported separately, while the case study "
        "covers the full S3 interval. Any extremes listed in section 6 are newly observed "
        "E8B diagnostics, not independently confirmed discoveries.",
        "",
        "## 8. Historical E8 comparison",
        "",
        "Preliminary E8 used A→B, a 10 Hz reference grid, E6 B2 and E7 whole-sequence T1 "
        "seed 2 interpolated to that grid, unweighted means and sliding roughly 3-second "
        "windows. E8B uses E7B’s 5 Hz frame/time grid, local-policy T1 seed 0, fixed S3 "
        "intervals, duration weighting and matched edge/sample support. Therefore C0 is "
        "a control from the same E7B generation, not a numerical replica of preliminary E8. "
        "Historical support percentages were sample based and are not interchangeable "
        "with E8B duration coverage. The historical peak/interval is investigated above "
        "without treating its previous selection as new evidence.",
        "",
        "## 9. Positive, negative and inconclusive results",
        "",
        "- Positive: all available policy comparisons are reproducible on identical "
        "observation support, and full-interval measurements preserve the prominent right-wrist "
        "region for direct inspection. The body-part pattern and local changes are quantified.",
        "- Negative: S3 produces small global downstream changes relative to C0; scope "
        "restriction does not by itself establish a distinct or superior measurement outcome. "
        "C1 also changes local measurements. No quality or correctness advantage follows.",
        "- Inconclusive: full-sequence downstream variation across seeds cannot be measured "
        "from the published artifacts. Upstream mapping-time seed statistics have different "
        "units and cannot be substituted for residual seed sensitivity. Direction differences "
        "are reported separately; neither direction is selected as the preferred answer.",
        "",
        "## 10. Limits and next research question",
        "",
        "Residual stability is compatible with shared alignment bias, projection differences, "
        "pose estimation error and normalization effects. Stable interval ranks do not prove "
        "physical movement differences, semantic correspondence or acceptable technique. "
        "These two demonstrations do not establish generalization. No human annotations "
        "were created by the agent. There was no new training, upstream experiment rerun, "
        "depth work, root/coordination analysis or quality score.",
        "",
        "**Next scientific question:** do human-reviewed corresponding stages across the "
        "complete historical right-wrist interval explain the residual as correspondence "
        "error, projection/pose uncertainty or visible execution variation? Review that "
        "interval before interpreting the residual physically. Completing seed sensitivity "
        "separately requires the original saved full-sequence seed 1/2 maps or explicit "
        "authorization for a bounded upstream re-export; this run did neither.",
        "",
        "## 11. Inventory and reproduction",
        "",
        "- Numerical tables: `tables/interval_summary.csv`, `global_summary.csv`, "
        "`policy_sensitivity.csv`, `localized_sensitivity.csv`, `joins.csv`, "
        "`case_selection.csv`, `sample_trace.csv`, `input_audit.csv`.",
        "- `seed_sensitivity.csv` explicitly has no rows because the necessary maps are absent.",
        "- Worked data: `findings/worked_calculation.csv`; case source data and manifest "
        "beside it. Rank movement: `findings/interval_rank_movement.csv`.",
        "- Plots: full-recording interval overview, policy change overview, four figures "
        "per complete case, and historical wrist inset. Plot values come from the same CSVs.",
        "- Optional RGB/contact-sheet extraction remains separate from numerical completion. "
        "No hardware-accelerated media encoding was used.",
        "- CPU-only: one numerical process, two compute threads, Arrow I/O pool one; "
        "`CUDA_VISIBLE_DEVICES=-1`. Existing environment reused without package changes. "
        "No action targeted OCR/YOLO jobs or their controlling task.",
        "",
        "Reproduce in PowerShell from this worktree:",
        "",
        "```powershell",
        ".\\scripts\\run_e8b.ps1 -DataRoot D:\\TaiChi_Motion_Experiment",
        f'.\\scripts\\run_e8b.ps1 -ReportOnly -Generation "{g.root}"',
        "```",
        "",
        "The report renderer first checks the numerical artifact hashes and reconstructs "
        "every per-feature interval mean. Reports/plots have a separate SHA-256 inventory "
        "so the immutable numerical generation is not rewritten. Generated results and "
        "findings remain uncommitted; no push was performed.",
        "",
    ]
    vr = next(
        r
        for r in grouped[ids[0], worked_ordinal, "C0", "trajectory:right_wrist"]
        if float(r["common_weight_seconds"]) > 0
    )
    lines += [
        "",
        "### Numerical vector trace",
        "",
        f"At A frame {vr['source_frame']} under C0, p_R=({fmt(vr['reference_x'],9)}, "
        f"{fmt(vr['reference_y'],9)}) and p_Q=({fmt(vr['query_x'],9)}, {fmt(vr['query_y'],9)}). "
        f"The signed vector is ({fmt(vr['signed_residual_x'],9)}, {fmt(vr['signed_residual_y'],9)}); "
        f"sqrt(dx²+dy²)={fmt(vr['difference'],9)} pelvis_scale. This row contributes "
        f"{fmt(vr['common_weight_seconds'],9)} × {fmt(vr['difference'],9)} = "
        f"{fmt(vr['weighted_contribution'],9)} to the full numerator, not the entire interval mean.",
        "",
    ]
    supplement = out / "saved_evidence_supplement.md"
    if supplement.is_file():
        lines += [supplement.read_text(encoding="utf-8")]
    # Save numerical findings BEFORE plotting or optional media work.
    text = "\n".join(lines)
    (out / "findings.md").write_text(text, encoding="utf-8")
    (code_root / "docs/experiment_08b_segment_motion_findings.md").write_text(
        text, encoding="utf-8"
    )
    print("Numerical findings saved; rendering case curves", flush=True)
    render_plots(plots, grouped, cases, common, policy, ids)
    inventory = {
        str(p.relative_to(out)): file_sha256(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "inventory.json"
    }
    (out / "inventory.json").write_text(
        json.dumps(
            dict(
                numerical_token=g.generation_token,
                report_code_commit=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=code_root, text=True
                ).strip(),
                reconstructed_means=checked,
                artifacts=inventory,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Report complete:", out / "findings.md", flush=True)


def render_plots(plots, grouped, cases, common, policy, ids):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"C0": "#2864b4", "C3": "#cb4b16", "C1": "#25854b"}

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(plots / name, dpi=140)
        plt.close(fig)

    def series(rid, ordinal, c, feature, field):
        return np.array([float(r[field]) for r in grouped[rid, ordinal, c, feature]])

    def draw_line(ax, rows, field, *, label, colour, style="-"):
        t = np.array([float(r["reference_seconds"]) for r in rows])
        y = np.array([float(r[field]) for r in rows])
        # Separate line pieces at zero-weight samples and blocked common edges.
        valid = np.array([float(r["common_weight_seconds"]) > 0 for r in rows])
        edge = np.array([r["common_edge_after"] == "True" for r in rows])
        starts = [0] + [
            i + 1
            for i in range(len(rows) - 1)
            if not edge[i] or not valid[i] or not valid[i + 1]
        ]
        for k, (a, b) in enumerate(zip(starts, starts[1:] + [len(rows)])):
            ax.plot(
                t[a:b],
                np.where(valid[a:b], y[a:b], np.nan),
                style,
                color=colour,
                lw=0.9,
                label=label if k == 0 else None,
            )

    for case in cases:
        label, ordinal = case["cases"], int(case["ordinal"])
        title = f'Case {label}: A S3 #{ordinal+1}, {float(case["start"]):.3f}–{float(case["end"]):.3f} s; seed 0'
        fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
        for ax, feature in zip(axes.flat, FEATURES[:8]):
            rows = grouped[ids[0], ordinal, "C0", feature]
            draw_line(ax, rows, "reference_x", label="Reference", colour="#222222")
            for c in CONDITIONS:
                draw_line(
                    ax,
                    grouped[ids[0], ordinal, c, feature],
                    "query_x",
                    label=c + " mapped query",
                    colour=colours[c],
                )
            ax.set_title(feature)
            ax.set_ylabel("projected degrees")
            ax.grid(alpha=0.2)
        axes.flat[0].legend(fontsize=7)
        for ax in axes[-1]:
            ax.set_xlabel("actual reference seconds")
        fig.suptitle(title + " — projected angle values")
        save(fig, f"case_{label}_angles.png")
        fig, axes = plt.subplots(4, 2, figsize=(13, 12), sharex=True)
        for ax, feature in zip(axes.flat, FEATURES[8:]):
            for c in CONDITIONS:
                draw_line(
                    ax,
                    grouped[ids[0], ordinal, c, feature],
                    "difference",
                    label=c,
                    colour=colours[c],
                )
            ax.set_title(feature)
            ax.set_ylabel("residual pelvis_scale")
            ax.grid(alpha=0.2)
        axes.flat[0].legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("actual reference seconds")
        fig.suptitle(title + " — complete trajectory residual curves")
        save(fig, f"case_{label}_trajectory_residuals.png")
        fig, axes = plt.subplots(8, 2, figsize=(13, 20), sharex=True)
        for k, feature in enumerate(FEATURES[8:]):
            for axis, component in enumerate(["x", "y"]):
                ax = axes[k, axis]
                draw_line(
                    ax,
                    grouped[ids[0], ordinal, "C0", feature],
                    "reference_" + component,
                    label="Reference",
                    colour="#222222",
                )
                for c in CONDITIONS:
                    draw_line(
                        ax,
                        grouped[ids[0], ordinal, c, feature],
                        "query_" + component,
                        label=c,
                        colour=colours[c],
                    )
                ax.set_title(feature + " " + component)
                ax.set_ylabel("pelvis_scale")
                ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("actual reference seconds")
        fig.suptitle(title + " — native feature values sampled at saved mapped times")
        save(fig, f"case_{label}_trajectory_coordinates.png")
        fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        for c in CONDITIONS:
            rows = grouped[ids[0], ordinal, c, "trajectory:right_wrist"]
            draw_line(axes[0], rows, "mapped_query_seconds", label=c, colour=colours[c])
            t = np.array([float(r["reference_seconds"]) for r in rows])
            axes[1].step(
                t,
                [float(r["own_weight_seconds"]) for r in rows],
                where="mid",
                label=c + " own",
                color=colours[c],
                alpha=0.75,
            )
        axes[1].step(
            t,
            [float(r["common_weight_seconds"]) for r in rows],
            where="mid",
            label="common",
            color="black",
            ls="--",
        )
        axes[0].set_ylabel("mapped query seconds")
        axes[0].legend()
        axes[1].set_ylabel("nodal duration weight (s)")
        axes[1].legend(ncol=4)
        axes[1].set_xlabel("actual reference seconds")
        fig.suptitle(
            title
            + " — saved mapping and right-wrist support; no interpolation across joins"
        )
        save(fig, f"case_{label}_mapping_support.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for i, rid in enumerate(ids):
        direction = rid + "->" + ids[1 - i]
        for j, feature in enumerate(["angle:upper", "trajectory:upper"]):
            ax = axes[i, j]
            for c in CONDITIONS:
                rows = [
                    r
                    for r in common
                    if r["direction"] == direction
                    and r["condition"] == c
                    and r["feature"] == feature
                ]
                ax.plot(
                    [int(r["interval_number"]) for r in rows],
                    [float(r["mean_absolute"]) for r in rows],
                    ".-",
                    label=c,
                )
            for r in rows:
                if r["eligible"] != "True":
                    x = int(r["interval_number"])
                    ax.axvspan(
                        x - 0.3,
                        x + 0.3,
                        color="gray",
                        alpha=0.25,
                        label="<80% coverage",
                    )
            ax.set_title(("A→B" if i == 0 else "B→A") + " " + feature)
            ax.set_xlabel("fixed S3 interval number")
            ax.set_ylabel("degrees" if j == 0 else "pelvis_scale")
            ax.legend()
            ax.grid(alpha=0.2)
    save(fig, "whole_recording_intervals.png")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for i, rid in enumerate(ids):
        direction = rid + "->" + ids[1 - i]
        for j, feature in enumerate(["angle:upper", "trajectory:upper"]):
            ax = axes[i, j]
            for contrast in ["C3-C0", "C1-C0", "C1-C3"]:
                rows = [
                    r
                    for r in policy
                    if r["direction"] == direction
                    and r["feature"] == feature
                    and r["contrast"] == contrast
                    and r["interval_ordinal"] != "-1"
                ]
                ax.plot(
                    [int(r["interval_ordinal"]) + 1 for r in rows],
                    [float(r["delta"]) for r in rows],
                    ".-",
                    label=contrast,
                )
            for r in rows:
                if r["eligible"] != "True":
                    x = int(r["interval_ordinal"]) + 1
                    ax.axvspan(
                        x - 0.3,
                        x + 0.3,
                        color="gray",
                        alpha=0.25,
                        label="<80% coverage",
                    )
            ax.axhline(0, color="black", lw=0.5)
            ax.set_title(("A→B" if i == 0 else "B→A") + " " + feature)
            ax.set_xlabel("fixed S3 interval number")
            ax.set_ylabel("degrees" if j == 0 else "pelvis_scale")
            ax.legend()
            ax.grid(alpha=0.2)
    save(fig, "policy_interval_changes.png")
    ordinal = int(next(c for c in cases if c["cases"] == "C")["ordinal"])
    fig, ax = plt.subplots(figsize=(11, 4))
    for c in CONDITIONS:
        draw_line(
            ax,
            grouped[ids[0], ordinal, c, "trajectory:right_wrist"],
            "difference",
            label=c,
            colour=colours[c],
        )
    ax.axvspan(
        111.014, 113.915, color="gray", alpha=0.12, label="historical selected window"
    )
    ax.set_title(
        "Historical right wrist: full S3 interval with fixed inset band; seed 0"
    )
    ax.set_xlabel("reference seconds")
    ax.set_ylabel("residual pelvis_scale")
    ax.legend()
    ax.grid(alpha=0.2)
    save(fig, "historical_right_wrist.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    args = parser.parse_args()
    render(args.generation.resolve(), args.code_root.resolve())
