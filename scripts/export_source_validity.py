"""Publish qualified current-packet reports; never recompute or overwrite frozen evidence."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "reports/source_validity/20261106"
OUT = ROOT / "reports/source_validity/20261106_integration"


def verify_manifest(manifest, root=ROOT):
    data = json.loads(Path(manifest).read_text())
    hashes = data.get("sha256", data.get("files", {}))
    if not hashes:
        raise ValueError("Evidence manifest is empty")
    for name, expected in hashes.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Evidence hash mismatch: {name}")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def identity(row):
    return row["case_id"], row["segment"], row["component"]


def build_packet():
    verify_manifest(EVIDENCE / "artifact_manifest.json")
    verify_manifest(ROOT / "reports/video_integrity/20261106_working/artifact_manifest.json")
    selected = lambda row: row["scenario"] == "confirmed" and float(row["window"]) == 2
    episodes = {}
    for row in read_csv(EVIDENCE / "retained_episodes.csv"):
        if selected(row):
            episodes.setdefault(identity(row), []).append(row)
    statuses = {}
    for row in read_csv(EVIDENCE / "center_validity.csv"):
        if selected(row):
            counts = statuses.setdefault(identity(row), {})
            status = row["source_status"]
            counts[status] = counts.get(status, 0) + 1
    reports = {}
    for row in read_csv(EVIDENCE / "component_impact.csv"):
        if not selected(row):
            continue
        key = identity(row)
        report = {k: row[k] for k in ("case_id", "segment", "component")}
        for k in ("original_seconds", "source_cut_removed_seconds", "source_unknown_removed_seconds", "fragmentation_loss_seconds", "retained_seconds"):
            report[k] = float(row[k])
        report.update(episodes=episodes.get(key, []), center_status_counts=statuses[key],
                      assessment_score=None, matching_status="not_verified_by_source_validity",
                      output_status="retained_reference_relative_difference" if report["retained_seconds"] else "no_reportable_feedback_not_a_good_score")
        total = sum(float(e["end"]) - float(e["start"]) for e in report["episodes"])
        if abs(total - report["retained_seconds"]) > 1e-7:
            raise ValueError(f"Episode duration mismatch: {key}")
        reports[key] = report
    context = {r["case_id"]: r for r in read_csv(ROOT / "reports/video_integrity/20261106_working/review_case_exposure.csv") if r["scenario"] == "confirmed"}
    expanded_context = {r["case_id"]: r for r in read_csv(ROOT / "reports/video_integrity/20261106_working/review_case_exposure.csv") if r["scenario"] == "expanded"}
    reviews = {}
    for row in read_csv(EVIDENCE / "review_case_impact.csv"):
        if selected(row):
            reviews[row["review_case"]] = {"report": reports[identity(row)], "context_cuts": context[row["review_case"]], "sensitivity_context": expanded_context[row["review_case"]]}
    return {"schema": "taichi-source-qualified-report-v1", "policy_id": "source-aware-20261106-confirmed-2s",
            "evidence_manifest_sha256": hashlib.sha256((EVIDENCE / "artifact_manifest.json").read_bytes()).hexdigest(),
            "exporter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "window_seconds": 2, "scenario": "confirmed", "method_frozen": False,
            "scope": "Current four recordings and fixed maps only; source-clear does not prove correct alignment or technique.",
            "reasons": {"cut": "Source discontinuity in required preprocessing/window support",
                        "unknown": "Insufficient source or mapping support",
                        "fragmentation": "Remaining run shorter than 0.6 seconds",
                        "other": "Original reporter exclusions remain; no new acceptance"},
            "sensitivity_evidence": "../20261106/summary.csv",
            "reports": list(reports.values()), "review_cases": reviews}


def main():
    packet = build_packet()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qualified_report.json").write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")
    view = {k: v for k, v in packet.items() if k != "reports"}
    (ROOT / "tools/matching_review/validity.js").write_text("window.SOURCE_VALIDITY = " + json.dumps(view, indent=2) + ";\n", encoding="utf-8")
    print(f"Exported {len(packet['reports'])} reports and {len(packet['review_cases'])} review cases")


if __name__ == "__main__":
    main()
