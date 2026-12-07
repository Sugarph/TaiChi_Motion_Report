"""Verify P02 extraction lineage and observation support before method scores."""

import json
from pathlib import Path
import numpy as np
from scripts.run_segmentation_alignment_study import ROOT, REPORT, P02, sha, save_json
from scripts.w1_mp4_trial import validate_conditioning
from taichi_motion.analysis.motion_features import read_variant_frames
from taichi_motion.alignment.features import build_sequence_features


def main():
    assert (REPORT / "development_verification.json").exists()
    assert (REPORT / "development_coverage.json").exists()
    screen = json.loads((REPORT / "P02_screening.json").read_text())
    rows = []
    hashes = {}
    for rid in P02:
        folder = ROOT / f"outputs/segmentation_alignment/P02/{rid}"
        extraction = json.loads((folder / "extraction.json").read_text())
        conditioning = json.loads((folder / "conditioning.json").read_text())
        table = folder / "conditioning" / rid / "conditioned_pose.parquet"
        source = ROOT / Path(extraction["source_path"])
        assert sha(source) == extraction["source_sha256"] == screen["raw_sha256"][rid]
        assert sha(folder / "raw_pose.parquet") == extraction["table"]["sha256"]
        validate_conditioning(
            conditioning, extraction, sha(table), sha(folder / "extraction.json")
        )
        frames, ns, xy, available, space = read_variant_frames(
            table, variant="normalized_image_w9"
        )
        np.testing.assert_array_equal(frames, np.arange(extraction["frames"]))
        np.testing.assert_array_equal(ns, extraction["timing"]["timestamps_ns"])
        assert np.all(np.diff(ns) > 0)
        seq = build_sequence_features(rid, table, hz=5)
        assert len(seq) >= 2 and seq.usable.sum() >= 2
        missing = np.flatnonzero(~seq.usable)
        rows.append(
            dict(
                recording_id=rid,
                native_frames=len(frames),
                native_duration_seconds=float((ns[-1] - ns[0]) / 1e9),
                grid_points=len(seq),
                usable_grid_points=int(seq.usable.sum()),
                usable_grid_fraction=float(seq.usable.mean()),
                unusable_grid_seconds=seq.seconds[missing].tolist(),
                coordinate_space=space,
                tracking_status_counts=extraction["tracking_status_counts"],
                extraction_seconds=extraction["elapsed_seconds"],
                eligibility="computationally usable; complete domains retained; no correspondence/technique labels",
            )
        )
        for p in [
            source,
            table,
            folder / "raw_pose.parquet",
            folder / "extraction.json",
            folder / "conditioning.json",
        ]:
            hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    save_json(
        REPORT / "P02_inputs.json",
        dict(
            recordings=rows,
            hashes=hashes,
            screen_sha256=sha(REPORT / "P02_screening.json"),
            script_sha256=sha(Path(__file__)),
            before_alignment_scores=not (REPORT / "P02_reserved").exists(),
        ),
    )
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
