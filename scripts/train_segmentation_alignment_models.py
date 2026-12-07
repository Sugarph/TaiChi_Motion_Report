"""Fit original three seeds once and preserve hash-checked frozen inference."""

from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import torch
from taichi_motion.analysis.representation_authority import (
    accept_conditioning_authority,
)
from taichi_motion.alignment.features import build_sequence_features
from taichi_motion.alignment.tcc import (
    TCC_CONFIG,
    encoder_input,
    train_tcc,
    collapse_diagnostics,
)
from taichi_motion.alignment.tcc_checkpoint import (
    save_frozen_encoder,
    load_frozen_encoder,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/segmentation_alignment/models_20261021"
REPORT = ROOT / "reports/segmentation_alignment/20261021_checkpoint3"


def main():
    if OUT.exists() or REPORT.exists():
        raise FileExistsError("preserve existing training realization")
    torch.set_num_threads(6)
    authority = accept_conditioning_authority(
        ROOT
        / "reports/pose_conditioning/generations/20260812T081953.293023Z-pose-conditioning/pose_conditioning.json",
        ROOT,
    )
    records = sorted(authority.recordings, key=lambda x: x.recording_id)
    seqs = [
        build_sequence_features(
            x.recording_id, x.table_path, variant="normalized_image_w9", hz=5
        )
        for x in records
    ]
    files = [
        Path(__file__),
        *(ROOT / "src/taichi_motion/alignment").glob("*.py"),
        *(x.table_path for x in records),
    ]
    hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    metadata = dict(
        source_hashes=hashes,
        conditioning_token=authority.generation_token,
        torch=torch.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        threads=6,
        fitting_recordings=[s.recording_id for s in seqs],
        selection="all seeds retained, no new-pair fitting",
    )
    rows = []
    for seed in (0, 1, 2):
        run = train_tcc(
            [(s.recording_id, encoder_input(s.values, s.support)) for s in seqs],
            seed=seed,
            device="cpu",
            log=lambda x: print(x, flush=True),
        )
        folder = OUT / f"seed{seed}"
        manifest = save_frozen_encoder(
            run, TCC_CONFIG, seqs[0], folder, metadata=metadata
        )
        model = load_frozen_encoder(folder)
        with np.load(
            ROOT / f"outputs/tcc_checkpoints/tcc_embeddings_seed{seed}.npz",
            allow_pickle=False,
        ) as old:
            for s in seqs:
                z = model.encode(s)
                assert np.array_equal(z, run.embeddings[s.recording_id])
                delta = np.abs(z - old[s.recording_id])
                rows.append(
                    dict(
                        seed=seed,
                        recording=s.recording_id,
                        training_seconds=run.seconds,
                        final_loss=run.final_loss,
                        reload_max_abs=0.0,
                        cached_max_abs=float(delta.max()),
                        cached_mean_abs=float(delta.mean()),
                        weights_sha256=manifest["weights_sha256"],
                        collapse=collapse_diagnostics(z),
                    )
                )
        np.savez_compressed(folder / "training_embeddings.npz", **run.embeddings)
        (folder / "training_history.json").write_text(
            json.dumps(
                dict(
                    loss=run.losses,
                    cycle_error=run.cycle_errors,
                    variance=run.variances,
                )
            ),
            encoding="utf-8",
        )
    assert hashes == {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    REPORT.mkdir(parents=True)
    (REPORT / "verification.json").write_text(
        json.dumps(dict(metadata=metadata, rows=rows), indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
