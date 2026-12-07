"""Hash-checked, schema-bound frozen TCC inference (no training on new clips)."""

from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import numpy as np

from .tcc import PoseEncoder, TccConfig, encoder_input, _torch

SCHEMA = "frozen-tcc-v1"


def feature_schema(sequence):
    return dict(
        feature_version=sequence.feature_version,
        labels=list(sequence.labels),
        coordinate_space=sequence.coordinate_space,
        feature_dimension=sequence.values.shape[1],
    )


@dataclass
class FrozenEncoder:
    encoder: PoseEncoder
    manifest: dict
    device: str

    def encode(self, sequence):
        if feature_schema(sequence) != self.manifest["feature_schema"]:
            raise ValueError("feature schema differs from the training representation")
        if sequence.values.shape != sequence.support.shape or not len(sequence):
            raise ValueError("nonempty values and support must share a grid")
        if np.any(np.diff(sequence.timestamps_ns) <= 0):
            raise ValueError("inference requires increasing timestamps")
        if len(sequence) > 2:
            step = float(np.median(np.diff(sequence.seconds)))
            expected = 1 / self.encoder.config.sample_hz
            if not 0.75 * expected <= step <= 1.25 * expected:
                raise ValueError("sequence must be sampled on the frozen encoder rate")
        inputs = encoder_input(sequence.values, sequence.support)
        if not np.isfinite(inputs).all():
            raise ValueError("encoder inputs must be finite after masking")
        torch = _torch()
        with torch.no_grad():
            return (
                self.encoder(
                    torch.tensor(inputs, dtype=torch.float32, device=self.device)
                )
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    def state_arrays(self):
        return {
            name: value.detach().cpu().numpy().copy()
            for name, value in self.encoder.module.state_dict().items()
        }


def save_frozen_encoder(run, config, reference, output, *, metadata):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if not run.encoder_state or run.input_dimension != 2 * reference.values.shape[1]:
        raise ValueError("training run lacks compatible final encoder state")
    manifest = dict(
        schema=SCHEMA,
        seed=run.seed,
        config=asdict(config),
        input_dimension=run.input_dimension,
        feature_schema=feature_schema(reference),
        metadata=metadata,
        inference="whole sequence; eval mode; no refit; GroupNorm uses current sequence statistics",
    )
    json.dumps(manifest, allow_nan=False)  # validate metadata before creating files
    output.mkdir(parents=True)
    np.savez_compressed(output / "weights.npz", **run.encoder_state)
    manifest["weights_sha256"] = hashlib.sha256(
        (output / "weights.npz").read_bytes()
    ).hexdigest()
    (output / "model.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest


def load_frozen_encoder(folder, *, device="cpu"):
    folder = Path(folder)
    manifest = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        raise ValueError("unknown frozen model schema")
    if (
        hashlib.sha256((folder / "weights.npz").read_bytes()).hexdigest()
        != manifest["weights_sha256"]
    ):
        raise ValueError("frozen weight hash mismatch")
    config = dict(manifest["config"])
    for name in ("dilations", "seeds"):
        config[name] = tuple(config[name])
    config = TccConfig(**config)
    encoder = PoseEncoder(manifest["input_dimension"], config)
    torch = _torch()
    with np.load(folder / "weights.npz", allow_pickle=False) as data:
        state = {name: torch.from_numpy(data[name].copy()) for name in data.files}
    encoder.module.load_state_dict(state, strict=True)
    encoder.module.to(device).eval()
    for parameter in encoder.module.parameters():
        parameter.requires_grad_(False)
    return FrozenEncoder(encoder, manifest, device)
