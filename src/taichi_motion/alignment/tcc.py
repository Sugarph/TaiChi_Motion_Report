"""Experiment 7 -- a compact pose-based adaptation of cycle-consistency learning.

The question is narrow: does a learned temporal encoder add correspondence that
Experiment 6's transparent baselines do not already provide?  Everything below
is built to make a negative answer as easy to reach as a positive one.

Three properties of the setup deserve stating up front, because they bound what
any result here can mean.

**This is a transductive two-sequence feasibility study.** Both recordings are
seen during fitting.  There is no held-out sequence, so nothing measured here
is evidence of generalization, and adjacent frames of one performance are not
independent demonstrations of it.

**The encoder is never told which recording a frame came from**, nor its
absolute timestamp, nor how far through the performance it is.  Any of those
would let the network solve cycle-consistency by reading a clock instead of
looking at the pose -- and it would still report a low loss.

**Low loss is not the result.** Cycle-back regression has a trivial solution:
collapse every embedding to one point, at which cycling back becomes a
uniform distribution and the variance term is all that remains. The
diagnostics below exist to detect exactly that, and they are reported whether
or not they are flattering.

The loss follows Dwibedi et al.'s cycle-back regression: soft-nearest-neighbour
into the other sequence, cycle back, and penalise the squared temporal return
error normalised by the returned distribution's variance, plus a log-variance
regulariser that stops the network from buying a low penalty with an
enormous variance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "EMBEDDING_DIMENSION",
    "TCC_CONFIG",
    "TccConfig",
    "PoseEncoder",
    "collapse_diagnostics",
    "cycle_back_regression_loss",
    "encoder_input",
    "soft_nearest_neighbour",
    "train_tcc",
]

EMBEDDING_DIMENSION = 32


@dataclass(frozen=True)
class TccConfig:
    """Every training choice, frozen before the final comparison was run."""

    #: Training and inference rate.  Lower than the 10 Hz alignment grid so a
    #: full sequence pair fits comfortably in one optimisation step.
    sample_hz: float = 5.0
    #: Temporal context in *seconds*.  The convolution stack is sized from this
    #: rather than from a kernel width, so the context stays interpretable.
    context_seconds: float = 5.8
    hidden_dimension: int = 64
    embedding_dimension: int = EMBEDDING_DIMENSION
    kernel_size: int = 5
    dilations: tuple[int, ...] = (1, 2, 4)
    #: Softmax temperature for both the forward and the cycle-back match.
    temperature: float = 0.1
    #: Weight on the log-variance regulariser.
    variance_weight: float = 0.001
    steps: int = 1500
    learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    #: Frames sampled from each sequence per optimisation step.  Sampling keeps
    #: the two-sequence problem stochastic instead of one repeated example.
    frames_per_step: int = 200
    seeds: tuple[int, ...] = (0, 1, 2)
    variance_floor: float = 1e-6
    gradient_clip: float = 5.0

    @property
    def receptive_field_frames(self) -> int:
        span = 1
        for dilation in self.dilations:
            span += (self.kernel_size - 1) * dilation
        return span

    @property
    def receptive_field_seconds(self) -> float:
        return self.receptive_field_frames / self.sample_hz

    def as_mapping(self) -> dict[str, object]:
        return {
            "context_seconds": self.context_seconds,
            "dilations": list(self.dilations),
            "embedding_dimension": self.embedding_dimension,
            "frames_per_step": self.frames_per_step,
            "gradient_clip": self.gradient_clip,
            "hidden_dimension": self.hidden_dimension,
            "kernel_size": self.kernel_size,
            "learning_rate": self.learning_rate,
            "receptive_field_frames": self.receptive_field_frames,
            "receptive_field_seconds": round(self.receptive_field_seconds, 4),
            "sample_hz": self.sample_hz,
            "seeds": list(self.seeds),
            "steps": self.steps,
            "temperature": self.temperature,
            "variance_floor": self.variance_floor,
            "variance_weight": self.variance_weight,
            "weight_decay": self.weight_decay,
        }


TCC_CONFIG = TccConfig()


def encoder_input(values: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Stack filled features with their explicit availability mask.

    Unsupported dimensions are zero-filled *and* flagged.  Passing the mask as
    its own channel lets the encoder distinguish "this joint is at the origin"
    from "this joint was not observed", which a zero-filled feature alone
    cannot express.
    """

    filled = np.where(support, np.nan_to_num(values, nan=0.0), 0.0)
    return np.concatenate([filled, support.astype(np.float64)], axis=1)


def _torch():
    try:
        import torch
    except ModuleNotFoundError as error:  # pragma: no cover - environment gate
        raise ModuleNotFoundError(
            "Experiment 7 needs the optional 'tcc' extra: pip install -e '.[tcc]'"
        ) from error
    return torch


class PoseEncoder:
    """Frame projection, dilated temporal convolutions, embedding projection.

    Deliberately small.  A Transformer or ST-GCN is not justified until the
    simple encoder shows a specific failure that more capacity would fix; with
    two sequences, extra capacity mostly buys a better memorisation of them.
    """

    def __init__(self, input_dimension: int, config: TccConfig = TCC_CONFIG):
        torch = _torch()
        nn = torch.nn

        class _Module(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.project = nn.Sequential(
                    nn.Linear(input_dimension, config.hidden_dimension),
                    nn.ReLU(),
                )
                blocks = []
                padding_kind = (config.kernel_size - 1) // 2
                for dilation in config.dilations:
                    blocks.append(
                        nn.Conv1d(
                            config.hidden_dimension,
                            config.hidden_dimension,
                            kernel_size=config.kernel_size,
                            dilation=dilation,
                            padding=padding_kind * dilation,
                        )
                    )
                    # GroupNorm rather than BatchNorm: with two sequences a
                    # batch statistic is a statistic over almost nothing.
                    blocks.append(nn.GroupNorm(8, config.hidden_dimension))
                    blocks.append(nn.ReLU())
                self.temporal = nn.Sequential(*blocks)
                self.embed = nn.Linear(config.hidden_dimension, config.embedding_dimension)

            def forward(self, sequence):  # (time, features)
                hidden = self.project(sequence)  # (time, hidden)
                hidden = self.temporal(hidden.T.unsqueeze(0)).squeeze(0).T
                return self.embed(hidden)  # (time, embedding)

        self.module = _Module()
        self.config = config
        self.input_dimension = input_dimension

    def __call__(self, sequence):
        return self.module(sequence)


def soft_nearest_neighbour(source, target, temperature: float):
    """Attention-weighted point in ``target`` for each row of ``source``.

    Uses ``cdist`` and a stabilised softmax; the logits are negative squared
    distances over the temperature, so the largest logit is zero by
    construction and no separate max-subtraction is needed for safety.
    """

    torch = _torch()
    squared = torch.cdist(source, target) ** 2
    weights = torch.softmax(-squared / temperature, dim=1)
    return weights @ target, weights


def cycle_back_regression_loss(
    embedded_u,
    embedded_v,
    *,
    temperature: float = TCC_CONFIG.temperature,
    variance_weight: float = TCC_CONFIG.variance_weight,
    variance_floor: float = TCC_CONFIG.variance_floor,
):
    """Cycle U -> V -> U and penalise the temporal return error.

    Positions are normalised to [0, 1] along the sequence so the penalty means
    the same thing for sequences of different length, and so the variance
    regulariser is not silently scaled by how many frames were sampled.
    """

    torch = _torch()
    count = embedded_u.shape[0]
    positions = torch.linspace(
        0.0, 1.0, count, dtype=embedded_u.dtype, device=embedded_u.device
    )

    soft_v, forward_weights = soft_nearest_neighbour(embedded_u, embedded_v, temperature)
    _back, back_weights = soft_nearest_neighbour(soft_v, embedded_u, temperature)

    predicted = back_weights @ positions
    spread = back_weights @ (positions**2) - predicted**2
    spread = torch.clamp(spread, min=variance_floor)

    error = (positions - predicted) ** 2
    # Dividing by the variance makes a confident wrong answer expensive and a
    # hedged one cheap; the log term stops the network from simply hedging.
    loss = (error / spread + variance_weight * torch.log(spread)).mean()
    return loss, {
        "cycle_error": float(torch.sqrt(error.mean()).detach()),
        "mean_variance": float(spread.mean().detach()),
        "forward_entropy": float(_entropy(forward_weights).detach()),
        "backward_entropy": float(_entropy(back_weights).detach()),
    }


def _entropy(weights):
    torch = _torch()
    safe = torch.clamp(weights, min=1e-12)
    return (-(safe * torch.log(safe)).sum(dim=1)).mean()


def collapse_diagnostics(embeddings: np.ndarray) -> dict[str, float]:
    """Evidence about whether the encoder learned anything but a constant.

    Two *different* failures need two different numbers, and conflating them
    would make a collapsed encoder look healthy:

    ``normalised_spread``
        Variation relative to the embedding's own scale.  This is the collapse
        detector.  It goes to zero when every frame lands on the same point.

    ``participation_ratio``
        The effective number of dimensions the variation occupies.  It
        describes the *shape* of the variance spectrum, not its size, so it is
        only meaningful once ``normalised_spread`` says there is variation to
        describe -- a fully collapsed encoder whose residue is numerical noise
        scores a perfect full-rank participation ratio, because isotropic noise
        spans every dimension equally.
    """

    if embeddings.size == 0:
        return {}
    centred = embeddings - embeddings.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centred, compute_uv=False)
    energy = singular**2
    total = float(energy.sum())
    participation = float(total**2 / np.maximum((energy**2).sum(), 1e-30)) if total > 0 else 0.0

    norms = np.linalg.norm(embeddings, axis=1)
    variance = float(centred.var(axis=0).sum())
    scale = float((norms**2).mean())
    sample = embeddings[:: max(embeddings.shape[0] // 400, 1)]
    pairwise = np.linalg.norm(sample[:, None, :] - sample[None, :, :], axis=2)
    upper = pairwise[np.triu_indices(sample.shape[0], k=1)]

    return {
        "embedding_dimensions": float(embeddings.shape[1]),
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std()),
        "total_variance": variance,
        "normalised_spread": float(variance / scale) if scale > 0 else 0.0,
        "participation_ratio": participation,
        "top_singular_fraction": float(energy[0] / total) if total > 0 else float("nan"),
        "mean_pairwise_distance": float(upper.mean()) if upper.size else float("nan"),
        "min_pairwise_distance": float(upper.min()) if upper.size else float("nan"),
    }


@dataclass
class TrainingRun:
    """One seed's fitted encoder and its history."""

    seed: int
    losses: list[float] = field(default_factory=list)
    cycle_errors: list[float] = field(default_factory=list)
    forward_entropies: list[float] = field(default_factory=list)
    variances: list[float] = field(default_factory=list)
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)
    seconds: float = 0.0
    device: str = "cpu"
    final_loss: float = float("nan")
    final_cycle_error: float = float("nan")
    #: Final inference state, copied after fitting; no optimiser or pickle payload.
    encoder_state: dict[str, np.ndarray] = field(default_factory=dict)
    input_dimension: int = 0


def train_tcc(
    sequences: Sequence[tuple[str, np.ndarray]],
    *,
    seed: int,
    config: TccConfig = TCC_CONFIG,
    device: str | None = None,
    log=None,
) -> TrainingRun:
    """Fit one encoder over both sequences and return its embeddings.

    ``sequences`` is ``[(recording_id, inputs)]`` where ``inputs`` is
    ``(time, features)`` already stacked with its availability mask.
    """

    torch = _torch()
    import time as _time

    if len(sequences) != 2:
        raise ValueError("cycle-consistency training needs exactly two sequences")

    chosen = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np_random = np.random.default_rng(seed)

    tensors = {
        name: torch.tensor(values, dtype=torch.float32, device=chosen)
        for name, values in sequences
    }
    names = [name for name, _values in sequences]
    encoder = PoseEncoder(sequences[0][1].shape[1], config)
    encoder.module.to(chosen)
    optimiser = torch.optim.Adam(
        encoder.module.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    run = TrainingRun(seed=seed, device=chosen)
    started = _time.monotonic()
    encoder.module.train()

    for step in range(config.steps):
        optimiser.zero_grad(set_to_none=True)
        # Embed the whole sequence so every frame keeps its true temporal
        # neighbourhood, then subsample *after* encoding.  Subsampling first
        # would hand the convolutions a sequence with holes in it.
        embedded = {name: encoder(tensors[name]) for name in names}

        total = 0.0
        record: dict[str, float] = {}
        for first, second in ((names[0], names[1]), (names[1], names[0])):
            length = embedded[first].shape[0]
            take = min(config.frames_per_step, length)
            picked = np.sort(np_random.choice(length, size=take, replace=False))
            index = torch.tensor(picked, dtype=torch.long, device=chosen)
            loss, stats = cycle_back_regression_loss(
                embedded[first][index],
                embedded[second],
                temperature=config.temperature,
                variance_weight=config.variance_weight,
                variance_floor=config.variance_floor,
            )
            total = total + loss
            for key, value in stats.items():
                record[key] = record.get(key, 0.0) + value / 2.0

        total = total / 2.0
        total.backward()
        torch.nn.utils.clip_grad_norm_(encoder.module.parameters(), config.gradient_clip)
        optimiser.step()

        run.losses.append(float(total.detach()))
        run.cycle_errors.append(record["cycle_error"])
        run.forward_entropies.append(record["forward_entropy"])
        run.variances.append(record["mean_variance"])
        if log is not None and (step % 100 == 0 or step == config.steps - 1):
            log(
                f"seed={seed} step={step} loss={float(total.detach()):.6f} "
                f"cycle_error={record['cycle_error']:.6f} "
                f"entropy={record['forward_entropy']:.4f}"
            )

    encoder.module.eval()
    with torch.no_grad():
        for name in names:
            run.embeddings[name] = encoder(tensors[name]).cpu().numpy().astype(np.float64)
    run.encoder_state = {
        name: tensor.detach().cpu().numpy().copy()
        for name, tensor in encoder.module.state_dict().items()
    }
    run.input_dimension = encoder.input_dimension

    run.seconds = _time.monotonic() - started
    run.final_loss = run.losses[-1] if run.losses else float("nan")
    run.final_cycle_error = run.cycle_errors[-1] if run.cycle_errors else float("nan")
    return run
