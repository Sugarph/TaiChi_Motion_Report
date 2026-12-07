"""The frozen explicit feature representation used by Experiments 6 to 8.

Every transparent alignment baseline, the TCC encoder's input, and the aligned
deviation analysis all read this one definition.  That is deliberate: if the
representation and the matching algorithm both changed between methods, a
difference in the result could not be attributed to either.

The definition is **frozen before any alignment outcome was computed**, and it
is versioned.  ``alignment_feature_v1`` is posture-only:

============  ====  ===============================================
Block         Dims  Content
============  ====  ===============================================
``angles``       8  Experiment 2's projected joint angles, degrees
``positions``   16  Elbow, wrist, knee, and ankle x/y in the
                    pelvis-centred, torso-scaled representation
============  ====  ===============================================

A deliberate omission is worth stating. Experiment 3 showed that pose
similarity alone confuses two quiet stances for a repetition, and a dynamics
channel would plainly help with that. It is still excluded from the primary
feature, because temporal context is precisely what Experiments 6 and 7 are
comparing: giving the transparent baseline a velocity channel and the learned
encoder a temporal window would blur the very contrast under test. The
dynamics-augmented vector exists as ``alignment_feature_v1_dyn`` and is
reported as a declared ablation, never as the primary.

Scaling policy: **fixed a-priori constants, no data-dependent normalization.**
Both recordings pass through identical transforms, so no per-recording
statistic can quietly absorb a real difference between the performances. The
constants only equalise units; they are not fitted to anything.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..analysis.motion_features import (
    ANGLE_DEFINITIONS,
    SELECTED_VARIANT,
    compute_joint_angles,
    read_variant_frames,
)

__all__ = [
    "ALIGNMENT_HZ",
    "ANGLE_SCALE_DEGREES",
    "FEATURE_VERSION",
    "FEATURE_VERSION_DYNAMIC",
    "POSITION_LANDMARKS",
    "POSITION_SCALE",
    "SequenceFeatures",
    "build_sequence_features",
    "feature_dimension_labels",
    "masked_distance_matrix",
    "resample_grid",
]

FEATURE_VERSION = "alignment_feature_v1"
FEATURE_VERSION_DYNAMIC = "alignment_feature_v1_dyn"

#: Alignment grid rate.  The source is ~30 Hz; 10 Hz keeps a 0.1 s resolution,
#: which is finer than any timing difference this study can defend, while
#: keeping the full cost matrix small enough to publish.
ALIGNMENT_HZ = 10.0

#: Elbows, wrists, knees, ankles.  These are the landmarks whose trajectories
#: Experiment 8 measures, so the alignment is driven by the same evidence the
#: deviation analysis later reads.
POSITION_LANDMARKS: tuple[int, ...] = (13, 14, 15, 16, 25, 26, 27, 28)

#: A projected interior angle spans 0-180 degrees, so dividing by 180 puts the
#: block on [0, 1].
ANGLE_SCALE_DEGREES = 180.0

#: Torso-scaled coordinates sit at roughly +/-2 pelvis-scale units for the
#: limbs used here, so dividing by 2 puts the block on roughly [-1, 1].
POSITION_SCALE = 2.0

#: Motion energy scale for the declared ablation only.
ENERGY_SCALE = 2.0

#: A grid point with fewer than this fraction of its dimensions supported is
#: treated as unusable rather than compared on a handful of dimensions.
MINIMUM_SUPPORT_FRACTION = 0.5


@dataclass(frozen=True)
class SequenceFeatures:
    """One recording resampled onto the alignment grid."""

    recording_id: str
    feature_version: str
    #: Indices into the recording's own frames, one per grid point.
    grid_positions: np.ndarray
    source_frames: np.ndarray
    timestamps_ns: np.ndarray
    values: np.ndarray  # (points, dims), NaN where unsupported
    support: np.ndarray  # (points, dims) bool
    labels: tuple[str, ...]
    coordinate_space: str

    @property
    def seconds(self) -> np.ndarray:
        if self.timestamps_ns.size == 0:
            return np.zeros(0, dtype=np.float64)
        return (self.timestamps_ns - self.timestamps_ns[0]).astype(np.float64) / 1e9

    @property
    def duration_seconds(self) -> float:
        seconds = self.seconds
        return float(seconds[-1]) if seconds.size else 0.0

    @property
    def usable(self) -> np.ndarray:
        """Grid points with enough supported dimensions to compare."""

        fraction = self.support.mean(axis=1) if self.support.size else np.zeros(0)
        return fraction >= MINIMUM_SUPPORT_FRACTION

    def __len__(self) -> int:  # pragma: no cover - trivial
        return int(self.values.shape[0])


def feature_dimension_labels(*, dynamic: bool = False) -> tuple[str, ...]:
    """Ordered, stable names for every feature dimension."""

    labels = [f"angle:{name}" for name, *_rest in ANGLE_DEFINITIONS]
    for landmark in POSITION_LANDMARKS:
        labels.append(f"position:{landmark}:x")
        labels.append(f"position:{landmark}:y")
    if dynamic:
        labels.append("dynamics:motion_energy")
    return tuple(labels)


def resample_grid(timestamps_ns: np.ndarray, hz: float = ALIGNMENT_HZ) -> np.ndarray:
    """Indices of the frames nearest a fixed-rate grid over *real* time.

    Snapping to real frames rather than interpolating onto a synthetic clock
    keeps every published grid point traceable to an actual sensor timestamp,
    and keeps the two real dropouts visible instead of interpolated away.
    """

    if timestamps_ns.size == 0:
        return np.zeros(0, dtype=np.int64)
    seconds = (timestamps_ns - timestamps_ns[0]).astype(np.float64) / 1e9
    wanted = np.arange(0.0, seconds[-1] + 1e-9, 1.0 / hz)
    nearest = np.searchsorted(seconds, wanted).clip(0, seconds.size - 1)
    # searchsorted lands on the first frame at or after the target; check the
    # previous frame too so the grid takes the genuinely nearest sample.
    lower = (nearest - 1).clip(0, seconds.size - 1)
    take_lower = np.abs(seconds[lower] - wanted) < np.abs(seconds[nearest] - wanted)
    chosen = np.where(take_lower, lower, nearest)
    # The final frame must always be present.  A grid that stops short of the
    # end would silently un-anchor the DTW end point, turning "aligned end to
    # end" into "aligned start to somewhere near the end".
    return np.unique(np.append(chosen, seconds.size - 1))


def build_sequence_features(
    recording_id: str,
    table_path: Path,
    *,
    variant: str = SELECTED_VARIANT,
    hz: float = ALIGNMENT_HZ,
    motion_energy: tuple[np.ndarray, np.ndarray] | None = None,
    dynamic: bool = False,
) -> SequenceFeatures:
    """Build the frozen alignment feature vector for one recording."""

    frames, stamps, coordinates, available, space = read_variant_frames(
        table_path, variant=variant
    )
    angles = compute_joint_angles(coordinates)

    grid = resample_grid(stamps, hz)
    angle_block = angles[grid] / ANGLE_SCALE_DEGREES
    position_block = (
        coordinates[np.ix_(grid, list(POSITION_LANDMARKS))] / POSITION_SCALE
    ).reshape(grid.size, len(POSITION_LANDMARKS) * 2)

    blocks = [angle_block, position_block]
    if dynamic:
        if motion_energy is None:
            raise ValueError("the dynamic ablation requires motion energy")
        energy_frames, energy_values = motion_energy
        positions = np.searchsorted(energy_frames, frames[grid]).clip(
            0, max(energy_frames.size - 1, 0)
        )
        sampled = (
            energy_values[positions] / ENERGY_SCALE
            if energy_frames.size
            else np.full(grid.size, np.nan)
        )
        blocks.append(sampled.reshape(-1, 1))

    values = np.concatenate(blocks, axis=1)
    support = np.isfinite(values)
    values = np.where(support, values, np.nan)

    return SequenceFeatures(
        recording_id=recording_id,
        feature_version=FEATURE_VERSION_DYNAMIC if dynamic else FEATURE_VERSION,
        grid_positions=grid,
        source_frames=frames[grid],
        timestamps_ns=stamps[grid],
        values=values,
        support=support,
        labels=feature_dimension_labels(dynamic=dynamic),
        coordinate_space=space,
    )


def masked_distance_matrix(
    reference: SequenceFeatures,
    query: SequenceFeatures,
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise masked Euclidean distance, and the support count per cell.

    A dimension unsupported in either sequence is dropped from that cell's
    distance, and the remaining sum is rescaled to the full dimensionality.
    Without the rescale, a cell comparing few dimensions would look
    artificially close and would attract the alignment path towards exactly the
    frames where the measurement is weakest.
    """

    left = reference.values
    right = query.values
    dimensions = left.shape[1]
    if right.shape[1] != dimensions:
        raise ValueError("feature dimensionality differs between sequences")

    left_ok = reference.support
    right_ok = query.support
    left_filled = np.where(left_ok, left, 0.0)
    right_filled = np.where(right_ok, right, 0.0)

    # Expand the masked squared distance so it stays a matrix product:
    #   sum_d m_d (a_d - b_d)^2
    #     = sum_d m_d a_d^2 + sum_d m_d b_d^2 - 2 sum_d m_d a_d b_d
    # where m is the elementwise AND of the two support masks.
    left_square = np.where(left_ok, left_filled**2, 0.0)
    right_square = np.where(right_ok, right_filled**2, 0.0)

    counts = left_ok.astype(np.float64) @ right_ok.astype(np.float64).T
    total = (
        left_square @ right_ok.astype(np.float64).T
        + left_ok.astype(np.float64) @ right_square.T
        - 2.0 * left_filled @ right_filled.T
    )
    total = np.maximum(total, 0.0)

    # The expansion above trades a little precision for a matrix product:
    # cancellation leaves ~1e-8 residue where the true distance is zero, which
    # is eight orders below the distances this feature actually produces.
    with np.errstate(invalid="ignore", divide="ignore"):
        scaled = np.sqrt(total * (dimensions / np.maximum(counts, 1.0)))
    distance = np.where(counts > 0, scaled, np.nan)
    return distance, counts


def fill_unsupported(distance: np.ndarray, *, multiple: float = 2.0) -> tuple[np.ndarray, float]:
    """Replace unusable cells with one declared penalty and return it.

    Leaving them infinite can make a constrained path infeasible; leaving them
    at zero would make missing data the cheapest route through the matrix. A
    penalty above the observed cost range makes them the last resort they are,
    and reporting its value keeps the choice auditable.
    """

    finite = distance[np.isfinite(distance)]
    penalty = float(np.quantile(finite, 0.99) * multiple) if finite.size else 1.0
    return np.where(np.isfinite(distance), distance, penalty), penalty


def read_energy(motion_energy_rows: Sequence[dict[str, str]], recording_id: str):
    """Extract ``(frames, values)`` motion energy for the declared ablation."""

    pairs = [
        (int(row["source_frame"]), float(row["value"]) if row["status"] == "available" else np.nan)
        for row in motion_energy_rows
        if row["recording_id"] == recording_id
    ]
    pairs.sort()
    frames = np.asarray([frame for frame, _ in pairs], dtype=np.int64)
    values = np.asarray([value for _, value in pairs], dtype=np.float64)
    return frames, values
