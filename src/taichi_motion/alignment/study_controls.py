"""Pose-level controls with clocks isolated from all matching inputs."""

from dataclasses import dataclass
import numpy as np
from .features import (
    SequenceFeatures,
    resample_grid,
    feature_dimension_labels,
    POSITION_LANDMARKS,
    FEATURE_VERSION,
)
from .reference_scope import RecordingSignals
from .study_metrics import TimingTruth
from ..analysis.motion_features import (
    compute_joint_angles,
    _derivatives,
    ARTICULATED_BODY,
)


@dataclass(frozen=True)
class PoseClip:
    recording_id: str
    frames: np.ndarray
    timestamps_ns: np.ndarray
    coordinates: np.ndarray
    coordinate_space: str

    @property
    def seconds(self):
        return (self.timestamps_ns - self.timestamps_ns[0]).astype(float) / 1e9


def prepare_clip(clip):
    angles = compute_joint_angles(clip.coordinates)
    grid = resample_grid(clip.timestamps_ns, 5)
    positions = (
        clip.coordinates[grid][:, list(POSITION_LANDMARKS)].reshape(len(grid), 16) / 2
    )
    values = np.concatenate([angles[grid] / 180, positions], axis=1)
    seq = SequenceFeatures(
        clip.recording_id,
        FEATURE_VERSION,
        grid,
        clip.frames[grid],
        clip.timestamps_ns[grid],
        values,
        np.isfinite(values),
        feature_dimension_labels(),
        clip.coordinate_space,
    )
    speed, _ = _derivatives(clip.coordinates, clip.timestamps_ns)
    subset = speed[:, list(ARTICULATED_BODY)]
    valid = np.isfinite(subset)
    count = valid.sum(axis=1)
    energy = np.where(
        count > 0, np.where(valid, subset, 0).sum(axis=1) / np.maximum(count, 1), np.nan
    )
    return (
        seq,
        RecordingSignals(clip.recording_id, clip.frames, clip.timestamps_ns, energy),
        {int(f): a for f, a in zip(clip.frames, angles, strict=True)},
    )


def clock_map(t, duration, family):
    if family == "slower":
        return t * 1.2
    if family == "nonuniform":
        if duration <= 6 * np.pi:
            raise ValueError("nonuniform clock not strictly monotone for this duration")
        return t + 3 * np.sin(2 * np.pi * t / duration)
    if family == "padding":
        return t + 3
    return np.asarray(t).copy()


def transform_clip(source, family, *, noise_seed=20261016):
    if family not in (
        "identity",
        "slower",
        "nonuniform",
        "padding",
        "noise",
        "missing",
    ):
        raise ValueError("unknown control")
    t = source.seconds
    qt = clock_map(t, t[-1], family)
    coords = source.coordinates.copy()
    if family == "noise":
        coords += np.random.default_rng(noise_seed).normal(0, 0.01, coords.shape)
    if family == "missing":
        coords[np.abs(qt - t[-1] / 2) <= 0.25] = np.nan
    if family == "padding":
        supported = np.flatnonzero(
            np.isfinite(coords[:, list(POSITION_LANDMARKS)]).all(axis=(1, 2))
        )
        if not len(supported):
            raise ValueError("no supported hold posture")
        lead = np.arange(0, 3, 0.05)
        tail = qt[-1] + np.arange(1, 81) * 0.05
        coords = np.concatenate(
            [
                np.repeat(coords[[supported[0]]], len(lead), axis=0),
                coords,
                np.repeat(coords[[supported[-1]]], len(tail), axis=0),
            ]
        )
        qt = np.r_[lead, qt, tail]
    stamps = np.rint(qt * 1e9).astype("int64")
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("transformed clock must be increasing")
    return PoseClip(
        f"{source.recording_id}_{family}_{noise_seed}",
        np.arange(len(qt)),
        stamps,
        coords,
        source.coordinate_space,
    )


def clock_truth(source, target, reference, query, family):
    """Padding has explicit independent edge exclusions, not invented uniqueness."""
    t = source.seconds
    clock = clock_map(t, t[-1], family)
    forward = clock_map(reference.seconds, t[-1], family)
    inverse = np.interp(query.seconds, clock, t, left=np.nan, right=np.nan)
    valid_forward = np.isfinite(forward)
    valid_reverse = np.isfinite(inverse)
    if family == "padding":
        valid_forward &= (reference.seconds >= 5) & (reference.seconds <= t[-1] - 5)
        valid_reverse &= (inverse >= 5) & (inverse <= t[-1] - 5)
    return TimingTruth(forward, forward, valid_forward), TimingTruth(
        inverse, inverse, valid_reverse
    )
