"""Adapt native recording signals to the frozen S0–S5 study policies.

Inputs belong to the recording being segmented. No timing truth or transferred
cuts enter this API. Angle values are the eight E5B projected angles in degrees;
energy is the existing articulated-body energy, sampled at native timestamps.
"""

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
import numpy as np

from .comparison import segment_recording
from ..alignment.reference_scope import (
    RecordingSignals,
    detect_energy_minima,
    detect_energy_change,
)
from ..alignment.segmented_tcc import PublishedSegmentation, SegmentInterval


@dataclass(frozen=True)
class PolicyBundle:
    segmentation: PublishedSegmentation
    status: dict[tuple[str, str], str]
    reasons: dict[tuple[str, str], str]
    diagnostics: dict[tuple[str, str], dict]


def build_policy_bundle(
    signals: Sequence[RecordingSignals], angles: Mapping
) -> PolicyBundle:
    intervals, status, reasons, diagnostics = {}, {}, {}, {}
    seen = set()
    for recording in signals:
        rid = recording.recording_id
        if rid in seen:
            raise ValueError("duplicate recording identity")
        seen.add(rid)
        stamps = recording.timestamps_ns
        if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
            raise ValueError(
                "native segmentation needs at least two increasing timestamps"
            )
        if len(recording.source_frames) != len(stamps) or len(
            recording.motion_energy
        ) != len(stamps):
            raise ValueError("native signals must share a frame grid")
        rows = angles.get(rid, {})
        if any(len(row) != 8 for row in rows.values()):
            raise ValueError("expected eight projected angle channels in degrees")
        result = segment_recording(recording, rows)
        # E5B's report adapter retains cuts but discards these detector statuses.
        # Preserve the actual frozen detector outcome for new study consumers.
        energy_results = {
            "S2_energy_minima": detect_energy_minima(recording),
            "S3_energy_change": detect_energy_change(recording),
        }
        for item in result.boundary_sets:
            key = rid, item.method_id
            state, reason = item.status, item.reason
            if item.method_id in energy_results:
                detected = energy_results[item.method_id]
                state, reason = detected.status, detected.reason
            status[key], reasons[key] = state, reason
            diagnostics[key] = dict(item.diagnostics)
            intervals[key] = (
                tuple(
                    SegmentInterval(rid, item.method_id, i, float(lo), float(hi))
                    for i, (lo, hi) in enumerate(item.segments(result.duration_seconds))
                )
                if state == "available"
                else ()
            )
    return PolicyBundle(
        PublishedSegmentation(
            "native-study-adapter-v1", "native-study-adapter-v1", intervals
        ),
        status,
        reasons,
        diagnostics,
    )
