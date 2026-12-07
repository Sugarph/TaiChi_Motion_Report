from __future__ import annotations

from pathlib import Path

import pytest

from taichi_motion.fingerprint import FileFingerprint
from taichi_motion.models import CalibrationInfo, InspectionResult


@pytest.fixture
def inspection_result() -> InspectionResult:
    return InspectionResult(
        source=FileFingerprint(
            path=str(Path("C:/fixture/input.bag")),
            size_bytes=3,
            created_utc="2026-08-09T00:00:00.000000Z",
            modified_utc="2026-08-09T00:00:00.000000Z",
            sha256="abc123",
        ),
        detected_format="generic_ros1",
        confidence="high",
        reasons=("topic/type evidence",),
        backend="rosbags",
        backend_version=None,
        start_ns=None,
        end_ns=None,
        duration_s=None,
        connections=(),
        streams=(),
        calibration=CalibrationInfo(intrinsics=(), extrinsics=(), depth_scale=None),
        diagnostics=(),
        preview_eligible=True,
    )
