"""Lazy public exports for raw-pose conditioning contracts."""

from __future__ import annotations

from importlib import import_module
from typing import Final


_SCHEMA_EXPORTS: Final = {
    "ALLOWED_COORDINATE_SYSTEMS",
    "EXPECTED_EXTRACTION_GENERATION_TOKEN",
    "EXPECTED_EXTRACTION_TOKEN",
    "EXPECTED_EXTRACTION_RUN_ID",
    "EXPECTED_MODEL_SHA256",
    "EXPECTED_RAW_SCHEMA_SHA256",
    "EXPECTED_RAW_TABLE_SHA256",
    "EXPECTED_RAW_TABLE_SHA256_BY_RECORDING",
    "EXPECTED_RAW_TABLE_HASHES",
    "EXPECTED_RECORDING_IDS",
    "EXPECTED_SCHEMA_SHA256",
    "EXPECTED_TABLE_SHA256",
    "EXPECTED_VARIANTS",
    "EXTRACTION_GENERATION_TOKEN",
    "IMAGE_COORDINATE_SYSTEM",
    "IMAGE_VARIANTS",
    "LANDMARK_COUNT",
    "NORMALIZED_VARIANTS",
    "PELVIS_SCALE_COORDINATE_SYSTEM",
    "POSE_LANDMARK_NAMES",
    "RawPoseFrame",
    "DerivedPoseRow",
    "ConfidenceSummary",
    "LandmarkConfidenceSummary",
    "GapDisposition",
    "SmoothingDisposition",
    "NormalizationEvidence",
    "ConditioningTableSummary",
    "RecordingConditioningManifest",
    "PoseConditioningCollection",
}

_CLEANING_EXPORTS: Final = {
    "SmoothingSummary",
    "smooth_candidates",
    "summarize_smoothing",
}

_NORMALIZATION_EXPORTS: Final = {
    "INSUFFICIENT_SCALE_EVIDENCE",
    "NORMALIZATION_NONFINITE_RESULT",
    "NORMALIZATION_UNAVAILABLE",
    "PELVIS_UNAVAILABLE",
    "NormalizationSummary",
    "measure_normalization",
    "normalize_frame",
    "summarize_normalization",
}

_CONDITIONING_EXPORTS: Final = {
    "condition_pose_recording",
    "run_pose_conditioning_collection",
    "verify_pose_conditioning_generation_pair",
}

__all__ = sorted(_SCHEMA_EXPORTS | _CLEANING_EXPORTS | _NORMALIZATION_EXPORTS | _CONDITIONING_EXPORTS)


def __getattr__(name: str) -> object:
    if (
        name not in _SCHEMA_EXPORTS
        and name not in _CLEANING_EXPORTS
        and name not in _NORMALIZATION_EXPORTS
        and name not in _CONDITIONING_EXPORTS
    ):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in _SCHEMA_EXPORTS:
        module_name = ".schema"
    elif name in _CLEANING_EXPORTS:
        module_name = ".cleaning"
    elif name in _NORMALIZATION_EXPORTS:
        module_name = ".normalization"
    else:
        module_name = ".conditioning"
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | _SCHEMA_EXPORTS
        | _CLEANING_EXPORTS
        | _NORMALIZATION_EXPORTS
        | _CONDITIONING_EXPORTS
    )
