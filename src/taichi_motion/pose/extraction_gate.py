"""Immutable human authorization for paired raw pose extraction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Final
from uuid import uuid4

from .burst_pipeline import verify_temporal_burst_generation_pair


EXPECTED_BURST_RUN_ID: Final = "20260810T171404.174259Z-temporal-bursts"
EXPECTED_BURST_GENERATION_TOKEN: Final = (
    "61a41da4a5e4a00b878e64bef48adbba2a21c55ac6cebe37d8a49b71e382c933"
)
EXPECTED_CATALOG_GENERATION_TOKEN: Final = (
    "776d23b0e6cb23b4c02d2a5de02f0393955595630ac6beb627fc658bc46a6dbf"
)
EXPECTED_MODEL_SHA256: Final = (
    "4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad"
)
EXPECTED_POLICY_ID: Final = "audit_only_content_identity_v1"
EXPECTED_RECORDING_IDS: Final = ("20240321_184704", "20240321_185711")
_EXPECTED_ANCHOR_IDS: Final = ("A01", "A02", "A03", "A04", "A05")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_DECISION_KEYS = frozenset(
    {
        "schema_version",
        "decision",
        "rationale",
        "burst_run_id",
        "burst_generation_token",
        "catalog_generation_token",
        "recording_ids",
        "authorized_stage",
        "valid_for_full_extraction",
        "tcc_authorized",
        "form_or_quality_assessment_authorized",
        "decision_token",
    }
)


def _canonical_bytes(payload: dict[str, object]) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ExtractionDecision:
    """One content-addressed authorization bound to the reviewed burst run."""

    schema_version: int
    decision: str
    rationale: str
    burst_run_id: str
    burst_generation_token: str
    catalog_generation_token: str
    recording_ids: tuple[str, ...]
    authorized_stage: str
    valid_for_full_extraction: bool
    tcc_authorized: bool
    form_or_quality_assessment_authorized: bool
    decision_token: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != 1:
            raise ValueError("extraction decision must use schema version 1")
        if self.decision != "proceed":
            raise ValueError("extraction decision must be proceed")
        if not isinstance(self.rationale, str) or not self.rationale.strip():
            raise ValueError("rationale must be a non-empty string")
        object.__setattr__(self, "rationale", self.rationale.strip())
        if self.burst_run_id != EXPECTED_BURST_RUN_ID:
            raise ValueError("extraction decision burst run is nonmatching")
        if self.burst_generation_token != EXPECTED_BURST_GENERATION_TOKEN:
            raise ValueError("extraction decision burst token is nonmatching")
        if self.catalog_generation_token != EXPECTED_CATALOG_GENERATION_TOKEN:
            raise ValueError("extraction decision catalog token is nonmatching")
        if self.recording_ids != EXPECTED_RECORDING_IDS:
            raise ValueError("extraction decision recording IDs are nonmatching")
        if self.authorized_stage != "raw_pose_extraction":
            raise ValueError("authorized stage must be raw_pose_extraction")
        if self.valid_for_full_extraction is not True:
            raise ValueError("full extraction must be explicitly authorized")
        if self.tcc_authorized is not False:
            raise ValueError("TCC must remain unauthorized")
        if self.form_or_quality_assessment_authorized is not False:
            raise ValueError("form and quality assessment must remain unauthorized")
        expected = hashlib.sha256(
            _canonical_bytes(_decision_payload(self, include_token=False))
        ).hexdigest()
        if self.decision_token:
            if not isinstance(self.decision_token, str) or _SHA256.fullmatch(
                self.decision_token
            ) is None:
                raise ValueError("decision token must be a lowercase SHA-256")
            if self.decision_token != expected:
                raise ValueError("extraction decision token is nonmatching")
        object.__setattr__(self, "decision_token", expected)


def _decision_payload(
    decision: ExtractionDecision,
    *,
    include_token: bool = True,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": decision.schema_version,
        "decision": decision.decision,
        "rationale": decision.rationale,
        "burst_run_id": decision.burst_run_id,
        "burst_generation_token": decision.burst_generation_token,
        "catalog_generation_token": decision.catalog_generation_token,
        "recording_ids": list(decision.recording_ids),
        "authorized_stage": decision.authorized_stage,
        "valid_for_full_extraction": decision.valid_for_full_extraction,
        "tcc_authorized": decision.tcc_authorized,
        "form_or_quality_assessment_authorized": (
            decision.form_or_quality_assessment_authorized
        ),
    }
    if include_token:
        payload["decision_token"] = decision.decision_token
    return payload


def _authoritative_burst(payload: dict[str, object]) -> None:
    expected_scalars = {
        "schema_version": 1,
        "run_id": EXPECTED_BURST_RUN_ID,
        "generation_token": EXPECTED_BURST_GENERATION_TOKEN,
        "catalog_generation_token": EXPECTED_CATALOG_GENERATION_TOKEN,
        "model_sha256": EXPECTED_MODEL_SHA256,
        "policy_id": EXPECTED_POLICY_ID,
        "burst_count": 5,
        "frame_count": 55,
        "edge_section_count": 50,
        "measurement_only": True,
        "valid_for_full_extraction": False,
        "downstream_authorized": False,
    }
    if any(payload.get(key) != value for key, value in expected_scalars.items()):
        raise ValueError("temporal burst evidence is not authoritative")
    bursts = payload.get("bursts")
    if not isinstance(bursts, list) or len(bursts) != 5:
        raise ValueError("temporal burst evidence is not authoritative")
    anchors: list[tuple[object, object]] = []
    outcomes: list[object] = []
    for burst in bursts:
        if not isinstance(burst, dict):
            raise ValueError("temporal burst evidence is not authoritative")
        anchor = burst.get("anchor")
        trace = burst.get("trace")
        if not isinstance(anchor, dict) or not isinstance(trace, dict):
            raise ValueError("temporal burst evidence is not authoritative")
        anchors.append((anchor.get("anchor_id"), anchor.get("recording_id")))
        outcomes.append(trace.get("outcome"))
    if tuple(value[0] for value in anchors) != _EXPECTED_ANCHOR_IDS:
        raise ValueError("temporal burst evidence is not authoritative")
    if tuple(value[1] for value in anchors) != (
        "20240321_184704",
        "20240321_184704",
        "20240321_184704",
        "20240321_184704",
        "20240321_185711",
    ):
        raise ValueError("temporal burst evidence is not authoritative")
    if tuple(outcomes) != ("temporally_supported_candidate",) * 5:
        raise ValueError("temporal burst evidence is not authoritative")


def _new_decision(*, decision: str, rationale: str) -> ExtractionDecision:
    return ExtractionDecision(
        schema_version=1,
        decision=decision,
        rationale=rationale,
        burst_run_id=EXPECTED_BURST_RUN_ID,
        burst_generation_token=EXPECTED_BURST_GENERATION_TOKEN,
        catalog_generation_token=EXPECTED_CATALOG_GENERATION_TOKEN,
        recording_ids=EXPECTED_RECORDING_IDS,
        authorized_stage="raw_pose_extraction",
        valid_for_full_extraction=True,
        tcc_authorized=False,
        form_or_quality_assessment_authorized=False,
    )


def _load_decision(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("pose extraction decision could not be loaded") from exc
    if not isinstance(value, dict) or frozenset(value) != _DECISION_KEYS:
        raise ValueError("pose extraction decision keys are not exact")
    return value


def verify_pose_extraction_decision(path: Path) -> ExtractionDecision:
    """Verify a decision and the owned temporal-burst pair it authorizes."""

    source = Path(path).resolve()
    if source.name != "decision.json":
        raise ValueError("pose extraction decision basename must be decision.json")
    burst_report = source.with_name("temporal_bursts.json")
    burst = verify_temporal_burst_generation_pair(burst_report)
    _authoritative_burst(burst)
    if source.parent.name != EXPECTED_BURST_RUN_ID or source.parent.parent.name != "generations":
        raise ValueError("pose extraction decision is outside the authoritative generation")
    payload = _load_decision(source)
    recording_ids = payload["recording_ids"]
    if not isinstance(recording_ids, list) or any(
        not isinstance(value, str) for value in recording_ids
    ):
        raise ValueError("recording_ids must be a list of strings")
    result = ExtractionDecision(
        schema_version=payload["schema_version"],  # type: ignore[arg-type]
        decision=payload["decision"],  # type: ignore[arg-type]
        rationale=payload["rationale"],  # type: ignore[arg-type]
        burst_run_id=payload["burst_run_id"],  # type: ignore[arg-type]
        burst_generation_token=payload["burst_generation_token"],  # type: ignore[arg-type]
        catalog_generation_token=payload["catalog_generation_token"],  # type: ignore[arg-type]
        recording_ids=tuple(recording_ids),
        authorized_stage=payload["authorized_stage"],  # type: ignore[arg-type]
        valid_for_full_extraction=payload["valid_for_full_extraction"],  # type: ignore[arg-type]
        tcc_authorized=payload["tcc_authorized"],  # type: ignore[arg-type]
        form_or_quality_assessment_authorized=payload[
            "form_or_quality_assessment_authorized"
        ],  # type: ignore[arg-type]
        decision_token=payload["decision_token"],  # type: ignore[arg-type]
    )
    if payload != _decision_payload(result):
        raise ValueError("pose extraction decision is not canonical")
    return result


def _write_fsync(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def record_pose_extraction_decision(
    burst_report: Path,
    *,
    decision: str,
    rationale: str,
) -> Path:
    """Exclusively publish the human decision without source or model access."""

    report = Path(burst_report).resolve()
    burst = verify_temporal_burst_generation_pair(report)
    _authoritative_burst(burst)
    if report.name != "temporal_bursts.json" or report.parent.name != EXPECTED_BURST_RUN_ID:
        raise ValueError("temporal burst report is not the authoritative generation")
    value = _new_decision(decision=decision, rationale=rationale)
    destination = report.with_name("decision.json")
    temporary = destination.with_name(f"decision.json.{uuid4().hex}.tmp")
    published = False
    _write_fsync(temporary, _canonical_bytes(_decision_payload(value)) + b"\n")
    try:
        os.link(temporary, destination)
        published = True
        verify_pose_extraction_decision(destination)
    except Exception:
        if published and destination.exists() and temporary.exists():
            try:
                if os.path.samefile(temporary, destination):
                    destination.unlink()
            except OSError:
                pass
        raise
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


__all__ = [
    "EXPECTED_BURST_GENERATION_TOKEN",
    "EXPECTED_BURST_RUN_ID",
    "EXPECTED_CATALOG_GENERATION_TOKEN",
    "EXPECTED_RECORDING_IDS",
    "ExtractionDecision",
    "record_pose_extraction_decision",
    "verify_pose_extraction_decision",
]
