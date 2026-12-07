"""Registry-driven entry points for staged multi-recording experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import TYPE_CHECKING

from .fingerprint import fingerprint_file, verify_unchanged
from .recording_config import load_recording_registry

if TYPE_CHECKING:
    from .recording_catalog import CatalogResult


def catalog_recordings(*args: object, **kwargs: object):
    from .recording_catalog import catalog_recordings as implementation

    return implementation(*args, **kwargs)


def catalog_result_from_dict(*args: object, **kwargs: object):
    from .recording_catalog import catalog_result_from_dict as implementation

    return implementation(*args, **kwargs)


def publish_catalog_reports(*args: object, **kwargs: object):
    from .recording_catalog import publish_catalog_reports as implementation

    return implementation(*args, **kwargs)


def sample_recordings(*args: object, **kwargs: object):
    from .catalog_sampling import sample_recordings as implementation

    return implementation(*args, **kwargs)


def _run_catalog_command(arguments: argparse.Namespace) -> int:
    from .recording_catalog import CatalogResult

    try:
        registry = load_recording_registry(arguments.config)
        if arguments.dry_run:
            print(
                json.dumps(
                    {
                        "event": "catalog_plan",
                        "config": str(Path(arguments.config).resolve()),
                        "recordings": [
                            {
                                "recording_id": item.recording_id,
                                "source_bag": str(item.source_bag),
                                "expected_sha256": item.expected_sha256,
                                "role": item.role,
                                "enabled": item.enabled,
                            }
                            for item in sorted(
                                registry.recordings, key=lambda value: value.recording_id
                            )
                            if item.enabled
                        ],
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                flush=True,
            )
            return 0
        result = catalog_recordings(registry)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "event": "catalog_failed",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2

    canonical_json = Path(arguments.catalog_json)
    canonical_markdown = Path(arguments.catalog_markdown)
    if not canonical_json.is_absolute():
        project_root = Path(arguments.config).resolve().parent.parent
        canonical_json = project_root / canonical_json
    if not canonical_markdown.is_absolute():
        project_root = Path(arguments.config).resolve().parent.parent
        canonical_markdown = project_root / canonical_markdown
    if isinstance(result, CatalogResult):
        try:
            publish_catalog_reports(result, canonical_json, canonical_markdown)
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "event": "catalog_publish_failed",
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
            return 2

    print(
        json.dumps(
            {
                "event": "catalog_complete",
                "run_id": result.run_id,
                "generation_token": result.generation_token,
                "entry_count": len(result.entries),
                "incomplete_count": sum(
                    entry.status == "incomplete" for entry in result.entries
                ),
                "json_path": str(result.json_path) if result.json_path else None,
                "markdown_path": str(result.markdown_path)
                if result.markdown_path
                else None,
                "canonical_json_path": str(canonical_json),
                "canonical_markdown_path": str(canonical_markdown),
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 1 if any(entry.status == "error" for entry in result.entries) else 0


def catalog_recordings_cli(argv: list[str] | None = None) -> int:
    """Run the read-only catalog transaction from ``recordings.yaml``."""

    parser = argparse.ArgumentParser(prog="catalog-recordings")
    parser.add_argument("--config", type=Path, default=Path("config/recordings.yaml"))
    parser.add_argument("--dry-run", action="store_true", help="print enabled sources and expected hashes without reading them")
    parser.add_argument("--catalog-json", type=Path, default=Path("reports/recording_catalog.json"))
    parser.add_argument("--catalog-markdown", type=Path, default=Path("reports/recording_catalog.md"))
    return _run_catalog_command(parser.parse_args(argv))


def _catalog_matches_registry(catalog: CatalogResult, registry) -> None:
    configured = {
        item.recording_id: item
        for item in registry.recordings
        if item.enabled
    }
    observed = {
        item.recording_id: item
        for item in catalog.entries
        if item.enabled
    }
    if set(configured) != set(observed):
        raise ValueError("catalog enabled recording IDs do not match config")
    for recording_id, spec in configured.items():
        entry = observed[recording_id]
        if entry.source_bag.resolve() != spec.source_bag.resolve():
            raise ValueError(f"catalog source path does not match config: {recording_id}")
        if entry.expected_sha256 != spec.expected_sha256:
            raise ValueError(f"catalog expected SHA256 does not match config: {recording_id}")


def _verify_catalog_lineage(catalog: CatalogResult, registry) -> None:
    """Verify catalog before/after and current source fingerprints before sampling."""

    for entry in catalog.entries:
        if not entry.enabled:
            continue
        before = entry.fingerprint_before
        after = entry.fingerprint_after
        if before is None or after is None:
            raise RuntimeError(f"catalog source fingerprints are incomplete: {entry.recording_id}")
        verify_unchanged(before, after)
        spec = next(
            item for item in registry.recordings if item.recording_id == entry.recording_id
        )
        expected = spec.expected_sha256
        if expected is not None and (
            before.sha256 != expected or after.sha256 != expected
        ):
            raise RuntimeError(f"catalog source fingerprint does not match expected: {entry.recording_id}")
        current = fingerprint_file(entry.source_bag)
        verify_unchanged(after, current)
        if expected is not None and current.sha256 != expected:
            raise RuntimeError(f"current source fingerprint does not match expected: {entry.recording_id}")


def _required_sample_failures(catalog: CatalogResult, result) -> tuple[dict[str, object], ...]:
    required = {
        entry.recording_id
        for entry in catalog.entries
        if entry.enabled and entry.role == "full_candidate"
    }
    failures: list[dict[str, object]] = []
    for recording_id in sorted(required):
        rows = [item for item in result.samples if item.recording_id == recording_id]
        if not rows:
            failures.append({"recording_id": recording_id, "reason": "no_samples"})
            continue
        for row in rows:
            if not row.available:
                failures.append(
                    {
                        "recording_id": row.recording_id,
                        "topic": row.topic,
                        "position": row.position,
                        "reason": tuple(row.diagnostic_codes) or ("sample_frame_unavailable",),
                    }
                )
    return tuple(failures)


def sample_recordings_cli(argv: list[str] | None = None) -> int:
    """Run one bounded representative sampling transaction."""

    parser = argparse.ArgumentParser(prog="sample-recordings")
    parser.add_argument("--config", type=Path, default=Path("config/recordings.yaml"))
    parser.add_argument("--catalog", type=Path, default=Path("reports/recording_catalog.json"))
    parser.add_argument("--output-root", type=Path, default=Path("reports/recording_catalog_samples"))
    arguments = parser.parse_args(argv)
    project_root = Path(arguments.config).resolve().parent.parent
    catalog_path = Path(arguments.catalog)
    output_root = Path(arguments.output_root)
    if not catalog_path.is_absolute():
        catalog_path = project_root / catalog_path
    if not output_root.is_absolute():
        output_root = project_root / output_root
    try:
        registry = load_recording_registry(arguments.config)
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
        catalog = catalog_result_from_dict(payload, json_path=catalog_path)
        _catalog_matches_registry(catalog, registry)
        _verify_catalog_lineage(catalog, registry)
        result = sample_recordings(
            catalog,
            output_root=output_root,
            run_artifact_root=registry.catalog_root / f"{catalog.run_id}-sample-artifacts",
        )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "event": "sampling_failed",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2
    failures = _required_sample_failures(catalog, result)
    if failures:
        print(
            json.dumps(
                {
                    "event": "sampling_failed",
                    "error": "required full-candidate samples are unavailable",
                    "diagnostics": failures,
                    "run_id": result.run_id,
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 3
    print(
        json.dumps(
            {
                "event": "sampling_complete",
                "run_id": result.run_id,
                "generation_token": result.generation_token,
                "sample_count": len(result.samples),
                "contact_sheet_count": len(result.contact_sheets),
                "json_path": str(result.json_path) if result.json_path else None,
                "markdown_path": str(result.markdown_path) if result.markdown_path else None,
                "performer_identity": result.performer_identity,
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def pose_feasibility_cli(argv: list[str] | None = None) -> int:
    """Run one bounded pose feasibility transaction and optional human gate."""

    parser = argparse.ArgumentParser(prog="pose-feasibility")
    parser.add_argument("--config", type=Path, default=Path("config/recordings.yaml"))
    parser.add_argument("--catalog", type=Path, default=Path("reports/recording_catalog.json"))
    parser.add_argument("--output-root", type=Path, default=Path("reports/pose_feasibility"))
    parser.add_argument(
        "--recording",
        dest="recordings",
        action="append",
        help="enabled recording ID (repeat for multiple; defaults to full candidates)",
    )
    parser.add_argument(
        "--decision",
        choices=("proceed", "adjust_tracking", "change_baseline"),
        help="explicit human gate; omitted means measured-only and blocks extraction",
    )
    parser.add_argument(
        "--rationale",
        help="free-text evidence/rationale required with --decision",
    )
    parser.add_argument(
        "--decision-only",
        action="store_true",
        help="record --decision from an existing report without opening bags or the model",
    )
    arguments = parser.parse_args(argv)
    project_root = Path(arguments.config).resolve().parent.parent
    catalog_path = Path(arguments.catalog)
    output_root = Path(arguments.output_root)
    if not catalog_path.is_absolute():
        catalog_path = project_root / catalog_path
    if not output_root.is_absolute():
        output_root = project_root / output_root
    if arguments.decision_only:
        try:
            if arguments.decision is None or not arguments.rationale:
                raise ValueError("--decision-only requires --decision and --rationale")
            from .pose.pipeline import (
                latest_pose_feasibility_report,
                record_pose_feasibility_decision,
            )

            decision_path = record_pose_feasibility_decision(
                latest_pose_feasibility_report(output_root),
                arguments.decision,
                rationale=arguments.rationale,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "event": "pose_decision_failed",
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )
            return 2
        print(
            json.dumps(
                {
                    "event": "pose_decision_recorded",
                    "decision": arguments.decision,
                    "decision_path": str(decision_path),
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    try:
        registry = load_recording_registry(arguments.config)
        catalog = catalog_result_from_dict(
            json.loads(catalog_path.read_text(encoding="utf-8")),
            json_path=catalog_path,
        )
        _catalog_matches_registry(catalog, registry)
        recording_ids = tuple(arguments.recordings or tuple(
            entry.recording_id
            for entry in catalog.entries
            if entry.enabled and entry.role == "full_candidate"
        ))
        if not recording_ids:
            raise ValueError("catalog contains no enabled full_candidate recordings")
        from .pose.mediapipe_adapter import MediaPipePoseEstimator
        from .pose.pipeline import run_pose_feasibility

        def create_estimator(recording_id: str):
            return MediaPipePoseEstimator.create(
                registry.pose_model,
                registry.pose_model_sha256,
                recording_id=recording_id,
            )

        estimator = create_estimator(recording_ids[0])
        result = run_pose_feasibility(
            registry,
            catalog,
            estimator,
            recording_ids,
            output_root=output_root,
            estimator_factory=create_estimator if len(recording_ids) > 1 else None,
        )
        decision_path = None
        if arguments.decision is not None:
            if not arguments.rationale:
                raise ValueError("--decision requires --rationale")
            from .pose.pipeline import record_pose_feasibility_decision

            decision_path = record_pose_feasibility_decision(
                result.json_path,
                decision=arguments.decision,
                rationale=arguments.rationale,
            )
    except Exception as exc:
        print(
            json.dumps(
                {
                    "event": "pose_feasibility_failed",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2
    print(
        json.dumps(
            {
                "event": "pose_feasibility_complete",
                "run_id": result.run_id,
                "recording_ids": list(result.recording_ids),
                "decision_unrecorded": result.decision is None,
                "decision_recorded": decision_path is not None,
                "decision_path": str(decision_path) if decision_path is not None else None,
                "json_path": str(result.json_path) if result.json_path else None,
                "markdown_path": str(result.markdown_path) if result.markdown_path else None,
                "coverage": result.coverage,
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def pose_burst_audit_cli(argv: list[str] | None = None) -> int:
    """Run the fixed, measurement-only five-anchor temporal burst audit."""

    parser = argparse.ArgumentParser(prog="pose-burst-audit")
    parser.add_argument("--config", type=Path, default=Path("config/recordings.yaml"))
    parser.add_argument("--catalog", type=Path, default=Path("reports/recording_catalog.json"))
    parser.add_argument(
        "--input-generation",
        type=Path,
        default=Path(
            "reports/pose_feasibility/generations/"
            "20260810T103412.797486Z-pose-feasibility/pose_feasibility.json"
        ),
    )
    parser.add_argument("--output-root", type=Path, default=Path("reports/pose_bursts"))
    arguments = parser.parse_args(argv)
    try:
        config = Path(arguments.config).resolve()
        project_root = config.parent.parent

        def contained(value: Path, field: str) -> Path:
            resolved = value.resolve() if value.is_absolute() else (project_root / value).resolve()
            if resolved != project_root and project_root not in resolved.parents:
                raise ValueError(f"{field} must remain within the project root")
            return resolved

        catalog_path = contained(Path(arguments.catalog), "catalog")
        input_generation = contained(Path(arguments.input_generation), "input generation")
        output_root = contained(Path(arguments.output_root), "output root")
        registry = load_recording_registry(config)
        catalog = catalog_result_from_dict(
            json.loads(catalog_path.read_text(encoding="utf-8")),
            json_path=catalog_path,
        )
        _catalog_matches_registry(catalog, registry)
        from .pose.burst_pipeline import (
            load_temporal_burst_plan,
            run_temporal_burst_audit,
            verify_temporal_burst_generation_pair,
        )

        load_temporal_burst_plan(input_generation)
        from .pose.mediapipe_adapter import MediaPipePoseEstimator

        def create_estimator(recording_id: str):
            return MediaPipePoseEstimator.create(
                registry.pose_model,
                registry.pose_model_sha256,
                recording_id=recording_id,
            )

        report = run_temporal_burst_audit(
            registry,
            catalog,
            input_generation,
            output_root,
            estimator_factory=create_estimator,
        )
        payload = verify_temporal_burst_generation_pair(report)
    except Exception as exc:
        print(
            json.dumps(
                {
                    "event": "pose_burst_audit_failed",
                    "error": " ".join(str(exc).split()) or "exception message unavailable",
                    "error_type": type(exc).__name__,
                },
                ensure_ascii=True,
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 2
    print(
        json.dumps(
            {
                "event": "pose_burst_audit_complete",
                "run_id": payload["run_id"],
                "generation_token": payload["generation_token"],
                "outcomes": [item["trace"]["outcome"] for item in payload["bursts"]],
                "decision_recorded": False,
                "valid_for_full_extraction": False,
                "json_path": str(report),
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def _pose_estimator_factory(model_path: Path, model_sha256: str, *, recording_id: str):
    """Lazy optional-dependency boundary for raw pose extraction."""

    from .pose.mediapipe_adapter import MediaPipePoseEstimator

    return MediaPipePoseEstimator.create(
        model_path,
        model_sha256,
        recording_id=recording_id,
    )


def _sanitized_error(
    event: str,
    exc: BaseException,
    *,
    stage: str | None = None,
    run_id: str | None = None,
    input_token: str | None = None,
) -> int:
    payload: dict[str, object] = {
        "event": event,
        "error": (
            "transaction failed"
            if stage is not None
            else " ".join(str(exc).split()) or "exception message unavailable"
        ),
        "error_type": type(exc).__name__,
    }
    if stage is not None:
        payload.update({"stage": stage, "run_id": run_id, "input_token": input_token})
    print(
        json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )
    return 2


def pose_extraction_decision_cli(argv: list[str] | None = None) -> int:
    """Record the one narrow human authorization beside the reviewed burst pair."""

    parser = argparse.ArgumentParser(prog="pose-extraction-decision")
    parser.add_argument("--burst-generation", type=Path, required=True)
    parser.add_argument("--decision", choices=("proceed",), required=True)
    parser.add_argument("--rationale", required=True)
    arguments = parser.parse_args(argv)
    try:
        from .pose import extraction_gate

        destination = extraction_gate.record_pose_extraction_decision(
            Path(arguments.burst_generation),
            decision=arguments.decision,
            rationale=arguments.rationale,
        )
        decision = extraction_gate.verify_pose_extraction_decision(destination)
    except Exception as exc:
        return _sanitized_error("pose_extraction_decision_failed", exc)
    print(
        json.dumps(
            {
                "event": "pose_extraction_decision_recorded",
                "decision_token": decision.decision_token,
                "path": str(destination),
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def extract_pose_cli(argv: list[str] | None = None) -> int:
    """Run the exact paired raw-pose extraction authorized by the burst decision."""

    parser = argparse.ArgumentParser(prog="extract-pose")
    parser.add_argument("--config", type=Path, default=Path("config/recordings.yaml"))
    parser.add_argument("--catalog", type=Path, default=Path("reports/recording_catalog.json"))
    parser.add_argument("--burst-decision", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("experiments/02_pose_extraction/runs"),
    )
    parser.add_argument(
        "--report-root",
        type=Path,
        default=Path("reports/pose_extractions"),
    )
    arguments = parser.parse_args(argv)
    try:
        config = Path(arguments.config).resolve()
        project_root = config.parent.parent

        def contained(value: Path, field: str) -> Path:
            resolved = value.resolve() if value.is_absolute() else (project_root / value).resolve()
            try:
                relative = resolved.relative_to(project_root)
            except ValueError as exc:
                raise ValueError(f"{field} must remain within the project root") from exc
            if not relative.parts:
                raise ValueError(f"{field} must remain beneath the project root")
            return resolved

        catalog_path = contained(Path(arguments.catalog), "catalog")
        decision_path = contained(Path(arguments.burst_decision), "burst decision")
        output_root = contained(Path(arguments.output_root), "output root")
        report_root = contained(Path(arguments.report_root), "report root")
        registry = load_recording_registry(config)
        catalog = catalog_result_from_dict(
            json.loads(catalog_path.read_text(encoding="utf-8")),
            json_path=catalog_path,
        )
        _catalog_matches_registry(catalog, registry)
        from .pose import extraction_gate

        decision = extraction_gate.verify_pose_extraction_decision(decision_path)
        if catalog.generation_token != decision.catalog_generation_token:
            raise ValueError("catalog and extraction decision tokens are nonmatching")
        from .pose.extraction import (
            run_pose_extraction_collection,
            verify_pose_extraction_generation_pair,
        )

        report = run_pose_extraction_collection(
            registry,
            catalog,
            decision,
            output_root,
            report_root,
            estimator_factory=_pose_estimator_factory,
        )
        payload = verify_pose_extraction_generation_pair(report)
    except Exception as exc:
        return _sanitized_error("pose_extraction_failed", exc)
    print(
        json.dumps(
            {
                "event": "pose_extraction_complete",
                "run_id": payload["run_id"],
                "generation_token": payload["generation_token"],
                "report_path": str(report),
                "recordings": [
                    {
                        "recording_id": row["recording_id"],
                        "frame_count": row["frame_count"],
                        "row_count": row["row_count"],
                    }
                    for row in payload["recordings"]
                ],
                "valid_for_cleaning_review": False,
                "tcc_authorized": False,
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def condition_pose_cli(argv: list[str] | None = None) -> int:
    """Run the fixed paired pose-conditioning transaction."""

    parser = argparse.ArgumentParser(prog="condition-pose")
    parser.add_argument("--extraction-report", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("experiments/03_pose_conditioning/runs"),
    )
    arguments = parser.parse_args(argv)
    extraction_report = Path(arguments.extraction_report).resolve()
    input_run_id: str | None = None
    input_token: str | None = None
    try:
        context = json.loads(extraction_report.read_text(encoding="utf-8"))
        if isinstance(context, dict):
            candidate_run_id = context.get("run_id")
            candidate_token = context.get("generation_token")
            if isinstance(candidate_run_id, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", candidate_run_id):
                input_run_id = candidate_run_id
            if isinstance(candidate_token, str) and re.fullmatch(r"[0-9a-f]{64}", candidate_token):
                input_token = candidate_token
    except (OSError, UnicodeError, json.JSONDecodeError):
        pass
    try:
        project_root = next(
            ancestor.parent
            for ancestor in (extraction_report, *extraction_report.parents)
            if ancestor.name == "reports"
        )
        output_root = Path(arguments.output_root)
        if not output_root.is_absolute():
            output_root = project_root / output_root
        output_root = output_root.resolve()
        try:
            output_root.relative_to(project_root)
        except ValueError as exc:
            raise ValueError("output root must remain within the project root") from exc
        config_path = project_root / "config" / "recordings.yaml"
        if not config_path.is_file():
            raise ValueError("fixed recording config is missing")
        report_root = (project_root / "reports" / "pose_conditioning").resolve()
        from .motion.conditioning import (
            run_pose_conditioning_collection,
            verify_pose_conditioning_generation_pair,
        )

        report = run_pose_conditioning_collection(extraction_report, output_root, report_root)
        payload = verify_pose_conditioning_generation_pair(report)
    except Exception as exc:
        return _sanitized_error(
            "pose_conditioning_failed",
            exc,
            stage="pose_conditioning",
            run_id=input_run_id,
            input_token=input_token,
        )
    print(
        json.dumps(
            {
                "event": "pose_conditioning_complete",
                "run_id": payload["run_id"],
                "generation_token": payload["generation_token"],
                "report_path": str(report),
                "recording_ids": payload["recording_ids"],
                "measurement_only": True,
                "valid_for_comparability_review": False,
                "dtw_authorized": False,
                "tcc_authorized": False,
                "form_or_quality_assessment_authorized": False,
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


def analyze_motion_representation_cli(argv: list[str] | None = None) -> int:
    """Run the thin, measurement-only Experiment 1 transaction."""

    parser = argparse.ArgumentParser(prog="analyze-motion-representation")
    parser.add_argument("--conditioning-report", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("experiments/03_motion_features/runs")
    )
    parser.add_argument(
        "--report-root", type=Path, default=Path("reports/motion_representation")
    )
    parser.add_argument("--write-cache", action="store_true")
    arguments = parser.parse_args(argv)

    conditioning_report = Path(arguments.conditioning_report).resolve()
    input_run_id: str | None = None
    input_token: str | None = None

    try:
        project_root = next(
            ancestor.parent
            for ancestor in (conditioning_report, *conditioning_report.parents)
            if ancestor.name == "reports"
        )

        try:
            context = json.loads(conditioning_report.read_text(encoding="utf-8"))
            if isinstance(context, dict):
                candidate_run_id = context.get("run_id")
                candidate_token = context.get("generation_token")
                if isinstance(candidate_run_id, str) and re.fullmatch(
                    r"[A-Za-z0-9_.-]{1,128}", candidate_run_id
                ):
                    input_run_id = candidate_run_id
                if isinstance(candidate_token, str) and re.fullmatch(r"[0-9a-f]{64}", candidate_token):
                    input_token = candidate_token
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass

        def contained(value: Path, field: str) -> Path:
            resolved = value.resolve() if value.is_absolute() else (project_root / value).resolve()
            if resolved != project_root and project_root not in resolved.parents:
                raise ValueError(f"{field} must remain within the project root")
            return resolved

        conditioning_report = contained(conditioning_report, "conditioning report")
        output_root = contained(Path(arguments.output_root), "output root")
        report_root = contained(Path(arguments.report_root), "report root")
        # Keep the dependency-heavy analysis module behind the command call.
        from .analysis.representation_experiment import (
            run_representation_experiment,
            verify_motion_representation_generation,
        )

        report = run_representation_experiment(
            conditioning_report,
            output_root,
            report_root,
            write_cache=arguments.write_cache,
        )
        payload = verify_motion_representation_generation(report, project_root)
    except Exception as exc:
        return _sanitized_error(
            "motion_representation_failed",
            exc,
            stage="motion_representation",
            run_id=input_run_id,
            input_token=input_token,
        )

    semantic = payload.get("semantic")
    if not isinstance(semantic, dict):
        return _sanitized_error(
            "motion_representation_failed",
            ValueError("verified payload is malformed"),
            stage="motion_representation",
            run_id=input_run_id,
            input_token=input_token,
        )
    conditioning = semantic.get("conditioning")
    authorization = semantic.get("authorization")
    recording_ids = conditioning.get("recording_ids", []) if isinstance(conditioning, dict) else []
    flags = authorization if isinstance(authorization, dict) else {}
    operational = payload.get("operational")
    run_id = operational.get("run_id") if isinstance(operational, dict) else None
    print(
        json.dumps(
            {
                "event": "motion_representation_complete",
                "run_id": run_id,
                "generation_token": payload.get("generation_token"),
                "report_path": str(report),
                "recording_ids": recording_ids,
                "measurement_only": True,
                "representation_review_required": True,
                "temporal_alignment_authorized": flags.get("temporal_alignment_authorized", False),
                "dtw_authorized": flags.get("dtw_authorized", False),
                "tcc_authorized": flags.get("tcc_authorized", False),
                "form_or_quality_assessment_authorized": flags.get(
                    "form_or_quality_assessment_authorized", False
                ),
            },
            ensure_ascii=True,
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


__all__ = [
    "catalog_recordings_cli",
    "extract_pose_cli",
    "condition_pose_cli",
    "analyze_motion_representation_cli",
    "pose_extraction_decision_cli",
    "pose_burst_audit_cli",
    "pose_feasibility_cli",
    "sample_recordings_cli",
]
