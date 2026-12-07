# Assessment freeze-readiness evidence — November 7

Weekly presentation: **November 11**. [Method specification](../../../docs/weeks/2026-11-06_assessment-s3/assessment_method_v1.md), [slide material](../../../docs/weeks/2026-11-06_assessment-s3/presentation_material_2026-11-11.md), [work log](../../../docs/weeks/2026-11-06_assessment-s3/assessment_work.md).

## Reproduction result

Recomputed all **380primary2-second reports** from saved conditioned poses and five saved maps, starting from revision`7b163a2`. Each entire report object (center decisions, episode values and whole-parent result) is exactly equal to its saved packet. Across the four directions this includes18,080centers and118original episodes.

Source-validity replay was written separately under `outputs/assessment_freeze/20261107/source_validity`; it reproduced nine source-validity/preprocessing result files byte-for-byte. All53protocol source/input hashes and8protected map/report hashes match. The qualified report reconstructs exactly, as does the browser data projection: **115episodes/164.0component-seconds**. See [verification.json](verification.json).

This is reproduction from saved conditioned poses and fixed maps, not video-to-pose re-extraction, TCC retraining, S3/map regeneration or real accuracy validation. No parameters were selected. The preprocessing test replays actual functions near12cuts, but does not reset upstream detector state.

## Presentation assets

- [PNG](weekly_summary.png) / [SVG](weekly_summary.svg): three explicitly separate evidence sets—real output retention, known-clock controlled recall, wrong-clock negatives.
- [Calculation table](presentation_numbers.csv): values, numerators/denominators where applicable, formula, source and scope.
- [Worked examples](worked_examples.json): exact R03/R05/R06/R07 episode values. R05 retains1.0s, R06 retains1.4s; R03 andR07 have no qualified output for different reasons. No output is not a good score.
- [Environment](environment.json): local package/runtime snapshot. Installing this snapshot alone does not supply ignored video/pose/model inputs.

## Reproduction commands

Original run (completed output refuses overwrite):

```powershell
.venv/Scripts/python.exe -u -m scripts.verify_assessment_freeze
.venv/Scripts/python.exe -m scripts.build_freeze_presentation_assets
.venv/Scripts/python.exe tools/matching_review/check_ui.py
.venv/Scripts/python.exe -m pytest -q --basetemp D:/tc-freeze-20261107
```

To independently repeat the verification without replacing this checkpoint, choose fresh local output directories:

```powershell
.venv/Scripts/python.exe -c "from pathlib import Path; from scripts import verify_assessment_freeze as v; v.OUT=Path('outputs/assessment_freeze/recheck_report'); v.BULK=Path('outputs/assessment_freeze/recheck_bulk'); v.main()"
```

Run from repository root with the local conditioned poses, original report packets and map files present. The verifier rejects source/hash drift and writes a completion record only after all assertions pass. It does not silently reconstruct missing raw inputs. The first direct-path invocation failed to import the scripts package; using module invocation from repo root resolved the environment-path issue without changing the method.

## Freeze boundary

Recommendation: retain the2s/source-qualified configuration and explicitly limited reference-relative claim. Present the failed recall and wrong-clock stress alongside useful examples. The1s reporter and uncertain-cut scenario stay comparative evidence. Three broad human observations are not frame-level ground truth.

Full project freeze remains pending the collaborator's S3 interface and final claim decision. An S3 explanation can be documented without changing these results; changed boundaries require separately evaluated/versioned downstream evidence. No further threshold sweep is proposed. Method decision targetNov16or earlier; hard freezeNov20; final presentationDec7.

## Final verification

Full suite: **1,449 passed, 1 skipped**,63warnings in315.29s. Browser checks and visual figure inspection passed. Independent review requested explicit evaluation definitions; those are now included in the method and backup material. No remaining important findings. [Validation](validation.json) and [pinned input inventory](input_inventory.json). No original protocol/map/report changed.
