# Source validity integration checkpoint — 2026-11-06

The user accepted the policy recommendation. Current-packet reporting now uses the **2-second reporter with confirmed source-cut and unknown-support exclusions**. The 1-second reporter and confirmed-plus-uncertain scenarios remain experimental/sensitivity evidence. This does not freeze or claim validation of the entire method.

[Qualified export](qualified_report.json) contains all 380 component reports: **115 retained episodes, 164.0 component-seconds**, versus 118 episodes / 167.2 seconds originally. Separate removal fields record 2.8 source-cut seconds and 0.4 insufficient-support seconds. Empty output has no numerical assessment score; it is not a good-performance result. Retained episode boundaries and signed center-mean bounds come unchanged from the [tested validity evidence](../20261106/README.md). These bounds are not one episode score. No source video, conditioning, S3 boundary, saved map or original report was edited.

The [local review page](../../../tools/matching_review/index.html) displays source/context warnings, a collapsed optional numerical panel and a complete-report download. The page's notes export includes current validity metadata alongside unchanged human responses. Confirmed context jumps and uncertain sensitivity context are distinguished. Source-clear means only no audited cut in known support; it does not establish correct correspondence. The two players remain independent.

## Reproduce

```powershell
.venv/Scripts/python.exe scripts/export_source_validity.py
.venv/Scripts/python.exe -m pytest tests/test_source_validity_export.py tests/test_source_validity.py -q
.venv/Scripts/python.exe tools/matching_review/check_ui.py
```

The exporter verifies both prior evidence manifests and rejects missing, changed or empty evidence. Its own hash and the evidence-manifest hash are embedded in the export. It writes a new report and page data only. Scope is these four recordings and saved maps; a future run requires new source evidence and regeneration, not automatic reuse of these labels. Historical exports retain their original status and must not be presented as qualified results.

## User task and freeze boundary

Review **R03, R05 and R06**, at most three minutes each, using the [guide](../../../docs/weeks/2026-11-06_assessment-s3/matching_review_guide.md). Record comparable movement phase, visibility, one sentence, and an optional anchor; uncertainty is acceptable. Keep the numerical panel closed until observations are recorded. Return downloaded JSON. This deliberately selected qualitative subset is not an accuracy evaluation. R01/R07 are held out of continuous-motion judgment because of source jumps.

Method freeze remains pending interpretation of those observations and the final reporting scope. Existing failed recall and shared-wrong-map results remain part of the findings; this integration does not overturn them. No new research experiment or parameter tuning was run.

Full regression suite: **1,449 passed, 1 skipped**, 63 warnings, 373.50 seconds. Browser integration checks passed. Independent review found no important issues; stale status wording was corrected. No method-wide freeze or new accuracy claim.
