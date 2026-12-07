# Source-aware local validity checkpoint — 2026-11-06

Research-only postprocessing; no production default or method freeze. [Work log](../../../docs/weeks/2026-11-06_assessment-s3/assessment_work.md), [predeclared plan](../../../docs/weeks/2026-11-06_assessment-s3/source_validity_plan.md), [preceding continuity audit](../../video_integrity/20261106_working/README.md).

## Question and scope

Does a local feedback measurement depend on both sides of an audited source-content jump, including preprocessing support? Four current P01/P02 recordings, both comparison directions, fixed S3 boundaries, five saved alignment maps, 95 parent intervals and 380 component-intervals. Primary scenario uses 12 visually confirmed jumps; sensitivity adds three uncertain transitions. These assistant-inspected candidates are not an exhaustive source-error ground truth.

## Implemented rule

Trace saved masked-pose support through one-frame gap interpolation, centered quadratic nine-frame smoothing, per-frame pelvis/torso normalization, native sampling brackets, and the local assessment window on reference and all five query maps. Conservative support unions all 33 landmarks, including normalization dependencies. For each native support interval, a cut is crossed when `low_raw < cut_frame <= high_raw`.

A center is **cut-dependent** if any required local support crosses an audited cut; **unknown** if required native support or mapping is missing/outside the available domain; otherwise **clear**. Existing boundary exclusions remain. Remove only previously emitted cut/unknown centers and regroup with the original 0.6-second minimum duration. All retained center measurements are unchanged. Clear means no audited cut in this known local support; it does not establish correct correspondence or technique.

| Stage | Dependency and qualification |
|---|---|
| One-frame interpolation | Immediate raw neighbors; synthetic unit test exercises extension. No filled coordinates occurred in these four real inputs. |
| Nine-frame smoothing | Four native frames on either side. Eight pose frames per confirmed cut depend on both sides. |
| Normalization / assessment features | Framewise normalization, angles and wrist coordinates; no recordingwide fitted normalization scale. |
| Sampling / local windows | Native brackets and mapped query envelope are included; conservative envelopes may over-withhold. |
| S3 energy | Central differences extend local support to ten frames per cut. S3 also has broader smoothing, a recordingwide quantile and refractory selection; this audit does not certify global segmentation independence. |
| TCC / DTW correspondence | Existing maps are held fixed. Sequencewide alignment effects are not repaired or bounded by a local mask. |
| MediaPipe | Trace begins at saved masked poses; upstream temporal tracking state was not reset or re-extracted. |

## Preprocessing verification

Replayed the actual production interpolation, smoothing and normalization around all 12 confirmed cuts, once continuously and once split at the cut. Each split makes eight nearby smoothed pose frames unavailable. Outside predicted support, the full and split normalized coordinates are exactly identical (726 compared coordinate values per cut). All 528 newly unavailable coordinate values per cut lie inside predicted support. Across the confirmed set this is 96 cut-dependent pose frames; adding the derivative neighbor gives 120 locally dependent energy frames. These counts do not estimate missing real time.

Recomputation also matches saved conditioned coordinates exactly at their stored float32 precision. The initial check compared float64 recomputation to float32 storage with an inappropriate 1e-8 tolerance and failed at approximately 1.16e-7. Inspection confirmed float32 schema; casting the replay to the stored representation gives exact equality at all 12 cuts. No scientific threshold or source data was changed.

## Feedback retention

Units below are **component-seconds** summed across reports, not unique video duration, accuracy or recall. These are postprocessing costs conditional on saved correspondence.

| Scenario | Window | Original seconds / episodes | Point-only mask retained seconds | Cut removal | Unknown removal | Fragment loss | Final seconds / episodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Confirmed | 2 s | 167.2 / 118 | 164.8 | 2.8 | 0.4 | 0.0 | **164.0 / 115** |
| Confirmed | 1 s | 274.2 / 244 | 267.2 | 8.6 | 0.4 | 2.2 | **263.0 / 235** |
| Expanded | 2 s | 167.2 / 118 | 163.0 | 4.6 | 0.4 | 0.0 | 162.2 / 112 |
| Expanded | 1 s | 274.2 / 244 | 262.4 | 13.6 | 0.4 | 3.8 | 256.4 / 230 |

Conservation: original = cut removal + unknown removal + fragment loss + retained. Fragment loss is clear time that no longer forms a sufficiently long contiguous episode after exclusions.

Confirmed cut support touches **13/95 parents**; unresolved support touches seven, with one overlap: union 19 parents / 76 component-intervals. Expanded: 19 cut parents plus seven unknown, with two overlaps: union 24 / 96. The summary CSV's `exposed_parents` includes both cut and unknown; 19 is not the count of cut-dependent parents.

The 0.4 seconds of unknown removal per width comes from two right-wrist-x centers near the ends of the two P01 directions. This stricter support requirement has a cost separate from source cuts and the old 80% coverage criterion. Consequently, whole-report identity without cuts is not promised. Fully supported no-cut primitive cases remain clear.

R01 still emits no feedback. R07's remaining 1-second candidate output falls from 2.2 original seconds (0.8 under point-only masking) to **zero**; its 2-second 0.6-second episode also remains fully withheld. This is a useful case-level consequence despite small aggregate removal.

## Verification and reproducibility

- Four new tests exercise smoothing support, interpolation expansion, impossible support, bracket/envelope mapping and unknown/no-cut behavior; initial missing-module failures preceded implementation.
- Full suite: **1,446 passed, 1 skipped**, 63 warnings, 326.87 s.
- Independent read-only review: no important findings; checked hashes, duration accounting, retained centers and values. Reports with no removals preserve episode counts/bounds (608 primary and 568 expanded scenario reports).
- 53 protocol source/input hashes and eight protected report/map hashes verified. Original videos, conditioned poses, S3, maps and reports unchanged.

Commands, from the repository with local data present:

```powershell
.venv/Scripts/python.exe scripts/source_validity.py predeclare
.venv/Scripts/python.exe scripts/source_validity.py run
.venv/Scripts/python.exe scripts/check_source_preprocessing.py
.venv/Scripts/python.exe -m pytest -q --basetemp D:/tc-sourcevalid-full-20261106
```

The frozen runner refuses to overwrite a completed experiment. `protocol.json` pins execution inputs. `center_validity.csv` gives center labels; `component_impact.csv` gives conserved totals; `retained_episodes.csv` gives retained intervals and original center-mean bounds. `native_dependency.csv` and `preprocessing_replay.csv` record support and replay checks. `review_case_impact.csv` joins component impact to the preceding audit's review-case labels. Bulk local pose/map inputs remain outside Git.

## Stop point before freeze

The proposed local exclusion rule is implemented and tested, but not adopted as the production method. A defensible freeze choice is to retain it as a mandatory source-validity qualification for any reported local feedback, with confirmed versus uncertain handling stated explicitly. Keep unknown-support exclusions separately reported. This does not resolve the existing recall failure or shared-wrong-map failure and does not justify switching to the 1-second reporter.

No attempt was made to recover missing motion, infer missing real duration, retrain, globally rematch or certify the rest of each recording as independent of source defects. The next decision is policy adoption and reporting scope, not another parameter search. R01/R07 continuous-motion judgments remain unsuitable across the identified cuts.
