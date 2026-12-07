# Tai Chi motion: local, reference-relative feedback from ordinary video

Report repository for the final study, presented on 7 December 2026. It holds what we did, what
we found, and the main code and evidence behind the results.

Free to use under the [MIT licence](LICENSE): please credit Sugarph (see
[Licence and credit](#licence-and-credit)).

## The question

Two recordings of the same Tai Chi form: a **reference** and a **query**. Where, and in which
direction, does the query's arm differ from the reference, and how sure can we be? The answer is
a short, qualified sentence such as:

> R06: the query has a smaller projected right-elbow angle over reference 105.3–106.7 s; the
> signed 2-second window means range from −16.98° to −12.82°.

There is no overall score and no coaching advice. A sentence describes a measured difference
under stated conditions. It does not say the movement is wrong.

## What we did

1. **Pose from ordinary video.** MediaPipe finds 2D body points in each frame of the RGB video.
2. **Conditioning.** The points are cleaned and scaled to the body (variant `normalized_image_w9`).
   Angles such as the elbow angle are measured from them.
3. **Segmentation (S3).** The recording is cut where the motion energy changes strongly. We
   compared six ways of cutting (S0–S5) and kept S3 as the best we have. It is not proven better
   than equal-length windows.
4. **Time maps.** A time map pairs each reference moment with a query moment. Five maps are built
   for every comparison, each by constrained local DTW inside a coarse scaffold: an explicit
   pose-feature baseline, the same with the right-arm features removed, and three maps from a
   learned TCC embedding (three training seeds). They are sensitivity alternatives, not five
   independent confirmations.
5. **Local assessment.** The difference d = query − reference is averaged over a 2-second window,
   stepped every 0.2 s. A step passes three checks: enough pose in the window; at least 80% of
   the window beyond ±5° (0.05 body units for wrist position) on one side, under all five maps;
   and the five window means within that same threshold of each other. Three passing steps in a
   row, all of one sign, make an **episode**.
6. **Qualified sentences.** Each episode becomes deterministic text with the component,
   direction, reference-time interval, magnitude range and its caveats. Steps that cross a
   confirmed recording jump or lack local support are withheld, and the text says why.

Data: four of Prof Chen's RGB recordings, two pairs (P01: 1334/1355, P02: 1340/1346), each
compared in both directions.

## What we found

- **Cutting helps nearest-pose matching; ordered (DTW) matching does not need it.**
  [Segmentation × alignment findings](docs/segmentation_alignment_findings_2026-10-21.md).
- **Local windows find planted changes that whole segments miss: 32 against 0 of 47** reserved
  events. The 80% recall screen still failed.
  [Local assessment findings](docs/weeks/2026-10-28_assessment/local_assessment_findings_2026-10-30.md).
- **Four full comparisons give 115 local, qualified statements** (164.0 component-seconds; this
  counts overlapping time across components, not unique seconds of video).
  [Assessment method](docs/weeks/2026-11-06_assessment-s3/assessment_method_v1.md),
  [feedback closeout](docs/weeks/2026-11-13_feedback/closeout.md).

### Limits

- Exact frame matching is not verified. Under a deliberately wrong shared map, the method still
  produces false descriptions.
- The sentences have not been tested with readers.
- No pose-accuracy, technique-correctness or speed claim is made.

## Where things are

| Step | Code | Evidence | Read |
| --- | --- | --- | --- |
| Pose and conditioning | `scripts/w1_mp4_extract.py`; `src/taichi_motion/pose/`, `motion/` | (local only) | [video intake](docs/professor_rgb_video_intake_2026-10-16.md) |
| Segmentation, six methods | `scripts/run_segmentation_alignment_study.py`; `alignment/reference_scope.py` (S3), `segmentation/` | `reports/segmentation_alignment/` | [findings](docs/segmentation_alignment_findings_2026-10-21.md), [S3 report](docs/weeks/2026-11-06_assessment-s3/s3_final_report.md) |
| Five time maps | `scripts/train_segmentation_alignment_models.py`, `scripts/reference_relative_assessment.py`; `alignment/baselines.py`, `tcc.py` | `reports/reference_feedback/` | [reference-relative findings](docs/reference_relative_assessment_findings_2026-10-28.md) |
| Local assessment | `scripts/local_assessment_*.py`, `export_local_assessment_real.py`; `alignment/local_feedback.py` | `reports/local_assessment/`, `assessment_probe/`, `sustained_assessment/` | [method v1](docs/weeks/2026-11-06_assessment-s3/assessment_method_v1.md), [findings](docs/weeks/2026-11-06_assessment-s3/assessment_findings.md) |
| Source checks | `scripts/continuity_audit.py`, `source_validity.py` | `reports/video_integrity/`, `source_validity/` | [freeze readiness](docs/weeks/2026-11-06_assessment-s3/freeze_readiness_2026-11-07.md) |
| Sentences | `scripts/export_feedback_text.py`; `alignment/feedback_text.py` | `reports/feedback_text/v1_1/` | [spec](docs/weeks/2026-11-13_feedback/feedback_spec.md), [findings](docs/weeks/2026-11-13_feedback/findings.md) |

`docs/paper_materials/2026-10-21/` is a draft manuscript on the segmentation comparison. It
predates the assessment and feedback work.

The copied docs keep their original links. Links to files that are not in this repository's list
do not resolve here.

## What is not here

Recordings, participant video and frames, pose tables, time maps and model weights are not
included. The code can be read and its tests run, but the study cannot be rerun from video.
Six video-frame contact sheets in `reports/video_integrity/20261106_working/` are left out, so the
evidence manifests name some files that are not here. Side studies, review tools and the
presentation decks are not included either.

## Running the tests

Windows, Python 3.11. Tested with numpy 2.4.6, pyarrow 22.0.0, mediapipe 1.0.0, torch 2.14.1
(CPU), matplotlib 3.11.1, Pillow 11.3.0, imageio-ffmpeg 0.6.0, PyYAML 6.0.3 and pytest 8.4.2.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[preview,pose,analysis,tcc]" "pytest>=8,<9"
.\.venv\Scripts\python.exe -m pytest tests -q --basetemp=C:\t\pt
```

The short `--basetemp` matters. Two conditioning tests write deeply nested temporary files and
exceed the Windows path-length limit under the default temp folder.

Scripts run as modules from the repository root, for example
`python -m scripts.verify_feedback_text`. Most need the withheld local inputs.

## Layout

```text
src/taichi_motion/   package: pose, motion conditioning, segmentation, alignment, assessment, text
scripts/             entry points for each step
tests/               tests for the main path
docs/                method and findings docs, paper materials
reports/             saved evidence for the results above
```

## Licence and credit

Copyright (c) 2026 Sugarph. Released under the [MIT licence](LICENSE): you may use, change and
share the code, docs and findings, including commercially, as long as you keep the copyright line
and licence text. If you use or build on this work, please credit it as:

> Sugarph (2026). *Tai Chi motion: local, reference-relative feedback from ordinary video.*
> https://github.com/Sugarph/TaiChi_Motion_Report

[CITATION.cff](CITATION.cff) has the same reference for GitHub's "Cite this repository" button.
The licence does not cover the third-party packages the code uses (MediaPipe, PyTorch and others),
which keep their own licences.
