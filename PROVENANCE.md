# Provenance

## Source

- Development repository: `Sugarph/TaiChi_Motion_Experiment` (private).
- Version: commit `45b19e3`, clean working tree, copied on 7 December 2026.
- Files were copied byte-for-byte, so the saved hashes in `reports/` still match, with the
  exceptions below. [`provenance/copied_files.sha256`](provenance/copied_files.sha256) lists the
  SHA-256 of every copied file as it is here.
- This repository starts a fresh Git history. No development commits are included.

## Approval for this sharing

Recorded under the project's [sharing policy](SHARING_POLICY.md).

- **Approved by:** Sugarph (maintainer), 7 December 2026, in the maintainer's working
  conversation.
- **Recipients:** Prof Chen, and the 3D group.
- **Purpose:** a report repository for the final study: what we did, the findings, and the main
  code behind them.
- **Destination:** built locally, then pushed to a private GitHub repository under Sugarph's
  account. Sugarph grants the recipients access.
- **Material:** the approved list of 419 files (main-path code, tests, docs and compact
  evidence), less the two tests below, plus the new files listed below. Reviewer names in five
  files were kept as they are, by decision.
- Anything beyond this material, or any other recipient, needs a new approval.

## Changes from the source

| File | Change | Why |
| --- | --- | --- |
| `docs/professor_rgb_video_intake_2026-10-16.md` | Line with the absolute Windows path to the local video folder removed; the relative path kept, marked as not included | Local path |
| `tests/test_feedback_text_export.py`, `tests/test_source_validity_export.py` | Left out | They hash-check the withheld contact sheets and cannot pass without them |

New files, not in the source: `README.md`, `NOTICE.md`, `PROVENANCE.md`, `.gitignore`,
`provenance/copied_files.sha256`, `provenance/withheld_files.txt`.

## Withheld

- **Participant images:** the six video-frame contact sheets in
  `reports/video_integrity/20261106_working/` ([list](provenance/withheld_files.txt)). The
  evidence manifests still name and hash them. As a result, `export_feedback_text`'s input check
  and `export_source_validity`'s evidence check pass only in the source repository.
- **Restricted research data:** recordings, participant video and frames, pose tables,
  conditioned pose files, time maps (`maps.npz`, saved map CSVs), and model weights (MediaPipe
  model file, TCC encoders). The TCC encoders were trained on the March 2024 RealSense
  recordings, which are also withheld.
- **Not part of the main path:** side studies (UMONS AI segmentation, W1–W4, E1–E8, RealSense
  inspection and preview, S2 directional support, S3 count-investigation scripts, B1/B2 video
  review), review UIs in `tools/`, and presentation decks and their figures.
- **Internal material:** agent instructions, handoffs, work logs, maintenance notes, transfer
  notes, and `config/` (local paths and recording hashes).

## Notes on the copied code

- `src/` holds the main path's import closure. Some of its modules come from the earlier
  RealSense milestone: `pose/__init__.py` and `frame_stream.py` import them, so they are kept.
  Nine further `alignment/` and `segmentation/` files are kept because the source-hash checks
  read those folders as a whole.
- `src/taichi_motion/experiment_cli.py` is kept for one conditioning test.
- `pyproject.toml` is unchanged. Some of its console scripts point to modules that are not
  included. Its comment that the pipeline never imports torch is out of date: the assessment
  scripts import torch.
- `.gitattributes` is unchanged. It pins line endings for files whose bytes are hashed.

## Checks run on this copy

- **Hashes:** all 417 kept files match the source byte-for-byte, except the one edited doc.
- **Withheld files:** none of them are present.
- **Tests:** run with `PYTHONPATH=src` against this copy's own modules (Windows, Python 3.11.9).
  **617 passed**, none failed or skipped, on commit `d20ce9c` with a short `--basetemp`. Under the
  default temp folder, two conditioning tests hit the Windows path-length limit; they fail the
  same way in the source repository.
- **Sensitive strings:** the kept files were searched for user folders, project drive paths,
  OneDrive and Canva links; none were found.
  - Reviewer names appear in six files, kept by decision: the five approved files plus
    `.gitattributes`, which names a withheld review folder.
  - A few generic temporary run folders (`D:/tc-…`, `C:/Temp/…`) appear inside hash-pinned
    evidence files and are left as recorded.
- **Media:** no video, video frames, maps or weights are present. The remaining PNGs are charts
  and stick-figure plots.
