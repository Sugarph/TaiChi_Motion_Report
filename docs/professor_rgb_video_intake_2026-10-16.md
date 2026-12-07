# Professor-provided RGB videos: intake and proposed pairs

Downloaded on 2026-10-16 from the share supplied by the user. **All 10 original
RGB videos are available locally**, preserving the source folder and file names.
No depth videos or combined RGB/depth variants were downloaded.

## Location and integrity

Local root: `data/external/professor_share_20261016/` (not included in this repository).

- 10 MP4s; 1,715,948,031 bytes (about 1.72 GB / 1.60 GiB).
- 37 min 11.3 s total; 44,626 decoded video frames.
- Every video is H.264, 640×480, reported 20 fps.
- All downloads match the remote listed sizes; each has a local SHA256 checksum.
- All ten passed full first-video-stream decoding with FFmpeg `-xerror`.
- Ten distinct file hashes; no claim of perceptual duplicate detection.
- Original bytes were not transcoded, trimmed, renamed or mirrored.

[Video inventory and checksums](../reports/professor_rgb_intake/20261016/video_inventory.csv)
and [verification summary](../reports/professor_rgb_intake/20261016/download_verification.json)
are stored in the repo. The raw videos, original share listing, download manifest,
frame samples and decode logs stay under Git-ignored `data/external/`.
Cloning this repository does not supply the MP4s.

The requested Chrome computer-use runtime could not initialize because its
`sandboxCwd` handling rejected the WSL workspace URI, even after reset. Instead,
the public File Browser share API supplied the directory listings and downloads.
The server uses a self-signed certificate: download connections were pinned to
the SHA256 of its first observed certificate. That provides continuity, not
independent CA-authenticated identity. No credentials, browser settings or system
security settings were changed. The exact source URL and certificate fingerprint
are recorded in the local download manifest.

The listing contained RGB, depth-colormap and combined variants. Selection was
exactly `original_*.mp4`, one per folder. Several combined variants were empty;
that does not affect the successfully decoded originals. These variants are
alternative products for a recording, not additional independent motion samples.

## Inventory

| Recording folder | Duration (s) | Frames | Initial visual context |
| --- | ---: | ---: | --- |
| 20231120_0853 | 205.60 | 4,112 | Wooden floor; substantial near-camera cropping in sampled frames |
| 20231120_0856 | 211.00 | 4,220 | Wooden floor; wider framing than 0853 in sampled frames |
| 20231120_0947 | 224.60 | 4,492 | Red-floor room; forward-facing start |
| 20231120_0954(back) | 178.35 | 3,567 | Red-floor room; back-facing start, consistent with folder label |
| 20231120_1005 | 282.50 | 5,650 | Blue-floor room; longer clip and near-camera exit at the end |
| 20231124_1334 | 212.75 | 4,255 | Blue-floor room; useful initial comparison candidate |
| 20231124_1340 | 240.05 | 4,801 | Blue-floor room; reserved comparison candidate |
| 20231124_1346 | 231.25 | 4,625 | Blue-floor room; reserved comparison candidate |
| 20231124_1355 | 217.60 | 4,352 | Blue-floor room; useful initial comparison candidate |
| 20231124_1400 | 227.60 | 4,552 | Blue-floor room; duration/session comparison candidate |

Visual screening used five independent samples per video: 2 s, 25%, 50%, 75%,
and two seconds before the end. It does not establish that every clip contains
the same complete form, that corresponding stages occur at those fractions, or
that either performance is correct. No performer identities or skill labels
were inferred.

[Contact sheet 1: November 20](../reports/professor_rgb_intake/20261016/contact_sheet_1.jpg)

[Contact sheet 2: November 24](../reports/professor_rgb_intake/20261016/contact_sheet_2.jpg)

## Five provisional test pairs

The [machine-readable pair plan](../reports/professor_rgb_intake/20261016/pair_plan.csv)
includes both relative file paths. Each pair also has a local
`data/external/professor_share_20261016/pairs/Pxx/pair.json` manifest. Paths in
these manifests resolve from the project root. Pairing does not duplicate media.

| Pair | Candidate reference → query | Purpose |
| --- | --- | --- |
| P01 | 20231124_1334 → 20231124_1355 | First pilot: similar setting and close duration; confirm stages and pose quality first |
| P02 | 20231124_1340 → 20231124_1346 | Reserved validation pair after pilot settings freeze |
| P03 | 20231120_0853 → 20231120_0856 | Framing/cropping stress case, unsuitable as the first clean quality comparison |
| P04 | 20231120_0947 → 20231120_0954(back) | Front/back-view stress case; test correspondence/support, not raw 2-D quality |
| P05 | 20231120_1005 → 20231124_1400 | Larger duration difference and different recording-date filenames; check shared content |

Every file appears in exactly one pair. These are file-disjoint groups, not a
claim of independent subjects or independent capture conditions. Candidate
reference/query denotes a computational direction, **not a teacher/student or
correct/incorrect assignment**. The professor's provision of a dataset does not
by itself label every included execution as a quality reference.

## How these enter W1/W2

1. Start with P01, keeping the original files immutable. Review start/end waiting,
   walking into/out of view, full-body visibility and movement-stage compatibility.
   Record any working intervals separately rather than editing the originals.
2. Extract 2-D poses using the existing model and an explicit MP4 adapter. These
   are MP4 presentation clocks, not the original `.bag` sensor timestamps. Use
   actual presentation timestamps and retain source frame IDs; do not borrow the
   old 30 fps clock or silently multiply/divide times. A nominal 20 fps does not
   prove the original acquisition timing was preserved in the export.
3. Inspect wrist/elbow/shoulder coverage and tracking before applying S3. The
   background, viewpoint and framing differ from the existing 2024 recordings.
   Finite landmarks alone are not evidence of accurate tracking.
4. Freeze extraction/normalization and run current S3 first. Review boundaries
   and obtain stage anchors before interpreting cross-recording residuals.
   Segment numbers are local: old A_S17 is not a movement label in these videos.
5. Use the existing W2 component-card format after valid correspondence exists.
   Keep P02 out of parameter tuning; approach P03/P04/P05 as explicit stress cases.
   Front/back projection changes must not be scored directly as technique errors.

This intake performed downloads, checksum/size verification, full decoding,
metadata extraction, sampled visual inspection and pair organization only.
No pose extraction, segmentation run, alignment refinement or technique scoring
was started. The original W3/W4 S17/S3 handoff remains usable; this dataset is an
additional test resource rather than a replacement for that case evidence.
