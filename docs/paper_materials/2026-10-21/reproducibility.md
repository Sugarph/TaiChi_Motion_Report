# Reproducibility and availability notes

## Evidence identity

Study commit: `fe51f49` (`research: complete S0-S5 alignment study and reserved validation`).
Canonical generation: `reports/segmentation_alignment/20261021_native_v2/`.
The earlier interrupted native generation is historical, not a source for
paper results. This paper-material batch is an editorial derivative and does
not change any study result or default method.

- [Frozen configuration](../../../reports/segmentation_alignment/20261021_native_v2/frozen_configuration.json)
- [Consolidated manifest](../../../reports/segmentation_alignment/20261021_native_v2/consolidated/manifest.json)
- [Closeout verification](../../../reports/segmentation_alignment/20261021_native_v2/closeout_verification.json)
- [Independent numerical audit](../../../reports/segmentation_alignment/20261021_native_v2/final_numeric_audit.json)
- [Exact executed sources](../../../reports/segmentation_alignment/20261021_native_v2/executed_sources.zip)
- [Final reporting/verification source snapshot](../../../reports/segmentation_alignment/20261021_native_v2/closeout_sources.zip)

The recorded closeout suite passed 1,361 tests with one skip and 63 warnings.
The independent saved-output audit passed 118,404 scalar checks across all
3,762 local cells. These are historical execution results documented by the
linked artifacts; this editorial batch verifies exported assets without rerunning
training or the experiment matrix. Warnings and the skip are not silently
relabelled as clean passes.

## What a GitHub clone contains

| Versioned | Local and not included |
|---|---|
| Code, tests, frozen settings, compact CSV/JSON evidence, figures and source snapshots | Original RGB/depth recordings, pose tables, full maps and raw local paths, trained weights and caches |
| Paper text, table subsets and SHA-256 manifest | An immediately executable full experiment without data preparation |

The original videos were supplied through the professor's share. Their access
and redistribution terms have not been established for a paper release. Do not
describe them as a public benchmark, promise download access, or invent an
ethics/consent approval. The authors must confirm the appropriate statement.

Draft availability wording, subject to author/data-owner confirmation:

> Analysis code, frozen settings, compact numerical results and diagnostic
> figures are provided in the project repository. Original recordings,
> conditioned pose data, full correspondence traces and trained weights are
> not included in that repository. Reproducing the full experiment requires
> access to those inputs and the documented preparation steps. Recording
> redistribution and participant-related publication statements remain to be
> confirmed before submission.

## Reuse the paper tables

From the repository root, either Python 3 environment can validate this packet:

```bash
python3 docs/paper_materials/2026-10-21/export_tables.py --check
```

The standard-library-only script checks frozen input hashes, derives the four
CSV/Markdown table exports and compares their bytes with the committed exports.
Without `--check`, it rewrites only this package's generated tables and manifest,
after validating the study's original consolidated hashes. It does not run any
experiment or alter the report generation. Numeric CSV strings are preserved
from the original source fields; display tables round to four decimals.

`asset_manifest.json` identifies source CSVs, existing figures, configuration,
verification records and generated tables. It is not a claim that raw recordings
or weights have been distributed. Manual manuscript prose still requires author
review; table verification alone cannot certify the interpretation.

## Reproduce the actual study later

Follow the [findings reproduction section](../../segmentation_alignment_findings_2026-10-21.md)
and [running work log](../../segmentation_alignment_study_work.md), using the
established Windows `.venv/Scripts/python.exe` environment. The saved generation
must be preserved: training refuses to replace weights, the report refuses to
overwrite consolidated evidence, and resume validates source/input/model identity.
Changed code or new data requires a new output generation.

Large local artifacts are under `outputs/segmentation_alignment/`: native-v2
traces, `models_20261021/seed{0,1,2}/` and `P02/`. The P01 mapping-curve figure
uses those local traces, so the PNG is available in a clone but complete curve
regeneration requires the local inputs. Per-case manifests preserve their
identities even when the bulk files are absent.

Timing measurements are shared-machine CPU observations. Fits took 62.7 seconds
total, development 799.4 seconds, and the reserved matrix 59.0 seconds; reserved
pose extraction separately took 139.9/133.7 seconds. Conditioning is additional.
Sampled peak process working sets were about 802.5/618.6 MiB for development/
reserved runs. Reused preparation entries must not be summed as fresh work,
and grouped local matching/export times are not per-matcher speed benchmarks.
