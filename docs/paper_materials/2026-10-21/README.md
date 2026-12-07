# Paper materials — first batch, 2026-10-21

Status: **preliminary manuscript material from completed experiments**, not a
submission-ready paper. This package organizes the frozen S0–S5 alignment study;
it adds no experiments, method tuning, new scores or significance claims.

Working paper angle: **How segmentation changes temporal correspondence in
reference-based Tai Chi comparison**. The strongest current evidence concerns
search restriction, matching rules and observation support. A claim of improved
Tai Chi assessment still needs independent validation.

## Use this package

| Material | Purpose |
|---|---|
| [Manuscript draft](manuscript_draft.md) | Copyable abstract, motivation, results and discussion |
| [Methods and metric definitions](methods.md) | Dataset roles, algorithm settings, formulas and aggregation |
| [Tables](tables.md) | Four numbered tables, captions and full-precision CSV exports |
| [Figure captions](figure_captions.md) | Five existing figures with selection notes and caveats |
| [Claim-to-evidence map](claims_and_next_evidence.md) | Defensible claims, unsupported claims and remaining paper work |
| [Reproducibility and availability](reproducibility.md) | Exact study identity, artifact inventory and access limits |
| [Reference starter](references.md), [BibTeX](references.bib) | Three verified foundational references; literature review incomplete |
| [Asset manifest](asset_manifest.json) | SHA-256 identities of source evidence, figures and table exports |

Read the raw timing matrix **together with** the comparison on shared observed
support. The large raw feature-NN improvement mostly disappears after that
support restriction. Real-video map changes must never be titled “accuracy.”

The source of record remains the [study findings](../../segmentation_alignment_findings_2026-10-21.md),
[frozen plan](../../segmentation_alignment_study_plan_2026-10-21.md) and
[work log](../../segmentation_alignment_study_work.md). Study code/results were
committed as `fe51f49`; this package is a later editorial layer. Figures stay in
the original report folder rather than being copied into a second evidence set.

## Suggested eventual paper order

1. Motivation: interval-level differences depend on frame correspondence.
2. Method: segmentation, flexible query scopes, representation and matcher.
3. Protocol: known-clock controls, observation support and reserved recordings.
4. Results: paired timing comparison, mechanism checks, real-map diagnostics.
5. Discussion: what this supports for assessment and what remains unvalidated.

Use Table 2 as the principal comparison and Table 1 as its necessary context.
Table 3 tests alternative explanations. Table 4 and the real-map figures show
recording transfer without claiming correctness. Supplementary methods preserve
settings and evidence details. Authors, venue, publication permissions and final
paper contribution remain to be decided.
