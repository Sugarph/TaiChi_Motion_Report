# Feedback text v1 — specification

Prepared November 14, 2026, from the direction agreed November 13.
Status: **planned**. This specifies the next layer; it does not declare that it
is implemented, evaluated or frozen.

## Intent and approach

Explain qualified reference-relative measurements faithfully and make their
limits understandable. The intended reader is a student or professor who need
not remember every previous experiment or know named Tai Chi forms.

| Approach considered | Benefit | Cost / decision |
|---|---|---|
| Deterministic templates over saved evidence | Every statement can be traced and tested; no model dependency | Selected direction; limited to supported measurements and reasons |
| LLM-generated explanations | Flexible phrasing | Adds unsupported-inference and reproducibility problems without validating matching; deferred |
| New motion descriptors or corrective scoring | Could eventually explain more aspects of technique | Requires new measurements, criteria and validation near freeze; outside this cycle |

The user agreed to the template-based direction. English is the initial output
language, consistent with the presentation; translation is a separate reviewed
wording version if later requested. Numeric details remain accessible under the
short observation.

## Fixed scientific boundary

Use the [current numerical method](../2026-11-06_assessment-s3/assessment_method_v1.md)
and the [qualified packet](../../../reports/source_validity/20261106_integration/qualified_report.json).
Retain S3, the five saved maps, `normalized_image_w9`, 2-second windows, 0.2-second
sampling, 80% support/persistence requirements, 5-degree/0.05-body-unit thresholds,
0.6-second minimum episodes and confirmed-source exclusions.

No pose extraction, training, map regeneration, threshold search, boundary
change or new measurement is part of this cycle. The failed recovery screen and
wrong-clock false output remain in the final discussion. All maps agreeing is
not independent confirmation. Source qualification does not validate matching.

The primary text describes measured larger/smaller projected elbow angles or
larger/smaller normalized wrist x/y. It does not diagnose anatomical motion,
Tai Chi correctness, severity, speed, timing mistakes or an overall score.
An empty result is not zero difference and does not mean correct movement.

“Appears more bent in this view” is an optional, explicitly conditional elbow
gloss to review separately. It is not required for v1. Do not introduce anatomical
left/right or higher/lower wrist instructions from image-coordinate signs.

## Inputs and provenance

Required saved inputs:

- `reports/source_validity/20261106_integration/qualified_report.json`:
  source-qualified report objects and selected R01–R08 case lookup.
- `reports/source_validity/20261106/center_validity.csv`: source and original
  reporter statuses, selected only where `scenario=confirmed` and `window=2.0`.
- `reports/source_validity/20261106/artifact_manifest.json` and
  `reports/video_integrity/20261106_working/artifact_manifest.json`: existing
  evidence integrity checks, using their repository-root paths.
- `reports/source_validity/20261106_integration/artifact_manifest.json`:
  integrity of the qualified export and its integration artifacts.
- `reports/assessment_freeze/20261107/worked_examples.json`: independently
  inspectable R03/R05/R06/R07 examples for acceptance checks.

Pin exact input hashes, source revision, specification hash and template version
before the first feedback run. Check the qualified packet against its recorded
source manifest and the prior reproduction evidence; do not regenerate or
overwrite the old export merely to obtain a hash. Preserve its `method_frozen`
value. A later freeze decision belongs in a new versioned record.

Only the four declared components and the existing primary policy are accepted
by the first real-packet exporter. Synthetic fixtures are a separate test input,
clearly labelled and never added to the real counts. An unknown schema, policy,
component, nonfinite required value, inconsistent sign, duplicate report identity
or broken provenance fails validation instead of generating plausible text.

## Output contract

The planned output schema is `taichi-feedback-text-v1`, with independent
`template_version`, `input_hashes`, `policy_id` and `feedback_status=experimental`.
Carry the input's `method_frozen` flag without promoting it.
Each output record wraps one original component report:

| Field | Rule |
|---|---|
| `record_id` | Stable combination of case ID, zero-based segment index and component |
| `source_record` | Exact deep copy of the input report, including raw string/number representations, episodes, statuses and null score |
| `episode_messages` | One message per retained episode in input order, with `episode_index` pointing into `source_record.episodes` |
| `summary` | Whether this component has a retained observation or no reportable feedback |
| `explanations` | Evidence-backed reasons with their scope; several may coexist |
| `evidence_status` | Source-support qualification and unverified matching kept distinct |

Each episode message contains `title`, `observation`, `reference_interval_text`,
`detail` and `limitations`. No sentence replaces the raw numbers. No new episode,
merged interval, severity order or score is introduced. The export must account
for all 380 reports, including empty ones; zero output is never silently dropped.

Use reference time for episode bounds. There is no independently verified query
interval in the saved episode. A video search range is context only, not the
episode's estimated matched duration. A future mapped query display would need
a named map and an explicit estimated-time label; it is not required here.

## Message construction and examples

For each episode, use `direction` together with the sign of the saved signed-mean
range. Negative means query less than reference; positive means greater.
Reject contradictions rather than taking absolute values and guessing direction.

Preserve internal values. Display times/duration to one decimal place, angles to
two decimals and body units to three decimals. Display rounding must not affect
decisions or totals. Reject a display that reverses/collapses a positive interval,
or hides a nonzero signed value as zero; such an input needs explicit handling
before a v1 message can be published. The current valid episode ranges should
not reach these formatting limits. Never show negative zero.

The range is the minimum and maximum of constituent signed window means across
retained centers/maps. It is not a confidence interval, peak error, percentage
error or independently computed episode mean.

**R06, retained elbow example**

> Possible right-elbow difference
>
> The query's projected right-elbow angle was smaller during reference time
> 105.3–106.7 s (1.4 s).
>
> Signed window means: −16.98° to −12.82° across the tested maps and windows.
> Exact matching remains unverified. No audited source cut crosses the checked
> local support; this does not establish correct matching or technique.

**R05, retained wrist example**

> Possible right-wrist position difference
>
> The query's normalized right-wrist x coordinate was larger during reference
> time 142.1–143.1 s (1.0 s).
>
> Signed window means: +0.140 to +0.272 body units. This is an image-coordinate
> measurement, not an anatomical direction or percentage error. Exact matching
> remains unverified.

Define x/y as the horizontal/vertical coordinate used by the saved representation.
Do not convert that definition into a body-relative or corrective instruction.

**R07, removed candidate**

> No reportable feedback for this component. The original 0.6-second candidate
> was withheld because its required source support crosses a confirmed recording
> jump. This does not mean the movement matches the reference.

**R03 or a generic empty report**

> No reportable difference was found for this component under the current
> settings. This does not establish that the movement is the same or correct.

More specific R03 explanations must be obtained from its saved rows, not inferred
from this example. Previously judged broad comparability is review context and
does not turn into an exact-matching label.

## Reasons, mixed states and partial exclusions

Use explicit removal seconds to explain removed emitted output. `cut` or
`unknown` center counts describe some checked support; their presence alone does
not prove that all retained episodes, or the whole video, are unusable.

If some episodes survive and some support is excluded, show the retained messages
and a separate exclusion notice. Never suppress a surviving observation because
another part of the parent crosses a jump, and never describe the entire parent
as source-clear because one episode survives.

For source-clear, unreported centers, the companion CSV may substantiate original
statuses such as alignment sensitivity, mixed/small differences, boundaries or
short runs. Report them as reasons affecting parts of the interval. A status-count
summary is not an exclusive causal explanation for the whole report and is not
a new time-duration metric. Preserve simultaneous conditions. If evidence is
unavailable, use the general empty-report statement rather than guessing.

Unknown status values must not map to “good”, “safe”, “correct” or confident
observation. Missing mandatory evidence blocks publication of the affected export;
the page should explain unavailable feedback rather than silently use stale data.

## Evaluation and adoption

Separate three questions:

1. **Fidelity:** did the wording reproduce its input facts, qualifications and
   empty-state meaning? Evaluate controlled fixtures and every real report.
2. **Understanding:** can readers identify the observation and its limits?
   Evaluate a small declared packet; record errors and revisions.
3. **Underlying validity:** did matching and measurement represent the real
   movement correctly? This cycle does not resolve that question.

Automatic acceptance requires zero factual mismatches in evaluated outputs,
complete record/episode coverage, unchanged numerical payloads and no unsupported
certainty or corrective claims. Report the actual denominator for each check.
One shared wrong map can still produce a faithfully described false difference;
retain that counterexample instead of claiming the text layer detects it.

Reader review is formative. Use 6–8 fixed examples, ideally two readers, with
their project familiarity recorded. A template/question author's own responses
are self-review and must be reported separately from other readers' first
responses. A one-reader pilot plus author review is a limited outcome, not two
independent unexposed readers. Report answer counts by question and case,
not a population accuracy estimate. If a reader mistakes a candidate for a
confirmed technique error, mistakes no output for correctness or loses the
matching warning, revise the wording and repeat the affected questions. Repeated
exposure is a limitation, not an independent validation sample.

Do not claim comprehension was tested if responses have not arrived. A technically
verified candidate can be archived with reader evaluation pending. Freeze the
numeric method and feedback version as distinct decisions; successful text tests
do not reverse the prior detection failure or authorize a production technique score.
