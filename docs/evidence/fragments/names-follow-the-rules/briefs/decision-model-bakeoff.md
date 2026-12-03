# Decision models are measured on finding broken names

## Why

The model reader that will drive name repair finds 14 of the 22 broken names in
the third blind hand read (64%). It raises few false alarms: 3 of 74 conforming
names. Repair reads every flagged name, so a false alarm costs one read, while a
missed break leaves a wrong name in the catalog. The quantity that matters is
detection of broken names at a false-alarm rate repair can absorb, not overall
agreement.

The eight misses need name, unit and definition read together:

- a bare name whose definition is one specific thing (`duration`, `radius`,
  `ion_skewness`);
- a word that changes the number is missing (`pressure_bessel_1`,
  `perturbed_gyrocenter_pressure_bessel_0`,
  `thermal_ion_power_at_inside_flux_surface`);
- a unit or sign that contradicts the name
  (`neutral_particle_flux_at_wall_due_to_pumping`,
  `total_particle_source_rate_due_to_neutral_beam_shinethrough`).

The lead directed a bake-off of the frontier **decision models**: models that
answer typed questions with calibrated probabilities rather than generating text.

## Models under test

All are served through OpenRouter's decisions endpoint, under these ids:

- `typesafe/jev-1.14`
- `google/gemini-decision-1`
- `openai/gpt-6-luna-decisions`
- `liquid/d1.3-ultra`
- `perplexity/pplx-decider-v1.3:free`
  (fall back to `perplexity/pplx-decider-v1.2` if the free endpoint
  rate-limits, and say so)
- `nace-ai/drex-max`
- `baseten/bison-1`
- `microsoft/microsoft-decision-1.1`

The current reader is the reference arm. Its recorded rules-3.3 verdicts are in
`docs/evidence/fragments/names-follow-the-rules/catalog-model-reading.json`
(`every_name`); it is not re-run.

## Inputs

- **Labels**: the three committed blind hand reads, 300 names. These are the
  only labels, and no arm under test contributes to them.
  - `catalog-model-reading-hand-read.json` (seed 20261202, rules 3.1 plus the
    two 2026-12-02 rulings);
  - `catalog-model-reading-hand-read-confirmation.json` (seed 20261203, 3.2);
  - `catalog-model-reading-hand-read-third.json` (seed 20261204, 3.2).

  All three are under `docs/evidence/fragments/names-follow-the-rules/`.
  Score `breaks_a_rule` against `conforms`. Hand `edge_case` rows are excluded
  from scoring and listed. The reader's prompt was tuned while seed 20261202 was
  open, so report the current reader on that seed separately as well as pooled.
- **Name records**: name, unit, definition, documentation and source
  descriptions for every live name, read-only at
  `/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl`
  (3,149 lines; sha256
  `4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428`). This is
  the snapshot the samples were drawn from.
- **Rules**: rules 3.3 as the reader renders them.

## Done when

For every model, on the scored hand-labelled names, the report gives:

- the area under its detection curve (breaks against conforming), with a 95%
  bootstrap interval;
- its detection of broken names and its false-alarm rate at a threshold fixed
  on one seed's names and applied to the other two, for each of the three
  rotations, each with a Wilson interval;
- its detection where its false-alarm rate is at most 10% of conforming names;
- whether each of the eight misses named above is flagged at that threshold.

The report also gives:

- the current reader's detection and false-alarm rate on the same names;
- the best model taken together with the current reader (a name is flagged if
  either flags it), with the same figures;
- every model's spend, against a ceiling of USD 10 for the whole node.

**Negative control.** Pair each scored conforming name with another name's
definition and unit. A model that reads the definition gives those mismatched
pairs a clearly higher break probability than the true pairs. Report the
separation for each model, and name any model that fails to separate as not
reading the definition.

The report's check mode exits non-zero, naming the failed check, on a planted
report where the mismatched arm is not separated from the true one. That run
is the negative-control log, at one absolute path ending in `EXIT=1`.

**Figure.** One SVG plotting detection against false alarms per model, with the
current reader as a point. Render it to PNG and inspect it before committing.

## Scope

- Writes only:
  - `docs/evidence/fragments/names-follow-the-rules/decision-model-bakeoff.py`
  - `docs/evidence/fragments/names-follow-the-rules/decision-model-bakeoff.json`
  - `docs/evidence/fragments/names-follow-the-rules/decision-model-bakeoff.html`
  - `docs/evidence/fragments/names-follow-the-rules/decision-model-bakeoff-negative-control.log`
  - the figure directory
    `docs/figures/names-follow-the-rules/decision-model-bakeoff/`
- No product source change, no graph read or write, and no change to the
  reader's seat or rules.
- Run the model calls and the scoring as one job on `all_debug`, submitted with
  `env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug
  --time=00:59:00`, logging to a GPFS path. If that node cannot reach
  openrouter.ai, run the calls from the worktree with concurrency of at most 8,
  and say so in the manifest.

## Reuse

- Call the endpoint through the shared decisions client
  (`iter_codex/discovery/base/judgment.py`, `decide_batch`). It posts to
  OpenRouter's decisions endpoint and takes any decision model id.
- Build the state from the same name, unit, definition and source fields the
  model reader puts to its model.
- Take the rules text from the reader's own rendering.
- The questions, their wording and how answers combine into one break
  probability are yours to settle. Every model must get identical state and
  questions.

## May not settle

Which model drives repair. The report recommends; the lead decides.
