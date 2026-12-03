# The rules file carries the 2026-12-03 rulings, and detection is re-measured against them

## Why

Round one (`name-reading-question-shape.json` at commit `d4c8ca287`) measured
four changes against the bake-off's form: a single question carrying the whole
rule set. All four lost:

- one question per rule;
- worked examples;
- family siblings;
- a trimmed state.

Each loss was 0.07 to 0.17 in area, on all three models, with paired intervals
that exclude zero.

Round one also found five rule-text gaps behind five of the eight misses. On
2026-12-03 the lead ruled all three gap areas into the rules. The rulings are
recorded in comment `c-rulings-2026-12-03` on the plan
`names-follow-the-rules`:

| Rule | Ruling | Example |
|---|---|---|
| NR-7 | Its inverse: one name must not denote distinct quantities | `radius` |
| NR-5 | A name's head quantity agrees with its unit and with the direction its definition gives: unit 1 is named as normalised, a flux is per area, a rate is not, and a loss is not a source | `pressure_bessel_1`, `perturbed_gyrocenter_pressure_bessel_0`, `neutral_particle_flux_at_wall_due_to_pumping`, `total_particle_source_rate_due_to_neutral_beam_shinethrough` |
| NR-1 | When a definition names one kind of power, the name says it | `thermal_ion_power_at_inside_flux_surface` |

## Done when

**1. Rules file.** `iter_codex/llm/config/sn_composition_rules.yaml` is at
version 3.4 and states the three rulings, each with its example names.

- The reader, the composition prompts and the review prompts render 3.4
  wherever they render the rules.
- The tests covering the rules file pass, including one per ruling showing
  the reader's rules text contains it.
- `tests/standard_names` adds no failure against its base. Run both arms as
  one job on `all_debug`, each to its summary line.

**2. Re-measure.** `docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.json`
and its HTML page give, on the bake-off's 292 scored names and in its three
seed rotations:

- the single-question form (round one's arm A) with the rules text at 3.4,
  for each of:
  - `perplexity/pplx-decider-v1.3:free`
  - `perplexity/pplx-decider-v1.2`
  - `nace-ai/drex-max`
  - `microsoft/microsoft-decision-1.1`
- the average of the top three models' probabilities at 3.4, as one more arm.

Each arm reports:

- area with a bootstrap 95% interval;
- held-out detection and false alarms with Wilson intervals;
- its paired gain over the same model at rules 3.3 (round one's arm A);
- which of the eight named misses it catches.

**3. Labels and controls.** The labels are unchanged, and they are the only
labels. No example is added from a scored name.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report whose rules text is still 3.3. The log is
`docs/evidence/fragments/names-follow-the-rules/name-reading-round-two-negative-control.log`,
ending in `EXIT=1`.

Spend is at most USD 10.

## Scope

- Writes:
  - `iter_codex/llm/config/sn_composition_rules.yaml`
  - `tests/standard_names/test_naming_rules_file.py`
  - `tests/standard_names/test_naming_rule_reading.py`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.py`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.json`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-two.html`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-two-negative-control.log`
  - the figure directory
    `docs/figures/names-follow-the-rules/name-reading-round-two/`
- Inputs: the live-name snapshot at
  `/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl` (sha256
  `4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428`), and
  round one's script and saved probabilities.
- No graph write and no seat change.
- Calls and the suite run on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.

## May not settle

- **Rule wording beyond the three rulings.** List any further gap with its
  names for the lead.
- **Which model the repair adopts.** The report recommends.
