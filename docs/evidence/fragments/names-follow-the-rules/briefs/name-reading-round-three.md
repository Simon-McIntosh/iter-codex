# Rules 3.5 close the recurring gaps, quote no scored name, and detection is re-measured on corrected labels

## Why

Round two measured the single whole-rule-set question at rules 3.4 with
`perplexity/pplx-decider-v1.2`: area 0.955, about 81% of broken names found
out of sample at about 6% false alarms. Two problems remain.

**The rulings quote scored names.** The 3.4 rulings use `radius`,
`pressure_bessel_1`, `perturbed_gyrocenter_pressure_bessel_0`,
`neutral_particle_flux_at_wall_due_to_pumping`,
`total_particle_source_rate_due_to_neutral_beam_shinethrough` and
`thermal_ion_power_at_inside_flux_surface` as examples, and all six are among
the 292 scored names. Part of round two's gain on those names is the rules
text quoting the answer.

**Labels and gaps.** The coordinator re-read 50 names blind: the 25 the reader
disagreed with, mixed with 25 agreeing decoys. That reading corrects 11 labels,
listed with reasons in
`docs/evidence/fragments/names-follow-the-rules/round-three/label-corrections.json`.
It also found recurring distinctions the rules do not state.

## Done when

**1. Rules file at version 3.5.** `iter_codex/llm/config/sn_composition_rules.yaml`
states these coordinator rulings of 2026-12-03, made under the lead's standing
direction to add missing rules:

| Rule | Ruling | Counterexample in the data |
|---|---|---|
| NR-1 | A passing-class or population qualifier on a transfer quantity names the receiving population. The partner appears only in the `due_to` clause. | `co_passing_thermal_ion_charge_state_torque_density_due_to_collisions`, defined as torque from collisions with co-passing particles |
| NR-1 | The population adjectives `fast`, `thermal`, `runaway` and `suprathermal` qualify a named population (`particle`, `ion`, `electron`, `ion_charge_state`, …), never a bare quantity. | `fast_torque_due_to_collisions` |
| NR-5 | A bare `state` is not a settled term: a charged population takes `charge_state`, a neutral one takes `internal_state`. | `neutral_state_particle_flux`, `ion_state_energy_flux_limiter_coefficient` |
| Generic parents | The existing generic-parent rule gains conforming examples. | — |

**2. No scored name is quoted.** Every example name in the rules text,
including those of the 3.4 rulings, comes from outside the 292 scored names and
outside the 100-name final holdout. Live names that show the distinction are
preferred; a constructed name is marked as constructed. The table's
counterexamples are scored names, so they must not appear in the rules text.
The rulings' meaning is unchanged.

**3. Rendering and suite.** The reader, the composition prompts and the review
prompts render 3.5. The rules-file tests pass, and `tests/standard_names` adds
no failure against base, run on `all_debug` with both arms to the summary line.

**4. Re-measure.** `docs/evidence/fragments/names-follow-the-rules/name-reading-round-three.json`
and its HTML page report the single-question form on
`perplexity/pplx-decider-v1.2` and `perplexity/pplx-decider-v1.3:free`, over
the 292 scored names with the 11 corrections applied, in the same three seed
rotations. Four cells:

| Labels | Rules |
|---|---|
| original | 3.4 |
| corrected | 3.4 |
| corrected | 3.4 with out-of-set examples |
| corrected | 3.5 |

The cells separate the effect of the labels, of de-quoting and of the new
rules. Each cell reports:

- area with a bootstrap 95% interval;
- held-out detection and false alarms with Wilson intervals;
- paired gains between adjacent cells.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report whose rules text quotes a scored name. The log is
`docs/evidence/fragments/names-follow-the-rules/name-reading-round-three-negative-control.log`,
ending in `EXIT=1`.

**5. Holdout drawn, not read.** A fresh holdout of 100 live names is drawn at
seed 20261206. It excludes every name in the three earlier hand reads and in
the round-three packet. Commit it at
`docs/evidence/fragments/names-follow-the-rules/round-three/holdout-packet.json`,
holding only records: name, unit, definition, documentation and sources. No
model verdict on it is computed or written by this node.

Spend is at most USD 10.

## Scope

- Writes:
  - `iter_codex/llm/config/sn_composition_rules.yaml`
  - `tests/standard_names/test_naming_rules_file.py`
  - `tests/standard_names/test_naming_rule_reading.py`
  - `iter_codex/standard_names/name_reading.py`, only if rendering needs it
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-three.py`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-three.json`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-three.html`
  - `docs/evidence/fragments/names-follow-the-rules/name-reading-round-three-negative-control.log`
  - `docs/evidence/fragments/names-follow-the-rules/round-three/holdout-packet.json`
  - the figure directory
    `docs/figures/names-follow-the-rules/name-reading-round-three/`
- Extend round two's measurement script, and reuse the Wilson interval in
  `iter_codex/standard_names/benchmark.py`.
- Inputs: the live-name snapshot at
  `/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl` (sha256
  `4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428`), and the
  committed round-three corrections.
- No graph write and no seat change.
- Calls and the suite run on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
- Render every figure to PNG and look at it before committing. Labels, ticks
  and titles must be visible.

## May not settle

- **Rule meaning beyond the rulings above.** List any further gap with its
  names.
- **Which reader the repair adopts.**
