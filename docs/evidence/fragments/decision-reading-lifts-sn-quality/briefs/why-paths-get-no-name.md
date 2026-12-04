# Why most unnamed paths never get a name

## Why

decision-reading-lifts-sn-quality §17 drew 1,400 of the 3,018 live
data-dictionary paths that have no standard name (seed 20261204). It ran them
through production extraction and composition. Its record has not landed yet. Read-only copies are at:
`/home/ITER/mcintos/.cache/imas-codex-s17-evidence/decision-reading-lifts-sn-quality-s17.json`
(`dispositions`), with `-s17-batch.json` and `-s17-compose-skips.json` beside
it. The outcomes:

- **1,099 (78%)** were dropped by `extract_dd_candidates(explicit_paths=…,
  force=True)` before composition ran.
- **154 (11%)** were declined by the composer.
- **147 (11%)** got a name.

Several dropped paths look like physical quantities that should be named:

- `radiation/process/profiles_1d/emissivity_neutral_total`
- `distributions/distribution/profiles_1d/trapped/torque_tor_j_radial`
- `waves/coherent_wave/profiles_2d/n_tor`
- `equilibrium/time_slice/boundary_separatrix/closest_wall_point/z`

Several composer declines look questionable:

- `thomson_scattering/laser/start_point/r`
- `pf_active/supply/delay`
- `spectrometer_visible/channel/fibre_bundle/fibre_radius`

The lead rates the refusal rate a critical bug. This node finds where every
drop happens and which drops are wrong. It does not repair anything.

## Done when

- **Attribution.** Every one of the 1,253 dropped paths is attributed to the
  extraction or composition stage that dropped it, with the reason that stage
  gives. Examples of stages: a filter in the query, the unit override or skip
  configuration, mixed-unit, skip-by-design, extract-deny, the classifier's
  metadata or skip verdict, de-duplication or primary-cluster selection, or the
  composer's skip with its stated reason.
  - The record gives a count per stage and per reason.
  - Every attribution is made by running production code on the path. None is
    inferred from the path's spelling.
- **Correctness.** At least 20 drops per stage, or every drop when a stage has
  fewer, drawn by seed, are read blind by a reader that does not know which
  stage dropped them. The reader answers one question per path: does it carry
  a physical quantity a standard name should state?
  - The record gives each stage's wrongly-dropped share with a Wilson interval.
  - It extrapolates each stage's wrongly-dropped count to the 3,018-path pool.
- **Cause.** For each stage whose wrongly-dropped share's interval lies above
  10%, the record names the code that makes the decision, with file and line,
  and gives three wrongly dropped paths it drops.
- Records are committed at
  `docs/evidence/fragments/decision-reading-lifts-sn-quality/why-paths-get-no-name.json`
  with an HTML page beside it. Spend is at most USD 5.

**Negative control:** a path §17 named (any `qualifies` path that carries a
composed name) is attributed to no dropping stage.

## Scope

- Writes the record, its page, its script
  (`docs/evidence/fragments/decision-reading-lifts-sn-quality/why-paths-get-no-name.py`)
  and a figure under `docs/figures/decision-reading-lifts-sn-quality/why-paths-get-no-name`.
- No product source change and no graph write. Call extraction with
  `write_skipped=False`.
- Graph reads and model calls run on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
