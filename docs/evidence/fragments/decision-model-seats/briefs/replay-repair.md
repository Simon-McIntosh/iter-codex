# Two seat replays reproduce their recorded Jev result

## Why

The seat measurement (`seat-replacement.json` at commit `f438d1c31`) replayed
each Jev seat's committed labelled set. On two seats, Jev's replay missed its
originally recorded result, so neither seat's model comparison could be scored:

| Seat | Set | Replay | Recorded | Interval |
|---|---|---|---|---|
| `sn-judge` | 338 validation names from the name-defensibility golden set | 0.626 | 0.560 | [0.505, 0.616] |
| `sn-domain-tree` | 201 DD paths | 0.532 | 0.642 | [0.573, 0.705] |

Two causes are possible: the replay rebuilds a different state or question
than the recording used, or the inputs have moved since. On 2026-12-03 a
domain rerun moved 12,665 DD paths and retired `core_plasma_physics`. Labels
written under the old domain vocabulary could score lower against today's.

## Done when

`docs/evidence/fragments/decision-model-seats/replay-repair.json` and its
HTML page give, for each of the two seats:

- the named cause of the miss, shown by a replay that reproduces the recorded
  Jev result within its interval. Either:
  - recorded states and questions are restored or rebuilt as they were; or
  - labels are mapped from retired domain values to current ones, with every
    mapped row listed.
- then, on the repaired replay, the five arms' results with 95% intervals:
  `typesafe/jev-1.14`, `perplexity/pplx-decider-v1.3:free`,
  `perplexity/pplx-decider-v1.2`, `nace-ai/drex-max` and
  `microsoft/microsoft-decision-1.1`.
- a recommendation that names the arm and the measured difference with its
  interval, or "no change" where intervals overlap.

If a cause cannot be established, the report says so with what was ruled out,
and that seat stays unscored.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report whose Jev replay sits outside the recorded interval. The log is
`docs/evidence/fragments/decision-model-seats/replay-repair-negative-control.log`,
ending in `EXIT=1`.

Spend is at most USD 5.

## Scope

- Writes only:
  - `docs/evidence/fragments/decision-model-seats/replay-repair.py`
  - `docs/evidence/fragments/decision-model-seats/replay-repair.json`
  - `docs/evidence/fragments/decision-model-seats/replay-repair.html`
  - `docs/evidence/fragments/decision-model-seats/replay-repair-negative-control.log`
- Use committed labels only, plus a mapping of retired values that you state.
  Never label with an arm under test.
- No seat, source or plan change, and no graph write. Bounded graph reads are
  allowed.
- Calls run as one job on `all_debug` (`env -u SLURM_JOB_ID -u SLURM_JOBID
  sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.

## Reuse

Extend the seat measurement's script and its seat-built states. Call the
endpoint through `decide_batch`.

## May not settle

Any seat change. The lead decides.
