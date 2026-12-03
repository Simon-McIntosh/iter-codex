# Every Jev seat is measured against the leading decision models

## Why

In a bake-off of eight frontier decision models on reading standard names
against their definitions (`docs/evidence/fragments/names-follow-the-rules/`,
`decision-model-bakeoff.json` at commit `bdeb935e2`):

| Model | Area under the detection curve |
|---|---|
| `perplexity/pplx-decider-v1.3:free` | 0.945 |
| `nace-ai/drex-max` | 0.922 |
| `microsoft/microsoft-decision-1.1` | 0.904 |
| `typesafe/jev-1.14` | 0.806 |

Jev serves four model seats across the repository. The lead asked whether
replacing it everywhere is worth doing. One task does not answer that. Each
seat has to be measured on its own labelled set.

## Seats and their callers

| Seat | Read by |
|---|---|
| `discovery-relevance` | the path scorer, the path and code discovery loops |
| `mapping-candidates` | IDS mapping candidate selection |
| `sn-judge` | review cascade, judge stage, Jev review, docs review, families, context reranking, segment selection |
| `sn-domain-tree` | DD domain classifier, standard-name domain decision |

## Inputs

The committed labelled sets these seats were measured on are under
`docs/evidence/fragments/`. Start with:

- `discovery-judgments-through-jev`
- `mapping-candidate-selection`
- `mapping-decision-chain`
- `sn-review-through-jev`
- `sn-judgment-evaluation`
- `sn-selection-over-generation`
- `sn-domain-per-family`
- `domains-follow-the-physics`

Use only labels already committed. Never label with an arm under test.

## Done when

`docs/evidence/fragments/decision-model-seats/seat-replacement.json` and its
HTML page give, for every seat:

- which labelled set measures it, or that none exists (listed, never guessed);
- for each set:
  - the set's own measure (whatever it was originally scored by), with a
    bootstrap or Wilson 95% interval;
  - median latency;
  - spend;
  - refusals and malformed answers.

Each set is scored for each of these arms:

- `typesafe/jev-1.14`
- `perplexity/pplx-decider-v1.3:free`
- `perplexity/pplx-decider-v1.2` (the paid endpoint; v1.3 has none)
- `nace-ai/drex-max`
- `microsoft/microsoft-decision-1.1`

Every arm gets the identical states and questions the seat's code builds,
replayed from recorded states where the set holds them.

**Controls.** Jev's replayed result on each set must reproduce the set's
originally recorded Jev result within its interval. A replay that does not is
a replay defect, reported and not scored.

**Negative control.** The check mode exits non-zero, naming the check, on a
planted report where the Jev replay misses its recorded result. That run is
the log at
`docs/evidence/fragments/decision-model-seats/seat-replacement-negative-control.log`,
ending in `EXIT=1`.

**Recommendation.** A per-seat recommendation that names the arm, the measured
difference and its interval. Where intervals overlap, the recommendation is
"no change".

Spend is at most USD 10 for the whole node.

## Scope

- Writes only:
  - `docs/evidence/fragments/decision-model-seats/seat-replacement.py`
  - `docs/evidence/fragments/decision-model-seats/seat-replacement.json`
  - `docs/evidence/fragments/decision-model-seats/seat-replacement.html`
  - `docs/evidence/fragments/decision-model-seats/seat-replacement-negative-control.log`
- No change to any seat, product source or plan, and no graph write.
- A set that needs live graph reads runs them as a bounded, indexed read from
  the job.
- Run as one job on `all_debug`, submitted with
  `env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug
  --time=00:59:00` and logging to a GPFS path. If the node cannot reach
  openrouter.ai, run the calls from the worktree at concurrency of at most 8,
  and say so.

## Reuse

- Call the endpoint through `iter_codex/discovery/base/judgment.py`
  (`decide_batch`).
- Build states and questions with each seat's own code. Never re-author them.

## May not settle

Whether any seat changes. The lead decides from the report.
