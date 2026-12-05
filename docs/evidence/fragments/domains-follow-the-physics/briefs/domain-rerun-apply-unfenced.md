# The ruled domain rerun is applied to the live graph

## Why

`domains-follow-the-physics` §3 is the authority. Its narrowed domain step and read-back census are on main: run `r-20261129T201018721773`, head `7121b030a`. That run could not write. Its fence blocks the graph lock and a disposable Neo4j, both of which the section needs. The lead chose to checkpoint the graph and then relaunch unfenced. The verified checkpoint is
`~/.local/share/iter-codex/exports/iter-codex-graph-dev-265e2f3-20261205T195422Z.tar.gz`, taken 2026-12-05 19:54Z from the main checkout with graph writers at rest. It holds `graph.dump`, the restart logged no errors, and the live count read 1,978,406 nodes before and after.

## Done when

Every remaining done-when bullet of `domains-follow-the-physics` §3 holds, using the DD build's own command-line domain step narrowed to the ruled set:

- a dry run, then the apply, over exactly the two ruled sets, read from the live graph in the same run, with their sizes recorded beside §2's 7,943 and 5,177;
- the planted control recorded on a disposable graph;
- the live read-back: no removed value, no path without a recorded mechanism, per-domain counts before and after side by side, and every path outside the set unchanged;
- a seeded sample of moved paths staged for the coordinator's hand reading;
- the graph-marked DD domain tests.

The records are committed at `docs/evidence/fragments/domains-follow-the-physics/dd-path-domain-rerun.html` and `.json`.

**Negative control:** a path planted with an unchanged domain keeps it.

## Scope

- Graph writes only through the build's domain step. Never a bare property write.
- Heavy work runs on all_debug or rigel (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch`).
- Write the manifest before any long job.
