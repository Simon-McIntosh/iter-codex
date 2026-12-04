# A data-dictionary path's lifecycle reflects the current version

## Why

17,216 `IMASNode`s in the graph carry `lifecycle_status: 'removed'`. That is
about 28% of all nodes. Extraction (`iter_codex/standard_names/sources/dd.py`,
around line 653) refuses every one of them. In decision-reading-lifts-sn-quality
§17's draw of 1,400 unnamed paths, this filter alone dropped 657.

The coordinating session checked samples against the data dictionary:

| Path | Graph | DD 4.1.0 |
|---|---|---|
| `langmuir_probes/probe/position_static/r` | `removed`, `DEPRECATED_IN 3.24.0` | present, lifecycle alpha |
| `mhd/ggd/j_tor/values` | `removed`, `DEPRECATED_IN 4.0.0` | present, lifecycle alpha |
| `equilibrium/time_slice/boundary_separatrix/closest_wall_point/z` | `removed`, `DEPRECATED_IN 4.0.0` | present |
| six further sampled paths | `removed` | all present |

So the build appears to mark a path removed when it disappears at some
version, and never to clear the mark when the path is present in a later one.
The graph's current DD version is 4.1.1.

## Done when

- **Census.** For every `IMASNode` with `lifecycle_status: 'removed'`, the
  record states whether the path exists in the current DD version (4.1.1). It
  reads the installed data-dictionary package, not the graph. The record gives
  the counts present and absent, by IDS, with 20 sampled paths of each.
- **Cause.** The code that sets or keeps `removed` for a path present in the
  current version is named with file and line.
- **Build fix.** A DD build sets `lifecycle_status` from the current version's
  own lifecycle for every path that version contains, and never `removed`. A
  path absent from the current version keeps `removed`. Tests cover both
  cases.
- **Repair, staged.** The statement that corrects the existing nodes is
  written. Its dry run on the live graph reports how many nodes it would
  change. It is not applied: the coordinating session applies it after a
  verified graph checkpoint.
- `tests/graph` covering the DD build, and `tests/standard_names`, add no
  failure against base on `all_debug`.

**Negative control:** a path the census finds absent from 4.1.1 is still
`removed` after the build fix and the staged repair's dry run.

## Scope

- Writes:
  - the DD build module that sets lifecycle (named in the manifest);
  - its tests;
  - `docs/evidence/fragments/decision-reading-lifts-sn-quality/dd-lifecycle-census.json`;
  - the staged repair script beside that census.
- No graph write. Graph reads run on `all_debug`
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch --partition=all_debug --time=00:59:00`).
- Write the manifest before waiting on any job.
