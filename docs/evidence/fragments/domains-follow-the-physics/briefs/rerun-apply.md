# Apply the narrowed domain rerun (domains-follow-the-physics §3)

Authority: plan domains-follow-the-physics §3 (read it in your worktree). Its
done-when is the measure; this brief only says where the work stands.

## Where it stands

- The previous §3 run (r-20261129T201018721773) built the narrowed domain step
  and its read-back census and committed them: 80185f918, 0dd51d863, 7121b030a.
  This worktree is based on 7121b030a, so those commits are already here. Read
  that run's manifest for its checkpoint, gate log and dry-run log:
  /home/ITER/mcintos/.config/reckon/crew/runs/r-20261129T201018721773-domains-follow-the-physics-s3/manifest.md
- The ruled set is 12,665 paths (7,943 removed-value + 5,177 no-mechanism, 455
  in both). The pre-write snapshot is in that run's directory.
- The verified graph checkpoint is taken: the coordinator ran
  `iter-codex graph export` from the main checkout on 2026-12-03 at 00:10 UTC.
  Archive: ~/.local/share/iter-codex/exports/iter-codex-graph-dev-4ecf03b-20261202T231008Z.tar.gz
  (2,736,294,965 bytes, non-empty graph.dump). Live counts before and after the
  restart: 1,961,709 nodes, 5,592 StandardName. Do not take another checkpoint.
- This run is launched without the filesystem fence (lead approved) so the
  planted control can run on a disposable Neo4j under apptainer.

## What remains, in order

1. Dry run of the narrowed step against the live graph; confirm the set size.
2. Apply. No other graph writer runs during it.
3. Read-back census against the pre-write snapshot, as §3's done-when states.
4. Planted control on a disposable graph.
5. Graph-marked DD domain tests against the live graph.
6. Commit the evidence at the paths §3 names.

## Placement and safety

- Heavy steps (the census, the disposable graph, the graph-marked tests) run on
  `rigel` or `all_debug`, submitted with SLURM_JOB_ID unset
  (`env -u SLURM_JOB_ID -u SLURM_JOBID sbatch ...`). The live write goes over
  bolt and needs no partition.
- Unfenced does not widen your scope: write only the declared paths, remove only
  what this run created, and never touch the live graph's store files, its SLURM
  job (codex-neo4j) or the exports directory.
- If the dry run's set differs from 12,665 or any read-back clause fails, stop,
  write the manifest with status blocked and the numbers, and do not retry the
  write.
