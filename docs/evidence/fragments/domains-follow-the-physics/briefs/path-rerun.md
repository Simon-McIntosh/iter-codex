# Brief: the DD build's domain step reruns under the ruled vocabulary

Authority: `docs/plans/domains-follow-the-physics.html` §3. The coordinator holds this node until the lead's ruling on §2's recommendation is recorded on the plan.

## Reuse map
- Reassignment goes through the classifier that owns it: `classify_domains` and its path upsert in `iter_codex/graph/dd_domain_classifier.py`. A moved path records the mechanism that moved it in `domain_source`, so §2's buckets read the same way afterwards. A bare property write is a fork of that owner. The build's refresh path (`refresh_physics_domains`) currently writes only `physics_domain` and leaves `domain_source` unchanged, so making a rerun record its mechanism on every moved path is part of this node's work.
- Checkpoint: "Checkpointing the graph" in `iter_codex/graph/AGENTS.md`. It stops the database, so take it only with every graph-writing worker at rest, from the main checkout, and verify it.
- The planted control runs on a disposable graph, never on the live one.
- Read-back: re-run §2's committed census script. Do not restate the counts.
- The IDS-to-domain table is already on ruled values from §1; the rerun reads it. Do not change it here.

## Questions you may not settle
- Full rerun versus moving only the paths that carry removed values. The lead's ruling on the plan decides.

## Running
Heavy work runs on a compute partition: `all_debug` in one-hour slices, or `rigel`. No other graph writer may run at the same time.
