# Brief: the DD build's domain step reruns under the ruled vocabulary

Authority: `docs/plans/domains-follow-the-physics.html` §3. The coordinator holds this node until the lead's ruling on §2's recommendation is recorded on the plan.

## Reuse map
- Reassignment goes through the classifier that owns it: `classify_domains` and its path upsert in `iter_codex/graph/dd_domain_classifier.py`. A moved path records the mechanism that moved it in `domain_source`, so §2's buckets read the same way afterwards. A bare property write is a fork of that owner.
- Checkpoint: "Checkpointing the graph" in `iter_codex/graph/AGENTS.md`. It stops the database, so take it only with every graph-writing worker at rest, from the main checkout, and verify it.
- The planted control runs on a disposable graph, never on the live one.
- Read-back: re-run §2's committed census script. Do not restate the counts.
- IDS-to-domain table: `iter_codex/definitions/physics/ids_domains.json`. A model run wrote it, through `docs/evidence/fragments/sn-catalog-grouping/scg-ids-map-jev-run.py`. Nothing in the package writes it. List each changed entry old-to-new and say how each new value was chosen. Bring the tests that pin the table or the path domains onto ruled values in the same node: `tests/core/test_ids_domain_map.py`, `tests/graph/test_refresh_physics_domains.py`, `tests/graph/test_dd_path_domain_upsert.py`, and the path-domain fixtures in `tests/graph/test_dd_domain_classifier.py`.

## Questions you may not settle
- Full rerun versus moving only the paths that carry removed values. The lead's ruling on the plan decides.

## Running
Heavy work runs on a compute partition: `all_debug` in one-hour slices, or `rigel`. No other graph writer may run at the same time.
