# Brief: every live standard name carries the domain its physics names

Authority: `docs/plans/domains-follow-the-physics.html` §4. The placement file `docs/evidence/fragments/domains-follow-the-physics/transport-physics-placement.json` is the authority for its names. Apply it; do not re-judge it.

## Reuse map
- Write path: `reclassify_standard_name_domain` in `iter_codex/standard_names/graph_store/graph_foundation.py` (around line 315), the pipeline's own domain write. Every name gets its own change record. You may extend the writer to take a placement map, provided each name still gets its own record and the extension stays in that function's module.
- An earlier measurement found that a value the pinned vocabulary does not hold is refused under `--require-write-ready` (`docs/evidence/fragments/sn-audited-group-release/sagr-transport-parts-write.py`, around lines 186-291). `plasma_state` exists only from the release candidate §1 pins, so verify the pin before the first write.
- Read-back: re-run §2's committed census script for the per-domain counts and the removed values. Compare the digest of every name's stored text, excluding the domain field, before and after.

## Questions you may not settle
- Any name's placement. A name you believe is misplaced is reported in the manifest, not moved elsewhere.

## Running
Graph work runs as a job on a compute partition, one writer at a time, and no other graph writer runs concurrently.
