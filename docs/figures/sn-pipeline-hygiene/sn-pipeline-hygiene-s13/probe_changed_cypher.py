"""Execute the rendered admission and reconcile statements read-only.

Run against one tree's source. Prints the review_name admission cohort and
parses every statement the origin reconcile issues. The write statement is
EXPLAINed by a wrapper that returns without running it, so the graph is never
mutated.
"""

from __future__ import annotations

import json

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names import pools
from iter_codex.standard_names.graph_store import graph_audits

gc = GraphClient()


def count(cypher: str, params: dict | None = None) -> int:
    rows = gc.query(cypher, **(params or {}))
    return int(rows[0]["n"]) if rows else -1


print("== review_name admission")
where = pools.pool_admission_where("review_name")
params = pools.pool_admission_params()
print(
    json.dumps(
        {
            "admitted": count(
                f"MATCH (sn:StandardName) WHERE {where} RETURN count(sn) AS n",
                params,
            ),
            "derived_admitted": count(
                f"MATCH (sn:StandardName) WHERE sn.origin = 'derived' "
                f"AND ({where}) RETURN count(sn) AS n",
                params,
            ),
        }
    )
)

print("== origin reconcile")


class _ExplainOnly:
    """Pass reads through; EXPLAIN the write statement instead of running it."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.parsed: list[str] = []

    def query(self, cypher: str, **params):
        if "SET sn.origin" in cypher:
            self.inner.query("EXPLAIN " + cypher, **params)
            self.parsed.append(cypher)
            return [{"changed": -1}]
        return self.inner.query(cypher, **params)


reconcile = getattr(
    graph_audits,
    "reconcile_identity_origins",
    getattr(graph_audits, "reconcile_catalog_edit_origins", None),
)
print(json.dumps({"reconcile_symbol": reconcile.__name__}))
wrapper = _ExplainOnly(gc)
summaries = reconcile(wrapper, dry_run=False)
print(json.dumps({"counts": summaries, "write_statements_explained": len(wrapper.parsed)}))
gc.close()