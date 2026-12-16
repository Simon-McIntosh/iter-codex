"""Record where a name's stored physics domain disagrees with its own domain edges.

A standard name's ``physics_domain`` property and its ``HAS_PHYSICS_DOMAIN``
edges are two records of one fact, and one writer is supposed to set both. This
reads both for the measurement-position population and reports every name whose
property is not among its own edges, so the size of that fault is a measured
number rather than an impression.

Reads the population's own names, one bounded query. Writes one file.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \\
        python docs/evidence/fragments/sn-full-dd-continuation/measurement-position-domain-drift.py
"""

from __future__ import annotations

import json
from pathlib import Path

from iter_codex.graph.client import GraphClient

HERE = Path(__file__).resolve().parent
TRUTH = HERE / "measurement-position-truth.json"
OUT = HERE / "measurement-position-domain-drift.json"

DOMAINS = """
MATCH (n:StandardName) WHERE n.id IN $names
OPTIONAL MATCH (n)-[:HAS_PHYSICS_DOMAIN]->(p:PhysicsDomain)
WITH n, collect(DISTINCT p.id) AS edges
RETURN n.id AS name, n.physics_domain AS property, edges
ORDER BY name
"""


def main() -> None:
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))["items"]
    names = sorted(item["name"] for item in truth.values())
    with GraphClient() as client:
        rows = client.query(DOMAINS, names=names)
    records = [
        {
            "name": row["name"],
            "property": row.get("property"),
            "edges": sorted(edge for edge in (row.get("edges") or []) if edge),
        }
        for row in rows
    ]
    for record in records:
        record["property_in_edges"] = bool(
            record["edges"] and record["property"] in record["edges"]
        )
        record["edge_count"] = len(record["edges"])
    mismatched = [r for r in records if r["edges"] and not r["property_in_edges"]]
    edgeless = [r for r in records if not r["edges"]]
    payload = {
        "population": len(records),
        "mismatched": len(mismatched),
        "edgeless": len(edgeless),
        "note": (
            "A name is mismatched when its physics_domain property is not one of "
            "the domains its own HAS_PHYSICS_DOMAIN edges carry. Both are "
            "supposed to be written together, so a mismatch is one of the two "
            "records being stale. A name with several edges is not itself a "
            "fault: a name derived from paths in several domains carries each."
        ),
        "records": records,
    }
    OUT.write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: payload[k] for k in ("population", "mismatched", "edgeless")}, indent=1
        )
    )
    for record in mismatched:
        print(f"  {record['property']} | {record['edges']} | {record['name']}")


if __name__ == "__main__":
    main()
