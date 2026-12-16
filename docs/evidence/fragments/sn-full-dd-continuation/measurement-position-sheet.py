"""Extract the measurement-position name sheet for the physics-domain seat.

The population is every live standard name sourced from a Data Dictionary path
whose leaf sits under a diagnostic's measurement position (a ``/position/``
segment). The reader sheet carries only what a blind reader may see: the name,
its description and documentation, its unit, and the DD source paths. The
stored physics domain and the source paths' own DD domains are written to a
separate truth file the reader scripts never open, so a label cannot be a copy
of the answer under test.

Reads the graph with bounded queries over a named path set. Writes two files.

    UV_PROJECT_ENVIRONMENT=<repo>/.venv PYTHONPATH=<repo> \
        python docs/evidence/fragments/sn-full-dd-continuation/measurement-position-sheet.py
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from iter_codex.graph.client import GraphClient

HERE = Path(__file__).resolve().parent
READER_SHEET = HERE / "measurement-position-reader-sheet.json"
TRUTH = HERE / "measurement-position-truth.json"
DOMAINS_FILE = Path("iter_codex/definitions/physics/domains.yaml")

#: Names whose source paths carry a measurement-position leaf. One indexed
#: read over a named relationship, bounded by ``LIMIT`` above the population.
NAMES = """
MATCH (d:IMASNode)-[:HAS_STANDARD_NAME]->(n:StandardName)
WHERE d.id CONTAINS '/position/'
RETURN DISTINCT n.id AS name
ORDER BY name
LIMIT 200
"""

DETAIL = """
MATCH (n:StandardName {id: $name})
OPTIONAL MATCH (n)-[:HAS_PHYSICS_DOMAIN]->(p:PhysicsDomain)
RETURN n.id AS name, n.description AS description,
       n.documentation AS documentation, n.unit AS unit,
       n.source_domains AS source_domains, n.source_paths AS source_paths,
       p.id AS stored_domain
"""

PATH_DOMAIN = """
MATCH (d:IMASNode {id: $path})
RETURN d.physics_domain AS domain
"""


def bare(path: str) -> str:
    return path.removeprefix("dd:")


def main() -> None:
    domains = sorted(
        (yaml.safe_load(DOMAINS_FILE.read_text(encoding="utf-8")) or {})["domains"]
    )
    with GraphClient() as client:
        names = [row["name"] for row in client.query(NAMES)]
        items, truth = [], {}
        for index, name in enumerate(names, start=1):
            detail = client.query(DETAIL, name=name)[0]
            paths = [bare(p) for p in (detail.get("source_paths") or []) if p]
            path_domains = {}
            for path in paths:
                row = client.query(PATH_DOMAIN, path=path)
                path_domains[path] = row[0]["domain"] if row else None
            item_id = f"item-{index:03d}"
            items.append(
                {
                    "id": item_id,
                    "name": name,
                    "description": detail.get("description") or "",
                    "documentation": detail.get("documentation") or "",
                    "unit": detail.get("unit") or "",
                    "source_paths": [
                        {"path": path, "ids": path.split("/", 1)[0]} for path in paths
                    ],
                }
            )
            truth[item_id] = {
                "name": name,
                "stored_domain": detail.get("stored_domain"),
                "source_domains": path_domains,
            }
            if index % 10 == 0:
                print(f"{index}/{len(names)} names", flush=True)

    READER_SHEET.write_text(
        json.dumps({"domains": domains, "items": items}, indent=1, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    TRUTH.write_text(
        json.dumps({"items": truth}, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(items)} items to {READER_SHEET.name} and {TRUTH.name}")


if __name__ == "__main__":
    main()
