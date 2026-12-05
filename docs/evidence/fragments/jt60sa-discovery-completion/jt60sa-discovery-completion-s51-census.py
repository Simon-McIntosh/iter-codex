"""Per-database signal coverage census for the JT-60SA graph.

Reads the live graph and writes the coverage JSON beside this script. A unit
counts only when the source declares one: the empty string and the placeholder
strings a source writes in place of a unit are not declarations, so they are
excluded from every unit total and reported in their own block.

Run with the repository environment, from the repository root:

    python docs/evidence/fragments/jt60sa-discovery-completion/\
jt60sa-discovery-completion-s51-census.py
"""

from __future__ import annotations

import json
from pathlib import Path

from iter_codex.graph.client import GraphClient

OUT = Path(__file__).with_name("jt60sa-discovery-completion-s51-coverage.json")

DECLARED_DATABASES = [
    "EDDB",
    "UDDB",
    "PMDB",
    "FSMD",
    "EASY",
    "LCDB",
    "MBDB",
    "EQDB",
    "FLEDD",
]

# A source writes one of these where it has no unit to declare. They are kept
# in their own block rather than dropped, so the count of rows carrying a
# placeholder stays visible.
PLACEHOLDER_UNITS = ["-", "DEBUG", "n/a", "N/A", "none"]
REAL_UNIT = "s.unit IS NOT NULL AND trim(s.unit) <> '' AND NOT s.unit IN $placeholders"

COVERAGE = f"""
MATCH (s:FacilitySignal {{facility_id:'jt-60sa'}})
OPTIONAL MATCH (s)-[:DATA_ACCESS]->(d:DataAccess)
RETURN coalesce(s.data_source_name,'<none>') AS database,
       coalesce(d.id,'<unbound>') AS route,
       count(*) AS signals,
       sum(CASE WHEN {REAL_UNIT} THEN 1 ELSE 0 END) AS with_unit,
       sum(CASE WHEN s.description IS NOT NULL AND trim(s.description) <> ''
           THEN 1 ELSE 0 END) AS with_description,
       sum(CASE WHEN s.example_shot IS NOT NULL THEN 1 ELSE 0 END) AS with_example_shot,
       sum(CASE WHEN s.status IN ['checked','enriched','underspecified']
           THEN 1 ELSE 0 END) AS past_check,
       sum(CASE WHEN s.embedded_at IS NOT NULL THEN 1 ELSE 0 END) AS embedded
ORDER BY database, route
"""

PLACEHOLDER_ROWS = """
MATCH (s:FacilitySignal {facility_id:'jt-60sa'})
WHERE s.unit IN $placeholders
RETURN coalesce(s.data_source_name,'<none>') AS database, s.unit AS unit, count(*) AS n
ORDER BY database, n DESC
"""

UNIT_VALUES = f"""
MATCH (s:FacilitySignal {{facility_id:'jt-60sa'}})
WHERE {REAL_UNIT}
RETURN coalesce(s.data_source_name,'<none>') AS database, s.unit AS unit, count(*) AS n
ORDER BY database, n DESC
"""

UNBOUND = """
MATCH (s:FacilitySignal {facility_id:'jt-60sa'})
WHERE NOT (s)-[:DATA_ACCESS]->(:DataAccess)
RETURN count(*) AS n
"""

# Negative control: the same shape against a source that does not exist. It
# must return 0 while the five named sources return rows.
NEGATIVE = """
MATCH (s:FacilitySignal {facility_id:'jt-60sa', data_source_name:'NOT_A_DATABASE'})
RETURN count(*) AS n
"""

ACCESS_NODES = """
MATCH (d:DataAccess {facility_id:'jt-60sa'})
OPTIONAL MATCH (s:FacilitySignal)-[:DATA_ACCESS]->(d)
RETURN d.id AS id, d.name AS name, d.data_source AS data_source, count(s) AS signals
ORDER BY id
"""

CONTROLS = {
    "total_signals": (
        "MATCH (s:FacilitySignal {facility_id:'jt-60sa'}) RETURN count(*) AS n"
    ),
    "bound_signals": (
        "MATCH (s:FacilitySignal {facility_id:'jt-60sa'})"
        "-[:DATA_ACCESS]->(:DataAccess) RETURN count(*) AS n"
    ),
    "distinct_ids": (
        "MATCH (s:FacilitySignal {facility_id:'jt-60sa'})"
        " RETURN count(DISTINCT s.id) AS n"
    ),
    "empty_names": (
        "MATCH (s:FacilitySignal {facility_id:'jt-60sa'})"
        " WHERE s.name IS NULL OR trim(s.name) = '' RETURN count(*) AS n"
    ),
    "empty_descriptions": (
        "MATCH (s:FacilitySignal {facility_id:'jt-60sa'})"
        " WHERE s.description IS NULL OR trim(s.description) = '' RETURN count(*) AS n"
    ),
}


def main() -> None:
    client = GraphClient()
    params = {"placeholders": PLACEHOLDER_UNITS}
    payload = {
        "observed": "2026-12-05",
        "declared_databases": DECLARED_DATABASES,
        "coverage": client.query(COVERAGE, **params),
        "placeholder_units": client.query(PLACEHOLDER_ROWS, **params),
        "unit_values": client.query(UNIT_VALUES, **params),
        "unbound": client.query(UNBOUND),
        "negative_control": client.query(NEGATIVE),
        "access_nodes": client.query(ACCESS_NODES),
        "controls": {
            name: client.query(query)[0]["n"] for name, query in CONTROLS.items()
        },
    }
    OUT.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
