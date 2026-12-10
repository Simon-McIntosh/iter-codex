"""Read-only probe: how the derived label splits by producing-source evidence.

Bounded: five aggregate queries over StandardName, no row materialisation.
"""

from iter_codex.graph.client import GraphClient

QUERIES = {
    "derived_by_source_kinds": """
        MATCH (sn:StandardName {origin: 'derived'})
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        WITH CASE
               WHEN size(kinds) = 0 THEN 'none'
               WHEN any(k IN kinds WHERE k IN ['dd', 'signals', 'extracted'])
                 THEN 'generation'
               ELSE 'derived-only'
             END AS evidence
        RETURN evidence, count(*) AS n ORDER BY evidence
    """,
    "docs_accepted_by_evidence": """
        MATCH (sn:StandardName {origin: 'derived'})
        WHERE sn.docs_stage = 'accepted'
          AND sn.documentation IS NOT NULL AND trim(sn.documentation) <> ''
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        WITH CASE
               WHEN size(kinds) = 0 THEN 'none'
               WHEN any(k IN kinds WHERE k IN ['dd', 'signals', 'extracted'])
                 THEN 'generation'
               ELSE 'derived-only'
             END AS evidence
        RETURN evidence, count(*) AS n ORDER BY evidence
    """,
    "finalised_by_evidence": """
        MATCH (sn:StandardName {origin: 'derived'})
        WHERE sn.name_stage IN ['accepted', 'approved', 'reviewed']
           OR sn.docs_stage IN ['accepted', 'approved', 'reviewed']
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        WITH CASE
               WHEN size(kinds) = 0 THEN 'none'
               WHEN any(k IN kinds WHERE k IN ['dd', 'signals', 'extracted'])
                 THEN 'generation'
               ELSE 'derived-only'
             END AS evidence,
             CASE
               WHEN sn.name_stage IN ['accepted', 'approved'] THEN 'name-final'
               ELSE 'docs-only'
             END AS state
        RETURN evidence, state, count(*) AS n ORDER BY evidence, state
    """,
    "null_origin_by_source_kinds": """
        MATCH (sn:StandardName {origin: null})
        WHERE sn.name_stage = 'accepted'
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        RETURN kinds, count(*) AS n ORDER BY n DESC
    """,
    "stuck_derived": """
        MATCH (sn:StandardName {origin: 'derived'})
        WHERE sn.name_stage IN ['drafted', 'reviewed', 'exhausted', 'refining']
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        WITH CASE
               WHEN size(kinds) = 0 THEN 'none'
               WHEN any(k IN kinds WHERE k IN ['dd', 'signals', 'extracted'])
                 THEN 'generation'
               ELSE 'derived-only'
             END AS evidence
        RETURN evidence, count(*) AS n ORDER BY evidence
    """,
}


def main() -> None:
    with GraphClient() as gc:
        for name, cypher in QUERIES.items():
            rows = gc.query(cypher)
            print(f"{name}: {rows}")


if __name__ == "__main__":
    main()