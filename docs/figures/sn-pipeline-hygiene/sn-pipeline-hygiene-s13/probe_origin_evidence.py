"""Read-only probe: what generation evidence exists for names missing a provenance label."""

from iter_codex.graph.client import GraphClient

QUERIES = {
    "null_origin_accepted_by_source_kinds": """
        MATCH (sn:StandardName)
        WHERE sn.origin IS NULL AND sn.name_stage = 'accepted'
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        RETURN kinds, count(*) AS n ORDER BY n DESC
    """,
    "null_origin_any_stage": """
        MATCH (sn:StandardName)
        WHERE sn.origin IS NULL
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        RETURN kinds, count(*) AS n ORDER BY n DESC
    """,
    "derived_with_generation_detail": """
        MATCH (sn:StandardName {origin: 'derived'})
        OPTIONAL MATCH (source:StandardNameSource)-[:PRODUCED_NAME]->(sn)
        WITH sn, collect(DISTINCT source.source_type) AS kinds
        WHERE any(k IN kinds WHERE k IN ['dd', 'signals'])
        RETURN sn.id AS id, kinds, sn.name_stage AS name_stage,
               sn.docs_stage AS docs_stage,
               sn.description IS NULL AS description_missing,
               sn.description = 'Deterministic parent of its composing children.'
                 AS placeholder
        ORDER BY sn.id
    """,
}


def main() -> None:
    with GraphClient() as gc:
        for name, cypher in QUERIES.items():
            rows = gc.query(cypher)
            print(f"{name}: {rows}")


if __name__ == "__main__":
    main()
