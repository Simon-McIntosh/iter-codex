"""EXPLAIN every write statement the narrowed rerun would issue.

Reads one real rerun-set row so the IDS writer has a ledger entry, then runs
the production orchestration with a client that EXPLAINs write statements and
returns no rows for read statements. Nothing is written.
"""

from __future__ import annotations

import asyncio

from iter_codex.graph.build_dd import rerun_path_domains
from iter_codex.graph.client import GraphClient

PLANT = """
MATCH (p:IMASNode)
WHERE p.domain_source IS NULL AND p.physics_domain IS NOT NULL
RETURN p.id AS id, p.ids AS ids, p.physics_domain AS before,
       p.domain_source AS source
LIMIT 1
"""


class ExplainClient(GraphClient):
    def query(self, cypher: str, **params: object) -> list[dict]:
        text = cypher.strip()
        if "p.id IN $path_ids" in text and "RETURN p.id AS id" in text:
            return self._plant if "AS ids" in text else []
        if "p.physics_domain IS NOT NULL" in text and "RETURN p.id AS id" in text:
            return [
                {"id": row["id"], "domain": row["before"], "source": row["source"]}
                for row in self._plant
            ]
        if " SET " in text:
            with self._driver.session() as session:
                session.run("EXPLAIN " + text, **params).consume()
            self.explained.append(text.split("\n")[0].strip())
            return []
        return []


async def main() -> None:
    client = ExplainClient()
    client._plant = GraphClient.query(client, PLANT)
    client.explained = []
    summary = await rerun_path_domains(client, dry_run=False)
    print("set_size", summary["set_size"], "applied", summary["settle"]["applied"])
    print("settle rows", summary["settle"]["path_changed_count"])
    for statement in client.explained:
        print("EXPLAINED:", statement[:90])


asyncio.run(main())
