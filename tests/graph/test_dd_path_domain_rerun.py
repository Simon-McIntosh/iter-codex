"""A narrowed domain rerun touches only the ruled set and records provenance.

``classify_domains(path_ids=...)`` restricts every tier statement to the given
path ids, and ``refresh_physics_domains(path_ids=...)`` settles only those
paths, recording ``ids_default`` and the rerun marker. A path outside the set
is asserted unchanged, so a narrowing defect reddens here rather than in the
graph.
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from iter_codex.graph.build_dd import refresh_physics_domains, rerun_path_domains
from iter_codex.graph.client import GraphClient
from iter_codex.graph.dd_domain_classifier import (
    IDS_DEFAULT_MECHANISM,
    RERUN_MARKER_PROPERTY,
    _count_residual_unclassified,
    _query_unclassified_paths,
    classify_domains,
    classify_tier2_inherit,
    classify_tier3_none,
)
from tests.recording_graph_client import RecordingGraphClient

SET_PATHS = {"core_profiles/removed", "core_profiles/unrecorded"}
OUTSIDE = "core_profiles/untouched"


class _PlantedClient(RecordingGraphClient):
    """Model a small graph with one removed value and one unchanged path."""

    def __init__(self) -> None:
        super().__init__()
        self.paths = {
            "core_profiles/removed": {
                "ids": "core_profiles",
                "physics_domain": "core_plasma_physics",
                "domain_source": "llm_classified",
            },
            "core_profiles/unrecorded": {
                "ids": "core_profiles",
                "physics_domain": "transport",
                "domain_source": None,
            },
            OUTSIDE: {
                "ids": "core_profiles",
                "physics_domain": "plasma_state",
                "domain_source": "llm_classified",
            },
        }

    def query(self, cypher: str, **params: object) -> list[dict]:
        super().query(cypher, **params)
        if "p.id IN $path_ids" in cypher and "RETURN p.id AS id" in cypher:
            ids = params["path_ids"]
            return [
                {
                    "id": pid,
                    "ids": node["ids"],
                    "before": node["physics_domain"],
                    "source": node["domain_source"],
                }
                for pid, node in self.paths.items()
                if pid in ids
            ]
        if "UNWIND $rows AS row" in cypher and "row.after" in cypher:
            for row in params["rows"]:
                self.paths[row["id"]]["physics_domain"] = row["after"]
                self.paths[row["id"]]["domain_source"] = params["mechanism"]
            return [{"changed": len(params["rows"])}]
        return []


def test_narrowed_writer_touches_only_the_set_and_records_provenance() -> None:
    client = _PlantedClient()
    outside_before = dict(client.paths[OUTSIDE])

    result = refresh_physics_domains(client, path_ids=SET_PATHS)

    assert result["path_changed_count"] == 2
    assert client.paths[OUTSIDE] == outside_before
    for pid in SET_PATHS:
        assert client.paths[pid]["domain_source"] == IDS_DEFAULT_MECHANISM
    assert client.paths["core_profiles/removed"]["physics_domain"] == "plasma_state"

    writes = [
        (cypher, params)
        for cypher, params in client.calls
        if "UNWIND $rows AS row" in cypher and "row.after" in cypher
    ]
    assert len(writes) == 1
    cypher, params = writes[0]
    assert RERUN_MARKER_PROPERTY in cypher
    assert {row["id"] for row in params["rows"]} == SET_PATHS


def test_every_tier_statement_is_restricted_to_the_set() -> None:
    client = RecordingGraphClient()

    classify_tier3_none(client, path_ids=SET_PATHS)
    _query_unclassified_paths(client, path_ids=SET_PATHS)
    classify_tier2_inherit(client, path_ids=SET_PATHS)
    _count_residual_unclassified(client, path_ids=SET_PATHS)

    node_statements = [
        (cypher, params) for cypher, params in client.calls if "IMASNode" in cypher
    ]
    assert node_statements
    for cypher, params in node_statements:
        assert "id IN $path_ids" in cypher, cypher
        assert params["path_ids"] == sorted(SET_PATHS)
        assert params["ruled_domains"]


@pytest.mark.asyncio
async def test_orchestrator_forwards_the_set_to_every_tier() -> None:
    client = RecordingGraphClient()
    with (
        patch("iter_codex.settings.get_model", return_value="test-model"),
        patch(
            "iter_codex.graph.dd_domain_classifier.classify_tier3_none",
            return_value=0,
        ) as tier3,
        patch(
            "iter_codex.graph.dd_domain_classifier._query_unclassified_paths",
            return_value=[],
        ) as tier1,
        patch(
            "iter_codex.graph.dd_domain_classifier.classify_tier2_inherit",
            return_value=0,
        ) as tier2,
        patch(
            "iter_codex.graph.dd_domain_classifier._count_residual_unclassified",
            return_value=0,
        ) as residual,
    ):
        await classify_domains(client, path_ids=SET_PATHS)

    for call in (tier3, tier1, tier2, residual):
        assert call.call_args.kwargs["path_ids"] == SET_PATHS


PLANTED_REMOVED = "core_profiles/planted_removed"
PLANTED_KEPT = "core_profiles/planted_kept"


@pytest.mark.graph
@pytest.mark.asyncio
async def test_planted_control_on_a_disposable_graph() -> None:
    """A planted removed value moves; a planted unchanged domain stays put.

    Needs a disposable Neo4j named by ``DTP_DISPOSABLE_URI``. The test deletes
    every node it finds, so it refuses any graph that carries StandardName
    nodes or more than a handful of nodes, so it can never touch the live graph
    by accident.
    """
    uri = os.environ.get("DTP_DISPOSABLE_URI")
    if not uri:
        pytest.skip("set DTP_DISPOSABLE_URI to a disposable Neo4j to run this")
    host = uri.rsplit("//", 1)[-1].split(":")[0].strip("[]")
    assert host in {"127.0.0.1", "localhost", "::1"}, f"{uri} is not loopback"

    from iter_codex.core.physics_categorization import physics_categorizer

    with GraphClient(uri=uri) as gc:
        assert gc.query("MATCH (n:StandardName) RETURN count(n) AS c")[0]["c"] == 0
        assert gc.query("MATCH (n) RETURN count(n) AS c")[0]["c"] < 10
        gc.query("MATCH (n) DETACH DELETE n")
        gc.query(
            """
            UNWIND $rows AS row
            CREATE (:IMASNode {
                id: row.id, ids: row.ids, node_category: 'quantity',
                physics_domain: row.domain, domain_source: row.source,
                status: 'classified', documentation: 'Value'
            })
            """,
            rows=[
                {
                    "id": PLANTED_REMOVED,
                    "ids": "core_profiles",
                    "domain": "core_plasma_physics",
                    "source": "llm_classified",
                },
                {
                    "id": PLANTED_KEPT,
                    "ids": "core_profiles",
                    "domain": "transport",
                    "source": "llm_classified",
                },
            ],
        )

        summary = await rerun_path_domains(gc)

        rows = {
            row["id"]: row
            for row in gc.query(
                """
                MATCH (p:IMASNode)
                RETURN p.id AS id, p.physics_domain AS domain,
                       p.domain_source AS source, p.domain_rerun_at AS rerun_at
                """
            )
        }

    assert summary["set_size"] == 1
    assert summary["removed_count"] == 1
    assert summary["unrecorded_count"] == 0

    expected = physics_categorizer.get_domain_for_ids("core_profiles").value
    assert rows[PLANTED_REMOVED]["domain"] == expected
    assert rows[PLANTED_REMOVED]["source"] == IDS_DEFAULT_MECHANISM
    assert rows[PLANTED_REMOVED]["rerun_at"] is not None

    assert rows[PLANTED_KEPT]["domain"] == "transport"
    assert rows[PLANTED_KEPT]["source"] == "llm_classified"
    assert rows[PLANTED_KEPT]["rerun_at"] is None
