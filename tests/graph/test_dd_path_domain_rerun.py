"""A narrowed domain rerun touches only the ruled set and records provenance.

``classify_domains(path_ids=...)`` restricts every tier statement to the given
path ids, and ``refresh_physics_domains(path_ids=...)`` settles only those
paths, recording ``ids_default`` and the rerun marker. A path outside the set
is asserted unchanged, so a narrowing defect reddens here rather than in the
graph.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from iter_codex.graph.build_dd import refresh_physics_domains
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
