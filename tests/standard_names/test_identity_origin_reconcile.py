"""Origins are recovered from generation evidence, once, and only where they move."""

from __future__ import annotations

from typing import Any

from iter_codex.standard_names.graph_store.graph_audits import (
    reconcile_identity_origins,
)
from iter_codex.standard_names.provenance_evidence import origin_case_cypher


class _RecordingGraph:
    """Answer the classification, remember every statement, fake the write."""

    def __init__(self, classification: list[dict[str, Any]]) -> None:
        self.classification = classification
        self.statements: list[str] = []

    def query(self, cypher: str, **_params: Any) -> list[dict[str, Any]]:
        self.statements.append(cypher)
        if "RETURN target_origin, count(*) AS changed" in cypher:
            return self.classification
        if "RETURN count(sn) AS changed" in cypher:
            return [{"changed": sum(row["changed"] for row in self.classification)}]
        raise AssertionError(f"unexpected statement: {cypher[:80]}")


_CLASSIFICATION = [
    {"target_origin": "derived", "changed": 8},
    {"target_origin": "pipeline", "changed": 827},
]


def test_the_classification_selects_identities_missing_an_origin():
    graph = _RecordingGraph(_CLASSIFICATION)

    reconcile_identity_origins(graph)

    selection = graph.statements[0]
    assert "sn.origin IS NULL" in selection
    assert "sn.origin = 'catalog_edit'" in selection


def test_the_classification_uses_the_shared_derivation_rule():
    graph = _RecordingGraph(_CLASSIFICATION)

    reconcile_identity_origins(graph)

    assert origin_case_cypher() in graph.statements[0]
    assert origin_case_cypher() in graph.statements[1]


def test_counts_are_reported_by_recovered_origin():
    graph = _RecordingGraph(_CLASSIFICATION)

    counts = reconcile_identity_origins(graph)

    assert counts == {
        "eligible": 835,
        "pipeline": 827,
        "derived": 8,
        "unset": 0,
        "changed": 835,
    }


def test_a_dry_run_classifies_without_writing():
    graph = _RecordingGraph(_CLASSIFICATION)

    counts = reconcile_identity_origins(graph, dry_run=True)

    assert len(graph.statements) == 1
    assert counts["changed"] == 0
    assert counts["eligible"] == 835


def test_the_write_touches_only_identities_whose_value_moves():
    graph = _RecordingGraph(_CLASSIFICATION)

    reconcile_identity_origins(graph)

    write = graph.statements[1]
    assert "sn.origin IS NULL AND target_origin IS NOT NULL" in write
    assert "target_origin IS NULL OR target_origin <> 'catalog_edit'" in write


def test_each_changed_identity_records_why_its_origin_moved():
    graph = _RecordingGraph(_CLASSIFICATION)

    reconcile_identity_origins(graph)

    write = graph.statements[1]
    assert "origin recovered from generation evidence" in write
    assert "catalog_edit origin had no catalog request evidence" in write
    assert "operation: 'reconcile_identity_origin'" in write


def test_an_identity_with_no_evidence_is_reported_unset_not_guessed():
    graph = _RecordingGraph(
        [
            {"target_origin": None, "changed": 5},
            {"target_origin": "pipeline", "changed": 3},
        ]
    )

    counts = reconcile_identity_origins(graph)

    assert counts["unset"] == 5
    assert counts["pipeline"] == 3
    assert counts["eligible"] == 8
    assert counts["changed"] == 8
