"""Writing field-code definitions and readings against invented graph data.

Every code, wording and identity here is invented. The tests name the facts the
writer depends on: a reading is captured from the code node and linked as its
own node before the single-meaning slot is retired, the reading survives the
retirement, and a second write adds or changes nothing.
"""

from __future__ import annotations

import pytest

from iter_codex.discovery.signals.field_code_definitions import FieldCodeDefinition
from iter_codex.discovery.signals.field_code_graph_writes import (
    legacy_readings,
    persist_definitions,
    persist_readings,
    retire_meaning_slots,
)
from iter_codex.graph.client import GraphClient

pytestmark = pytest.mark.graph

FACILITY = "demo-writes"
CODE_ID = f"{FACILITY}:archive_field_code:QX"
ROW_ID = f"{FACILITY}:plant_signal_row:1"


@pytest.fixture()
def written_graph(disposable_graph):
    with GraphClient() as graph:
        graph.query("CREATE (:Facility {id: $facility})", facility=FACILITY)
        graph.create_nodes(
            "ArchiveFieldCode",
            [
                {
                    "id": CODE_ID,
                    "facility_id": FACILITY,
                    "code": "QX",
                    "meaning": "invented pilot wording",
                    "meaning_source": "invented pilot source",
                }
            ],
        )
        graph.create_nodes(
            "PlantSignalRow",
            [{"id": ROW_ID, "facility_id": FACILITY, "field_code": "QX"}],
        )
        graph.query(
            """MATCH (a:ArchiveFieldCode {id: $code})
            MATCH (r:PlantSignalRow {id: $row})
            MERGE (a)-[:FIELD_CODE_SOURCE_ROW]->(r)""",
            code=CODE_ID,
            row=ROW_ID,
        )
        yield graph


def _definition() -> FieldCodeDefinition:
    return FieldCodeDefinition(
        code="QX",
        meaning="an invented stated meaning",
        domain="invented domain",
        source_document_uid="ZZZ001",
        source_document_version="1.0",
        source_section="Invented table",
    )


def _code_props(graph):
    return graph.query(
        "MATCH (a:ArchiveFieldCode {id: $id}) RETURN properties(a) AS props",
        id=CODE_ID,
    )[0]["props"]


def _readings(graph):
    return graph.query(
        """MATCH (:ArchiveFieldCode {id: $id})-[:HAS_READING]->(r)
        RETURN r.reading AS reading ORDER BY reading""",
        id=CODE_ID,
    )


class TestAReadingSurvivesTheRetiredSlot:
    def test_the_reading_is_held_as_its_own_node_and_the_slot_is_cleared(
        self, written_graph
    ):
        readings = legacy_readings(written_graph, FACILITY)
        assert [(row["code"], row["meaning"], row["row_id"]) for row in readings] == [
            ("QX", "invented pilot wording", ROW_ID)
        ]

        written = persist_readings(written_graph, FACILITY, readings)
        assert written == {
            "reading_nodes": 1,
            "readings_linked": 1,
            "reading_source_rows": 1,
        }
        assert "meaning" in _code_props(written_graph)

        retired = retire_meaning_slots(written_graph, FACILITY)
        assert retired == {"meaning_cleared": 1, "source_row_edges_removed": 1}
        assert "meaning" not in _code_props(written_graph)
        assert [row["reading"] for row in _readings(written_graph)] == [
            "invented pilot wording"
        ]

    def test_a_second_run_writes_nothing(self, written_graph):
        persist_readings(
            written_graph, FACILITY, legacy_readings(written_graph, FACILITY)
        )
        retire_meaning_slots(written_graph, FACILITY)

        assert legacy_readings(written_graph, FACILITY) == []
        assert persist_readings(written_graph, FACILITY, []) == {
            "reading_nodes": 0,
            "readings_linked": 0,
            "reading_source_rows": 0,
        }
        assert retire_meaning_slots(written_graph, FACILITY) == {
            "meaning_cleared": 0,
            "source_row_edges_removed": 0,
        }
        assert len(_readings(written_graph)) == 1


class TestDefinitionsAreWrittenOncePerCitation:
    def test_a_repeated_write_keeps_one_node_and_one_link(self, written_graph):
        first = persist_definitions(written_graph, FACILITY, [_definition()])
        second = persist_definitions(written_graph, FACILITY, [_definition()])
        assert first["definitions_linked"] == 1
        assert second["definitions_linked"] == 1
        counts = written_graph.query(
            """MATCH (a:ArchiveFieldCode {id: $id})-[:HAS_DEFINITION]->(d)
            RETURN count(d) AS definitions, count(DISTINCT d) AS distinct_nodes""",
            id=CODE_ID,
        )[0]
        assert counts == {"definitions": 1, "distinct_nodes": 1}
