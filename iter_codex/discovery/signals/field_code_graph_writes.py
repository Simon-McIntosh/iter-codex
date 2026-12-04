"""Write field-code definitions and instance readings into the graph.

A code node carries no meaning of its own. What a code means lives on definition
nodes, one per naming convention and section, each with its own citation; what a
particular signal reports lives on reading nodes, held as instance context. Both
are written here, keyed to the code, so a reader can tell a convention's
definition apart from one signal's own wording.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from iter_codex.discovery.signals.field_code_definitions import FieldCodeDefinition

DEFINITION_LINK_QUERY = """
UNWIND $links AS link
MATCH (a:ArchiveFieldCode {facility_id: $facility, code: link.code})
MATCH (d:ArchiveFieldCodeDefinition {id: link.definition})
MERGE (a)-[:HAS_DEFINITION]->(d)
RETURN count(*) AS linked
"""

READING_LINK_QUERY = """
UNWIND $links AS link
MATCH (a:ArchiveFieldCode {facility_id: $facility, code: link.code})
MATCH (d:ArchiveFieldCodeReading {id: link.reading})
MERGE (a)-[:HAS_READING]->(d)
RETURN count(*) AS linked
"""


def persist_definitions(
    graph, facility: str, definitions: Sequence[FieldCodeDefinition]
) -> dict[str, Any]:
    """Write one definition node per convention citation and link it to its code."""
    items = []
    for definition in definitions:
        item = definition.as_dict()
        item["id"] = definition.node_id(facility)
        item["facility_id"] = facility
        items.append(item)
    written = graph.create_nodes("ArchiveFieldCodeDefinition", items)
    links = [
        {"code": definition.code, "definition": item["id"]}
        for definition, item in zip(definitions, items, strict=True)
    ]
    linked = graph.query(DEFINITION_LINK_QUERY, facility=facility, links=links)[0][
        "linked"
    ]
    return {
        "definition_nodes": written["processed"],
        "definitions_linked": linked,
    }


def persist_readings(
    graph, facility: str, records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Write one reading node per prior code reading, as instance context."""
    items = []
    for record in records:
        code = record["code"]
        row_id = record.get("row_id")
        suffix = row_id or "no-source-row"
        props = {
            "id": f"{facility}:archive_field_code_reading:{code}:{suffix}",
            "facility_id": facility,
            "code": code,
            "reading": record["meaning"],
        }
        if record.get("component_kind"):
            props["component_kind"] = record["component_kind"]
        if record.get("role"):
            props["role"] = record["role"]
        items.append(props)
    written = graph.create_nodes("ArchiveFieldCodeReading", items)
    links = [{"code": item["code"], "reading": item["id"]} for item in items]
    linked = graph.query(READING_LINK_QUERY, facility=facility, links=links)[0][
        "linked"
    ]
    with_row = [
        {"reading": item["id"], "row_id": record.get("row_id")}
        for item, record in zip(items, records, strict=True)
        if record.get("row_id")
    ]
    rows = 0
    if with_row:
        rows = graph.query(
            """
            UNWIND $links AS link
            MATCH (r:ArchiveFieldCodeReading {id: link.reading})
            MATCH (row:PlantSignalRow {id: link.row_id})
            MERGE (r)-[:READING_SOURCE_ROW]->(row)
            RETURN count(*) AS linked
            """,
            links=with_row,
        )[0]["linked"]
    return {
        "reading_nodes": written["processed"],
        "readings_linked": linked,
        "reading_source_rows": rows,
    }


LEGACY_READING_QUERY = """
MATCH (a:ArchiveFieldCode {facility_id: $facility})
WHERE a.meaning IS NOT NULL AND a.meaning <> ''
OPTIONAL MATCH (a)-[:FIELD_CODE_SOURCE_ROW]->(row:PlantSignalRow)
RETURN a.code AS code, a.component_kind AS component_kind,
       a.role AS role, a.meaning AS meaning, row.id AS row_id
ORDER BY a.code
"""


def legacy_readings(graph, facility: str) -> list[dict[str, Any]]:
    """The readings a code node held before the single-meaning slot is retired."""
    return graph.query(LEGACY_READING_QUERY, facility=facility)


def retire_meaning_slots(graph, facility: str) -> dict[str, int]:
    """Remove the retired single-meaning slots and their row edge from code nodes."""
    cleared = graph.query(
        """
        MATCH (a:ArchiveFieldCode {facility_id: $facility})
        WHERE a.meaning IS NOT NULL OR a.meaning_source IS NOT NULL
        REMOVE a.meaning, a.meaning_source
        RETURN count(a) AS cleared
        """,
        facility=facility,
    )[0]["cleared"]
    removed = graph.query(
        """
        MATCH (:ArchiveFieldCode {facility_id: $facility})
              -[e:FIELD_CODE_SOURCE_ROW]->()
        DELETE e
        RETURN count(e) AS removed
        """,
        facility=facility,
    )[0]["removed"]
    return {"meaning_cleared": cleared, "source_row_edges_removed": removed}


COVERAGE_BY_CONVENTION_QUERY = """
MATCH (d:ArchiveFieldCodeDefinition {facility_id: $facility})
RETURN d.source_document_uid AS document_uid,
       d.source_document_version AS document_version,
       d.domain AS domain,
       collect(DISTINCT d.code) AS codes
ORDER BY document_uid, document_version
"""

COVERAGE_BY_CONTROL_QUERY = """
MATCH (d:ArchiveFieldCodeDefinition {facility_id: $facility})
WITH collect(DISTINCT d.code) AS defined
MATCH (s:FacilitySignal {facility_id: $facility})-[:HAS_FIELD_CODE]->(a)
WHERE a.code IN defined
MATCH (s)-[:AT_CONTROL_NODE]->(c:ControlNode {facility_id: $facility})
WITH s, split(c.code, "-")[0] AS root_code
RETURN root_code AS control_node, count(DISTINCT s) AS signals
ORDER BY control_node
"""


def _signals_for_codes(graph, facility: str, codes: Sequence[str]) -> tuple[int, int]:
    rows = graph.query(
        """
        MATCH (s:FacilitySignal {facility_id: $facility})-[:HAS_FIELD_CODE]->(a)
        WHERE a.code IN $codes
        OPTIONAL MATCH (s)-[:AT_CONTROL_NODE]->(c:ControlNode {facility_id: $facility})
        RETURN count(DISTINCT a) AS codes, count(DISTINCT s) AS signals
        """,
        facility=facility,
        codes=list(codes),
    )[0]
    return rows["codes"], rows["signals"]


def coverage_by_convention(graph, facility: str) -> list[dict[str, Any]]:
    """Count the codes and signals each convention's definitions cover."""
    rows = graph.query(COVERAGE_BY_CONVENTION_QUERY, facility=facility)
    output = []
    for row in rows:
        codes, signals = _signals_for_codes(graph, facility, row["codes"])
        output.append(
            {
                "document_uid": row["document_uid"],
                "document_version": row["document_version"],
                "domain": row["domain"],
                "codes": codes,
                "signals": signals,
                "defined_codes": sorted(row["codes"]),
            }
        )
    return output


def coverage_by_control_node(graph, facility: str) -> list[dict[str, Any]]:
    """Count the defined-code signals each first-level control node carries."""
    return graph.query(COVERAGE_BY_CONTROL_QUERY, facility=facility)
