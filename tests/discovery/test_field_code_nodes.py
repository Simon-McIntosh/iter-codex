"""Field-code nodes: defined, conflicting, or unestablished, and nothing else.

Every code and wording here is invented. A code a convention defines is
established even when no signal source states a role for it, a code no
convention defines keeps its unestablished state, and a code whose sources
disagree stays conflicting whatever its definitions say. A code node carries no
meaning of its own.
"""

from __future__ import annotations

from iter_codex.discovery.signals.field_codes import (
    TABLE_SOURCES,
    FieldCodeStatement,
    build_field_code_table,
)
from iter_codex.discovery.signals.field_codes_graph import field_code_nodes

SIGNAL_ROW = TABLE_SOURCES[0]
CONTROLS = TABLE_SOURCES[1]


def _statement(code: str, role: str, source: str = SIGNAL_ROW) -> FieldCodeStatement:
    return FieldCodeStatement(
        code=code, component_kind=None, role=role, source=source, evidence="invented"
    )


def _nodes(statements, defined_codes, catalogue):
    table = build_field_code_table(statements, codes_in_catalogue=catalogue)
    built = field_code_nodes(
        None, "iter", table, catalogue=set(catalogue), defined_codes=defined_codes
    )
    return {node["props"]["code"]: node["props"] for node in built}


class TestAConventionDefinitionEstablishesTheCode:
    def test_a_defined_code_with_no_role_source_is_established(self):
        nodes = _nodes([], {"QA"}, ["QA"])
        assert nodes["QA"]["state"] == "established"

    def test_a_code_no_convention_defines_keeps_its_unestablished_state(self):
        nodes = _nodes([], {"QA"}, ["QA", "QZ"])
        assert nodes["QZ"]["state"] == "unestablished"

    def test_a_defined_code_with_a_role_keeps_the_role(self):
        nodes = _nodes([_statement("QA", "measurement")], {"QA"}, ["QA"])
        assert (nodes["QA"]["state"], nodes["QA"]["role"]) == (
            "established",
            "measurement",
        )

    def test_a_code_whose_sources_disagree_stays_conflicting(self):
        nodes = _nodes(
            [
                _statement("QA", "measurement"),
                _statement("QA", "state", CONTROLS),
            ],
            {"QA"},
            ["QA"],
        )
        assert nodes["QA"]["state"] == "conflicting"
        assert nodes["QA"]["conflict_roles"] == ["measurement", "state"]

    def test_a_defined_code_the_catalogue_does_not_hold_is_not_a_node(self):
        nodes = _nodes([_statement("QA", "measurement")], {"QA", "QB"}, ["QA"])
        assert set(nodes) == {"QA"}
