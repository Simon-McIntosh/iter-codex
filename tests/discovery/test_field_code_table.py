"""Field-code table: a role only where a source states one.

Every code, component kind and source text here is invented. The behaviours a
reader depends on: a code no source explains has no entry and is counted; a code
whose two sources disagree has no entry and a recorded conflict; a code's role
may differ by component kind, and a kind no entry covers resolves to nothing; an
entry carries no meaning, because a code's meanings are held separately as
definitions with their own citations; a rebuild changes nothing.
"""

from __future__ import annotations

import pytest

from iter_codex.discovery.signals.field_codes import (
    TABLE_SOURCES,
    FieldCodeEntry,
    FieldCodeRules,
    FieldCodeStatement,
    build_field_code_table,
    declared_role_terms,
    role_stated,
    statements_from_texts,
)

SIGNAL_ROW = TABLE_SOURCES[0]
CONTROLS = TABLE_SOURCES[1]
ROW_TEXT = "Signal purpose: Absolute Pressure transducer at the cold box outlet"
CONTROLS_TEXT = "AHU supply fan status"


def _statement(
    code: str, kind: str | None, role: str, source: str = SIGNAL_ROW
) -> FieldCodeStatement:
    return FieldCodeStatement(
        code=code,
        component_kind=kind,
        role=role,
        source=source,
        evidence="invented",
    )


class TestARoleIsReadFromWording:
    def test_an_instrument_noun_states_a_measurement(self):
        assert role_stated("a pressure transducer on the outlet") == "measurement"

    def test_a_request_states_a_command(self):
        assert role_stated("fast discharge request") == "command"

    def test_a_threshold_states_a_setpoint(self):
        assert role_stated("maintain condition threshold") == "setpoint"

    def test_wording_naming_two_members_states_neither(self):
        assert role_stated("valve request status") is None

    def test_wording_naming_no_member_states_no_role(self):
        assert role_stated("panel number four") is None

    def test_the_rule_set_refuses_a_role_outside_the_vocabulary(self):
        with pytest.raises(ValueError, match="outside the vocabulary"):
            FieldCodeRules(role_terms={"estimate": ("estimated",)})

    def test_the_declared_terms_keep_the_assignment_terms_and_add_source_wording(self):
        terms = declared_role_terms()
        assert "transducer" in terms["measurement"]
        assert all(isinstance(item, tuple) for item in terms.values())


class TestAnEntryNeedsOnlyAStatedRole:
    def test_a_code_with_no_statement_has_no_entry_and_is_counted(self):
        table = build_field_code_table([], codes_in_catalogue=["QX"])
        assert table.entries == ()
        assert [item["code"] for item in table.unestablished] == ["QX"]
        assert table.unestablished[0]["reason"] == "no source states a role"

    def test_a_stated_role_makes_one_entry(self):
        table = build_field_code_table(
            [_statement("QX", "MF", "measurement")], codes_in_catalogue=["QX"]
        )
        assert [
            (item.code, item.component_kind, item.role) for item in table.entries
        ] == [("QX", "MF", "measurement")]

    def test_an_entry_declares_no_meaning_field(self):
        fields = FieldCodeEntry.__dataclass_fields__
        assert set(fields) == {"code", "component_kind", "role", "source", "support"}

    def test_an_entry_mapping_carries_no_meaning(self):
        table = build_field_code_table([_statement("QX", "MF", "measurement")])
        assert "meaning" not in table.entries[0].as_dict()


class TestRoleByComponentKind:
    def test_one_code_may_be_a_command_on_one_kind_and_a_state_on_another(self):
        table = build_field_code_table(
            [
                _statement("ZZ", "VC", "command"),
                _statement("ZZ", "CU", "state", CONTROLS),
            ]
        )
        assert table.resolve("ZZ", "VC") == "command"
        assert table.resolve("ZZ", "CU") == "state"

    def test_a_signal_of_a_third_kind_resolves_to_no_role(self):
        table = build_field_code_table([_statement("ZZ", "VC", "command")])
        assert table.resolve("ZZ", "VC") == "command"
        assert table.resolve("ZZ", "MT") is None
        assert table.resolve("ZZ") is None

    def test_entries_are_counted_per_kind_and_per_code(self):
        table = build_field_code_table(
            [
                _statement("ZZ", "VC", "command"),
                _statement("ZZ", "CU", "state", CONTROLS),
            ]
        )
        summary = table.summary()
        assert summary["entries"] == 2
        assert summary["entry_codes"] == 1
        assert summary["entries_for_one_kind"] == 2


class TestSourcesThatDisagreeLeaveNoEntry:
    def test_two_sources_giving_one_code_different_roles_conflict(self):
        table = build_field_code_table(
            [
                _statement("QQ", "MF", "measurement"),
                _statement("QQ", "MF", "state", CONTROLS),
            ]
        )
        assert table.entries == ()
        assert len(table.conflicts) == 1
        assert table.conflicts[0].roles == ("measurement", "state")
        assert table.resolve("QQ", "MF") is None

    def test_one_source_stating_two_roles_for_a_key_conflicts(self):
        table = build_field_code_table(
            [
                _statement("QQ", "MF", "measurement"),
                _statement("QQ", "MF", "state"),
            ]
        )
        assert table.entries == ()
        assert table.conflicts[0].sources == (SIGNAL_ROW,)

    def test_a_conflict_on_one_kind_leaves_another_kind_established(self):
        table = build_field_code_table(
            [
                _statement("QQ", "MF", "measurement"),
                _statement("QQ", "MF", "state", CONTROLS),
                _statement("QQ", "CU", "state", CONTROLS),
            ]
        )
        assert [entry.component_kind for entry in table.entries] == ["CU"]
        assert table.resolve("QQ", "MF") is None
        assert table.resolve("QQ", "CU") == "state"


class TestPrecedenceAndFallback:
    def test_agreement_is_credited_to_the_first_source_in_precedence(self):
        table = build_field_code_table(
            [
                _statement("WZ", "MF", "measurement", CONTROLS),
                _statement("WZ", "MF", "measurement"),
            ]
        )
        assert table.entries[0].source == SIGNAL_ROW
        assert table.entries[0].support == 2

    def test_a_statement_without_a_kind_applies_to_every_kind(self):
        table = build_field_code_table([_statement("WZ", None, "measurement")])
        assert table.entries[0].component_kind is None
        assert table.resolve("WZ", "MP") == "measurement"


class TestCountsAndStability:
    def test_the_catalogue_split_counts_only_codes_the_catalogue_holds(self):
        signals_by_code = {"QX": 2, "ZZ": 3, "WZ": 1, "UN": 5}
        table = build_field_code_table(
            [_statement("QX", "MF", "measurement"), _statement("ZZ", "VC", "command")],
            codes_in_catalogue=signals_by_code,
        )
        summary = table.summary(signals_by_code)
        assert summary["entries"] == 2
        assert summary["entry_codes"] == 2
        assert summary["codes_with_entry"] == 2
        assert summary["codes_without_entry"] == 2
        assert summary["entry_codes_not_in_catalogue"] == []

    def test_an_entry_code_the_catalogue_does_not_hold_is_not_counted_with_it(self):
        signals_by_code = {"QX": 2, "UN": 5}
        table = build_field_code_table(
            [
                _statement("QX", "MF", "measurement"),
                _statement("ABS", "MF", "measurement"),
            ],
            codes_in_catalogue=signals_by_code,
        )
        summary = table.summary(signals_by_code)
        assert summary["entry_codes"] == 2
        assert summary["codes_with_entry"] == 1
        assert summary["codes_without_entry"] == 1
        assert summary["entry_codes_not_in_catalogue"] == ["ABS"]
        assert summary["codes_with_entry"] + summary["codes_without_entry"] == len(
            signals_by_code
        )

    def test_the_summary_counts_entries_by_source_and_role(self):
        table = build_field_code_table(
            [
                _statement("QX", "MF", "measurement"),
                _statement("ZZ", "VC", "command", CONTROLS),
            ],
            codes_in_catalogue=["QX", "ZZ"],
        )
        summary = table.summary()
        assert summary["entries_by_source"][SIGNAL_ROW] == 1
        assert summary["entries_by_source"][CONTROLS] == 1
        assert summary["entries_by_role"]["measurement"] == 1
        assert summary["entries_by_role"]["command"] == 1

    def test_a_rebuild_changes_nothing(self):
        statements = [
            _statement("QX", "MF", "measurement"),
            _statement("ZZ", "VC", "command", CONTROLS),
        ]
        first = build_field_code_table(statements, ["QX", "ZZ", "UN"])
        second = build_field_code_table(statements, ["QX", "ZZ", "UN"])
        assert [entry.as_dict() for entry in first.entries] == [
            entry.as_dict() for entry in second.entries
        ]
        assert first.unestablished == second.unestablished


class TestStatementReading:
    def test_a_text_that_states_no_role_yields_no_statement(self):
        assert statements_from_texts("QX", "MF", SIGNAL_ROW, ["panel four"]) == []

    def test_a_code_and_kind_are_carried_with_the_evidence(self):
        (statement,) = statements_from_texts("QX", "MF", SIGNAL_ROW, [ROW_TEXT])
        assert (statement.code, statement.component_kind, statement.role) == (
            "QX",
            "MF",
            "measurement",
        )
        assert statement.evidence == ROW_TEXT

    def test_controls_wording_states_a_state(self):
        (statement,) = statements_from_texts("QX", "FAN", CONTROLS, [CONTROLS_TEXT])
        assert statement.role == "state"
        assert statement.source == CONTROLS
