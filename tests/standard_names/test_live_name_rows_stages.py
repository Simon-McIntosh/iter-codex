"""Inventory readers can include terminal identities without changing live defaults."""

from iter_codex.standard_names.audits import live_name_rows
from iter_codex.standard_names.domain_audit import LIVE_NAME_STAGES


class Inventory:
    def __init__(self):
        self.rows = [
            {"sn_id": "electron_temperature", "name_stage": "accepted"},
            {"sn_id": "electron_pressure", "name_stage": "superseded"},
            {"sn_id": "ion_temperature", "name_stage": "exhausted"},
        ]
        self.requested = None

    def query(self, statement, *, live):
        assert "sn.name_stage IN $live" in statement
        self.requested = live
        return [row for row in self.rows if row["name_stage"] in live]


def test_live_inventory_excludes_terminal_stages_by_default():
    graph = Inventory()
    assert [row["sn_id"] for row in live_name_rows(graph)] == ["electron_temperature"]
    assert set(graph.requested) == LIVE_NAME_STAGES


def test_inventory_can_include_superseded_and_exhausted_identities():
    graph = Inventory()
    stages = {*LIVE_NAME_STAGES, "superseded", "exhausted"}
    assert {row["sn_id"] for row in live_name_rows(graph, stages=stages)} == {
        "electron_temperature",
        "electron_pressure",
        "ion_temperature",
    }
    assert set(graph.requested) == stages
