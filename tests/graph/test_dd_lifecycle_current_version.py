"""Current dictionary lifecycle wins over accumulated historical metadata."""

from unittest.mock import MagicMock

from iter_codex.graph.dd_lifecycle import dd_path_index, reconcile_node_lifecycle

PRESENT = "core_profiles/profiles_1d/electrons/temperature"
ABSENT = "summary/local/separatrix/momentum_tor/value"


def test_returned_path_receives_current_lifecycle():
    gc = MagicMock()
    gc.query.return_value = [{"id": PRESENT, "ls": "removed"}]
    result = reconcile_node_lifecycle(gc=gc, dd_version="4.1.1")
    assert result["restored"] == 1
    writes = gc.query.call_args_list[1:]
    assert any(
        {"id": PRESENT, "lifecycle_status": "active"} in call.kwargs.get("paths", [])
        for call in writes
    )


def test_absent_path_stays_removed():
    valid, _ = dd_path_index("4.1.1")
    assert PRESENT in valid
    assert ABSENT not in valid
    gc = MagicMock()
    gc.query.return_value = [{"id": ABSENT, "ls": "removed"}]
    result = reconcile_node_lifecycle(gc=gc, dd_version="4.1.1")
    assert result["marked_removed"] == 1
    assert result["restored"] == 0
    assert any(
        call.kwargs.get("removed") == "removed" and ABSENT in call.kwargs.get("ids", [])
        for call in gc.query.call_args_list[1:]
    )


def test_present_path_metadata_is_refreshed_even_without_removal():
    gc = MagicMock()
    gc.query.return_value = [{"id": PRESENT, "ls": "alpha"}]
    reconcile_node_lifecycle(gc=gc, dd_version="4.1.1")
    assert any(
        {"id": PRESENT, "lifecycle_status": "active"} in call.kwargs.get("paths", [])
        for call in gc.query.call_args_list[1:]
    )
