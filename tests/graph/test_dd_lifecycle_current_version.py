"""Current dictionary lifecycle wins over accumulated historical metadata."""

from unittest.mock import MagicMock

from iter_codex.graph.dd_lifecycle import dd_path_index, reconcile_node_lifecycle

PRESENT = "core_profiles/profiles_1d/electrons/temperature"
ABSENT = "summary/local/separatrix/momentum_tor/value"


def test_returned_path_receives_current_lifecycle():
    gc = MagicMock()
    gc.query.return_value = [{"id": PRESENT, "ls": "removed"}]
    reconcile_node_lifecycle(gc=gc, dd_version="4.1.1")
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


def test_indexes_share_one_xml_read(monkeypatch):
    import imas_data_dictionaries as idd

    from iter_codex.graph.dd_lifecycle import dd_lifecycle_index

    xml = b"""<IDSs><IDS name="shared_probe" lifecycle_status="alpha">
      <field name="section" change_nbc_previous_name="prior" lifecycle_status="obsolescent">
        <field name="value" />
      </field>
    </IDS></IDSs>"""
    read = MagicMock(return_value=xml)
    monkeypatch.setattr(idd, "get_dd_xml", read)
    dd_path_index.cache_clear()
    dd_lifecycle_index.cache_clear()
    paths, renames = dd_path_index("shared-index-fixture")
    lifecycles = dd_lifecycle_index("shared-index-fixture")
    assert paths == frozenset(lifecycles)
    assert lifecycles["shared_probe"] == "alpha"
    assert lifecycles["shared_probe/section/value"] == "obsolescent"
    assert renames["shared_probe/prior/value"] == "shared_probe/section/value"
    read.assert_called_once_with("shared-index-fixture")


def test_build_finishes_with_current_lifecycle(monkeypatch):
    from iter_codex.graph import build_dd

    # Isolate graph infrastructure while executing the real build write order.
    for name in (
        "_create_unit_nodes",
        "_create_coordinate_spec_nodes",
        "_batch_upsert_ids_nodes",
        "_batch_create_path_nodes",
        "_batch_mark_paths_deprecated",
        "_batch_create_path_changes",
        "_batch_create_renamed_to",
        "cleanup_orphan_embedding_text",
        "groom_cocos_half_state",
        "_reclassify_relational",
    ):
        monkeypatch.setattr(build_dd, name, MagicMock(return_value=0))
    monkeypatch.setattr(build_dd, "load_path_mappings", lambda _: {})
    monkeypatch.setattr(build_dd, "_collect_identifier_schemas", lambda _: {})
    monkeypatch.setattr(build_dd, "_backfill_cocos_labels", lambda *_: (0, set()))
    monkeypatch.setattr(build_dd, "_reference_cocos_labels", lambda _: (None, {}))
    monkeypatch.setattr(
        build_dd,
        "_apply_exact_active_unit_resolutions",
        lambda _, batch, version: batch,
    )
    state = {PRESENT: "removed", ABSENT: "removed"}
    metadata_writes = []

    def query(cypher, **params):
        if "RETURN n.id AS id, n.lifecycle_status AS ls" in cypher:
            return [{"id": path, "ls": status} for path, status in state.items()]
        if "SET path.lifecycle_status = p.lifecycle_status" in cypher:
            metadata_writes.append(True)
            for path in params["paths"]:
                state[path["id"]] = path["lifecycle_status"]
        if "SET n.lifecycle_status = p.lifecycle_status" in cypher:
            for path in params["paths"]:
                state[path["id"]] = path["lifecycle_status"]
        if "SET n.lifecycle_status = $removed" in cypher:
            for path in params["ids"]:
                state[path] = params["removed"]
        return []

    client = MagicMock()
    client.query.side_effect = query
    data = {
        "4.1.1": {
            "paths": {PRESENT: {"path_doc": "temperature", "units": "K"}},
            "ids_info": {},
        }
    }
    build_dd.phase_build(client, ["4.1.1"], data, {"K"})
    assert metadata_writes, (
        "The fixture must exercise the lifecycle-clearing metadata write"
    )
    assert state[PRESENT] == "active"
    assert state[ABSENT] == "removed"
