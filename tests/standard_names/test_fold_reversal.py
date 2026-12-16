"""A fold reversed from the snapshot the fold itself recorded.

Every restored value is read back from the ``fold_identity`` receipt, so these
checks seed a real fold through ``supersede_into`` rather than a hand-written
change row, then reverse it and compare the pair against the state that was
read before the fold.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import patch

import pytest
from neo4j import GraphDatabase

from iter_codex.graph.client import GraphClient as GraphClientClass
from iter_codex.standard_names import edit

pytestmark = pytest.mark.graph

OLD = "probe_density_at_the_wall"
INTO = "density_at_the_wall"
CHILD = "probe_density_at_the_wall_profile"
DD_PATH = "wall/ggd/density"


class _Endpoint:
    """The disposable graph in the shape the edit layer builds clients from."""

    def __init__(self, uri: str, password: str) -> None:
        self.uri = uri
        self.password = password

    def driver(self):
        return GraphDatabase.driver(
            self.uri, auth=("neo4j", self.password) if self.password else None
        )

    def client(self) -> GraphClientClass:
        # The edit module's own GraphClient name is patched to this factory in
        # each test, so build from the class captured at import.
        return GraphClientClass(
            uri=self.uri,
            username="neo4j",
            password=self.password,
            graph_name="disposable-fold-reversal",
        )


@pytest.fixture()
def endpoint(disposable_neo4j: tuple[str, str]) -> _Endpoint:
    return _Endpoint(*disposable_neo4j)


def _seed(endpoint: _Endpoint, seed_resolutions) -> None:
    with endpoint.driver() as driver, driver.session() as session:
        session.run("MATCH (node) DETACH DELETE node").consume()
    # The fold guard reads the graph's DD resolution authority, so the
    # disposable graph carries one resolution for the path it folds.
    seed_resolutions(
        [
            {
                "path": DD_PATH,
                "effective": "m^-3",
                # An active resolution must bridge a change, so the published
                # spelling differs from the effective one the name carries.
                "published": "1/m^3",
                "commit": "test-revision",
            }
        ]
    )
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            """
            MATCH (node:IMASNode {id: $path}), (unit:Unit {id: 'm^-3'})
            SET node.standard_name_id = $old,
                node.node_category = 'quantity',
                node.active = true
            CREATE (old:StandardName {
              id: $old, name_stage: 'accepted', status: 'active',
              validation_status: 'valid', unit: 'm^-3',
              description: 'Ion density measured at the wall probe.',
              documentation: 'The density the wall probe reports.',
              docs_stage: 'accepted', kind: 'scalar',
              physics_domain: 'transport',
              source_paths: ['dd:' + $path],
              edit_status: 'applied',
              claim_token: null, claimed_at: null,
              created_at: datetime('2026-11-02T10:00:00+00:00')
            })
            CREATE (target:StandardName {
              id: $into, name_stage: 'accepted', status: 'active',
              validation_status: 'valid', unit: 'm^-3',
              description: 'Line-averaged electron density.',
              documentation: 'The density the interferometer reports.',
              docs_stage: 'accepted', kind: 'scalar',
              physics_domain: 'transport',
              source_paths: [], edit_status: 'applied',
              claim_token: null, claimed_at: null,
              created_at: datetime('2026-09-01T09:00:00+00:00')
            })
            CREATE (child:StandardName {
              id: $child, name_stage: 'accepted', status: 'active',
              validation_status: 'valid', unit: 'm^-3',
              claim_token: null, claimed_at: null
            })
            CREATE (source:StandardNameSource {
              id: 'dd:' + $path, source_type: 'dd', source_id: $path,
              status: 'composed', produced_sn_id: $old,
              claim_token: null, claimed_at: null
            })
            CREATE (child)-[:HAS_PARENT]->(old)
            CREATE (old)-[:HAS_UNIT]->(unit)
            CREATE (target)-[:HAS_UNIT]->(unit)
            CREATE (source)-[:FROM_DD_PATH]->(node)
            CREATE (source)-[:PRODUCED_NAME]->(old)
            CREATE (node)-[:HAS_STANDARD_NAME]->(old)
            """,
            old=OLD,
            into=INTO,
            child=CHILD,
            path=DD_PATH,
        ).consume()


def _state(endpoint: _Endpoint) -> dict[str, Any]:
    with endpoint.driver() as driver, driver.session() as session:
        nodes = [
            dict(record)
            for record in session.run(
                "MATCH (node) RETURN labels(node) AS labels, properties(node) AS props "
                "ORDER BY node.id"
            )
        ]
        relationships = [
            dict(record)
            for record in session.run(
                "MATCH (start)-[relationship]->(end) "
                "RETURN start.id AS start, type(relationship) AS type, "
                "end.id AS end, properties(relationship) AS props "
                "ORDER BY start, type, end"
            )
        ]
    return {"nodes": nodes, "relationships": relationships}


def _pair(endpoint: _Endpoint) -> dict[str, Any]:
    """What a reader can see of the pair: text, bound sources, lineage, child."""
    with endpoint.driver() as driver, driver.session() as session:
        row = session.run(
            """
            MATCH (old:StandardName {id: $old}), (target:StandardName {id: $into})
            OPTIONAL MATCH (child:StandardName)-[:HAS_PARENT]->(old)
            RETURN properties(old) AS old,
                   properties(target) AS target,
                   child.id AS child,
                   [(source:StandardNameSource)-[:PRODUCED_NAME]->(bound)
                    WHERE bound IN [old, target] | {
                      source: source.id, bound: bound.id
                    }] AS bindings,
                   [(node:IMASNode)-[:HAS_STANDARD_NAME]->(bound)
                    WHERE bound IN [old, target] | {
                      node: node.id, bound: bound.id,
                      scalar: node.standard_name_id
                    }] AS projections,
                   [(target)-[edge:REFINED_FROM]->(old) | {
                      writer: edge.writer,
                      created_at: toString(edge.created_at)
                    }] AS lineage
            """,
            old=OLD,
            into=INTO,
        ).single(strict=True)
    return dict(row)


def _digest(properties: dict[str, Any]) -> str:
    return edit._reverse_fold_text_digest(properties)


def _history(endpoint: _Endpoint) -> list[dict[str, Any]]:
    with endpoint.driver() as driver, driver.session() as session:
        return [
            dict(record)
            for record in session.run(
                "MATCH (change:StandardNameChange) "
                "RETURN change.id AS id, change.operation AS operation, "
                "change.from_name AS from_name, change.to_name AS to_name, "
                "change.reason AS reason "
                "ORDER BY change.changed_at"
            )
        ]


def _binding_element_ids(endpoint: _Endpoint, source: str, bound: str) -> list[str]:
    """The element ids of the edges binding one source to one name."""
    with endpoint.driver() as driver, driver.session() as session:
        return [
            record[0]
            for record in session.run(
                """
                MATCH (source:StandardNameSource {id: $source})
                      -[binding:PRODUCED_NAME]->(bound:StandardName {id: $bound})
                RETURN elementId(binding) AS binding
                ORDER BY binding
                """,
                source=source,
                bound=bound,
            )
        ]


def _fold(endpoint: _Endpoint) -> dict[str, Any]:
    with (
        patch.object(edit, "GraphClient", side_effect=lambda: endpoint.client()),
        patch.object(edit, "_isn_round_trip_ok", return_value=(True, None)),
    ):
        result = edit.supersede_into(OLD, INTO)
    assert result.get("ok") is True, result
    return result


def _reverse(
    endpoint: _Endpoint, *, dry_run: bool = False, reason: str = "the fold was wrong"
) -> dict[str, Any]:
    with patch.object(edit, "GraphClient", side_effect=lambda: endpoint.client()):
        return edit.reverse_fold(OLD, INTO, reason=reason, dry_run=dry_run)


def test_round_trip_restores_the_pair_from_the_fold_snapshot(
    endpoint, seed_dd_resolutions
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    before = _pair(endpoint)
    _fold(endpoint)
    folded = _pair(endpoint)
    assert folded["old"]["name_stage"] == "superseded"
    assert [binding["bound"] for binding in folded["bindings"]] == [INTO]
    assert folded["child"] == CHILD

    state_before_dry_run = _state(endpoint)
    preview = _reverse(endpoint, dry_run=True)
    assert preview["ok"] is True, preview
    assert _state(endpoint) == state_before_dry_run
    folded_binding_ids = _binding_element_ids(endpoint, "dd:" + DD_PATH, INTO)
    assert len(folded_binding_ids) == 1, folded_binding_ids
    assert preview["mutation_plan"]["sources_to_retired"] == [
        {
            "source": "dd:" + DD_PATH,
            "remove_bindings_to": [INTO],
            "bind_to": OLD,
            "_remove_binding_element_ids": folded_binding_ids,
        }
    ]

    result = _reverse(endpoint, reason="the wall probe measures a different quantity")
    assert result["ok"] is True, result
    after = _pair(endpoint)

    for field in (
        "name_stage",
        "status",
        "validation_status",
        "description",
        "documentation",
        "docs_stage",
        "unit",
        "kind",
        "physics_domain",
        "source_paths",
        "edit_status",
    ):
        assert after["old"][field] == before["old"][field], field
    assert "superseded_from_stage" not in after["old"]
    assert _digest(after["old"]) == _digest(before["old"])
    assert _digest(after["target"]) == _digest(before["target"])

    assert after["bindings"] == [{"source": "dd:" + DD_PATH, "bound": OLD}]
    assert after["projections"] == [{"node": DD_PATH, "bound": OLD, "scalar": OLD}]
    assert after["lineage"] == []
    assert after["child"] == CHILD

    history = _history(endpoint)
    fold_rows = [row for row in history if row["operation"] == "fold_identity"]
    reversal_rows = [row for row in history if row["operation"] == "unfold_identity"]
    assert len(fold_rows) == 1
    assert len(reversal_rows) == 1
    assert reversal_rows[0]["from_name"] == INTO
    assert reversal_rows[0]["to_name"] == OLD
    receipt = json.loads(reversal_rows[0]["reason"])
    assert receipt["reason"] == "the wall probe measures a different quantity"
    assert receipt["closes_fold_change_id"] == fold_rows[0]["id"]
    assert receipt["lineage_closed"]["properties"]["writer"] == "edit.supersede_into"


@pytest.mark.parametrize("missing_paths", [(OLD,), (INTO,), (OLD, INTO)])
def test_derived_fold_preview_applies_with_absent_source_paths(
    endpoint, seed_dd_resolutions, missing_paths
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    with endpoint.driver() as driver, driver.session() as session:
        session.run("MATCH (source:StandardNameSource) DETACH DELETE source").consume()
        session.run(
            """
            MATCH (node:IMASNode)-[projection:HAS_STANDARD_NAME]->(:StandardName)
            DELETE projection
            REMOVE node.standard_name_id
            """
        ).consume()
        session.run(
            """
            MATCH (old:StandardName {id: $old})
            SET old.source_paths = []
            CREATE (source:StandardNameSource {
              id: 'derived:' + $old, source_type: 'derived', source_id: $old,
              status: 'composed', produced_sn_id: $old
            })
            CREATE (source)-[:PRODUCED_NAME]->(old)
            """,
            old=OLD,
        ).consume()
        session.run(
            "MATCH (name:StandardName) WHERE name.id IN $ids REMOVE name.source_paths",
            ids=list(missing_paths),
        ).consume()
    before = _pair(endpoint)
    _fold(endpoint)
    preview = _reverse(endpoint, dry_run=True)
    assert preview["ok"] is True, preview
    result = _reverse(endpoint)
    assert result["ok"] is True, result
    after = _pair(endpoint)
    for side in ("old", "target"):
        assert after[side].get("source_paths") == before[side].get("source_paths")
        assert _digest(after[side]) == _digest(before[side])
    assert after["bindings"] == [{"source": "derived:" + OLD, "bound": OLD}]
    assert after["projections"] == []
    assert _reverse(endpoint)["ok"] is False


def test_reversal_refuses_a_pair_that_was_never_folded(
    endpoint, seed_dd_resolutions
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    assert "never folded" in result["reason"]
    assert _state(endpoint) == before


def test_reversal_refuses_a_fold_with_no_recorded_prior_text(
    endpoint, seed_dd_resolutions
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    with endpoint.driver() as driver, driver.session() as session:
        rows = session.run(
            "MATCH (change:StandardNameChange {operation: 'fold_identity'}) "
            "RETURN change.id AS id, change.reason AS reason"
        ).single(strict=True)
        receipt = json.loads(rows["reason"])
        receipt.pop("before")
        session.run(
            "MATCH (change:StandardNameChange {id: $id}) SET change.reason = $reason",
            id=rows["id"],
            reason=json.dumps(receipt),
        ).consume()
    before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    assert "no recorded change carrying" in result["reason"]
    assert "'before'" in result["reason"]
    assert _state(endpoint) == before


def test_reversal_refuses_a_name_changed_since_the_fold(
    endpoint, seed_dd_resolutions
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            "MATCH (name:StandardName {id: $into}) "
            "SET name.documentation = 'Rewritten after the fold.'",
            into=INTO,
        ).consume()
    before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    assert "surviving name 'documentation' changed since the fold" in result["reason"]
    assert "Rewritten after the fold." in result["reason"]
    assert _state(endpoint) == before


def test_reversal_refuses_a_rename_after_the_fold(
    endpoint, seed_dd_resolutions
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            """
            MATCH (target:StandardName {id: $into})
            CREATE (successor:StandardName {
              id: 'electron_density_at_the_wall',
              name_stage: 'accepted', status: 'active',
              validation_status: 'valid'
            })
            CREATE (successor)-[:REFINED_FROM]->(target)
            CREATE (change:StandardNameChange {
              id: 'sn-change:planted-rename',
              from_name: $into,
              to_name: 'electron_density_at_the_wall',
              operation: 'semantics_preserving_rename',
              reason: 'planted rename',
              origin: 'catalog_edit',
              changed_at: datetime()
            })
            CREATE (successor)-[:HAS_INTERNAL_CHANGE]->(change)
            CREATE (target)-[:HAS_INTERNAL_CHANGE]->(change)
            """,
            into=INTO,
        ).consume()
    before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    assert (
        "was renamed to 'electron_density_at_the_wall' after the fold"
        in (result["reason"])
    )
    assert _state(endpoint) == before


def test_reversal_refuses_while_another_writer_is_active(
    endpoint, seed_dd_resolutions
) -> None:
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            "CREATE (other:StandardName {id: 'someone_elses_name', "
            "name_stage: 'accepted', claim_token: 'claim:live', "
            "claimed_at: datetime()})"
        ).consume()
    before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    assert "another standard-name writer is active" in result["reason"]
    assert "someone_elses_name" in result["reason"]
    assert _state(endpoint) == before

    preview = _reverse(endpoint, dry_run=True)
    assert preview["ok"] is True
    assert any("someone_elses_name" in entry for entry in preview["active_writers"])


def test_reversing_twice_refuses_the_second_time(endpoint, seed_dd_resolutions) -> None:
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    first = _reverse(endpoint)
    assert first["ok"] is True, first
    after_first = _state(endpoint)
    second = _reverse(endpoint)
    assert second["ok"] is False
    assert (
        "already reversed" in second["reason"]
        or "is already live" in (second["reason"])
    )
    assert _state(endpoint) == after_first


def _move_documentation_lifecycle(
    endpoint: _Endpoint, *, description: str | None = None
) -> None:
    """Move only the documentation lifecycle, as a release of unproduced attempts does."""
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            "MATCH (name:StandardName {id: $old}) "
            "SET name.docs_stage = 'pending', "
            "    name.docs_chain_length = 3, "
            "    name.docs_generated_at = null, "
            "    name.edit_status = null, "
            "    name.generate_docs_count = 4, "
            "    name.review_docs_count = 2, "
            "    name.refine_docs_count = 1",
            old=OLD,
        ).consume()
        session.run(
            "MATCH (name:StandardName {id: $into}) SET name.docs_stage = 'pending'",
            into=INTO,
        ).consume()
        if description is not None:
            session.run(
                "MATCH (name:StandardName {id: $old}) SET name.description = $description",
                old=OLD,
                description=description,
            ).consume()


def test_reversal_keeps_documentation_lifecycle_moved_after_the_fold(
    endpoint, seed_dd_resolutions
) -> None:
    """A release of unproduced attempts moves lifecycle fields, not recorded text.

    The reversal reads the fold's receipt for every byte of text and keeps the
    documentation stage and edit status the release left behind, rather than
    restoring the stage the fold saw and reopening work the release reopened.
    """
    _seed(endpoint, seed_dd_resolutions)
    before = _pair(endpoint)
    _fold(endpoint)
    _move_documentation_lifecycle(endpoint)
    moved = _pair(endpoint)
    assert moved["old"]["docs_stage"] == "pending"
    assert "edit_status" not in moved["old"]

    state_before_preview = _state(endpoint)
    preview = _reverse(endpoint, dry_run=True)
    assert preview["ok"] is True, preview
    assert _state(endpoint) == state_before_preview
    kept = {
        (item["name"], item["field"]): item
        for item in preview["documentation_lifecycle_kept"]
    }
    assert kept[("retired name", "docs_stage")]["kept"] == "pending"
    assert (
        kept[("retired name", "docs_stage")]["pre_fold"] == before["old"]["docs_stage"]
    )
    assert kept[("retired name", "edit_status")]["kept"] is None
    assert kept[("retired name", "docs_chain_length")]["kept"] == 3
    for field, value in (
        ("generate_docs_count", 4),
        ("review_docs_count", 2),
        ("refine_docs_count", 1),
    ):
        assert kept[("retired name", field)]["kept"] == value, field
    assert kept[("surviving name", "docs_stage")]["kept"] == "pending"
    assert "docs_stage" not in preview["mutation_plan"]["retired_name"]["set"]
    assert "edit_status" not in preview["mutation_plan"]["retired_name"]["set"]

    result = _reverse(endpoint, reason="the two loci are distinct")
    assert result["ok"] is True, result
    assert (
        result["documentation_lifecycle_kept"]
        == preview["documentation_lifecycle_kept"]
    )
    after = _pair(endpoint)
    assert after["old"]["docs_stage"] == "pending"
    assert "edit_status" not in after["old"]
    assert after["old"]["docs_chain_length"] == 3
    assert after["old"]["generate_docs_count"] == 4
    assert after["old"]["review_docs_count"] == 2
    assert after["old"]["refine_docs_count"] == 1
    assert after["target"]["docs_stage"] == "pending"
    assert _digest(after["old"]) == _digest(before["old"])
    assert _digest(after["target"]) == _digest(before["target"])
    for field in ("name_stage", "description", "documentation", "unit", "kind"):
        assert after["old"][field] == before["old"][field], field
    assert after["bindings"] == [{"source": "dd:" + DD_PATH, "bound": OLD}]
    assert after["lineage"] == []


def test_reversal_still_refuses_when_the_description_moved_too(
    endpoint, seed_dd_resolutions
) -> None:
    """A lifecycle move does not launder a moved description: the refusal stands."""
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    _move_documentation_lifecycle(
        endpoint, description="Rewritten after the fold by a docs attempt."
    )
    state_before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    assert _state(endpoint) == state_before
    assert "retired name 'description' changed since the fold" in result["reason"]
    assert "Rewritten after the fold by a docs attempt." in result["reason"]
    # The base revision also names the lifecycle fields it has not yet learned
    # to keep, so the guard is that the description itself is named, not that
    # the lifecycle is absent from the refusal.
    assert "description" in result["reason"]


OTHER = "density_at_the_wall_detector"


def _give_source_away(endpoint: _Endpoint, *, to: str) -> str:
    """Move the folded source and its path to another live name, as a split does."""
    source = "dd:" + DD_PATH
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            "CREATE (other:StandardName {id: $other, name_stage: 'accepted', "
            "status: 'active', validation_status: 'valid', unit: 'm^-3', "
            "source_paths: [$source], claim_token: null, claimed_at: null})",
            other=to,
            source=source,
        ).consume()
        session.run(
            """
            MATCH (source:StandardNameSource {id: $source})
                  -[binding:PRODUCED_NAME]->(:StandardName {id: $into}),
                  (node:IMASNode {id: $path})-[projection:HAS_STANDARD_NAME]
                  ->(:StandardName {id: $into}),
                  (other:StandardName {id: $other})
            DELETE binding, projection
            CREATE (source)-[:PRODUCED_NAME]->(other)
            CREATE (node)-[:HAS_STANDARD_NAME]->(other)
            SET source.produced_sn_id = $other,
                node.standard_name_id = $other,
                other.source_paths = [$source]
            """,
            source=source,
            path=DD_PATH,
            into=INTO,
            other=to,
        ).consume()
        session.run(
            "MATCH (name:StandardName {id: $into}) SET name.source_paths = []",
            into=INTO,
        ).consume()
    return source


def _holders(endpoint: _Endpoint) -> set[str | None]:
    """Every name the folded source and its path point at, by either link."""
    with endpoint.driver() as driver, driver.session() as session:
        row = session.run(
            """
            MATCH (source:StandardNameSource {id: $source})
            OPTIONAL MATCH (source)-[:PRODUCED_NAME]->(bound)
            RETURN [name IN collect(DISTINCT bound.id) | name] AS holders,
                   source.produced_sn_id AS scalar
            """,
            source="dd:" + DD_PATH,
        ).single(strict=True)
        node_row = session.run(
            "MATCH (node:IMASNode {id: $path}) RETURN node.standard_name_id AS scalar",
            path=DD_PATH,
        ).single(strict=True)
    return set(row["holders"]) | {row["scalar"], node_row["scalar"]}


def test_reversal_keeps_a_source_the_survivor_gave_to_another_live_name(
    endpoint, seed_dd_resolutions
) -> None:
    """A source split off after the fold keeps the binding the split gave it.

    The reversal restores what the fold moved and leaves the split's own work
    alone: the source stays on the name that holds it, on neither name of the
    pair, and the reversal prints it as kept with the name holding it.
    """
    _seed(endpoint, seed_dd_resolutions)
    before = _pair(endpoint)
    _fold(endpoint)
    source = _give_source_away(endpoint, to=OTHER)
    assert _holders(endpoint) == {OTHER}

    state_before_preview = _state(endpoint)
    preview = _reverse(endpoint, dry_run=True)
    assert preview["ok"] is True, preview
    assert _state(endpoint) == state_before_preview
    assert preview["sources_kept"] == [
        {"source": source, "held_by": OTHER, "fold_left": INTO}
    ]
    assert preview["backings_kept"] == [
        {"backing": DD_PATH, "held_by": OTHER, "fold_left": INTO}
    ]
    assert source not in [
        item["source"] for item in preview["mutation_plan"]["sources_to_retired"]
    ]
    assert DD_PATH not in [
        item["backing"] for item in preview["mutation_plan"]["backings_to_retired"]
    ]

    result = _reverse(endpoint, reason="the split moved the detector path")
    assert result["ok"] is True, result
    assert result["sources_kept"] == preview["sources_kept"]
    assert result["backings_kept"] == preview["backings_kept"]
    after = _pair(endpoint)
    assert _holders(endpoint) == {OTHER}
    assert list(after["bindings"]) == []
    assert list(after["projections"]) == []
    assert after["old"]["name_stage"] == before["old"]["name_stage"]
    assert after["old"]["description"] == before["old"]["description"]
    assert after["old"]["source_paths"] == []
    assert after["target"]["source_paths"] == []


def test_reversal_refuses_a_source_the_survivor_gained_after_the_fold(
    endpoint, seed_dd_resolutions
) -> None:
    """A source the survivor did not hold at the fold is not the fold's to move."""
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            """
            MATCH (target:StandardName {id: $into})
            CREATE (source:StandardNameSource {
              id: 'dd:wall/ggd/temperature', source_type: 'dd',
              source_id: 'wall/ggd/temperature', status: 'composed',
              produced_sn_id: $into, claim_token: null, claimed_at: null
            })
            CREATE (source)-[:PRODUCED_NAME]->(target)
            SET target.source_paths = target.source_paths + ['dd:wall/ggd/temperature']
            """,
            into=INTO,
        ).consume()
    state_before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    # Both revisions refuse; the wording differs, so assert only that the
    # added source is named.
    assert "dd:wall/ggd/temperature" in result["reason"]
    assert _state(endpoint) == state_before


def test_reversal_refuses_a_source_no_live_name_holds(
    endpoint, seed_dd_resolutions
) -> None:
    """A source released from the survivor and bound to nothing refuses by name."""
    _seed(endpoint, seed_dd_resolutions)
    _fold(endpoint)
    with endpoint.driver() as driver, driver.session() as session:
        session.run(
            """
            MATCH (source:StandardNameSource {id: $source})
                  -[binding:PRODUCED_NAME]->(:StandardName {id: $into}),
                  (node:IMASNode {id: $path})-[projection:HAS_STANDARD_NAME]
                  ->(:StandardName {id: $into}),
                  (target:StandardName {id: $into})
            DELETE binding, projection
            SET source.produced_sn_id = null,
                node.standard_name_id = null,
                target.source_paths = []
            """,
            source="dd:" + DD_PATH,
            path=DD_PATH,
            into=INTO,
        ).consume()
    state_before = _state(endpoint)
    result = _reverse(endpoint)
    assert result["ok"] is False
    # Both revisions refuse a source no live name holds; the wording differs,
    # so assert only that the source is named.
    assert "dd:wall/ggd/density" in result["reason"]
    assert _state(endpoint) == state_before
    assert _holders(endpoint) == {None}
