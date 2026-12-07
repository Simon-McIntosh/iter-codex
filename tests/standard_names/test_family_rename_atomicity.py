"""A family rename moves its whole membership, or refuses and names the block.

A family is a ``HAS_PARENT`` subtree: the parent plus every operator-derived
child.  Renaming it must move the parent and each child together.  When any
member cannot take its new spelling the whole rename is refused and the
refusal names that member — no member moves on its own.

Two things the earlier cascade got wrong and these tests pin:

* A prefix operator has two registered spellings.  ``flux_surface_averaged``
  is written bare (``flux_surface_averaged_density``) while ``gradient`` is
  written ``gradient_of_density``.  The cascade used the ``of`` form for every
  prefix operator, so a family with a bare-prefix child never derived a valid
  new child name and refused outright.
* An operator child records its lineage against the family root when it is
  composed, so the root has a live ``REFINED_FROM`` descendant.  The
  single-name guard rightly refuses to orphan that descendant; a family rename
  must instead carry it, because the child moves with the parent.

Runs against the in-memory ``FakeGraph`` from ``test_edit_engine`` — no live
Neo4j.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from iter_codex.standard_names.edit import apply_edit
from iter_codex.standard_names.graph_store.graph_refinement import (
    RefinedNamePersistenceRefusal,
    persist_refined_name,
)
from iter_codex.standard_names.graph_store.graph_review_persistence import (
    persist_reviewed_name,
)
from tests.standard_names.test_edit_engine import FakeGraph, _patched_graph

ROOT = "oxygen_density_at_plasma_boundary"
ROOT_NEW = "oxygen_ion_density_at_plasma_boundary"
PREFIX_CHILD = "flux_surface_averaged_oxygen_density_at_plasma_boundary"
PREFIX_CHILD_NEW = "flux_surface_averaged_oxygen_ion_density_at_plasma_boundary"

BLOCKED_ROOT = "nitrogen_density_at_plasma_boundary"
BLOCKED_ROOT_NEW = "nitrogen_ion_density_at_plasma_boundary"
BLOCKED_CHILD = "flux_surface_averaged_nitrogen_density_at_plasma_boundary"
OCCUPIED = "flux_surface_averaged_nitrogen_ion_density_at_plasma_boundary"


def _node(fake: FakeGraph, name: str, description: str) -> None:
    fake.add_node(
        name,
        name_stage="accepted",
        description=description,
        unit="m^-3",
        kind="scalar",
    )


def _plant_movable_family(fake: FakeGraph) -> None:
    """A parent and its bare-prefix operator child, both live."""
    _node(fake, ROOT, "Oxygen density at the plasma boundary")
    _node(fake, PREFIX_CHILD, "Flux-surface-averaged oxygen density")
    fake.add_edge(PREFIX_CHILD, ROOT, "flux_surface_averaged", "unary_prefix")
    # The operator child records its lineage against the root it was composed
    # from.  This is the edge the single-name live-descendant guard reads.
    fake.refined_from[PREFIX_CHILD] = ROOT


def _accept(fake: FakeGraph, sn_id: str) -> str:
    with _patched_graph(fake):
        return persist_reviewed_name(
            sn_id=sn_id,
            claim_token="tok",
            score=0.95,
            model="reviewer/x",
            min_score=0.75,
            rotation_cap=3,
            resolution_method="quorum_consensus",
            reviewer_chain_size=3,
        )


def test_family_rename_moves_the_parent_and_every_operator_child() -> None:
    fake = FakeGraph()
    _plant_movable_family(fake)

    with _patched_graph(fake):
        plan = apply_edit(
            target=ROOT,
            rename=ROOT_NEW,
            reason="name the ion population the family describes",
            include_accepted=True,
            gc=fake,
        )

    assert plan.blocked is None, plan.blocked
    assert plan.applied is True
    assert plan.successor == ROOT_NEW
    # The root moves now; the operator child is carried by the same operation
    # and moves when the root's review accepts it.
    assert fake.nodes[ROOT]["name_stage"] == "superseded"
    assert fake.nodes[ROOT_NEW]["name_stage"] == "drafted"
    assert {r["from"]: r["to"] for r in plan.cascade_deferred} == {
        PREFIX_CHILD: PREFIX_CHILD_NEW
    }

    assert _accept(fake, ROOT_NEW) == "accepted"

    assert fake.nodes[ROOT_NEW]["name_stage"] == "accepted"
    assert PREFIX_CHILD_NEW in fake.nodes
    assert PREFIX_CHILD not in fake.nodes
    assert fake.nodes[PREFIX_CHILD_NEW]["name_stage"] == "accepted"


def test_family_rename_refuses_and_names_the_blocking_member() -> None:
    fake = FakeGraph()
    _node(fake, BLOCKED_ROOT, "Nitrogen density at the plasma boundary")
    _node(fake, BLOCKED_CHILD, "Flux-surface-averaged nitrogen density")
    fake.add_edge(BLOCKED_CHILD, BLOCKED_ROOT, "flux_surface_averaged", "unary_prefix")
    # A different name already holds the spelling the child would take, so the
    # child cannot move with its parent.
    _node(fake, OCCUPIED, "Flux-surface-averaged nitrogen ion density")

    with _patched_graph(fake):
        plan = apply_edit(
            target=BLOCKED_ROOT,
            rename=BLOCKED_ROOT_NEW,
            reason="name the ion population the family describes",
            include_accepted=True,
            gc=fake,
        )

    assert plan.blocked is not None
    assert BLOCKED_CHILD in plan.blocked
    assert "cannot take its new spelling" in plan.blocked
    assert plan.successor is None
    assert plan.applied is False
    # Nothing moved: no member was renamed and the root gained no successor.
    assert fake.nodes[BLOCKED_ROOT]["name_stage"] == "accepted"
    assert fake.nodes[BLOCKED_CHILD]["name_stage"] == "accepted"
    assert fake.nodes[OCCUPIED]["name_stage"] == "accepted"
    assert BLOCKED_ROOT_NEW not in fake.nodes
    assert OCCUPIED in fake.nodes


def test_single_name_rename_still_refuses_to_orphan_a_live_descendant() -> None:
    fake = FakeGraph()
    _node(fake, ROOT, "Oxygen density at the plasma boundary")
    _node(fake, PREFIX_CHILD, "Flux-surface-averaged oxygen density")
    fake.refined_from[PREFIX_CHILD] = ROOT

    with pytest.raises(RefinedNamePersistenceRefusal) as refusal:
        persist_refined_name(
            old_name=ROOT,
            new_name=ROOT_NEW,
            description="Oxygen density at the plasma boundary",
            unit="m^-3",
            expected_old_stage="accepted",
            services=SimpleNamespace(GraphClient=lambda: fake),
        )

    assert "live descendant" in str(refusal.value)
    assert PREFIX_CHILD in str(refusal.value)
    assert fake.nodes[ROOT]["name_stage"] == "accepted"
    assert fake.nodes[PREFIX_CHILD]["name_stage"] == "accepted"


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
