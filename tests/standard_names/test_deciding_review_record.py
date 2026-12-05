"""A deciding cascade writes the authority that downstream pools consume."""

import json

import pytest

from iter_codex.standard_names.graph_store import graph_catalog
from iter_codex.standard_names.review import cascade


@pytest.mark.asyncio
async def test_deciding_route_has_one_scored_winning_record(monkeypatch):
    stored = []
    monkeypatch.setattr(
        graph_catalog, "write_reviews", lambda rows: stored.extend(rows)
    )
    route = cascade.CascadeRoute(
        "refine",
        0.9,
        (),
        {"physics_accuracy": 12, "description_quality": 12},
        selected_score=0.9,
        decision_score=0.6,
    )
    await cascade._store_route(
        {"id": "ion_temperature"},
        "docs",
        "decision-reader",
        route,
        {"defect": {"noul": 0.9}},
        0.001,
        deciding=True,
    )
    assert len(stored) == 1
    assert stored[0]["is_canonical"] is True
    assert stored[0]["resolution_method"] == "jev_cascade_refine"
    assert stored[0]["score"] == 0.6
    assert json.loads(stored[0]["scores_json"])["physics_accuracy"] == 12
    assert stored[0]["review_axis"] == "docs"
    assert stored[0]["review_group_id"]
