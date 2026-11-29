"""Every name and review the pipeline writes records the naming-rules version.

A stored name must say which version of the naming rules produced it, so a
later reader can tell a name composed under older rules from one composed
under the current file. The stamp is injected by the writers themselves rather
than by each caller, so these tests drive the real writer paths and read what
they hand the graph: a composed winner through the winner writer, and one
review through ``write_reviews``. Deleting either injection makes the
corresponding test fail.
"""

from __future__ import annotations

from unittest.mock import patch

from tests.standard_names.test_persist_refusal_per_source import (
    ACCEPTED,
    RefusalGraph,
    _persist,
)


def test_composed_name_carries_the_rules_version() -> None:
    """The winner writer stamps the rules version on the StandardName batch, not
    on each caller's record."""
    from iter_codex.llm.prompt_loader import composition_rules_version

    graph = RefusalGraph()
    _result, services = _persist(graph, [name for name, _path in ACCEPTED])

    written = services.write_standard_names.call_args.args[0]
    assert written, "the winner writer handed no candidate to write_standard_names"
    expected = composition_rules_version()
    assert expected, "sn_composition_rules.yaml declares no version to stamp"
    for entry in written:
        assert entry.get("rules_version") == expected, (
            f"{entry.get('id')!r} was written without the naming-rules version "
            f"{expected!r}"
        )


def test_review_carries_the_rules_version() -> None:
    """``write_reviews`` stamps the rules version into the Cypher batch."""
    from iter_codex.llm.prompt_loader import composition_rules_version
    from iter_codex.standard_names.graph_store.graph_catalog import write_reviews

    records = [
        {
            "id": "plasma_energy:name:abc:0",
            "standard_name_id": "plasma_energy",
            "model": "test-model",
            "reviewer_model": "test-model",
            "model_family": "other",
            "is_canonical": True,
            "score": 0.9,
            "scores_json": "{}",
            "tier": "outstanding",
            "comments": "",
            "reviewed_at": "2026-01-01T00:00:00+00:00",
        }
    ]

    with patch(
        "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
    ) as MockGC:  # noqa: N806
        MockGC.return_value.__enter__.return_value.query.return_value = []
        write_reviews(records)

    call = MockGC.return_value.__enter__.return_value.query.call_args
    batch = call.kwargs.get("batch") or call.args[1]
    assert batch, "write_reviews wrote an empty batch"
    expected = composition_rules_version()
    assert expected, "sn_composition_rules.yaml declares no version to stamp"
    assert batch[0]["rules_version"] == expected, (
        "the StandardNameReview record was written without the naming-rules "
        f"version {expected!r}"
    )
