"""Tests for the read-only dangling ``name:`` link resolver."""

from __future__ import annotations

from typing import Any

import pytest

from iter_codex.standard_names.graph_store.graph_doc_links import (
    _DOC_LINK_ROWS_QUERY,
    _LIVE_TARGETS_QUERY,
    _SUCCESSOR_QUERY,
    find_dangling_doc_links,
)


class _FakeGraph:
    """Answers the three queries the dangling reader issues."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        live: set[str],
        successors: dict[str, str] | None = None,
    ) -> None:
        self.rows = rows
        self.live = live
        self.successors = successors or {}

    def query(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        if cypher == _DOC_LINK_ROWS_QUERY:
            return self.rows
        if cypher == _LIVE_TARGETS_QUERY:
            return [{"id": identity} for identity in self.live]
        if cypher == _SUCCESSOR_QUERY:
            successor = self.successors.get(params["target"])
            return [{"successor": successor}] if successor else []
        raise AssertionError(f"unexpected query: {cypher}")


def _row(documenting_id: str, docs: str) -> dict[str, Any]:
    return {"id": documenting_id, "docs": docs, "links": []}


def test_a_link_to_a_live_name_is_not_dangling() -> None:
    graph = _FakeGraph(
        [_row("documentation_owner", "See [flux](name:poloidal_magnetic_flux).")],
        live={"documentation_owner", "poloidal_magnetic_flux"},
    )

    assert find_dangling_doc_links(graph) == ()


def test_a_link_to_a_retired_name_with_a_successor_is_dangling() -> None:
    graph = _FakeGraph(
        [_row("documentation_owner", "See [flux](name:old_flux).")],
        live={"documentation_owner", "new_flux"},
        successors={"old_flux": "new_flux"},
    )

    links = find_dangling_doc_links(graph)

    assert [(link.documenting_id, link.target, link.successor) for link in links] == [
        ("documentation_owner", "old_flux", "new_flux")
    ]


def test_a_link_to_a_retired_name_without_a_successor_is_dangling() -> None:
    graph = _FakeGraph(
        [_row("documentation_owner", "See [flux](name:retired_flux).")],
        live={"documentation_owner"},
    )

    links = find_dangling_doc_links(graph)

    assert [(link.target, link.successor) for link in links] == [("retired_flux", None)]


def test_each_occurrence_is_reported() -> None:
    graph = _FakeGraph(
        [
            _row("one", "[a](name:retired_flux)"),
            _row("two", "[b](name:retired_flux) and [c](name:retired_flux)"),
        ],
        live={"one", "two"},
    )

    assert len(find_dangling_doc_links(graph)) == 3


def test_pre_read_rows_are_reused() -> None:
    rows = [_row("documentation_owner", "[flux](name:retired_flux)")]
    graph = _FakeGraph(rows, live={"one", "two"})
    graph.rows = []

    assert len(find_dangling_doc_links(graph, rows)) == 1


def test_no_documentation_rows_means_no_links() -> None:
    assert find_dangling_doc_links(_FakeGraph([], live=set())) == ()
