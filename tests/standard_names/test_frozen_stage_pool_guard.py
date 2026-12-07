"""Ordinary pipeline work cannot mutate catalog-dispositioned names."""

from __future__ import annotations

import inspect
import re
from typing import Any
from unittest.mock import patch

import pytest

from iter_codex.standard_names import graph_ops
from iter_codex.standard_names.graph_store import (
    graph_catalog as _owning_graph_catalog,
    graph_cost_and_claims as _owning_graph_cost_and_claims,
    graph_docs_persistence as _owning_graph_docs_persistence,
    graph_parent_lifecycle as _owning_graph_parent_lifecycle,
    graph_refinement as _owning_graph_refinement,
    graph_review_persistence as _owning_graph_review_persistence,
)
from iter_codex.standard_names.promote import (
    mark_catalog_name_approved,
    resolve_contested_override,
)

from .graph_transaction_doubles import transaction_double


class _ClaimTransaction:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def run(self, statement: str, **parameters: Any) -> list[dict[str, Any]]:
        self.calls.append((statement, parameters))
        referenced = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", statement))
        missing = referenced - parameters.keys()
        if missing:
            raise RuntimeError(f"missing Cypher parameters: {sorted(missing)}")
        if "RETURN c.id AS _cluster_id" in statement:
            return [{"_cluster_id": None, "_unit": None, "_physics_domain": None}]
        return [{"id": "accepted_name", "claim_token": parameters["token"]}]

    def commit(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


class _ClaimSession:
    def __init__(self, transaction: _ClaimTransaction) -> None:
        self.transaction = transaction

    def __enter__(self) -> _ClaimSession:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def begin_transaction(self) -> _ClaimTransaction:
        return self.transaction


class _ClaimGraph:
    def __init__(self, transaction: _ClaimTransaction) -> None:
        self.transaction = transaction

    def __enter__(self) -> _ClaimGraph:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def session(self) -> _ClaimSession:
        return _ClaimSession(self.transaction)


def test_atomic_claim_binds_every_referenced_parameter() -> None:
    transaction = _ClaimTransaction()
    graph = _ClaimGraph(transaction)
    with patch(
        "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
        return_value=graph,
    ):
        claimed = _owning_graph_cost_and_claims._claim_sn_atomic(
            eligibility_where="sn.name_stage = 'accepted'",
            query_params={},
            batch_size=1,
        )

    assert [item["id"] for item in claimed] == ["accepted_name"]
    assert len(transaction.calls) == 2
    assert all(
        "frozen_name_stages" in parameters for _, parameters in transaction.calls
    )


@pytest.mark.parametrize(
    "claim",
    [
        _owning_graph_docs_persistence.claim_generate_docs_batch,
        _owning_graph_review_persistence.claim_review_docs_batch,
        _owning_graph_docs_persistence.claim_refine_docs_batch,
        _owning_graph_cost_and_claims.claim_review_name_batch,
        _owning_graph_refinement.claim_refine_name_batch,
        _owning_graph_parent_lifecycle.claim_enrich_parents_batch,
    ],
)
def test_standard_name_pool_claims_share_the_frozen_stage_guard(claim: Any) -> None:
    """Every StandardName pool reaches the one guarded atomic claim primitive."""
    seeded = {
        "approved_name": "approved",
        "contested_name": "contested",
        "accepted_name": "accepted",
    }
    assert [
        name for name, stage in seeded.items() if stage not in {"approved", "contested"}
    ] == ["accepted_name"]
    assert "_claim_sn_atomic" in inspect.getsource(claim)
    source = inspect.getsource(_owning_graph_cost_and_claims._claim_sn_atomic)
    assert source.count("IN $frozen_name_stages") >= 6
    assert "_PIPELINE_FROZEN_NAME_STAGES" in source


def test_generate_name_excludes_sources_bound_to_frozen_names() -> None:
    """The source pool applies the same guard before and after its write lock."""
    from iter_codex.standard_names.graph_store.graph_foundation import (
        source_claim_predicate,
    )

    source = inspect.getsource(_owning_graph_cost_and_claims.claim_generate_name_batch)
    guard_sites = source.count("source_claim_predicate(alias=")
    assert guard_sites >= 6
    # every guard site names one of the two source variables, so each of the
    # seed, the three expansions and the post-lock re-check carries the guard
    assert source.count("alias='sns'") + source.count("alias='sns2'") == guard_sites
    guard = inspect.getsource(source_claim_predicate)
    assert "MATCH ({alias})-[:PRODUCED_NAME]->(frozen:StandardName)" in guard
    assert "frozen.name_stage IN $frozen_name_stages" in guard


class _ReviewGraph:
    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.double = transaction_double(
            by_statement={
                "$frozen_name_stages": (
                    []
                    if stage in {"approved", "contested"}
                    else [{"id": "accepted_name"}]
                )
            }
        )

    @property
    def statements(self) -> list[str]:
        return [call[0][0] for call in self.double.query.call_args_list]

    def __enter__(self) -> _ReviewGraph:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def query(self, statement: str, **parameters: Any) -> list[dict[str, Any]]:
        return self.double.query(statement, **parameters)

    def session(self):
        return self.double.session()


@pytest.mark.parametrize("stage", ["approved", "contested"])
def test_review_persistence_and_aggregates_skip_frozen_names(stage: str) -> None:
    graph = _ReviewGraph(stage)
    with patch(
        "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
        return_value=graph,
    ):
        assert (
            _owning_graph_review_persistence.persist_reviewed_docs(
                sn_id=f"{stage}_name",
                claim_token="claim",
                score=0.9,
                model="reviewer",
            )
            == ""
        )
        assert _owning_graph_catalog.update_review_aggregates([f"{stage}_name"]) == 0
    aggregate = graph.statements[-1]
    assert "NOT (coalesce(sn.name_stage, '') IN $frozen_name_stages)" in aggregate


class _PromotionGraph:
    def __init__(self, *, name_stage: str, docs_stage: str) -> None:
        self.name_stage = name_stage
        self.docs_stage = docs_stage

    def query(self, statement: str, **parameters: Any) -> list[dict[str, str]]:
        if "name_stage: 'contested'" in statement:
            if self.name_stage != "contested":
                return []
            self.name_stage = "approved"
            self.docs_stage = "accepted"
            return [{"id": parameters["name"]}]
        if (
            self.name_stage not in {"accepted", "approved"}
            or self.docs_stage != "accepted"
        ):
            return []
        self.name_stage = "approved"
        self.docs_stage = "accepted"
        return [{"id": parameters["name"]}]

    def close(self) -> None:
        return None


def test_approval_and_contested_override_settle_documentation() -> None:
    auto = _PromotionGraph(name_stage="accepted", docs_stage="accepted")
    assert mark_catalog_name_approved(
        "auto_name",
        catalog_pr_number=3,
        catalog_pr_url="https://example.invalid/pull/3",
        catalog_merge_commit_sha="abc123",
        gc=auto,
    )
    assert (auto.name_stage, auto.docs_stage) == ("approved", "accepted")

    resolved = _PromotionGraph(name_stage="contested", docs_stage="drafted")
    assert resolve_contested_override(
        "resolved_name", reason="Human disposition.", gc=resolved
    )
    assert (resolved.name_stage, resolved.docs_stage) == ("approved", "accepted")
