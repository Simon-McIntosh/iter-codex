"""Provider reservations survive pool changes and do not steal claims."""

import pytest

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names import provider_limits as limits

pytestmark = [pytest.mark.graph, pytest.mark.timeout(180)]


def _account(graph, name="ion_temperature", run="run", pool="review_docs"):
    graph.query(
        "MERGE (:SNRun {id:$run}) MERGE (sn:StandardName {id:$id}) SET sn.run_id='edit', sn.claim_token='owned', sn.claim_seq=1, sn.name_stage='accepted', sn.docs_stage='drafted', sn.edit_status='open' RETURN sn.id AS id",
        run=run,
        id=name,
    )
    return limits.ProviderLimits(run, 1).account(
        {"id": name, "claim_token": "owned", "claim_seq": 1}, pool
    )


def test_call_limit_survives_restart_text_and_pool_changes(
    disposable_neo4j_empty, monkeypatch
):
    monkeypatch.setattr(limits, "NAME_CALL_LIMIT", 2)
    monkeypatch.setattr(
        limits.ProviderLimits, "exposure", lambda *args: (0.1, "test ceiling")
    )
    with GraphClient() as graph:
        account = _account(graph)
        ticket = account.reserve({"model": "test"}, False)
        account.receipt(ticket, 0.0)
        graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.documentation='changed text'"
        )
        restarted = limits.ProviderLimits("run", 1).account(account.item, "refine_docs")
        restarted.reserve({"model": "test"}, False)
        with pytest.raises(limits.NameProviderLimit, match="calls 2/2"):
            restarted.reserve({"model": "test"}, False)
        row = graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) RETURN sn.docs_stage AS stage,sn.reviewer_comments_docs AS reason,sn.claim_token AS token"
        )[0]
        assert row["stage"] == "exhausted" and row["token"] is None
        assert "calls 2/2" in row["reason"]


def test_spend_refuses_before_second_request_after_settlement(
    disposable_neo4j_empty, monkeypatch
):
    monkeypatch.setattr(
        limits.ProviderLimits, "exposure", lambda *args: (0.6, "test ceiling")
    )
    with GraphClient() as graph:
        account = _account(graph)
        ticket = account.reserve({"model": "test"}, False)
        account.receipt(ticket, 0.6)
        with pytest.raises(
            limits.NameProviderLimit,
            match=r"settled\+in-flight USD 0.60000000/1.00000000",
        ):
            account.reserve({"model": "test"}, False)
        assert (
            graph.query(
                "MATCH (rr:SNRun {id:'run'}) RETURN rr.provider_reserved_cost AS cost"
            )[0]["cost"]
            == 0.6
        )


def test_run_ceiling_is_shared_by_names(disposable_neo4j_empty, monkeypatch):
    monkeypatch.setattr(
        limits.ProviderLimits, "exposure", lambda *args: (0.6, "test ceiling")
    )
    with GraphClient() as graph:
        first = _account(graph)
        second = _account(graph, name="electron_temperature")
        first.reserve({"model": "test"}, False)
        with pytest.raises(
            limits.NameProviderLimit,
            match=r"run settled\+in-flight USD 0.60000000/1.00000000",
        ):
            second.reserve({"model": "test"}, False)


@pytest.mark.parametrize("cost", [None, 0.7])
def test_unreadable_or_excess_bill_is_recorded_and_stops_name(
    disposable_neo4j_empty, monkeypatch, cost
):
    monkeypatch.setattr(
        limits.ProviderLimits, "exposure", lambda *args: (0.6, "test ceiling")
    )
    with GraphClient() as graph:
        account = _account(graph)
        ticket = account.reserve({"model": "test"}, False)
        with pytest.raises(limits.NameProviderLimit, match="bill missing or above"):
            account.receipt(ticket, cost)
        rows = graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'})-[:HAS_INTERNAL_CHANGE]->(receipt:StandardNameChange {operation:'provider_receipt'}) RETURN receipt.from_name AS bill,sn.docs_stage AS stage"
        )
        assert rows == [
            {"bill": "unknown" if cost is None else repr(cost), "stage": "exhausted"}
        ]


def test_foreign_claim_cannot_be_charged_or_cleared(
    disposable_neo4j_empty, monkeypatch
):
    monkeypatch.setattr(
        limits.ProviderLimits, "exposure", lambda *args: (0.1, "test ceiling")
    )
    with GraphClient() as graph:
        account = _account(graph)
        graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) SET sn.claim_token='foreign'"
        )
        with pytest.raises(limits.NameProviderLimit):
            account.reserve({"model": "test"}, False)
        row = graph.query(
            "MATCH (sn:StandardName {id:'ion_temperature'}) RETURN sn.claim_token AS token,sn.docs_stage AS stage"
        )[0]
        assert row == {"token": "foreign", "stage": "drafted"}
