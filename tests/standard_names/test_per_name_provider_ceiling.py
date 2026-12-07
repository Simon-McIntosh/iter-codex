"""Per-name provider ceilings replace reservations with settled spend."""

from __future__ import annotations

import threading
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from iter_codex.core.provider_attempts import provider_account, provider_call
from iter_codex.standard_names import provider_limits as provider_limit_module
from iter_codex.standard_names.provider_limits import (
    NameAccount,
    NameProviderLimit,
    ProviderLimits,
)


class _MemoryStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.run_reserved = 0.0
        self.attempts = {}
        self.terminal_reason = None


class _MemoryTransaction:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        self.store.lock.acquire()
        return self

    def __exit__(self, *_args):
        self.store.lock.release()

    def commit(self):
        pass

    def run(self, query, **params):
        query = " ".join(query.split())
        if "RETURN rr.provider_reserved_cost AS spent" in query:
            if "OPTIONAL MATCH (sn:StandardName)" in query:
                self.store.run_reserved = sum(
                    attempt["reservation"]
                    if attempt.get("settled") is None
                    or attempt["settled"] > attempt["reservation"]
                    else attempt["settled"]
                    for attempt in self.store.attempts.values()
                )
            return [{"spent": self.store.run_reserved}]
        if "RETURN count(event) AS calls" in query:
            return [
                {
                    "calls": len(self.store.attempts),
                    "spent": sum(
                        attempt["reservation"]
                        for attempt in self.store.attempts.values()
                    ),
                }
            ]
        if "RETURN count(attempt) AS calls" in query:
            assert "provider_receipt" in query
            exposure = sum(
                attempt["reservation"]
                if attempt.get("settled") is None
                else attempt["settled"]
                for attempt in self.store.attempts.values()
            )
            return [{"calls": len(self.store.attempts), "spent": exposure}]
        if "SET rr.provider_reserved_cost=rr.provider_reserved_cost+$amount" in query:
            self.store.attempts[params["ticket"]] = {
                "reservation": params["amount"],
            }
            self.store.run_reserved += params["amount"]
            return [{"id": params["id"]}]
        if "MERGE (sn)-[:HAS_INTERNAL_CHANGE]->(receipt:StandardNameChange" in query:
            attempt = self.store.attempts[params["ticket"]]
            if not attempt.get("receipt_created"):
                settled = None if params["cost"] == "unknown" else float(params["cost"])
                attempt["settled"] = settled
                attempt["receipt_created"] = True
            return [{"reserved": attempt["reservation"], "cost": params["cost"]}]
        if (
            "SET sn.docs_stage='exhausted'" in query
            or "SET sn.name_stage='exhausted'" in query
        ):
            self.store.terminal_reason = params["reason"]
            return [{"id": params["id"]}]
        if "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange" in query:
            self.store.attempts[params["ticket"]] = {
                "reservation": params["amount"],
            }
            self.store.run_reserved += params["amount"]
            return [{"id": params["id"]}]
        raise AssertionError(f"Unexpected provider-account query: {query}")


class _MemorySession:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def begin_transaction(self):
        return _MemoryTransaction(self.store)


class _MemoryGraph:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def session(self):
        return _MemorySession(self.store)


def _account(monkeypatch, amounts, *, cost_limit=10.0, name="example_name"):
    store = _MemoryStore()
    monkeypatch.setattr(
        provider_limit_module, "GraphClient", lambda: _MemoryGraph(store)
    )
    limits = ProviderLimits("run", cost_limit=cost_limit)
    reservations = Queue()
    for amount in amounts:
        reservations.put(amount)
    monkeypatch.setattr(
        limits,
        "exposure",
        lambda _request, _decisions: (reservations.get_nowait(), "test price"),
    )
    item = {"id": name, "claim_token": "claim", "claim_seq": 1}
    return store, limits.account(item, "generate_docs")


def _request():
    return {"model": "openrouter/example/text"}


def _response(cost):
    return SimpleNamespace(_hidden_params={"response_cost": cost})


def test_settled_spend_replaces_sequential_reservations(monkeypatch):
    store, account = _account(monkeypatch, [0.6823, 0.3922], cost_limit=1.0)
    send = Mock(side_effect=[_response(0.05), _response(0.03)])

    with provider_account(account):
        provider_call(_request(), send)
        provider_call(_request(), send)

    assert send.call_count == 2
    assert len(store.attempts) == 2
    reservations = sum(attempt["reservation"] for attempt in store.attempts.values())
    settled = sum(attempt["settled"] for attempt in store.attempts.values())
    assert reservations > account.limits.cost_limit
    assert settled == pytest.approx(0.08)
    assert settled < account.limits.cost_limit
    assert store.run_reserved == pytest.approx(settled)


def test_run_ceiling_refuses_when_settled_spend_is_near_limit(monkeypatch):
    store, first = _account(
        monkeypatch, [0.99, 0.10], cost_limit=1.0, name="first_name"
    )
    second = first.limits.account(
        {"id": "second_name", "claim_token": "claim", "claim_seq": 1},
        "generate_docs",
    )
    ticket = first.reserve(_request(), False)
    first.receipt(ticket, 0.95)

    with pytest.raises(
        NameProviderLimit,
        match=r"run settled\+in-flight USD 0.95000000/1.00000000",
    ):
        second.reserve(_request(), False)

    assert store.run_reserved == pytest.approx(0.95)
    assert len(store.attempts) == 1


def test_receipt_retry_does_not_replace_settled_spend_twice(monkeypatch):
    store, account = _account(monkeypatch, [0.6], cost_limit=1.0)
    ticket = account.reserve(_request(), False)

    account.receipt(ticket, 0.25)
    account.receipt(ticket, 0.25)

    assert store.run_reserved == pytest.approx(0.25)
    assert store.attempts[ticket]["settled"] == pytest.approx(0.25)


def test_settled_spend_plus_next_reservation_refuses_at_ceiling(monkeypatch):
    store, account = _account(monkeypatch, [0.95, 0.10])
    send = Mock(side_effect=[_response(0.95), _response(0.01)])

    with provider_account(account):
        provider_call(_request(), send)
        with pytest.raises(ValueError, match="Provider ceiling"):
            provider_call(_request(), send)

    assert send.call_count == 1
    assert store.terminal_reason is not None
    assert "settled+in-flight USD 0.95000000/1.00000000" in store.terminal_reason


def test_call_limit_still_counts_every_provider_attempt(monkeypatch):
    store, account = _account(monkeypatch, [0.001] * 65)

    for _ in range(64):
        ticket = account.reserve(_request(), False)
        account.receipt(ticket, 0.001)

    with pytest.raises(NameProviderLimit, match="calls 64/64"):
        account.reserve(_request(), False)

    assert len(store.attempts) == 64
    assert store.terminal_reason is not None


def test_concurrent_reservations_all_count_toward_name_ceiling(monkeypatch):
    store, account = _account(monkeypatch, [0.6823, 0.3922])
    start = threading.Barrier(3)
    outcomes = []

    def reserve():
        start.wait()
        try:
            outcomes.append(("reserved", account.reserve(_request(), False)))
        except NameProviderLimit as exc:
            outcomes.append(("refused", str(exc)))

    workers = [threading.Thread(target=reserve) for _ in range(2)]
    for worker in workers:
        worker.start()
    start.wait()
    for worker in workers:
        worker.join(timeout=5)

    assert all(not worker.is_alive() for worker in workers)
    assert sorted(result[0] for result in outcomes) == ["refused", "reserved"]
    assert len(store.attempts) == 1
    assert store.terminal_reason is not None
    assert "settled+in-flight USD" in store.terminal_reason


def test_concurrent_run_reservations_all_count_toward_run_ceiling(monkeypatch):
    store, first = _account(monkeypatch, [0.6, 0.6], cost_limit=1.0, name="first_name")
    second = first.limits.account(
        {"id": "second_name", "claim_token": "claim", "claim_seq": 1},
        "generate_docs",
    )
    start = threading.Barrier(3)
    outcomes = []

    def reserve(account):
        start.wait()
        try:
            outcomes.append(("reserved", account.reserve(_request(), False)))
        except NameProviderLimit as exc:
            outcomes.append(("refused", str(exc)))

    workers = [
        threading.Thread(target=reserve, args=(account,)) for account in (first, second)
    ]
    for worker in workers:
        worker.start()
    start.wait()
    for worker in workers:
        worker.join(timeout=5)

    assert all(not worker.is_alive() for worker in workers)
    assert sorted(result[0] for result in outcomes) == ["refused", "reserved"]
    assert len(store.attempts) == 1
    assert store.run_reserved == pytest.approx(0.6)
    refusal = next(result[1] for result in outcomes if result[0] == "refused")
    assert "run settled+in-flight USD 0.60000000/1.00000000" in refusal
