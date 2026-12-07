"""Wire attempts, including retries, cannot bypass a name's account."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import BaseModel

from iter_codex.core.provider_attempts import (
    aprovider_call,
    provider_account,
    provider_call,
)
from iter_codex.discovery.base import llm
from iter_codex.standard_names.provider_limits import NameProviderLimit, ProviderLimits


class _Answer(BaseModel):
    value: str


class _Account:
    def __init__(self):
        self.calls = 0
        self.receipts = []

    def reserve(self, request, decisions):
        if self.calls >= 2:
            raise NameProviderLimit("name call ceiling reached")
        self.calls += 1
        return str(self.calls)

    def receipt(self, ticket, cost):
        self.receipts.append((ticket, cost))


def _response():
    return SimpleNamespace(
        model="openrouter/example/text",
        _hidden_params={"response_cost": 0.001},
        usage=SimpleNamespace(
            prompt_tokens=5, completion_tokens=5, prompt_tokens_details=None
        ),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='{"value":"ion"}'), finish_reason="stop"
            )
        ],
    )


@pytest.mark.parametrize("mode", ["structured", "raw", "frozen", "decisions"])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_all_call_surfaces_refuse_before_third_send(
    monkeypatch, mode, asynchronous
):
    monkeypatch.setenv("OPENROUTER_API_KEY_ITER_CODEX", "test-key")
    account = _Account()
    send = Mock(return_value=_response())
    asend = AsyncMock(return_value=_response())
    monkeypatch.setattr("litellm.completion", send)
    monkeypatch.setattr("litellm.acompletion", asend)
    wire = {
        "model": "openrouter/example/text",
        "messages": [{"role": "user", "content": "ion"}],
        "max_tokens": 32,
    }
    request = SimpleNamespace(_transport_copy=lambda: wire.copy())
    if mode == "decisions":
        response = SimpleNamespace(
            status_code=200,
            json=lambda: {
                "answers": {"quality": {"type": "noul", "noul": 0.9}},
                "usage": {"cost": 0.001},
            },
            text="",
        )
        send.return_value = asend.return_value = response
        monkeypatch.setattr(llm, "_post_decisions", send)
        monkeypatch.setattr(llm, "_apost_decisions", asend)

    async def invoke():
        if mode == "decisions":
            questions = {
                "quality": {
                    "type": "noul",
                    "instructions": "Is the definition precise?",
                    "criteria": {"true": "precise", "false": "vague"},
                }
            }
            if asynchronous:
                return await llm.acall_decisions(
                    "example/decision",
                    {},
                    questions,
                    service="standard-names",
                    max_retries=1,
                )
            return llm.call_decisions(
                "example/decision",
                {},
                questions,
                service="standard-names",
                max_retries=1,
            )
        if mode == "frozen":
            if asynchronous:
                return await llm._acall_frozen_structured_transport(
                    request, response_model=_Answer, model=wire["model"], max_attempts=1
                )
            return llm._call_frozen_structured_transport(
                request, response_model=_Answer, model=wire["model"], max_attempts=1
            )
        kwargs = {
            "model": wire["model"],
            "messages": wire["messages"],
            "max_tokens": 32,
            "service": "standard-names",
            "max_retries": 1,
        }
        if mode == "structured":
            kwargs["response_model"] = _Answer
            return (
                await llm.acall_llm_structured(**kwargs)
                if asynchronous
                else llm.call_llm_structured(**kwargs)
            )
        return await llm.acall_llm(**kwargs) if asynchronous else llm.call_llm(**kwargs)

    with provider_account(account):
        await invoke()
        await invoke()
        with pytest.raises(ValueError) as refused:
            await invoke()
        assert "billability is indeterminate" not in str(refused.value)
    assert account.calls == 2
    assert (asend if asynchronous else send).call_count == 2
    assert account.receipts == [("1", 0.001), ("2", 0.001)]


async def test_transport_retries_each_require_a_fresh_reservation(monkeypatch):
    import httpx

    monkeypatch.setenv("OPENROUTER_API_KEY_ITER_CODEX", "test-key")
    send = AsyncMock(side_effect=httpx.ReadError(""))
    monkeypatch.setattr("litellm.acompletion", send)
    account = _Account()
    with provider_account(account), pytest.raises(ValueError):
        await llm.acall_llm_structured(
            model="openrouter/example/text",
            messages=[{"role": "user", "content": "ion"}],
            response_model=_Answer,
            max_retries=5,
            retry_base_delay=0,
            service="standard-names",
        )
    assert send.call_count == 2
    assert account.calls == 2
    assert account.receipts == []


async def test_context_survives_thread_handoff_and_missing_bill_is_explicit():
    account = _Account()
    with provider_account(account):
        await asyncio.to_thread(
            provider_call,
            {"model": "openrouter/example/text"},
            lambda: SimpleNamespace(),
        )
        await aprovider_call(
            {"model": "openrouter/example/text"},
            AsyncMock(return_value=SimpleNamespace()),
        )
    assert account.receipts == [("1", None), ("2", None)]


def test_chat_exposure_uses_enforced_maximum_and_full_output_allowance():
    request = {
        "model": "openrouter/example/text",
        "messages": [{"role": "user", "content": "ions"}],
        "max_tokens": 100,
        "extra_body": {
            "provider": {"max_price": {"prompt": 2, "completion": 10, "request": 0.1}}
        },
    }
    amount, authority = ProviderLimits("run", 1).exposure(request, False)
    assert amount > 0.109
    assert "provider.max_price" in authority
    request.pop("extra_body")
    with pytest.raises(NameProviderLimit, match="price ceiling"):
        ProviderLimits("run", 1).exposure(request, False)


def test_configured_route_cap_funds_a_full_document_request(monkeypatch):
    from iter_codex import settings

    catalog = {
        "prompt": 2.0,
        "completion": 10.0,
        "cache_read": 0.1,
        "cache_write": 2.5,
        "request": 0.0,
        "image": 0.0,
        "source": "https://openrouter.ai/api/v1/model/example/text",
        "verified_at": "2026-11-14",
        "overrides": [
            {
                "min_input_tokens": 272_000,
                "prompt": 4.0,
                "completion": 15.0,
                "cache_read": 0.2,
                "cache_write": 5.0,
            }
        ],
    }
    monkeypatch.setattr(settings, "get_openrouter_pricing", lambda model: catalog)
    monkeypatch.setattr(llm, "_lookup_catalog", lambda *args, **kwargs: ({}, False))
    request = llm._build_kwargs(
        model="openrouter/example/text",
        api_key="test-key",
        messages=[{"role": "user", "content": "i" * 34_000}],
        response_format=None,
        max_tokens=64_000,
        temperature=None,
        timeout=None,
        service="standard-names",
    )
    assert request["extra_body"]["provider"]["max_price"] == {
        "prompt": 2.5,
        "completion": 10.0,
        "request": 0.0,
        "image": 0.0,
    }
    amount, _ = ProviderLimits("run", 1).exposure(request, False)
    assert 0.7 < amount < 1
    assert request["max_tokens"] == 64_000
    assert llm.get_openrouter_max_price(
        "openrouter/example/text", input_tokens=300_000
    ) == {"prompt": 5.0, "completion": 15.0, "request": 0.0, "image": 0.0}


def test_unknown_chat_route_keeps_the_enforced_policy_cap(monkeypatch):
    from iter_codex import settings

    monkeypatch.setattr(settings, "get_openrouter_pricing", lambda model: {})
    monkeypatch.setattr(llm, "_lookup_catalog", lambda *args, **kwargs: ({}, False))
    assert llm.get_openrouter_max_price(
        "openrouter/example/text", input_tokens=100
    ) == {
        "prompt": 20.0,
        "completion": 100.0,
        "request": 1.0,
        "image": 10.0,
    }


@pytest.mark.parametrize(
    "model", ["local/test", "hosted_vllm/test", "ollama/test", "openai/localhost"]
)
def test_local_cost_uses_the_canonical_route_classifier(model):
    from iter_codex.core.provider_attempts import _billed_cost

    assert ProviderLimits("run", 1).exposure({"model": model}, False) == (0.0, "local")
    assert _billed_cost(SimpleNamespace(), False, model) == 0.0


def test_decision_pricing_requires_matching_positive_control(monkeypatch):
    payload = {
        "data": {
            "id": "example/decision",
            "endpoints": [{"pricing": {"prompt": "0.000001", "completion": "0"}}],
        }
    }
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)
    monkeypatch.setattr("httpx.get", lambda *args, **kwargs: response)
    request = {"model": "example/decision", "state": {}, "questions": {"quality": {}}}
    amount, source = ProviderLimits("run", 1).exposure(request, True)
    assert amount > 0
    assert "sha256=" in source
    assert request["provider"]["max_price"] == {
        "prompt": 1,
        "completion": 0,
        "request": 0,
        "image": 0,
    }
    payload["data"]["id"] = "foreign/decision"
    with pytest.raises(NameProviderLimit, match="matching endpoints"):
        ProviderLimits("run", 1).exposure(request, True)


@pytest.mark.parametrize(
    "pool",
    [
        "review_name",
        "refine_name",
        "generate_docs",
        "review_docs",
        "refine_docs",
        "enrich_parents",
    ],
)
async def test_every_identity_pool_binds_each_item_to_its_own_account(
    monkeypatch, pool
):
    from iter_codex.standard_names.loop import _build_pool_specs

    functions = {
        "review_name": ("worker_review_names", "process_review_name_batch"),
        "refine_name": ("worker_refine_names", "process_refine_name_batch"),
        "generate_docs": ("worker_generate_docs", "process_generate_docs_batch"),
        "review_docs": ("worker_review_docs", "process_review_docs_batch"),
        "refine_docs": ("worker_refine_docs", "process_refine_docs_batch"),
        "enrich_parents": ("worker_enrich_parents", "process_enrich_parents_batch"),
    }
    accounts = {}
    seen = []

    def account(item, selected_pool):
        assert selected_pool == pool
        accounts[item["id"]] = _Account()
        return accounts[item["id"]]

    async def process(items, *_args, **_kwargs):
        assert len(items) == 1
        seen.append(items[0]["id"])
        provider_call({"model": "local/test"}, _response)
        return 1

    module, function = functions[pool]
    monkeypatch.setattr(
        "iter_codex.standard_names.worker_tasks." + module + "." + function, process
    )
    monkeypatch.setattr("iter_codex.settings.get_pool_replicas", lambda _: 1)
    specs = _build_pool_specs(
        Mock(),
        asyncio.Event(),
        only_pool=pool,
        provider_limits=SimpleNamespace(account=account),
    )
    spec = next(spec for spec in specs if spec.name == pool)
    result = await spec.process(
        {"items": [{"id": "ion_temperature"}, {"id": "electron_temperature"}]}
    )
    assert result == 2
    assert seen == ["ion_temperature", "electron_temperature"]
    assert [value.calls for value in accounts.values()] == [1, 1]
