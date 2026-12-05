"""Account for each wire attempt in the caller's durable resource scope."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol


class AttemptAccount(Protocol):
    def reserve(self, request: dict[str, Any], decisions: bool) -> str: ...

    def receipt(self, ticket: str, cost: float | None) -> None: ...


_ACCOUNT: ContextVar[AttemptAccount | None] = ContextVar(
    "provider_account", default=None
)


class ProviderAttemptRefused(ValueError):
    """Admission failed before the provider transport was invoked."""


def text_request_tokens(request: dict[str, Any]) -> int:
    """Bound text input by serialized UTF-8 bytes plus framing allowance."""
    body = {
        key: request[key]
        for key in ("messages", "response_format", "tools")
        if key in request
    }
    return len(json.dumps(body, ensure_ascii=False).encode()) + 4096


def _reserve(account: AttemptAccount, request: dict[str, Any], decisions: bool) -> str:
    try:
        return account.reserve(request, decisions)
    except Exception as exc:
        raise ProviderAttemptRefused(str(exc)) from exc


@contextmanager
def provider_account(account: AttemptAccount) -> Iterator[None]:
    """Propagate a name's account through child tasks and thread adapters."""
    token = _ACCOUNT.set(account)
    try:
        yield
    finally:
        _ACCOUNT.reset(token)


def _billed_cost(response: Any, decisions: bool, model: str) -> float | None:
    from iter_codex.discovery.base.llm import _is_local_model

    if _is_local_model(model):
        return 0.0
    try:
        if decisions:
            value = response.json().get("usage", {}).get("cost")
        else:
            hidden = getattr(response, "_hidden_params", None)
            value = hidden.get("response_cost") if isinstance(hidden, dict) else None
        if isinstance(value, bool) or value is None:
            return None
        cost = float(value)
        return cost if math.isfinite(cost) and cost >= 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def provider_call(
    request: dict[str, Any], send: Callable[[], Any], *, decisions: bool = False
) -> Any:
    """Reserve before sending; an unknown bill never refunds exposure."""
    account = _ACCOUNT.get()
    if account is None:
        return send()
    ticket = _reserve(account, request, decisions)
    if not decisions:
        request["num_retries"] = 0
    response = send()
    account.receipt(ticket, _billed_cost(response, decisions, request["model"]))
    return response


async def aprovider_call(
    request: dict[str, Any], send: Callable[[], Any], *, decisions: bool = False
) -> Any:
    account = _ACCOUNT.get()
    if account is None:
        return await send()
    ticket = await asyncio.to_thread(_reserve, account, request, decisions)
    if not decisions:
        request["num_retries"] = 0
    response = await send()
    await asyncio.to_thread(
        account.receipt, ticket, _billed_cost(response, decisions, request["model"])
    )
    return response
