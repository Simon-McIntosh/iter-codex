"""
Common LLM infrastructure for discovery operations.

Provides a uniform interface for calling LLMs across discovery domains
(paths, wiki, signals). Handles:
- LiteLLM noise suppression (stdout/stderr print messages)
- API key management
- Retry with exponential backoff (wraps both LLM call + response parsing)
- Cost extraction and accumulation across retries
- JSON sanitization and Pydantic structured output parsing
- Model-aware token limits

Both sync and async entry points share identical retry/parse/cost logic.
The retry loop wraps both the API call and the response parsing so that
truncated JSON or Pydantic validation errors from malformed responses
trigger a fresh LLM attempt rather than an immediate failure.

Usage:
    from iter_codex.discovery.base.llm import (
        call_llm_structured,
        acall_llm_structured,
        call_llm,
        acall_llm,
    )

    # Structured output with retry+parse (preferred for scoring)
    batch, cost, tokens = call_llm_structured(
        model="openrouter/google/gemini-3.8-flash",
        messages=[...],
        response_model=ScoreBatch,
    )

    # Async structured output (also returns LLMResult with cache info)
    llm_out = await acall_llm_structured(
        model="openrouter/google/gemini-3.8-flash",
        messages=[...],
        response_model=WikiScoreBatch,
    )
    batch, cost, tokens = llm_out          # backward-compatible
    cache_read = llm_out.cache_read_tokens  # new: cache metrics

    # Raw response (when caller needs custom parsing)
    response, cost = call_llm(
        model="openrouter/google/gemini-3.8-flash",
        messages=[...],
    )
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_args, get_origin

import yaml
from pydantic import BaseModel, ValidationError

from iter_codex.core.provider_attempts import (
    ProviderAttemptRefused,
    aprovider_call,
    provider_call,
)
from iter_codex.discovery.base.rate_governor import get_rate_governor

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dedicated local-endpoint HTTP client (connection-pool isolation)
# ---------------------------------------------------------------------------
# litellm shares ONE process-global httpx connection pool across every model.
# When many slow OpenRouter calls (review/docs) hold its connection slots,
# free local-GPU generate calls cannot acquire a connection —
# they wait client-side past the timeout and fail while the GPU sits idle.
# Local calls therefore get their OWN AsyncOpenAI client with a generous,
# isolated connection pool so local generation can never be starved by paid
# OpenRouter traffic. Keyed by api_base so each local endpoint is pooled once.
_LOCAL_CLIENTS: dict[str, Any] = {}
_LOCAL_SYNC_CLIENTS: dict[str, Any] = {}
_LOCAL_CLIENT_MAX_CONNECTIONS = 256


def _get_local_client(api_base: str, api_key: str | None) -> Any:
    """Return a pooled AsyncOpenAI client for a local OpenAI-compatible endpoint.

    One client per ``api_base`` (cached), each with an isolated httpx
    connection pool large enough to saturate the local GPU without
    contending with litellm's shared OpenRouter pool.
    """
    client = _LOCAL_CLIENTS.get(api_base)
    if client is None:
        import httpx
        from openai import AsyncOpenAI

        limits = httpx.Limits(
            max_connections=_LOCAL_CLIENT_MAX_CONNECTIONS,
            max_keepalive_connections=_LOCAL_CLIENT_MAX_CONNECTIONS,
        )
        client = AsyncOpenAI(
            base_url=api_base,
            api_key=api_key or "EMPTY",
            http_client=httpx.AsyncClient(limits=limits),
            max_retries=0,  # retry/backoff handled by the caller loop
        )
        _LOCAL_CLIENTS[api_base] = client
    return client


def _get_local_sync_client(api_base: str, api_key: str | None) -> Any:
    """Return a pooled synchronous OpenAI client for a local endpoint.

    The synchronous sibling of :func:`_get_local_client`: one cached client per
    ``api_base`` with the same isolated connection pool, so a local model sent
    through :func:`call_llm_structured` off the event loop is never starved by
    litellm's shared OpenRouter pool.
    """
    client = _LOCAL_SYNC_CLIENTS.get(api_base)
    if client is None:
        import httpx
        from openai import OpenAI

        limits = httpx.Limits(
            max_connections=_LOCAL_CLIENT_MAX_CONNECTIONS,
            max_keepalive_connections=_LOCAL_CLIENT_MAX_CONNECTIONS,
        )
        client = OpenAI(
            base_url=api_base,
            api_key=api_key or "EMPTY",
            http_client=httpx.Client(limits=limits),
            max_retries=0,  # retry/backoff handled by the caller loop
        )
        _LOCAL_SYNC_CLIENTS[api_base] = client
    return client


def _is_local_api_base(api_base: str | None) -> bool:
    """True if ``api_base`` points at a local/self-hosted OpenAI-compatible server."""
    return bool(api_base)


def _local_call_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Translate caller kwargs into the local OpenAI-compatible request.

    Shared by the async and synchronous local clients. Accepts the same
    ``kwargs`` litellm would receive (model, messages, api_base, api_key,
    max_tokens, timeout, extra_body, …) and returns the OpenAI SDK call
    arguments, stripping the endpoint-location prefix because the local
    endpoint serves the bare model name.
    """
    model = kwargs["model"]
    for prefix in _LOCAL_CLIENT_MODEL_PREFIXES:
        if model.startswith(prefix):
            model = model[len(prefix) :]
            break
    call_kwargs: dict[str, Any] = {
        "model": model,
        "messages": kwargs["messages"],
    }
    if kwargs.get("max_tokens") is not None:
        call_kwargs["max_tokens"] = kwargs["max_tokens"]
    if kwargs.get("temperature") is not None:
        call_kwargs["temperature"] = kwargs["temperature"]
    if kwargs.get("seed") is not None:
        call_kwargs["seed"] = kwargs["seed"]
    if kwargs.get("timeout") is not None:
        call_kwargs["timeout"] = kwargs["timeout"]
    if kwargs.get("extra_body"):
        call_kwargs["extra_body"] = kwargs["extra_body"]
    return call_kwargs


async def _acompletion_local(kwargs: dict[str, Any]) -> Any:
    """Async chat-completion against a local endpoint via the dedicated client.

    Returns the OpenAI SDK response object, which is shape-compatible with the
    ``response.choices[0].message.content`` / ``response.usage`` access the
    caller already uses for litellm responses.
    """
    client = _get_local_client(kwargs["api_base"], kwargs.get("api_key"))
    return await client.chat.completions.create(**_local_call_kwargs(kwargs))


def _completion_local(kwargs: dict[str, Any]) -> Any:
    """Synchronous sibling of :func:`_acompletion_local`.

    A local model routed through :func:`call_llm_structured` uses the cached
    synchronous client, so it never reaches litellm's provider dispatch (which
    rejects the ``local/`` provider).
    """
    client = _get_local_sync_client(kwargs["api_base"], kwargs.get("api_key"))
    return client.chat.completions.create(**_local_call_kwargs(kwargs))


T = TypeVar("T")

LLM_SERVICE = Literal[
    "facility-discovery",
    "standard-names",
    "data-dictionary",
    "imas-mapping",
    "embedding",
    "rate-probe",
    "untagged",
]

_VALID_SERVICES: set[str] = set(LLM_SERVICE.__args__)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Fatal error: provider budget/credit exhaustion
# ---------------------------------------------------------------------------


class ProviderBudgetExhausted(Exception):
    """Raised when the LLM provider rejects requests due to credit/budget limits.

    This is a fatal, non-retryable error. Callers should halt all LLM-dependent
    work immediately rather than retrying — the key/account needs manual
    intervention (top-up credits or raise the spending limit).
    """

    def __init__(
        self,
        message: str,
        *,
        cost: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        response_count: int = 0,
        attempt_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.cost = cost
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.tokens = input_tokens + output_tokens
        self.cache_read_tokens = cache_read_tokens
        self.cache_creation_tokens = cache_creation_tokens
        self.response_count = response_count
        self.attempt_count = response_count if attempt_count is None else attempt_count


class ProviderPricingUnbounded(RuntimeError):
    """Raised before launch when a Standard Names route has no rate ceiling."""


_STANDARD_NAMES_RATE_CEILING = {
    "prompt": 20.0,
    "completion": 100.0,
    "request": 1.0,
    "image": 10.0,
}
"""Immutable OpenRouter dollars-per-million/request/image policy ceiling.

Future production seats can precede LiteLLM's bundled price catalog. OpenRouter
enforces this model-independent ceiling during provider selection, so an
unknown or newly repriced route cannot turn local catalog lag into overspend.
"""


def _lookup_catalog(model: str, *, route_only: bool) -> tuple[dict[str, Any], bool]:
    """Return catalog metadata for *model* and whether it is the route's own.

    An OpenRouter route is catalogued under either the provider-qualified id
    (``openrouter/anthropic/claude-sonnet-5.5``) or only under the bare vendor
    id (``openai/gpt-6.1-sol``), and which one carries the entry differs per
    vendor.  The bare entry describes the vendor's *direct* API rather than
    the OpenRouter route, so callers that care about the difference get it
    reported instead of inferred.
    """
    import litellm

    prefixed = ensure_model_prefix(model)
    candidates = [(prefixed, True)]
    if not route_only and prefixed.startswith("openrouter/"):
        candidates.append((prefixed.removeprefix("openrouter/"), False))
    for candidate, is_route in candidates:
        try:
            info = litellm.get_model_info(candidate)
        except Exception:
            continue
        if info:
            return dict(info), is_route
    return {}, False


def get_catalog_model_info(model: str) -> dict[str, Any]:
    """Return LiteLLM catalog metadata for *model*, empty when it is unknown.

    Both the provider-qualified and bare vendor spellings are tried, because
    trying only one silently discards the published context limit for half the
    fleet and falls back to the far looser policy ceiling.

    A production seat can precede LiteLLM's bundled catalog, and such a route
    carries no catalog ``max_input_tokens``.  The project's checked-in pricing
    table records the allowance for a route newer than the catalog, so its
    value fills the gap.  A route recorded by neither keeps the catalog's
    empty answer, which leaves the caller's bounded-input guard refusing an
    unbounded model rather than silently admitting one.
    """
    info = _lookup_catalog(model, route_only=False)[0]
    if info.get("max_input_tokens") is not None:
        return info
    allowance = _checked_in_input_allowance(model)
    if allowance is None:
        return info
    return {**info, "max_input_tokens": allowance}


def _checked_in_input_allowance(model: str) -> int | None:
    """Return the pricing table's recorded input allowance for *model*.

    The value is the OpenRouter model endpoint's context length, read from the
    source the table names and recorded beside it, so a route newer than the
    catalog has one owner for its bound.  Reading it through
    :func:`iter_codex.settings.get_openrouter_pricing` keeps this module out of
    the table's internals.  An entry that is absent, or records no positive
    allowance, returns ``None``.
    """
    from iter_codex.settings import get_openrouter_pricing

    for key in (model, ensure_model_prefix(model)):
        value = get_openrouter_pricing(key).get("max_input_tokens")
        if isinstance(value, int) and value > 0:
            return value
    return None


def get_openrouter_max_price(
    model: str, *, input_tokens: int | None = None
) -> dict[str, float]:
    """Return an OpenRouter-enforced rate ceiling in dollars per million.

    Project-cataloged routes use their input-tier and cache-inclusive rates.
    Bundled catalog routes use their tighter known text rates. A route newer than
    the bundled catalog uses the immutable Standard Names policy ceiling.
    Request-based pricing is included when present.  Separately billed
    dimensions that the Standard Names text-only request cannot cap are
    rejected.

    Every resolved rate is additionally clamped to the policy ceiling, so a
    catalog entry can only ever tighten the bound, never raise it.

    The returned mapping is the same object stamped onto the request as
    ``extra_body.provider.max_price``, so the reservation priced from it can
    never be smaller than what the provider is permitted to charge.
    """
    from iter_codex.settings import get_openrouter_pricing

    configured_key = ensure_model_prefix(model)
    configured = get_openrouter_pricing(configured_key)
    if configured:
        checked = get_openrouter_expected_price(
            configured_key, input_tokens=1 if input_tokens is None else input_tokens
        )
        entries = [configured, *configured.get("overrides", [])]
        applicable = [
            entry
            for entry in entries
            if input_tokens is None or entry.get("min_input_tokens", 0) <= input_tokens
        ]
        prices = (
            [
                get_openrouter_expected_price(
                    configured_key,
                    input_tokens=max(1, entry.get("min_input_tokens", 0)),
                )
                for entry in entries
            ]
            if input_tokens is None
            else [checked]
        )
        cache_rates = [
            float(entry[key])
            for entry in applicable
            for key in ("cache_read", "cache_write")
            if entry.get(key) is not None
        ]
        if any(not math.isfinite(rate) or rate < 0 for rate in cache_rates):
            raise ProviderPricingUnbounded(f"OpenRouter cache rate invalid for {model}")
        ceiling = {
            "prompt": max([*(price["prompt"] for price in prices), *cache_rates]),
            "completion": max(price["completion"] for price in prices),
            "request": max(price["request"] for price in prices),
            "image": 0.0,
        }
        if any(float(entry.get("image", 0) or 0) != 0 for entry in applicable):
            raise ProviderPricingUnbounded(
                f"OpenRouter image pricing unbounded for {model}"
            )
        return {
            field: min(value, _STANDARD_NAMES_RATE_CEILING[field])
            for field, value in ceiling.items()
        }

    info, is_route_entry = _lookup_catalog(model, route_only=False)
    if not info:
        return dict(_STANDARD_NAMES_RATE_CEILING)

    unsupported = (
        "input_cost_per_second",
        "input_cost_per_audio_token",
        "input_cost_per_image_token",
        "input_cost_per_audio_per_second",
        "input_cost_per_video_per_second",
        "output_cost_per_reasoning_token",
        "output_cost_per_second",
        "output_cost_per_video_per_second",
        "output_cost_per_image_token",
        "citation_cost_per_token",
        "search_context_cost_per_query",
        "tiered_pricing",
        "input_cost_per_token_batches",
        "output_cost_per_token_batches",
    )
    if is_route_entry and any(info.get(field) is not None for field in unsupported):
        raise ProviderPricingUnbounded(
            f"OpenRouter route {model} has pricing outside the bounded text request"
        )

    def _maximum_rate(*prefixes: str) -> float:
        rates = [
            float(value)
            for key, value in info.items()
            if value is not None
            and any(key.startswith(prefix) for prefix in prefixes)
            and not key.endswith(("_flex", "_priority", "_batches"))
        ]
        if not rates or max(rates) <= 0:
            raise ProviderPricingUnbounded(
                f"OpenRouter token rate unavailable for {model}"
            )
        return max(rates)

    try:
        ceiling = {
            "prompt": _maximum_rate(
                "input_cost_per_token", "cache_creation_input_token_cost"
            )
            * 1_000_000,
            "completion": _maximum_rate("output_cost_per_token") * 1_000_000,
            "request": float(info.get("input_cost_per_query") or 0.0),
            "image": max(
                float(info.get("input_cost_per_image") or 0.0),
                float(info.get("output_cost_per_image") or 0.0),
            ),
        }
    except ProviderPricingUnbounded:
        if is_route_entry:
            raise
        # A bare vendor entry without usable token rates says nothing about
        # the route; the policy ceiling still bounds it.
        return dict(_STANDARD_NAMES_RATE_CEILING)

    if any(not math.isfinite(value) or value < 0 for value in ceiling.values()):
        raise ProviderPricingUnbounded(f"OpenRouter rate ceiling invalid for {model}")
    # Clamp rather than reject: a catalog rate above policy would be stamped as
    # a max_price the route cannot satisfy, which OpenRouter refuses at
    # selection time — a visible, unbilled failure.  Clamping keeps the
    # reservation and the provider cap the same number in every case.
    return {
        field: min(value, _STANDARD_NAMES_RATE_CEILING[field])
        for field, value in ceiling.items()
    }


def get_openrouter_expected_price(
    model: str,
    *,
    input_tokens: int,
) -> dict[str, float]:
    """Return the expected text price for reservation admission.

    The project catalog takes precedence because newly configured routes can
    predate LiteLLM's bundled data.  Optional long-input overrides are selected
    from the rendered request size.  Routes absent from both catalogs fail
    closed; the provider policy ceiling is intentionally not a substitute for
    a mean price because it describes the maximum route OpenRouter may select,
    not the expected bill for one request.

    Returned token rates are USD per million tokens and ``request`` is USD per
    request.  Provider selection remains independently constrained by
    :func:`get_openrouter_max_price` at dispatch.
    """
    from iter_codex.settings import get_openrouter_pricing

    if not isinstance(input_tokens, int) or input_tokens <= 0:
        raise ProviderPricingUnbounded(
            f"OpenRouter expected-price input bound invalid for {model}"
        )

    entry = get_openrouter_pricing(model)
    if entry:
        source = entry.get("source")
        verified_at = entry.get("verified_at")
        if not (
            isinstance(source, str)
            and source.startswith("https://openrouter.ai/api/v1/model/")
            and isinstance(verified_at, str)
            and verified_at
        ):
            raise ProviderPricingUnbounded(
                f"OpenRouter expected-price provenance unavailable for {model}"
            )
        selected = entry
        thresholds: set[int] = set()
        for override in entry.get("overrides", []):
            threshold = override.get("min_input_tokens")
            if not isinstance(threshold, int) or threshold <= 0:
                raise ProviderPricingUnbounded(
                    f"OpenRouter expected-price threshold invalid for {model}"
                )
            if threshold in thresholds:
                raise ProviderPricingUnbounded(
                    f"OpenRouter expected-price threshold duplicated for {model}"
                )
            thresholds.add(threshold)
            if input_tokens >= threshold:
                selected = override
        price = {
            "prompt": selected.get("prompt"),
            "completion": selected.get("completion"),
            "request": selected.get("request", entry.get("request", 0.0)),
        }
    else:
        info, _ = _lookup_catalog(model, route_only=False)
        if not info:
            raise ProviderPricingUnbounded(
                f"OpenRouter expected price unavailable for {model}"
            )
        price = {
            "prompt": float(info.get("input_cost_per_token") or 0.0) * 1_000_000,
            "completion": float(info.get("output_cost_per_token") or 0.0) * 1_000_000,
            "request": float(info.get("input_cost_per_query") or 0.0),
        }

    if (
        not math.isfinite(float(price["prompt"]))
        or float(price["prompt"]) <= 0
        or not math.isfinite(float(price["completion"]))
        or float(price["completion"]) <= 0
        or not math.isfinite(float(price["request"]))
        or float(price["request"]) < 0
    ):
        raise ProviderPricingUnbounded(f"OpenRouter expected price invalid for {model}")
    return {field: float(value) for field, value in price.items()}


class EmptyResponseError(ValueError):
    """The LLM returned a response with no usable content.

    Retryable. Carries ``finish_reason`` so the retry loop can tell budget
    exhaustion (``finish_reason='length'`` — a reasoning model spent its whole
    completion budget on thinking) from other transient empties, and grow the
    token budget before the next attempt in the former case.

    An engine-aborted reply (``finish_reason='abort'``) counts as empty even
    when it carries a partial content: the engine stopped generation mid-stream,
    so the prefix is a truncated fragment rather than an answer and must be
    retried instead of handed to the JSON parser. An abort does not grow the
    token budget — only ``finish_reason='length'`` does.

    Subclasses ``ValueError`` for backward compatibility with callers that
    catch a ``ValueError`` for empty response content.

    The message always contains ``"empty response content"`` so it matches the
    retryable-pattern set.
    """

    def __init__(self, finish_reason: str | None) -> None:
        self.finish_reason = finish_reason
        super().__init__(
            f"LLM returned empty response content (finish_reason={finish_reason!r})"
        )


class LLMResult:
    """Return type for call_llm_structured / acall_llm_structured.

    Backward-compatible with 3-tuple unpacking::

        result, cost, tokens = call_llm_structured(...)  # still works

    Also carries prompt-cache token counts for callers that need them::

        llm_out = await acall_llm_structured(...)
        result, cost, tokens = llm_out
        cache_read = llm_out.cache_read_tokens
        cache_creation = llm_out.cache_creation_tokens

    Attributes:
        parsed: The Pydantic model instance returned by the LLM.
        cost: Total cost in USD (accumulated across retries).
        tokens: Total tokens (prompt + completion).
        cache_read_tokens: Tokens served from provider prompt cache (0 if
            the provider doesn't report caching or the prompt wasn't cached).
        cache_creation_tokens: Tokens written to the provider prompt cache.
        raw_response_json: Complete validated structured response serialized
            before callers can invoke fallible business methods on its members.
    """

    __slots__ = (
        "parsed",
        "cost",
        "tokens",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "response_count",
        "attempt_count",
        "raw_response_json",
    )

    def __init__(
        self,
        parsed: Any,
        cost: float,
        tokens: int,
        cache_read_tokens: int = 0,
        cache_creation_tokens: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        response_count: int = 1,
        attempt_count: int | None = None,
        raw_response_json: str | None = None,
    ) -> None:
        self.parsed = parsed
        self.cost = cost
        self.tokens = tokens
        # Split prompt/completion counts. When the caller doesn't provide
        # them (backward-compat), default to 0 — consumers that need the
        # split should read these fields rather than unpacking the tuple.
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_read_tokens = cache_read_tokens
        self.cache_creation_tokens = cache_creation_tokens
        self.response_count = response_count
        self.attempt_count = response_count if attempt_count is None else attempt_count
        self.raw_response_json = raw_response_json

    # Allow ``result, cost, tokens = call_llm_structured(...)``
    def __iter__(self):
        return iter((self.parsed, self.cost, self.tokens))

    def __len__(self) -> int:
        return 3

    def __repr__(self) -> str:
        return (
            f"LLMResult(cost={self.cost:.4f}, tokens={self.tokens}, "
            f"cache_read={self.cache_read_tokens}, "
            f"cache_creation={self.cache_creation_tokens})"
        )


class LLMStructuredCallError(ValueError):
    """A structured LLM call failed after at least one provider response.

    Provider responses are billable even when their content cannot be parsed
    or validated.  The structured-call retry loop raises this error with the
    aggregate telemetry from every completed response so callers can record
    the spend once before handling the underlying failure.
    """

    __slots__ = (
        "cost",
        "tokens",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_creation_tokens",
        "response_count",
        "attempt_count",
        "telemetry_states",
        "telemetry_failure",
    )

    def __init__(
        self,
        message: str,
        *,
        cost: float | None,
        input_tokens: int | None,
        output_tokens: int | None,
        cache_read_tokens: int | None,
        cache_creation_tokens: int | None,
        response_count: int,
        attempt_count: int | None = None,
        telemetry_states: Mapping[str, str] | None = None,
        telemetry_failure: bool = False,
    ) -> None:
        super().__init__(message)
        self.cost = cost
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.tokens = (input_tokens or 0) + (output_tokens or 0)
        self.cache_read_tokens = cache_read_tokens
        self.cache_creation_tokens = cache_creation_tokens
        self.response_count = response_count
        self.attempt_count = response_count if attempt_count is None else attempt_count
        states = {
            "input_tokens": "valid",
            "output_tokens": "valid",
            "cached_read_tokens": "valid",
            "cached_write_tokens": "valid",
            "actual_cost": "valid",
            "attempt_count": "valid",
            "response_count": "valid",
            "billability": "valid",
        }
        states.update(telemetry_states or {})
        self.telemetry_states = states
        self.telemetry_failure = telemetry_failure


def _structured_call_error(
    error_msg: str,
    *,
    cost: float,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_creation_tokens: int,
    response_count: int,
    attempt_count: int | None = None,
    telemetry_states: Mapping[str, str] | None = None,
    telemetry_failure: bool = False,
) -> LLMStructuredCallError:
    """Build a telemetry-bearing terminal structured-call error."""
    return LLMStructuredCallError(
        f"LLM structured call failed after {response_count} provider "
        f"response(s): {error_msg[:200]}",
        cost=cost,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
        response_count=response_count,
        attempt_count=attempt_count,
        telemetry_states=telemetry_states,
        telemetry_failure=telemetry_failure,
    )


# Patterns indicating the API key or account has hit a hard spending cap.
# Matched case-insensitively against the full error message.
_BUDGET_EXHAUSTED_PATTERNS = (
    "requires more credits",
    "insufficient_quota",
    "billing_hard_limit_reached",
    "exceeded your current quota",
    "payment required",
)


def _is_budget_exhausted(error_msg: str) -> bool:
    """Return True if *error_msg* indicates a hard credit/budget limit."""
    msg = error_msg.lower()
    # HTTP 402 Payment Required is the canonical signal from OpenRouter
    if "402" in msg and ("credit" in msg or "payment" in msg or "afford" in msg):
        return True
    return any(p in msg for p in _BUDGET_EXHAUSTED_PATTERNS)


# ---------------------------------------------------------------------------
# Retry configuration
# ---------------------------------------------------------------------------
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_BASE_DELAY = 5.0  # seconds, doubles each retry

# Error patterns that warrant retry (all lowercase for matching).
# Proven in wiki pipeline — shared across all discovery domains.
RETRYABLE_PATTERNS = frozenset(
    {
        "overloaded",
        "rate",
        "429",
        "503",
        # Upstream 500s are provider-side transients (the backend accepted the
        # request but errored building the response), NOT rate-limits — a retry
        # of the single call recovers them, whereas the AIMD governor's
        # concurrency pullback (429-only, by design) cannot. Matched by phrase,
        # not a bare "500", to avoid colliding with token counts / prices in an
        # error string. Covers OpenRouter ("the server had an error") and
        # litellm's canonical InternalServerError ("internal server error").
        "internal server error",
        "the server had an error",
        "timeout",
        "eof",  # EOF while parsing JSON (truncated response)
        "json",  # JSON parsing errors
        "truncated",
        "validation",  # Pydantic validation errors from malformed responses
        # Empty-content responses are transient, not deterministic: a reasoning
        # model (DeepSeek-V4 thinking mode) can spend its whole completion-token
        # budget on reasoning and return finish_reason='length' with EMPTY
        # content. Retrying — with a larger token budget on the length case —
        # recovers it, so the empty-content sentinel must land in the retry path.
        "empty response content",
    }
)

# Errors that should NOT be retried even though they match a retryable
# pattern (e.g. "validation").  Vocab-gap errors are deterministic — the LLM
# will keep selecting the same unregistered token on every attempt.
NON_RETRYABLE_PATTERNS = frozenset(
    {
        "not a registered",  # IR segment vocab-gap validation
        "kind must be one of",  # schema enum violation (deterministic)
    }
)

# ---------------------------------------------------------------------------
# Model-aware token limits
# ---------------------------------------------------------------------------
# Gemini 3 Flash: 1M context, 65k output
# Claude Sonnet: 200k context, ~8k output default
# Claude Haiku: 200k context, ~4k output default
#
# These limits are intentionally generous for Gemini Flash since it's
# the primary scoring model and large batches (50+ items) need room.
MODEL_TOKEN_LIMITS: dict[str, dict[str, int]] = {
    "gemini": {
        "max_tokens": 16000,  # Observed completions are ~9-10K; 16K gives ample headroom
        "timeout": 120,  # 2 min — large batches take time
    },
    "claude": {
        "max_tokens": 32000,
        "timeout": 120,
    },
    "hosted_vllm": {
        # Output budget = reasoning_content + answer. DeepSeek-V4 thinking mode
        # at reasoning_effort="max" spends most of the budget on reasoning; a
        # 32k cap let the model exhaust it mid-think and return finish_reason=
        # "length" with EMPTY content (the "empty response content" failures,
        # 2026-06-16). The served context window is 1,048,576, and generation is
        # free on the local GPU, so size the cap to the task with generous
        # margin rather than the minimum: ~18.5k answer tokens for a 25-path
        # batch plus ample max-thinking headroom. 131072 sits well inside the
        # native 1,048,576-token context even with a large prompt. (Defense in
        # depth: an empty length-response
        # is retryable and _bump_max_tokens_for_length grows the budget further
        # on the rare overrun.)
        "max_tokens": 131072,
        # 15 min. Max-thinking 25-path compose batches generate ~18.5k answer
        # tokens (≈199 s solo, ~305 s at the 4-way concurrency knee — see the
        # generate-name-replicas tuning note in pyproject [sn-compose]). Under
        # sustained load the tail runs longer: 600 s still left a ~5% APITimeout
        # tail on a real run (2026-06-15), so raised to 900 s to clear it.
        # Concurrency is bounded by the replica count, not this value.
        "timeout": 900,
    },
    # Engine-neutral local model ids retain the established self-hosted limits.
    "local": {
        "max_tokens": 131072,
        "timeout": 900,
    },
    "default": {
        "max_tokens": 32000,
        "timeout": 120,
    },
}


def get_model_limits(model: str) -> dict[str, int]:
    """Get token limits for a model based on its family.

    Args:
        model: Model identifier (e.g., "openrouter/google/gemini-3.8-flash")

    Returns:
        Dict with max_tokens and timeout values.
    """
    model_lower = model.lower()
    for family, limits in MODEL_TOKEN_LIMITS.items():
        if family in model_lower:
            return limits
    return MODEL_TOKEN_LIMITS["default"]


# ---------------------------------------------------------------------------
# LiteLLM noise suppression
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _can_reach_github(timeout: float = 1.5) -> bool:
    """Fast cached check for GitHub raw content connectivity.

    Used to decide whether LiteLLM should fetch remote model pricing
    and Anthropic beta headers, or use bundled local copies.

    Returns True when GitHub is reachable (e.g. login nodes with
    internet), False on air-gapped compute nodes (e.g. Titan).
    """
    import socket

    try:
        socket.create_connection(
            ("raw.githubusercontent.com", 443), timeout=timeout
        ).close()
        return True
    except OSError:
        return False


def set_litellm_offline_env() -> None:
    """Set env vars to prevent LiteLLM import-time remote fetches.

    **Must be called before** ``import litellm`` to be effective.
    Only sets the vars when GitHub is unreachable (air-gapped nodes).
    When GitHub is reachable, lets LiteLLM fetch the latest data.
    """
    if not _can_reach_github():
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        os.environ.setdefault("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
        logger.debug("Air-gapped: using local LiteLLM model cost map")


def suppress_litellm_noise() -> None:
    """Suppress all LiteLLM and HuggingFace diagnostic output.

    LiteLLM prints "Give Feedback", "Provider List", and debug info
    directly to stdout/stderr via print() calls, bypassing Python's
    logging system. This function suppresses both:
    1. Logger-based output (via logging levels)
    2. Print-based output (via litellm.suppress_debug_info)

    Also suppresses huggingface_hub/transformers/sentence_transformers
    logging which pollutes discovery output when these are installed.

    Call this once at module load time in any module that uses LiteLLM.
    """
    set_litellm_offline_env()
    try:
        import litellm
    except ModuleNotFoundError:
        # litellm not installed — nothing to suppress.  This can happen
        # when the CLI is imported outside the managed venv (e.g. bare
        # ``python`` on WSL) and litellm is not on sys.path.
        return

    # Suppress print-based diagnostic messages
    litellm.suppress_debug_info = True

    # Suppress all litellm logging to ERROR level
    for logger_name in (
        "LiteLLM",
        "LiteLLM Router",
        "httpx",
        "huggingface_hub",
        "sentence_transformers",
        "transformers",
    ):
        level = logging.WARNING if logger_name == "httpx" else logging.ERROR
        logging.getLogger(logger_name).setLevel(level)

    # Environment variables for litellm internals
    os.environ.setdefault("LITELLM_LOG", "ERROR")
    # Disable hf_xet native bindings (set early in __init__.py too,
    # but reinforce here in case suppress_litellm_noise is called
    # before package __init__ in some import path)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


# ---------------------------------------------------------------------------
# API key / model helpers
# ---------------------------------------------------------------------------


def get_api_key() -> str:
    """Get OpenRouter API key from environment.

    Raises:
        ValueError: If OPENROUTER_API_KEY_ITER_CODEX is not set.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY_ITER_CODEX")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY_ITER_CODEX not set. Add to .env or export."
        )
    return api_key


def get_api_key_for_service(service: str) -> str:
    """Get OpenRouter API key, with per-service override support.

    Checks OPENROUTER_API_KEY_<SERVICE_UPPER> first (hyphens → underscores),
    then falls back to OPENROUTER_API_KEY_ITER_CODEX.

    Examples:
        service="facility-discovery" → checks OPENROUTER_API_KEY_FACILITY_DISCOVERY
        service="standard-names" → checks OPENROUTER_API_KEY_STANDARD_NAMES
        service="untagged" → checks OPENROUTER_API_KEY_UNTAGGED (unlikely set)
    """
    return get_api_key_for_service_with_source(service)[0]


def get_api_key_for_service_with_source(service: str) -> tuple[str, str]:
    """Return a service credential and its non-secret registry identity."""
    if service and service != "untagged":
        env_var = f"OPENROUTER_API_KEY_{service.upper().replace('-', '_')}"
        per_service_key = os.environ.get(env_var)
        if per_service_key:
            return per_service_key, env_var
    return get_api_key(), "OPENROUTER_API_KEY_ITER_CODEX"


_LOCAL_MODEL_PREFIXES = (
    "ollama/",
    "local/",
    "hosted_vllm/",
    "openai/localhost",
)

# Model prefixes served by the dedicated OpenAI-compatible local client and
# its chat template. A strict subset of _LOCAL_MODEL_PREFIXES: ``ollama/`` and
# ``openai/localhost`` route through litellm, so keeping this narrower set
# distinct avoids silently rerouting them when the two meanings are read as
# one. Declared beside the parent set so the relationship stays visible.
_LOCAL_CLIENT_MODEL_PREFIXES = (
    "local/",
    "hosted_vllm/",
)


def _is_local_client_model(model: str) -> bool:
    """True if ``model`` is served by the dedicated local OpenAI-compatible client."""
    return any(model.startswith(p) for p in _LOCAL_CLIENT_MODEL_PREFIXES)


def ensure_model_prefix(model: str) -> str:
    """Ensure model ID has the correct provider prefix for LiteLLM routing.

    OpenRouter models get the ``openrouter/`` prefix to preserve
    ``cache_control`` blocks. Local models are passed
    through without modification.
    """
    if any(model.startswith(p) for p in _LOCAL_MODEL_PREFIXES):
        return model
    if not model.startswith("openrouter/"):
        return f"openrouter/{model}"
    return model


# ---------------------------------------------------------------------------
# JSON schema format — always convert Pydantic models to json_schema dicts
# ---------------------------------------------------------------------------


def _is_pydantic_model(obj: Any) -> bool:
    """Check if obj is a Pydantic BaseModel class (not instance)."""
    try:
        from pydantic import BaseModel

        return isinstance(obj, type) and issubclass(obj, BaseModel)
    except ImportError:
        return False


def _strip_unsupported_schema_props(schema: dict) -> dict:
    """Recursively strip JSON Schema properties unsupported by some providers.

    Anthropic (via Azure/OpenRouter) rejects several JSON Schema features
    in structured output schemas even with ``strict: false``:

    - ``maxItems``, ``minItems``, ``minLength``, ``maxLength``, ``pattern``,
      ``minimum``, ``maximum`` — constraint keywords
    - ``default`` — default value hints
    - ``title`` — auto-generated by Pydantic, adds noise

    We strip them so the schema works across all providers; our Pydantic
    parsing still validates these constraints.
    """
    unsupported = {
        "maxItems",
        "minItems",
        "minLength",
        "maxLength",
        "pattern",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "default",
        "title",
    }
    cleaned: dict = {}
    for key, value in schema.items():
        if key in unsupported:
            continue
        if isinstance(value, dict):
            cleaned[key] = _strip_unsupported_schema_props(value)
        elif isinstance(value, list):
            cleaned[key] = [
                _strip_unsupported_schema_props(item)
                if isinstance(item, dict)
                else item
                for item in value
            ]
        else:
            cleaned[key] = value
    return cleaned


def _to_json_schema_format(model_cls: type) -> dict:
    """Convert a Pydantic model class to a non-strict json_schema format.

    Uses ``strict: false`` so that freeform dicts (``dict[str, str]``)
    are accepted by the API.  Strips provider-unsupported constraints
    (``maxItems``, etc.) — Pydantic parsing validates them instead.
    """
    raw_schema = model_cls.model_json_schema()
    return {
        "type": "json_schema",
        "json_schema": {
            "name": model_cls.__name__,
            "strict": False,
            "schema": _strip_unsupported_schema_props(raw_schema),
        },
    }


# ---------------------------------------------------------------------------
# Tolerant batch-wrapper coercion
# ---------------------------------------------------------------------------


def _wrapper_field(response_model: type) -> tuple[str, type] | None:
    """Return ``(field_name, inner_model)`` if *response_model* is a wrapper.

    A "wrapper" model is a Pydantic model with EXACTLY ONE required field
    whose annotation is ``list[InnerModel]`` for some Pydantic ``InnerModel``.
    Optional additional fields (defaults / ``default_factory``) are allowed —
    the rule is exactly one *required* list-of-model field.

    Returns ``None`` for non-wrappers (single objects, multi-required-field
    models, or list fields whose element type is not a Pydantic model).
    """
    if not _is_pydantic_model(response_model):
        return None
    required = [
        (name, field)
        for name, field in response_model.model_fields.items()
        if field.is_required()
    ]
    if len(required) != 1:
        return None
    name, field = required[0]
    annotation = field.annotation
    if get_origin(annotation) is not list:
        return None
    args = get_args(annotation)
    if len(args) != 1 or not _is_pydantic_model(args[0]):
        return None
    return name, args[0]


def _coerce_to_wrapper(raw: Any, response_model: type) -> BaseModel | None:
    """Coerce a bare inner item/list into a single-list-field wrapper model.

    Some models ignore a batch-wrapper schema and return the bare inner
    object (``{...}``) or a bare list (``[{...}, ...]``) instead of
    ``{"<field>": [...]}``. This wraps such payloads when *response_model*
    is a wrapper (see :func:`_wrapper_field`):

    - ``raw`` is a ``dict`` → try ``{field: [raw]}``
    - ``raw`` is a ``list`` → try ``{field: raw}``

    The candidate is re-validated through the wrapper, which enforces that
    the inner items validate as the element model. Returns the validated
    wrapper instance on success, or ``None`` if *response_model* is not a
    wrapper or the payload cannot be coerced.

    Pure and side-effect free (no logging) so it is trivially unit-testable.
    """
    spec = _wrapper_field(response_model)
    if spec is None:
        return None
    field_name, _inner = spec
    if isinstance(raw, dict):
        candidate = {field_name: [raw]}
    elif isinstance(raw, list):
        candidate = {field_name: raw}
    else:
        return None
    try:
        return response_model.model_validate(candidate)
    except ValidationError:
        return None


def _parse_structured_content(
    content: str, response_model: type, model: str
) -> BaseModel:
    """Validate sanitized LLM *content* against *response_model*.

    On a Pydantic ``ValidationError``, attempt tolerant batch-wrapper
    coercion (a model returning a bare inner item/list when a single-list
    -field wrapper was requested) BEFORE surfacing the error. Successful
    coercion logs a DEBUG line and returns the wrapper instance — no retry
    is consumed.

    If the content is not valid JSON, or coercion does not apply / fails,
    the original ``ValidationError`` is re-raised so the existing retry
    behaviour in the caller is preserved unchanged.
    """
    try:
        return response_model.model_validate_json(content)
    except ValidationError as exc:
        try:
            raw = json.loads(content)
        except ValueError:
            # Not valid JSON at all (e.g. truncated) — coercion can't help.
            raise exc from None
        coerced = _coerce_to_wrapper(raw, response_model)
        if coerced is None:
            raise
        field_name = _wrapper_field(response_model)[0]  # type: ignore[index]
        logger.debug(
            "coerced bare item(s) into %s.%s for model %s",
            response_model.__name__,
            field_name,
            model,
        )
        return coerced


# ---------------------------------------------------------------------------
# Retry / cost helpers
# ---------------------------------------------------------------------------


def fault_text(fault: BaseException) -> str:
    """Describe a fault for a log line or a record, never as an empty string.

    An exception raised with a bare message — an HTTP read timeout, for
    instance — would otherwise render as nothing after a fault label, leaving
    a log line and a recorded reason that cannot be told from a missing value.
    The exception's own type and its ``repr`` stand in whenever the message
    carries nothing, so a fault is always identifiable from what was written.
    """
    message = str(fault).strip()
    if message:
        return message
    return f"{type(fault).__name__}: {fault!r}"


def _is_retryable(error_msg: str) -> bool:
    """Check if an error message indicates a retryable condition.

    Non-retryable patterns (e.g. vocab-gap validation) take priority over
    retryable patterns so that deterministic failures short-circuit early.
    """
    msg_lower = error_msg.lower()
    if any(pattern in msg_lower for pattern in NON_RETRYABLE_PATTERNS):
        return False
    return any(pattern in msg_lower for pattern in RETRYABLE_PATTERNS)


# Substrings identifying an upstream provider rate-limit (HTTP 429). Matched
# case-insensitively. Kept narrow (unlike the broad "rate" retryable token) so
# only genuine 429s trigger global concurrency pullback — a transient timeout or
# JSON error must not shrink the fleet's ceiling.
_RATE_LIMIT_PATTERNS = frozenset(
    {
        "429",
        "rate limit",
        "rate-limit",
        "ratelimit",
        "too many requests",
    }
)


def _is_rate_limited(error_msg: str) -> bool:
    """Return True if *error_msg* looks like an upstream 429 rate-limit.

    litellm surfaces OpenRouter throttling as ``RateLimitError`` whose message
    carries "Provider returned error" with code 429 / "rate-limited upstream".
    """
    msg_lower = error_msg.lower()
    return any(pattern in msg_lower for pattern in _RATE_LIMIT_PATTERNS)


# ---------------------------------------------------------------------------
# LLM-activity heartbeat (observability)
# ---------------------------------------------------------------------------
# A long campaign (12h+) of async LLM calls is otherwise a black box: with the
# governor pulling concurrency back on 429s, "slow" and "hung" look identical
# from the outside. This module tracks fleet-wide call activity and a lazily
# started background task logs a periodic snapshot, escalating to a WARNING when
# work is in flight but nothing is completing (a provider or governor stall).

# Warn when calls are in flight but none have completed for this many seconds.
_HEARTBEAT_STALL_SECONDS = 120.0


class _ActivityState:
    """Process-wide counters for in-flight LLM structured calls.

    All mutations are synchronous and run on the single event-loop thread, so
    plain field updates are atomic with respect to other coroutines. ``time_fn``
    is injectable for deterministic tests.
    """

    def __init__(self, time_fn: Callable[[], float] = time.monotonic) -> None:
        self._time_fn = time_fn
        self.started = 0
        self.completed = 0
        self.failed = 0
        self.in_flight = 0
        self.spend_usd = 0.0
        # Stall clock: time of the last completion, or — while a burst is
        # running before its first completion — the moment the burst began.
        self.last_completion_monotonic: float | None = None

    def record_started(self) -> None:
        # A fresh burst (in_flight 0 → 1) restarts the stall clock so an idle
        # gap since the previous completion is not mistaken for a stall.
        if self.in_flight == 0:
            self.last_completion_monotonic = self._time_fn()
        self.started += 1
        self.in_flight += 1

    def add_spend(self, usd: float) -> None:
        self.spend_usd += usd

    def record_completed(self) -> None:
        self.completed += 1
        self.in_flight = max(0, self.in_flight - 1)
        self.last_completion_monotonic = self._time_fn()

    def record_failed(self) -> None:
        self.failed += 1
        self.in_flight = max(0, self.in_flight - 1)

    def snapshot(self) -> dict[str, Any]:
        return {
            "started": self.started,
            "completed": self.completed,
            "failed": self.failed,
            "in_flight": self.in_flight,
            "spend_usd": round(self.spend_usd, 4),
            "last_completion_monotonic": self.last_completion_monotonic,
        }


_ACTIVITY = _ActivityState()
_HEARTBEAT_TASK: asyncio.Task[None] | None = None


def heartbeat_snapshot() -> dict[str, Any]:
    """Return a copy of the current LLM-activity counters (for callers/tests)."""
    return _ACTIVITY.snapshot()


def _heartbeat_should_warn(
    snap: dict[str, Any],
    now: float,
    stall_seconds: float = _HEARTBEAT_STALL_SECONDS,
) -> bool:
    """True if work is in flight but nothing has completed for *stall_seconds*."""
    if snap["in_flight"] <= 0:
        return False
    last = snap["last_completion_monotonic"]
    if last is None:
        return False
    return (now - last) >= stall_seconds


def _heartbeat_material_change(
    *,
    prev_busy: bool,
    busy: bool,
    prev_failed: int,
    failed: int,
    prev_ceiling: float | None,
    ceiling: float,
    stalling: bool,
) -> bool:
    """True when the fleet's state moved enough to warrant dense sampling again.

    A "material change" is a fresh burst (idle→busy), a new failure, a
    governor-ceiling move (throttle up or down), or an active stall. Any of
    these snaps the adaptive cadence back to the base interval so the
    interesting stretch is sampled at full rate rather than deep in backoff.
    ``NaN`` ceilings (governor read failed) never count as a move — ``x != x``
    is only true for NaN, so both-non-NaN-and-different is required.
    """
    if busy and not prev_busy:
        return True
    if failed > prev_failed:
        return True
    if stalling:
        return True
    if (
        prev_ceiling is not None
        and prev_ceiling == prev_ceiling  # not NaN
        and ceiling == ceiling  # not NaN
        and ceiling != prev_ceiling
    ):
        return True
    return False


def _advance_cadence(
    interval: float,
    beat: int,
    *,
    changed: bool,
    base: float,
    factor: float,
    cap: float,
    fast_beats: int,
) -> tuple[float, int]:
    """Return ``(next_interval, next_beat_index)`` for one busy heartbeat tick.

    The first ``fast_beats`` beats after a (re)start fire at ``base`` — the
    ramp; thereafter each quiet beat multiplies the interval by ``factor`` up to
    ``cap`` — the settle backoff. A material ``changed`` restarts the ramp, so
    the cadence re-densifies whenever the run gets interesting again.
    """
    beat = 1 if changed else beat + 1
    if beat <= fast_beats:
        return base, beat
    return min(interval * factor, cap), beat


def _log_heartbeat(
    snap: dict[str, Any], since: float | None, ceiling: float, next_desc: str
) -> None:
    logger.info(
        "LLM heartbeat: in_flight=%d started=%d completed=%d failed=%d "
        "spend=$%.4f since_completion=%s ceiling=%s next_beat=%s",
        snap["in_flight"],
        snap["started"],
        snap["completed"],
        snap["failed"],
        snap["spend_usd"],
        "n/a" if since is None else f"{since:.0f}s",
        ceiling,
        next_desc,
    )


async def _heartbeat_loop(
    base_interval: float,
    *,
    max_interval: float | None = None,
    fast_beats: int | None = None,
    backoff_factor: float | None = None,
) -> None:
    """Periodically log LLM-activity with an adaptive, self-advertising cadence.

    A 12h campaign should not drown its own log once it settles, yet must be
    sampled densely while volatile. So the cadence is dense at the start and
    after any material change, and relaxes geometrically as the run steadies:

    * the first ``fast_beats`` beats fire at ``base_interval`` (the ramp);
    * each quiet beat thereafter multiplies the interval by ``backoff_factor``
      up to ``max_interval`` (the settle backoff);
    * a material change — fresh burst, new failure, governor-ceiling move, or an
      active stall — snaps the cadence back to ``base_interval``.

    Every line advertises ``next_beat=in <secs>`` so a reader can tell "settled"
    (silence shorter than the advertised gap) from "hung" (silence past it).
    When the fleet goes idle the loop emits one final ``next_beat=idle`` trailer
    beat and stops; the next LLM call re-arms it via
    ``_heartbeat_ensure_started()``, restarting the fast ramp.
    """
    if max_interval is None:
        max_interval = _heartbeat_max_interval()
    if fast_beats is None:
        fast_beats = _heartbeat_fast_beats()
    if backoff_factor is None:
        backoff_factor = _heartbeat_backoff_factor()

    interval = base_interval
    beat = 0
    idle_ticks = 0
    prev_failed = 0
    prev_ceiling: float | None = None
    prev_busy = False
    while True:
        await asyncio.sleep(interval)
        snap = _ACTIVITY.snapshot()
        now = _ACTIVITY._time_fn()
        last = snap["last_completion_monotonic"]
        since = None if last is None else now - last
        try:
            ceiling = get_rate_governor().effective_ceiling()
        except Exception:  # pragma: no cover - governor must never break logging
            ceiling = float("nan")

        busy = snap["in_flight"] > 0
        if not busy:
            # One base-interval re-check confirms a settle before the trailer,
            # so a momentary lull between batches does not stop the heartbeat.
            idle_ticks += 1
            trailer = idle_ticks >= 2
            _log_heartbeat(
                snap, since, ceiling, "idle" if trailer else f"in {base_interval:.0f}s"
            )
            if trailer:
                return
            interval = base_interval
            beat = 0
            prev_busy = False
            continue

        idle_ticks = 0
        stalling = _heartbeat_should_warn(snap, now)
        changed = _heartbeat_material_change(
            prev_busy=prev_busy,
            busy=busy,
            prev_failed=prev_failed,
            failed=snap["failed"],
            prev_ceiling=prev_ceiling,
            ceiling=ceiling,
            stalling=stalling,
        )
        interval, beat = _advance_cadence(
            interval,
            beat,
            changed=changed,
            base=base_interval,
            factor=backoff_factor,
            cap=max_interval,
            fast_beats=fast_beats,
        )
        _log_heartbeat(snap, since, ceiling, f"in {interval:.0f}s")
        if stalling:
            logger.warning(
                "LLM possible stall: %d call(s) in flight, no completion for "
                "%.0fs — provider or governor",
                snap["in_flight"],
                since if since is not None else 0.0,
            )
        prev_failed = snap["failed"]
        prev_ceiling = ceiling
        prev_busy = True


def _heartbeat_ensure_started() -> None:
    """Lazily start the heartbeat task; idempotent and loop-safe.

    No-op when the heartbeat is disabled (interval 0), when there is no running
    event loop, or when a heartbeat task is already running.
    """
    interval = _heartbeat_interval()
    if interval <= 0:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    global _HEARTBEAT_TASK
    if _HEARTBEAT_TASK is not None and not _HEARTBEAT_TASK.done():
        return
    _HEARTBEAT_TASK = loop.create_task(_heartbeat_loop(interval))


def _heartbeat_interval() -> float:
    from iter_codex.settings import get_llm_heartbeat_interval

    return get_llm_heartbeat_interval()


def _heartbeat_max_interval() -> float:
    from iter_codex.settings import get_llm_heartbeat_max_interval

    return get_llm_heartbeat_max_interval()


def _heartbeat_fast_beats() -> int:
    from iter_codex.settings import get_llm_heartbeat_fast_beats

    return get_llm_heartbeat_fast_beats()


def _heartbeat_backoff_factor() -> float:
    from iter_codex.settings import get_llm_heartbeat_backoff_factor

    return get_llm_heartbeat_backoff_factor()


def _finish_reason(response: Any) -> str | None:
    """Return ``choices[0].finish_reason`` from an LLM response, if present.

    Shape-compatible with both the litellm response object and the OpenAI SDK
    response returned by the local-endpoint client. Returns ``None`` when the
    field is absent so callers can treat "unknown" distinctly from "length".
    """
    try:
        return response.choices[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        return None


def _reject_unusable_reply(response: Any, content: str | None) -> None:
    """Raise :class:`EmptyResponseError` when a reply carries no usable content.

    A reply is unusable when it has no content at all, or when the engine
    aborted generation (``finish_reason='abort'``) — an aborted reply's content
    is a truncated prefix, not an answer, so the structured loops must retry
    rather than hand the prefix to the JSON parser. Every structured loop calls
    this in place of an ``if not content`` guard so the abort cause reaches the
    same retry path. An abort does not grow the token budget: that stays keyed
    on ``finish_reason == 'length'`` at the callers.
    """
    finish_reason = _finish_reason(response)
    if not content or finish_reason == "abort":
        raise EmptyResponseError(finish_reason)


# Multiplier applied to the request's max_tokens when an empty-content response
# was caused by completion-budget exhaustion (finish_reason='length'). The next
# retry gets more headroom so reasoning + the JSON answer both fit.
_LENGTH_RETRY_TOKEN_MULTIPLIER = 2
# Ceiling for the bumped budget. Must stay ABOVE the base local-endpoint cap
# (131072) so a rare length-exhaustion at the base budget can still grow, yet
# well inside the served 1,048,576-token context (leaving room for the prompt).
# 262144 is one quarter of the context window.
_LENGTH_RETRY_TOKEN_CAP = 262144


def _bump_max_tokens_for_length(
    kwargs: dict[str, Any], *, output_token_ceiling: int | None = None
) -> int | None:
    """Grow ``kwargs['max_tokens']`` after a length-exhaustion empty response.

    Mutates *kwargs* in place and returns the new budget (or ``None`` when no
    bump was applied because the budget is already at the cap). The grown
    budget lets a reasoning model that exhausted its tokens mid-think finish
    and emit the answer on the next attempt.
    """
    current = kwargs.get("max_tokens")
    if not isinstance(current, int) or current <= 0:
        return None
    ceiling = (
        min(output_token_ceiling, _LENGTH_RETRY_TOKEN_CAP)
        if output_token_ceiling is not None
        else _LENGTH_RETRY_TOKEN_CAP
    )
    if current >= ceiling:
        return None
    bumped = min(current * _LENGTH_RETRY_TOKEN_MULTIPLIER, ceiling)
    kwargs["max_tokens"] = bumped
    return bumped


def _validate_output_token_bound(
    max_tokens: int | None, output_token_ceiling: int | None
) -> None:
    """Require a pre-priced ceiling to bound the initial request as well as retries."""
    if output_token_ceiling is None:
        return
    if (
        not isinstance(output_token_ceiling, int)
        or output_token_ceiling <= 0
        or max_tokens is None
        or max_tokens <= 0
        or max_tokens > output_token_ceiling
    ):
        raise ValueError(
            "output_token_ceiling requires a positive max_tokens value at or "
            "below the ceiling"
        )


def _is_local_model(model_id: str) -> bool:
    """Return True if the model is served locally (zero cost)."""
    return any(model_id.startswith(p) for p in _LOCAL_MODEL_PREFIXES)


def extract_cost(response: Any, *, model: str | None = None) -> float:
    """Extract actual LLM cost from a LiteLLM response.

    Priority:
    1. Local models (local/, hosted_vllm/, ollama/) → always 0.0
    2. OpenRouter response_cost from _hidden_params (most accurate)
    3. Fallback: Claude Sonnet rates ($3/$15 per 1M tokens)

    Args:
        response: LiteLLM completion response object
        model: Model identifier used in the request.  When provided,
            local models short-circuit to zero cost.

    Returns:
        Cost in USD.
    """
    # Local/self-hosted models are free at point of use.
    resp_model = model or getattr(response, "model", "") or ""
    if _is_local_model(resp_model):
        return 0.0

    if hasattr(response, "_hidden_params"):
        cost = response._hidden_params.get("response_cost")
        if cost is not None:
            return float(cost)

    usage = getattr(response, "usage", None)
    if usage:
        input_tokens = usage.prompt_tokens or 0
        output_tokens = usage.completion_tokens or 0
        return (input_tokens * 3 + output_tokens * 15) / 1_000_000
    return 0.0


def _extract_cache_fields(ptd: Any) -> tuple[int, int]:
    """Extract cache read/write token counts from prompt_tokens_details.

    Different providers use different field names:
    - litellm formal: ``cache_creation_tokens`` (None by default)
    - OpenRouter extra: ``cache_write_tokens``
    - Both use: ``cached_tokens`` for reads

    Returns ``(cached_read, cache_write)`` with 0 defaults.
    """
    if ptd is None:
        return 0, 0
    cached = getattr(ptd, "cached_tokens", 0) or 0
    # Check both litellm formal field and OpenRouter's extra field
    cache_write = getattr(ptd, "cache_creation_tokens", 0) or 0
    if cache_write == 0:
        cache_write = getattr(ptd, "cache_write_tokens", 0) or 0
    return cached, cache_write


def _log_cache_metrics(response: Any, model: str) -> None:
    """Log prompt cache hit/miss metrics from LLM response usage.

    Providers report cached token counts in ``usage.prompt_tokens_details``.
    This logs at DEBUG level for post-hoc analysis of cache effectiveness
    via the auto-rotating CLI log files.
    """
    usage = getattr(response, "usage", None)
    if not usage:
        return
    ptd = getattr(usage, "prompt_tokens_details", None)
    cached, cache_write = _extract_cache_fields(ptd)
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    cost = extract_cost(response, model=model)

    if cached > 0:
        pct = cached / prompt * 100 if prompt > 0 else 0
        logger.debug(
            "LLM cache HIT: %d/%d prompt tokens cached (%.0f%%), "
            "completion=%d, cost=$%.4f, model=%s",
            cached,
            prompt,
            pct,
            completion,
            cost,
            model,
        )
    elif cache_write > 0:
        logger.debug(
            "LLM cache WRITE: %d tokens written, prompt=%d, "
            "completion=%d, cost=$%.4f, model=%s",
            cache_write,
            prompt,
            completion,
            cost,
            model,
        )
    else:
        logger.debug(
            "LLM cache MISS: prompt=%d, completion=%d, cost=$%.4f, model=%s",
            prompt,
            completion,
            cost,
            model,
        )


def extract_cache_tokens(response: Any) -> tuple[int, int]:
    """Extract prompt-cache token counts from an LLM response.

    Providers (OpenRouter, Anthropic, OpenAI) report cached token counts
    in ``usage.prompt_tokens_details``.  This helper mirrors the extraction
    logic of :func:`_log_cache_metrics` but returns the values instead of
    logging them, so callers can accumulate cache statistics.

    Args:
        response: Raw litellm response object.

    Returns:
        ``(cache_read_tokens, cache_creation_tokens)`` — both default to 0
        when the provider does not report caching information.
    """
    usage = getattr(response, "usage", None)
    if not usage:
        return 0, 0
    ptd = getattr(usage, "prompt_tokens_details", None)
    return _extract_cache_fields(ptd)


def _sanitize_content(content: str) -> str:
    """Sanitize LLM response content for JSON parsing.

    Removes control characters, strips markdown code fences, extracts JSON
    from prose wrappers, and fixes surrogate encoding issues.

    Args:
        content: Raw LLM response content string.

    Returns:
        Cleaned string safe for JSON/Pydantic parsing.
    """
    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    content = re.sub(r"^```(?:json)?\s*\n?", "", content.strip())
    content = re.sub(r"\n?```\s*$", "", content)

    # Extract JSON from prose wrappers — LLMs sometimes "think aloud" before
    # or after the JSON object (e.g. "Looking at these paths...\n{...}")
    stripped = content.strip()
    if stripped and stripped[0] not in ("{", "["):
        json_start = _find_json_start(stripped)
        if json_start >= 0:
            content = _extract_balanced_json(stripped, json_start)

    # Remove control characters
    content = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", content)

    # Fix surrogate encoding issues
    content = content.encode("utf-8", errors="surrogateescape").decode(
        "utf-8", errors="replace"
    )
    return content


def _find_json_start(text: str) -> int:
    """Find the start of a JSON object or array in text.

    Looks for ``{`` or ``[`` that is likely the start of a JSON value,
    skipping occurrences inside obvious prose (e.g. ``{variable}``
    template markers).
    """
    for i, ch in enumerate(text):
        if ch == "{":
            # Skip Jinja/template-like markers: single word in braces
            # e.g. {variable} but not {"key": ...}
            rest = text[i + 1 : i + 50]
            if rest.lstrip().startswith('"') or rest.lstrip().startswith("'"):
                return i
            # Also accept if it looks like the start of JSON with newlines
            if "\n" in text[i : i + 200]:
                return i
            # Fallback: accept any { that's followed by another { or "
            for ch2 in rest:
                if ch2 in ('"', "'", "{", "["):
                    return i
                if ch2 in (" ", "\t", "\n", "\r"):
                    continue
                break
        elif ch == "[":
            return i
    return -1


def _extract_balanced_json(text: str, start: int) -> str:
    """Extract a balanced JSON object/array starting at *start*.

    Uses a simple brace/bracket counter that respects JSON strings
    (skipping escaped characters inside double quotes).
    Falls back to ``text[start:]`` if no balanced close is found.
    """
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_string = False
    i = start
    while i < len(text):
        ch = text[i]
        if in_string:
            if ch == "\\" and i + 1 < len(text):
                i += 2  # skip escaped char
                continue
            if ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        i += 1
    # No balanced close found — return from start to end
    return text[start:]


# ---------------------------------------------------------------------------
# Prompt caching (data-driven from config/prompt_caching.yaml)
# ---------------------------------------------------------------------------

_PROMPT_CACHING_CONFIG = (
    Path(__file__).resolve().parents[2] / "config" / "prompt_caching.yaml"
)


@lru_cache(maxsize=1)
def _cache_control_patterns() -> tuple[str, ...]:
    """Match patterns for providers needing explicit cache_control breakpoints."""
    with _PROMPT_CACHING_CONFIG.open() as f:
        config = yaml.safe_load(f)
    patterns: list[str] = []
    for provider in config.get("providers", {}).values():
        patterns.extend(provider.get("match", []))
    return tuple(patterns)


def _supports_cache_control(model: str) -> bool:
    """Check if a model needs explicit cache_control breakpoints."""
    model_lower = model.lower()
    return any(p in model_lower for p in _cache_control_patterns())


def inject_cache_control(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add cache_control breakpoints to system messages for prompt caching.

    Converts the last system message's content to a content-block list
    with ``cache_control: {"type": "ephemeral"}`` on the last block.
    Provider support is configured in ``config/prompt_caching.yaml``.

    The default 5-minute ``ephemeral`` TTL is optimal for discovery
    workers that fire calls every 1-3 seconds, keeping the cache warm
    continuously throughout a CLI run.

    Args:
        messages: Chat messages (not mutated — a shallow copy is returned).

    Returns:
        New message list with cache_control injected on the last system message.
    """
    messages = [m.copy() for m in messages]

    # Walk backwards to find the last system message
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "system":
            content = messages[i]["content"]
            if isinstance(content, str):
                messages[i]["content"] = [
                    {
                        "type": "text",
                        "text": content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]
            elif isinstance(content, list) and content:
                # Already in block format — add cache_control to last block
                content = [block.copy() for block in content]
                content[-1]["cache_control"] = {"type": "ephemeral"}
                messages[i]["content"] = content
            break

    return messages


# Instruction appended to satisfy providers that require the literal word
# "json" in the prompt before honouring a response_format / json_schema
# request (Alibaba Dashscope, which backs qwen, rejects the call otherwise:
# "'messages' must contain the word 'json' in some form, to use
# 'response_format'"). Harmless for every other provider — they already
# receive the schema and ignore the extra sentence.
_JSON_INSTRUCTION = "Respond with a single valid JSON object."


def _message_text(content: Any) -> str:
    """Flatten a message ``content`` field to plain text for substring scans.

    Handles both the plain-string form and the list-of-content-block form
    (each block a dict carrying a ``text`` key, optionally with
    ``cache_control``). Non-text blocks contribute nothing.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(block.get("text", "")) for block in content if isinstance(block, dict)
        )
    return ""


def _messages_mention_json(messages: list[dict[str, Any]]) -> bool:
    """Return True if any message's text already contains "json" (case-insensitive)."""
    return any("json" in _message_text(m.get("content")).lower() for m in messages)


def _ensure_json_in_messages(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Ensure the word "json" appears in *messages* for response_format calls.

    Some providers (Dashscope/qwen) hard-reject a ``response_format`` /
    json_schema request unless the literal word "json" is present in the
    prompt. This appends a minimal JSON instruction so the guard passes,
    while remaining:

    - **Idempotent** — a no-op when "json" is already present anywhere in
      the system/user text (many prompts already mention JSON).
    - **Cache-safe** — appends to the existing text of the last system
      message rather than adding a new uncached message, preserving any
      ``cache_control`` breakpoint prefix. The append targets the LAST text
      block (where ``inject_cache_control`` places the breakpoint), keeping
      the cacheable prefix byte-identical.
    - **Provider-agnostic** — every other provider already gets the schema
      and treats the extra sentence as harmless guidance.

    When no system message exists, one is prepended carrying the
    instruction. The input list is not mutated — a shallow copy is returned.
    """
    if not messages or _messages_mention_json(messages):
        return messages

    messages = [m.copy() for m in messages]

    # Append to the last system message to preserve any cache_control prefix.
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") != "system":
            continue
        content = messages[i]["content"]
        if isinstance(content, str):
            sep = "" if content.endswith(("\n", " ")) or not content else " "
            messages[i]["content"] = f"{content}{sep}{_JSON_INSTRUCTION}"
        elif isinstance(content, list) and content:
            # Append to the last text block, keeping its cache_control intact.
            content = [block.copy() for block in content]
            for j in range(len(content) - 1, -1, -1):
                block = content[j]
                if isinstance(block, dict) and "text" in block:
                    text = str(block["text"])
                    sep = "" if text.endswith(("\n", " ")) or not text else " "
                    block["text"] = f"{text}{sep}{_JSON_INSTRUCTION}"
                    break
            else:
                # No text block to append to — add a fresh text block.
                content.append({"type": "text", "text": _JSON_INSTRUCTION})
            messages[i]["content"] = content
        else:
            # Empty/None content — set the instruction directly.
            messages[i]["content"] = _JSON_INSTRUCTION
        return messages

    # No system message — prepend one carrying the instruction.
    return [{"role": "system", "content": _JSON_INSTRUCTION}, *messages]


def _service_headers(service: str) -> dict[str, str]:
    """OpenRouter dashboard headers identifying the calling service.

    The ``X-Title`` names the service on the OpenRouter dashboard and the
    ``HTTP-Referer`` attributes the traffic. Defined once here so the chat
    (``_build_kwargs``) and decisions callers share a single definition.
    """
    return {
        "X-Title": "iter-codex:" + service,
        "HTTP-Referer": "https://github.com/iterorganization/iter-codex",
    }


def _build_kwargs(
    model: str,
    api_key: str,
    messages: list[dict[str, Any]],
    response_format: type[BaseModel] | None,
    max_tokens: int | None,
    temperature: float | None,
    timeout: int | None,
    *,
    seed: int | None = None,
    service: str = "untagged",
    api_base: str | None = None,
    api_key_override: str | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Build litellm completion kwargs with model-aware defaults.

    An explicit or registered *api_base* routes directly to a self-hosted
    endpoint. Other chat models call OpenRouter directly.

    When max_tokens or timeout are not explicitly set, uses
    model-family defaults from MODEL_TOKEN_LIMITS.
    """
    from iter_codex.settings import get_model_endpoint

    limits = get_model_limits(model)

    # Auto-resolve endpoint from the model registry if not explicitly passed
    if not api_base:
        endpoint = get_model_endpoint(model)
        if endpoint:
            api_base = endpoint["api_base"]
            if not api_key_override and endpoint.get("api_key_env"):
                api_key_override = os.getenv(endpoint["api_key_env"])

    # ── Per-section endpoint override (local/self-hosted models) ──────
    if api_base:
        # The endpoint serves the model under its own identifier.
        effective_key = api_key_override or api_key
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": effective_key,
            "api_base": api_base,
            "max_tokens": max_tokens
            if max_tokens is not None
            else limits["max_tokens"],
            "timeout": timeout if timeout is not None else limits["timeout"],
            "messages": messages,
        }
        logger.debug(
            "Direct endpoint for %s → %s",
            model,
            api_base,
        )
    else:
        if model.startswith(("local/", "hosted_vllm/")):
            raise ValueError(f"Local model {model!r} requires a configured endpoint")
        if _supports_cache_control(model):
            messages = inject_cache_control(messages)
        kwargs = {
            "model": ensure_model_prefix(model),
            "api_key": get_api_key_for_service(service)
            if os.getenv("OPENROUTER_API_KEY_ITER_CODEX")
            or os.getenv(f"OPENROUTER_API_KEY_{service.upper().replace('-', '_')}")
            else api_key,
            "max_tokens": max_tokens
            if max_tokens is not None
            else limits["max_tokens"],
            "timeout": timeout if timeout is not None else limits["timeout"],
            "messages": messages,
        }

    if response_format is not None:
        # Always convert Pydantic models to explicit json_schema dicts.
        # Explicit schemas enforce structured output consistently across providers.
        # The explicit schema dict is provider-agnostic; strict=false lets
        # the model use it as guidance while our Pydantic parsing validates.
        if _is_pydantic_model(response_format):
            kwargs["response_format"] = _to_json_schema_format(response_format)
        else:
            kwargs["response_format"] = response_format
        # Dashscope (qwen) rejects response_format unless the prompt mentions
        # "json". Inject a minimal instruction on the FINAL messages — covers
        # both endpoint paths and preserves cache_control.
        kwargs["messages"] = _ensure_json_in_messages(kwargs["messages"])
    if temperature is not None:
        # GPT reasoning models reject temperature=0.0; use the provider default.
        if temperature == 0.0 and re.search(r"gpt-[56](?:\.|-|$)", model):
            logger.debug("Clamping temperature=0.0 for GPT model %s", model)
        else:
            kwargs["temperature"] = temperature
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer or None")
        kwargs["seed"] = seed

    # Per-service X-Title for OpenRouter dashboard visibility.
    kwargs["extra_headers"] = _service_headers(service)

    kwargs["metadata"] = {
        "service": service,
    }

    # Reasoning-effort passthrough — provider-shaped:
    #
    # * ``local/`` and legacy ``hosted_vllm/`` DeepSeek models:
    #   the local OpenAI-compatible server takes ``chat_template_kwargs`` in the request
    #   body. DeepSeek V4 thinking mode requires
    #   ``{"thinking": true, "reasoning_effort": "high"|"max"}`` — WITHOUT
    #   this the model silently runs in non-think mode, which materially
    #   degrades generation quality.
    # * Everything else: OpenRouter's NATIVE unified field
    #   (``reasoning: {effort: minimal|low|medium|high|xhigh}``) carried in
    #   ``extra_body``, which litellm forwards verbatim. We deliberately avoid
    #   litellm's ``reasoning_effort`` kwarg — its per-provider mapping raises
    #   UnsupportedParamsError for many OpenRouter models. OpenRouter ignores
    #   the field for models without reasoning. None = provider default.
    #
    #   ``"max"`` is a vLLM-only level (DeepSeek V4 thinking mode); OpenRouter's
    #   reasoning.effort enum tops out at ``"xhigh"`` and rejects ``"max"`` with
    #   a 400. Map it so cross-provider callers (e.g. the compose benchmark) can
    #   request ``"max"`` uniformly and get each provider's maximum effort.
    if reasoning_effort is not None:
        extra_body = kwargs.setdefault("extra_body", {})
        if _is_local_client_model(model):
            extra_body["chat_template_kwargs"] = {
                "thinking": True,
                "reasoning_effort": reasoning_effort,
            }
        else:
            or_effort = "xhigh" if reasoning_effort == "max" else reasoning_effort
            extra_body["reasoning"] = {"effort": or_effort}

    if service == "standard-names" and not _is_local_model(model):
        from iter_codex.core.provider_attempts import text_request_tokens

        if api_base:
            raise ProviderPricingUnbounded(
                "paid Standard Names calls require direct OpenRouter routing "
                "with an enforceable max_price"
            )
        extra_body = kwargs.setdefault("extra_body", {})
        extra_body["provider"] = {
            "max_price": get_openrouter_max_price(
                model, input_tokens=text_request_tokens(kwargs)
            )
        }

    return kwargs


# ---------------------------------------------------------------------------
# Structured output: call + parse in shared retry loop
# ---------------------------------------------------------------------------


def call_llm_structured(
    model: str,
    messages: list[dict[str, Any]],
    response_model: type[BaseModel],
    *,
    max_tokens: int | None = None,
    output_token_ceiling: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    timeout: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    service: str = "untagged",
    reasoning_effort: str | None = None,
) -> LLMResult:
    """Call LLM and parse structured output, retrying on both API and parse errors.

    Wraps the LLM call and Pydantic parsing in a single retry loop so that
    truncated JSON or validation errors trigger a fresh attempt. Cost is
    accumulated across retries since API calls are billed regardless.

    This pattern was proven in the wiki scoring pipeline and is shared
    across all discovery domains.

    Args:
        model: Model identifier (e.g., "openrouter/google/gemini-3.8-flash").
        messages: Chat messages [{"role": ..., "content": ...}].
        response_model: Pydantic model for structured output parsing.
        max_tokens: Max output tokens (None = model-family default).
        output_token_ceiling: Immutable retry ceiling for a pre-priced request.
            Legacy callers leave this unset and retain adaptive length retries.
        temperature: Sampling temperature (None = model default).
        seed: Provider request seed (None omits the field entirely).
        timeout: Request timeout seconds (None = model-family default).
        max_retries: Maximum retry attempts.
        retry_base_delay: Base delay for exponential backoff (seconds).

    Returns:
        :class:`LLMResult` — backward-compatible with 3-tuple unpacking
        ``(parsed_model, total_cost_usd, total_tokens)`` and also carries
        ``cache_read_tokens`` / ``cache_creation_tokens``.

    Raises:
        ValueError: If response parsing fails after all retries.
        Exception: Non-retryable errors from LLM provider.
    """
    import litellm

    suppress_litellm_noise()
    _validate_output_token_bound(max_tokens, output_token_ceiling)

    api_key = get_api_key()
    kwargs = _build_kwargs(
        model,
        api_key,
        messages,
        response_model,
        max_tokens,
        temperature,
        timeout,
        seed=seed,
        service=service,
        reasoning_effort=reasoning_effort,
    )

    last_error: Exception | None = None
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_read = 0
    total_cache_creation = 0
    response_count = 0

    # Local endpoints bypass litellm's provider dispatch (which rejects the
    # local/ provider) and use the dedicated synchronous client, so a local
    # model reaches the same isolated connection pool the async path uses.
    # Detected by the api_base _build_kwargs already resolved for local models.
    _use_local = _is_local_client_model(model) and _is_local_api_base(
        kwargs.get("api_base")
    )

    for attempt in range(max_retries):
        try:
            response = provider_call(
                kwargs,
                lambda: (
                    _completion_local(kwargs)
                    if _use_local
                    else litellm.completion(**kwargs)
                ),
            )
            total_cost += extract_cost(response, model=model)
            input_tokens = response.usage.prompt_tokens or 0
            output_tokens = response.usage.completion_tokens or 0
            cache_read, cache_creation = extract_cache_tokens(response)
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            total_cache_read += cache_read
            total_cache_creation += cache_creation
            response_count += 1
            _log_cache_metrics(response, model)

            # Parse response content through Pydantic
            content = response.choices[0].message.content
            _reject_unusable_reply(response, content)

            content = _sanitize_content(content)
            parsed = _parse_structured_content(content, response_model, model)

            return LLMResult(
                parsed,
                total_cost,
                total_input_tokens + total_output_tokens,
                total_cache_read,
                total_cache_creation,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                response_count=response_count,
                raw_response_json=parsed.model_dump_json(),
            )

        except Exception as e:
            last_error = e
            error_msg = str(e)
            if _is_budget_exhausted(error_msg):
                raise ProviderBudgetExhausted(
                    f"LLM provider budget exhausted: {error_msg[:200]}",
                    cost=total_cost,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    cache_read_tokens=total_cache_read,
                    cache_creation_tokens=total_cache_creation,
                    response_count=response_count,
                ) from e
            if _is_retryable(error_msg) and attempt < max_retries - 1:
                # Budget-exhaustion empty (reasoning model spent its whole
                # completion budget on thinking): grow the token budget so the
                # retry can finish reasoning AND emit the answer.
                if isinstance(e, EmptyResponseError) and e.finish_reason == "length":
                    bumped = _bump_max_tokens_for_length(
                        kwargs, output_token_ceiling=output_token_ceiling
                    )
                    if bumped is not None:
                        logger.debug(
                            "Empty response (finish_reason=length): raised "
                            "max_tokens to %d for retry",
                            bumped,
                        )
                delay = retry_base_delay * (2**attempt)
                logger.debug(
                    "LLM error (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    error_msg[:100],
                    delay,
                )
                time.sleep(delay)
            elif attempt == max_retries - 1:
                logger.error(
                    "LLM failed after %d attempts: %s",
                    max_retries,
                    error_msg[:200],
                )
                if response_count:
                    raise _structured_call_error(
                        error_msg,
                        cost=total_cost,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cache_read_tokens=total_cache_read,
                        cache_creation_tokens=total_cache_creation,
                        response_count=response_count,
                    ) from e
                raise ValueError(
                    f"LLM failed after {max_retries} attempts: {error_msg[:200]}"
                ) from e
            else:
                if response_count:
                    raise _structured_call_error(
                        error_msg,
                        cost=total_cost,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cache_read_tokens=total_cache_read,
                        cache_creation_tokens=total_cache_creation,
                        response_count=response_count,
                    ) from e
                raise

    raise last_error  # type: ignore[misc]


async def acall_llm_structured(
    model: str,
    messages: list[dict[str, Any]],
    response_model: type[BaseModel],
    *,
    max_tokens: int | None = None,
    output_token_ceiling: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    timeout: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    service: str = "untagged",
    reasoning_effort: str | None = None,
    before_attempt: Callable[[int, int], None] | None = None,
    local_schema_constraint: bool = False,
    local_json_mode: bool = False,
    validation_reask: bool = False,
) -> LLMResult:
    """Async version of call_llm_structured.

    Identical retry+parse semantics using litellm.acompletion() and
    asyncio.sleep() for non-blocking backoff.

    Args:
        model: Model identifier (e.g., "openrouter/google/gemini-3.8-flash").
        messages: Chat messages [{"role": ..., "content": ...}].
        response_model: Pydantic model for structured output parsing.
        max_tokens: Max output tokens (None = model-family default).
        output_token_ceiling: Immutable retry ceiling for a pre-priced request.
            Legacy callers leave this unset and retain adaptive length retries.
        temperature: Sampling temperature (None = model default).
        seed: Provider request seed (None omits the field entirely).
        timeout: Request timeout seconds (None = model-family default).
        max_retries: Maximum retry attempts.
        retry_base_delay: Base delay for exponential backoff (seconds).
        before_attempt: Called as ``(attempt_index, max_output_tokens)``
            immediately before each provider request, with the output
            allowance that request will carry.  Raising aborts the call
            before it reaches the provider, which lets a caller bind each
            attempt's spend to a budget as the allowance escalates.

    Returns:
        :class:`LLMResult` — backward-compatible with 3-tuple unpacking
        ``(parsed_model, total_cost_usd, total_tokens)`` and also carries
        ``cache_read_tokens`` / ``cache_creation_tokens``.

    Raises:
        ValueError: If response parsing fails after all retries.
        Exception: Non-retryable errors from LLM provider.
    """
    import litellm

    suppress_litellm_noise()
    _validate_output_token_bound(max_tokens, output_token_ceiling)

    api_key = get_api_key()
    kwargs = _build_kwargs(
        model,
        api_key,
        messages,
        response_model,
        max_tokens,
        temperature,
        timeout,
        seed=seed,
        service=service,
        reasoning_effort=reasoning_effort,
    )
    if local_schema_constraint:
        if not _is_local_client_model(model):
            raise ValueError("local_schema_constraint requires a local model")
        # The SDK merges extra_body into the request after translating options.
        kwargs.setdefault("extra_body", {})["response_format"] = kwargs[
            "response_format"
        ]
    if local_json_mode:
        if not _is_local_client_model(model) or local_schema_constraint:
            raise ValueError(
                "local_json_mode requires a local model without a schema constraint"
            )
        kwargs.setdefault("extra_body", {})["response_format"] = {"type": "json_object"}
    if validation_reask:
        # One initial request and at most one validation-directed replacement.
        max_retries = 2

    last_error: Exception | None = None
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_read = 0
    total_cache_creation = 0
    response_count = 0

    # Local endpoints bypass litellm's shared connection pool —
    # they use a dedicated, isolated client so free GPU generation is never
    # starved by concurrent slow OpenRouter traffic. Detected by the api_base
    # the routing logic already resolved into kwargs for local models.
    _use_local = _is_local_client_model(model) and _is_local_api_base(
        kwargs.get("api_base")
    )

    # Global AIMD backpressure: every attempt takes a governor slot around the
    # network call so a fleet-wide 429 pulls the shared concurrency ceiling back
    # instead of all replicas hammering the throttled provider. Local calls have
    # their own isolated pool and are never rate-limited, so they run ungoverned.
    governor = None if _use_local else get_rate_governor()

    # Fleet-wide activity accounting for the heartbeat/stall watchdog. One
    # started is paired with exactly one completed (success) or failed (any
    # raise) via the finally below.
    _heartbeat_ensure_started()
    _ACTIVITY.record_started()
    succeeded = False
    try:
        for attempt in range(max_retries):
            if before_attempt is not None:
                try:
                    before_attempt(attempt, int(kwargs.get("max_tokens") or 0))
                except Exception as denial:
                    # Attempts already billed must still reach the caller's
                    # charge site, so a denial after a paid response is
                    # reported as a terminal structured failure carrying the
                    # accumulated telemetry rather than a bare refusal.
                    if response_count:
                        raise _structured_call_error(
                            str(denial),
                            cost=total_cost,
                            input_tokens=total_input_tokens,
                            output_tokens=total_output_tokens,
                            cache_read_tokens=total_cache_read,
                            cache_creation_tokens=total_cache_creation,
                            response_count=response_count,
                        ) from denial
                    raise
            try:
                if _use_local:
                    response = await aprovider_call(
                        kwargs, lambda: _acompletion_local(kwargs)
                    )
                else:
                    async with governor.slot():
                        response = await aprovider_call(
                            kwargs, lambda: litellm.acompletion(**kwargs)
                        )
                    # The call returned without a 429 — probe the ceiling up.
                    governor.record_success()
                cost_delta = extract_cost(response, model=model)
                total_cost += cost_delta
                _ACTIVITY.add_spend(cost_delta)
                input_tokens = response.usage.prompt_tokens or 0
                output_tokens = response.usage.completion_tokens or 0
                cache_read, cache_creation = extract_cache_tokens(response)
                total_input_tokens += input_tokens
                total_output_tokens += output_tokens
                total_cache_read += cache_read
                total_cache_creation += cache_creation
                response_count += 1
                _log_cache_metrics(response, model)

                # Parse response content through Pydantic
                content = response.choices[0].message.content
                _reject_unusable_reply(response, content)

                try:
                    if validation_reask:
                        parsed = response_model.model_validate_json(content)
                    else:
                        content = _sanitize_content(content)
                        parsed = _parse_structured_content(
                            content, response_model, model
                        )
                except ValidationError as validation_error:
                    if not validation_reask or attempt != 0:
                        raise
                    kwargs["messages"] = [
                        *kwargs["messages"],
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": "The response failed validation:\n"
                            + str(validation_error)
                            + "\nReturn one corrected JSON object for the same inputs. "
                            "Use the required field types and enumeration values. "
                            "Do not add fences or commentary.",
                        },
                    ]
                    continue

                _ACTIVITY.record_completed()
                succeeded = True
                return LLMResult(
                    parsed,
                    total_cost,
                    total_input_tokens + total_output_tokens,
                    total_cache_read,
                    total_cache_creation,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    response_count=response_count,
                    raw_response_json=parsed.model_dump_json(),
                )

            except Exception as e:
                last_error = e
                error_msg = str(e)
                if _is_budget_exhausted(error_msg):
                    raise ProviderBudgetExhausted(
                        f"LLM provider budget exhausted: {error_msg[:200]}",
                        cost=total_cost,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cache_read_tokens=total_cache_read,
                        cache_creation_tokens=total_cache_creation,
                        response_count=response_count,
                    ) from e
                # Global concurrency pullback on a provider 429 (independent of
                # the per-call retry/backoff, which still retries this attempt).
                if governor is not None and _is_rate_limited(error_msg):
                    governor.record_rate_limited()
                # A transport fault is decided by its type before its text is
                # read: a dropped connection carries an empty message
                # (``httpx.ReadError``) and a bare connect refusal carries no
                # phrase the patterns match (``httpx.ConnectError``), so
                # substring classification alone gives each of them one
                # attempt. The type set is this module's own, read here rather
                # than restated, so the two seams cannot drift.
                _retryable_fault = isinstance(
                    e, _transient_transport_errors()
                ) or _is_retryable(error_msg)
                if _retryable_fault and attempt < max_retries - 1:
                    # Budget-exhaustion empty (reasoning model spent its whole
                    # completion budget on thinking): grow the token budget so
                    # the retry can finish reasoning AND emit the answer.
                    if (
                        isinstance(e, EmptyResponseError)
                        and e.finish_reason == "length"
                    ):
                        bumped = _bump_max_tokens_for_length(
                            kwargs, output_token_ceiling=output_token_ceiling
                        )
                        if bumped is not None:
                            logger.debug(
                                "Empty response (finish_reason=length): raised "
                                "max_tokens to %d for retry",
                                bumped,
                            )
                    delay = retry_base_delay * (2**attempt)
                    logger.debug(
                        "LLM error (attempt %d/%d): %s. Retrying in %.1fs...",
                        attempt + 1,
                        max_retries,
                        error_msg[:100],
                        delay,
                    )
                    await asyncio.sleep(delay)
                elif attempt == max_retries - 1:
                    logger.error(
                        "LLM failed after %d attempts: %s",
                        max_retries,
                        error_msg[:200],
                    )
                    if response_count:
                        raise _structured_call_error(
                            error_msg,
                            cost=total_cost,
                            input_tokens=total_input_tokens,
                            output_tokens=total_output_tokens,
                            cache_read_tokens=total_cache_read,
                            cache_creation_tokens=total_cache_creation,
                            response_count=response_count,
                        ) from e
                    raise ValueError(
                        f"LLM failed after {max_retries} attempts: {error_msg[:200]}"
                    ) from e
                else:
                    if response_count:
                        raise _structured_call_error(
                            error_msg,
                            cost=total_cost,
                            input_tokens=total_input_tokens,
                            output_tokens=total_output_tokens,
                            cache_read_tokens=total_cache_read,
                            cache_creation_tokens=total_cache_creation,
                            response_count=response_count,
                        ) from e
                    raise

        raise last_error  # type: ignore[misc]
    finally:
        if not succeeded:
            _ACTIVITY.record_failed()


def _typed_response_telemetry(response: Any, *, model: str) -> dict[str, Any]:
    """Extract one response's telemetry or fail with explicit field states."""
    values: dict[str, Any] = {
        "cost": None,
        "input_tokens": None,
        "output_tokens": None,
        "cache_read_tokens": None,
        "cache_creation_tokens": None,
    }
    states = {
        "actual_cost": "unavailable",
        "input_tokens": "unavailable",
        "output_tokens": "unavailable",
        "cached_read_tokens": "unavailable",
        "cached_write_tokens": "unavailable",
    }
    problems: list[str] = []
    if _is_local_model(model):
        values["cost"] = 0.0
        states["actual_cost"] = "valid"
    else:
        try:
            hidden = getattr(response, "_hidden_params", None)
            reported_cost = (
                hidden.get("response_cost") if isinstance(hidden, Mapping) else None
            )
        except Exception as exc:
            hidden = None
            reported_cost = None
            states["actual_cost"] = "invalid"
            problems.append(f"provider response cost cannot be read: {exc}")
        if reported_cost is None and states["actual_cost"] != "invalid":
            problems.append("provider response cost is unavailable")
        elif reported_cost is not None:
            cost = reported_cost
            if (
                isinstance(cost, bool)
                or not isinstance(cost, int | float)
                or not math.isfinite(float(cost))
                or cost < 0
            ):
                states["actual_cost"] = "invalid"
                problems.append("provider response cost is invalid")
            else:
                values["cost"] = float(cost)
                states["actual_cost"] = "valid"

    try:
        usage = getattr(response, "usage", None)
    except Exception as exc:
        usage = None
        problems.append(f"provider usage cannot be read: {exc}")
    for provider_name, result_name, state_name in (
        ("prompt_tokens", "input_tokens", "input_tokens"),
        ("completion_tokens", "output_tokens", "output_tokens"),
    ):
        if usage is None:
            problems.append(f"provider usage is missing {provider_name}")
            continue
        try:
            value = getattr(usage, provider_name)
        except AttributeError:
            problems.append(f"provider usage is missing {provider_name}")
            continue
        except Exception as exc:
            states[state_name] = "invalid"
            problems.append(f"provider usage {provider_name} cannot be read: {exc}")
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            states[state_name] = "invalid"
            problems.append(f"provider usage {provider_name} is invalid")
            continue
        values[result_name] = value
        states[state_name] = "valid"

    try:
        cache_read, cache_creation = extract_cache_tokens(response)
        for value, result_name, state_name in (
            (cache_read, "cache_read_tokens", "cached_read_tokens"),
            (cache_creation, "cache_creation_tokens", "cached_write_tokens"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"provider {result_name} is invalid")
            values[result_name] = value
            states[state_name] = "valid"
    except Exception as exc:
        states["cached_read_tokens"] = "invalid"
        states["cached_write_tokens"] = "invalid"
        problems.append(str(exc))

    if problems:
        raise LLMStructuredCallError(
            "Provider response telemetry is invalid or unavailable: "
            + "; ".join(problems)[:400],
            response_count=1,
            telemetry_states=states,
            telemetry_failure=True,
            **values,
        )
    return values


def _aggregate_typed_telemetry(
    error: LLMStructuredCallError,
    *,
    total_cost: float,
    total_input_tokens: int,
    total_output_tokens: int,
    total_cache_read: int,
    total_cache_creation: int,
    response_count: int,
    attempt_count: int,
) -> LLMStructuredCallError:
    """Bind a malformed response to all telemetry known before it arrived."""

    def known(name: str, prior: int | float) -> int | float | None:
        value = getattr(error, name)
        return prior + value if value is not None else (prior or None)

    return LLMStructuredCallError(
        str(error),
        cost=known("cost", total_cost),
        input_tokens=known("input_tokens", total_input_tokens),
        output_tokens=known("output_tokens", total_output_tokens),
        cache_read_tokens=known("cache_read_tokens", total_cache_read),
        cache_creation_tokens=known("cache_creation_tokens", total_cache_creation),
        response_count=response_count,
        attempt_count=attempt_count,
        telemetry_states={
            **error.telemetry_states,
            "attempt_count": "valid",
            "response_count": "valid",
            "billability": "unavailable",
        },
        telemetry_failure=True,
    )


def _ambiguous_typed_send_error(
    error: BaseException,
    *,
    attempt_count: int,
    response_count: int,
) -> LLMStructuredCallError:
    """Terminate an invocation that may have reached a billable provider."""
    return LLMStructuredCallError(
        f"Provider invocation billability is indeterminate: {str(error)[:200]}",
        cost=None,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        cache_creation_tokens=None,
        response_count=response_count,
        attempt_count=attempt_count,
        telemetry_states={
            "input_tokens": "unavailable",
            "output_tokens": "unavailable",
            "cached_read_tokens": "unavailable",
            "cached_write_tokens": "unavailable",
            "actual_cost": "unavailable",
            "attempt_count": "valid",
            "response_count": "valid",
            "billability": "unavailable",
        },
        telemetry_failure=True,
    )


def _call_frozen_structured_transport(
    request: Any,
    *,
    response_model: type[BaseModel],
    model: str,
    max_attempts: int,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
) -> LLMResult:
    """Send one already-built typed request without rebuilding or mutating it."""
    import litellm

    suppress_litellm_noise()
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_read = 0
    total_cache_creation = 0
    response_count = 0
    attempt_count = 0
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        attempt_count += 1
        try:
            try:
                wire = request._transport_copy()
                response = provider_call(
                    wire, lambda wire=wire: litellm.completion(**wire)
                )
            except ProviderAttemptRefused:
                raise
            except Exception as exc:
                raise _ambiguous_typed_send_error(
                    exc,
                    attempt_count=attempt_count,
                    response_count=response_count,
                ) from exc
            response_count += 1
            try:
                telemetry = _typed_response_telemetry(response, model=model)
            except LLMStructuredCallError as telemetry_error:
                raise _aggregate_typed_telemetry(
                    telemetry_error,
                    total_cost=total_cost,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_cache_read=total_cache_read,
                    total_cache_creation=total_cache_creation,
                    response_count=response_count - 1,
                    attempt_count=attempt_count,
                ) from telemetry_error
            total_cost += telemetry["cost"]
            input_tokens = telemetry["input_tokens"]
            output_tokens = telemetry["output_tokens"]
            cache_read = telemetry["cache_read_tokens"]
            cache_creation = telemetry["cache_creation_tokens"]
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens
            total_cache_read += cache_read
            total_cache_creation += cache_creation
            content = response.choices[0].message.content
            _reject_unusable_reply(response, content)
            parsed = _parse_structured_content(
                _sanitize_content(content), response_model, model
            )
            return LLMResult(
                parsed,
                total_cost,
                total_input_tokens + total_output_tokens,
                total_cache_read,
                total_cache_creation,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                response_count=response_count,
                attempt_count=attempt_count,
                raw_response_json=parsed.model_dump_json(),
            )
        except Exception as exc:
            last_error = exc
            if isinstance(exc, LLMStructuredCallError) and exc.telemetry_failure:
                raise
            message = str(exc)
            if _is_budget_exhausted(message):
                raise ProviderBudgetExhausted(
                    f"LLM provider budget exhausted: {message[:200]}",
                    cost=total_cost,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    cache_read_tokens=total_cache_read,
                    cache_creation_tokens=total_cache_creation,
                    response_count=response_count,
                    attempt_count=attempt_count,
                ) from exc
            if _is_retryable(message) and attempt < max_attempts - 1:
                time.sleep(retry_base_delay * (2**attempt))
                continue
            if response_count:
                raise _structured_call_error(
                    message,
                    cost=total_cost,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    cache_read_tokens=total_cache_read,
                    cache_creation_tokens=total_cache_creation,
                    response_count=response_count,
                    attempt_count=attempt_count,
                ) from exc
            raise
    raise last_error  # type: ignore[misc]


async def _acall_frozen_structured_transport(
    request: Any,
    *,
    response_model: type[BaseModel],
    model: str,
    max_attempts: int,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
) -> LLMResult:
    """Async exact-wire counterpart of :func:`_call_frozen_structured_transport`."""
    import litellm

    suppress_litellm_noise()
    routing_kwargs = request._transport_copy()
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    total_cache_read = 0
    total_cache_creation = 0
    response_count = 0
    attempt_count = 0
    last_error: Exception | None = None
    use_local = _is_local_client_model(model) and _is_local_api_base(
        routing_kwargs.get("api_base")
    )
    governor = None if use_local else get_rate_governor()
    _heartbeat_ensure_started()
    _ACTIVITY.record_started()
    succeeded = False
    try:
        for attempt in range(max_attempts):
            attempt_count += 1
            try:
                try:
                    if use_local:
                        wire = request._transport_copy()
                        response = await aprovider_call(
                            wire, lambda wire=wire: _acompletion_local(wire)
                        )
                    else:
                        async with governor.slot():
                            wire = request._transport_copy()
                            response = await aprovider_call(
                                wire, lambda wire=wire: litellm.acompletion(**wire)
                            )
                        governor.record_success()
                except ProviderAttemptRefused:
                    raise
                except Exception as exc:
                    raise _ambiguous_typed_send_error(
                        exc,
                        attempt_count=attempt_count,
                        response_count=response_count,
                    ) from exc
                response_count += 1
                try:
                    telemetry = _typed_response_telemetry(response, model=model)
                except LLMStructuredCallError as telemetry_error:
                    raise _aggregate_typed_telemetry(
                        telemetry_error,
                        total_cost=total_cost,
                        total_input_tokens=total_input_tokens,
                        total_output_tokens=total_output_tokens,
                        total_cache_read=total_cache_read,
                        total_cache_creation=total_cache_creation,
                        response_count=response_count - 1,
                        attempt_count=attempt_count,
                    ) from telemetry_error
                cost_delta = telemetry["cost"]
                total_cost += cost_delta
                _ACTIVITY.add_spend(cost_delta)
                input_tokens = telemetry["input_tokens"]
                output_tokens = telemetry["output_tokens"]
                cache_read = telemetry["cache_read_tokens"]
                cache_creation = telemetry["cache_creation_tokens"]
                total_input_tokens += input_tokens
                total_output_tokens += output_tokens
                total_cache_read += cache_read
                total_cache_creation += cache_creation
                content = response.choices[0].message.content
                _reject_unusable_reply(response, content)
                parsed = _parse_structured_content(
                    _sanitize_content(content), response_model, model
                )
                _ACTIVITY.record_completed()
                succeeded = True
                return LLMResult(
                    parsed,
                    total_cost,
                    total_input_tokens + total_output_tokens,
                    total_cache_read,
                    total_cache_creation,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    response_count=response_count,
                    attempt_count=attempt_count,
                    raw_response_json=parsed.model_dump_json(),
                )
            except Exception as exc:
                last_error = exc
                if isinstance(exc, LLMStructuredCallError) and exc.telemetry_failure:
                    raise
                message = str(exc)
                if _is_budget_exhausted(message):
                    raise ProviderBudgetExhausted(
                        f"LLM provider budget exhausted: {message[:200]}",
                        cost=total_cost,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cache_read_tokens=total_cache_read,
                        cache_creation_tokens=total_cache_creation,
                        response_count=response_count,
                        attempt_count=attempt_count,
                    ) from exc
                if governor is not None and _is_rate_limited(message):
                    governor.record_rate_limited()
                if _is_retryable(message) and attempt < max_attempts - 1:
                    await asyncio.sleep(retry_base_delay * (2**attempt))
                    continue
                if response_count:
                    raise _structured_call_error(
                        message,
                        cost=total_cost,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        cache_read_tokens=total_cache_read,
                        cache_creation_tokens=total_cache_creation,
                        response_count=response_count,
                        attempt_count=attempt_count,
                    ) from exc
                raise
        raise last_error  # type: ignore[misc]
    finally:
        if not succeeded:
            _ACTIVITY.record_failed()


# Public legacy wrappers remain unchanged until the executable inventory has
# reached zero legacy expressions. Typed business calls use only the frozen
# private transport functions above.
_call_structured_transport = call_llm_structured
_acall_structured_transport = acall_llm_structured


# ---------------------------------------------------------------------------
# Raw LLM calls (when caller needs custom response handling)
# ---------------------------------------------------------------------------


def call_llm(
    model: str,
    messages: list[dict[str, Any]],
    response_format: type[BaseModel] | None = None,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    timeout: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    service: str = "untagged",
) -> tuple[Any, float]:
    """Call LLM synchronously with retry logic and cost tracking.

    Returns the raw LiteLLM response for callers that need custom
    parsing. Prefer call_llm_structured() for Pydantic models.

    Args:
        model: Model identifier (e.g., "openrouter/google/gemini-3.8-flash").
        messages: Chat messages [{"role": ..., "content": ...}].
        response_format: Optional Pydantic model for structured output.
        max_tokens: Max output tokens (None = model-family default).
        temperature: Sampling temperature (None = model default).
        seed: Provider request seed (None omits the field entirely).
        timeout: Request timeout seconds (None = model-family default).
        max_retries: Maximum retry attempts.
        retry_base_delay: Base delay for exponential backoff (seconds).

    Returns:
        Tuple of (litellm_response, cost_usd).

    Raises:
        ValueError: If API key is not set.
        Exception: Non-retryable errors from LLM provider.
    """
    import litellm

    suppress_litellm_noise()

    api_key = get_api_key()
    kwargs = _build_kwargs(
        model,
        api_key,
        messages,
        response_format,
        max_tokens,
        temperature,
        timeout,
        seed=seed,
        service=service,
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = provider_call(kwargs, lambda: litellm.completion(**kwargs))
            cost = extract_cost(response, model=model)
            _log_cache_metrics(response, model)
            return response, cost
        except Exception as e:
            last_error = e
            error_msg = str(e)
            if _is_budget_exhausted(error_msg):
                raise ProviderBudgetExhausted(
                    f"LLM provider budget exhausted: {error_msg[:200]}"
                ) from e
            if _is_retryable(error_msg) and attempt < max_retries - 1:
                delay = retry_base_delay * (2**attempt)
                logger.debug(
                    "LLM rate limited (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    error_msg[:100],
                    delay,
                )
                time.sleep(delay)
            elif attempt == max_retries - 1:
                logger.error(
                    "LLM failed after %d attempts: %s",
                    max_retries,
                    error_msg[:200],
                )
                raise
            else:
                raise

    raise last_error  # type: ignore[misc]


async def acall_llm(
    model: str,
    messages: list[dict[str, Any]],
    response_format: type[BaseModel] | None = None,
    *,
    max_tokens: int | None = None,
    temperature: float | None = None,
    seed: int | None = None,
    timeout: int | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    service: str = "untagged",
) -> tuple[Any, float]:
    """Call LLM asynchronously with retry logic and cost tracking.

    Returns the raw LiteLLM response for callers that need custom
    parsing. Prefer acall_llm_structured() for Pydantic models.

    Args:
        model: Model identifier (e.g., "openrouter/google/gemini-3.8-flash").
        messages: Chat messages [{"role": ..., "content": ...}].
        response_format: Optional Pydantic model for structured output.
        max_tokens: Max output tokens (None = model-family default).
        temperature: Sampling temperature (None = model default).
        seed: Provider request seed (None omits the field entirely).
        timeout: Request timeout seconds (None = model-family default).
        max_retries: Maximum retry attempts.
        retry_base_delay: Base delay for exponential backoff (seconds).

    Returns:
        Tuple of (litellm_response, cost_usd).

    Raises:
        ValueError: If API key is not set.
        Exception: Non-retryable errors from LLM provider.
    """
    import litellm

    suppress_litellm_noise()

    api_key = get_api_key()
    kwargs = _build_kwargs(
        model,
        api_key,
        messages,
        response_format,
        max_tokens,
        temperature,
        timeout,
        seed=seed,
        service=service,
    )

    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await aprovider_call(
                kwargs, lambda: litellm.acompletion(**kwargs)
            )
            cost = extract_cost(response, model=model)
            _log_cache_metrics(response, model)
            return response, cost
        except Exception as e:
            last_error = e
            error_msg = str(e)
            if _is_budget_exhausted(error_msg):
                raise ProviderBudgetExhausted(
                    f"LLM provider budget exhausted: {error_msg[:200]}"
                ) from e
            if _is_retryable(error_msg) and attempt < max_retries - 1:
                delay = retry_base_delay * (2**attempt)
                logger.debug(
                    "LLM rate limited (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    error_msg[:100],
                    delay,
                )
                await asyncio.sleep(delay)
            elif attempt == max_retries - 1:
                logger.error(
                    "LLM failed after %d attempts: %s",
                    max_retries,
                    error_msg[:200],
                )
                raise ValueError(
                    f"LLM failed after {max_retries} attempts: {error_msg[:200]}"
                ) from e
            else:
                raise

    raise last_error  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Decisions endpoint (typed judgements, distinct from chat completions)
# ---------------------------------------------------------------------------
# The OpenRouter alpha decisions endpoint takes a request of
# ``{model, state, questions}`` and answers each question with a typed
# judgement: a ``noul`` answer carries a probability in [0, 1]; a ``choice``
# answer names one of the offered criteria, carries its probability
# distribution over them, and a confidence. Both the request and the response
# shape differ from chat completions, so a decisions call cannot route through
# :func:`call_llm_structured`; these functions are the one canonical route to a
# decisions model.

DECISIONS_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
DECISIONS_TIMEOUT = 60.0


class DecisionsError(RuntimeError):
    """A decisions call failed at the transport layer.

    Carries the HTTP ``status`` when one was returned so the retry loop can
    treat 429 and 5xx as retryable alongside the shared ``_is_retryable``
    patterns.
    """

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class DecisionsValidationError(ValueError):
    """A decisions answer violated the contract its question declared.

    A deterministic contract violation — a noul outside [0, 1], a choice
    outside the offered criteria, probabilities that do not sum to 1, or a
    confidence outside [0, 1]. Raised without retry so a malformed judgement
    is never mistaken for a usable one.
    """


@lru_cache(maxsize=1)
def _transient_transport_errors() -> tuple[type[BaseException], ...]:
    """The exception types a transport fault arrives as at the decisions seam.

    Read from the HTTP client the seam itself posts with, so the classes are
    the installed client's rather than a second list of names typed here. The
    builtin timeout and connection errors are included because the same seam
    is exercised through both the synchronous and the asynchronous client.
    The async structured call reads this same set, so a connection fault
    reaches one classification rather than two.
    """
    import httpx

    return (
        TimeoutError,
        ConnectionError,
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
    )


def _decisions_retryable(error: BaseException) -> bool:
    """Return True when a decisions attempt should be retried.

    A transport fault is decided by its type before its text is read, so a
    timeout, a dropped connection or a truncated read is retried however bare
    its message is — classification by substring alone would read a
    message-less transient fault as permanent and give it one attempt. A
    contract violation is deterministic and is refused ahead of that test,
    whatever words its message happens to carry. 429 and 5xx are retryable by
    HTTP status; everything else is judged by the shared ``_is_retryable``
    patterns rather than a second copy of that policy.
    """
    if isinstance(error, DecisionsValidationError):
        return False
    if isinstance(error, _transient_transport_errors()):
        return True
    status = getattr(error, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        if status == 429 or status >= 500:
            return True
    return _is_retryable(fault_text(error))


def _validate_distribution(
    name: str,
    probabilities: Any,
    offered: frozenset[str],
    unknown_label: str,
) -> None:
    """Validate one probability distribution over a fixed set of levels.

    Every key must name an offered level and every probability must lie in
    [0, 1]. The total must be 1 within the model's rounding slack. The model
    rounds each probability to two decimals, so an option whose true
    probability is 0.004 is reported as 0.00 while still holding that mass:
    the bound on the rounding loss therefore counts every offered option, not
    only the ones reported nonzero. The tolerance is 0.005 per offered option,
    plus 1e-9 for float accumulation error.
    """
    if not isinstance(probabilities, Mapping):
        raise DecisionsValidationError(f"decision {name!r} carried no probabilities")
    total = 0.0
    for level, probability in probabilities.items():
        if str(level) not in offered:
            raise DecisionsValidationError(
                f"decision {name!r} carried a probability for unknown "
                f"{unknown_label} {level!r}"
            )
        if (
            isinstance(probability, bool)
            or not isinstance(probability, int | float)
            or not 0.0 <= float(probability) <= 1.0
        ):
            raise DecisionsValidationError(
                f"decision {name!r} probability {probability!r} lies outside [0, 1]"
            )
        total += float(probability)
    tolerance = 0.005 * len(offered) + 1e-9
    if abs(total - 1.0) > tolerance:
        raise DecisionsValidationError(
            f"decision {name!r} probabilities sum to {total:.4f}, not 1"
        )


def _validate_confidence(name: str, answer: Mapping[str, Any]) -> None:
    """Refuse a confidence that lies outside [0, 1]."""
    confidence = answer.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, int | float)
        or not 0.0 <= float(confidence) <= 1.0
    ):
        raise DecisionsValidationError(
            f"decision {name!r} confidence {confidence!r} lies outside [0, 1]"
        )


def _validate_decisions_answers(
    questions: Mapping[str, Any], answers: Mapping[str, Any]
) -> None:
    """Validate every answer against the contract its question declared.

    ``noul`` probabilities must lie in [0, 1]; a ``choice`` selection must be
    one of the offered criteria, its probability distribution must cover only
    those criteria and sum to 1 within the rounding slack of its offered
    criteria (0.005 per offered option, since the model rounds each
    probability to two decimals and an option reported as 0.00 may still hold
    mass, plus 1e-9 for float error); a ``score`` selection must name a level
    the question offered, its own value must lie within the level range and
    its distribution must satisfy the same rule; and any confidence must lie
    in [0, 1]. Any violation raises :class:`DecisionsValidationError`.
    """
    for name, question in questions.items():
        answer = answers.get(name)
        if not isinstance(answer, Mapping):
            raise DecisionsValidationError(f"decision {name!r} carried no answer")
        question_type = question.get("type")
        if question_type == "noul":
            value = answer.get("noul")
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not 0.0 <= float(value) <= 1.0
            ):
                raise DecisionsValidationError(
                    f"decision {name!r} noul {value!r} lies outside [0, 1]"
                )
        elif question_type == "choice":
            criteria = question.get("criteria") or {}
            choice = answer.get("choice")
            if choice not in criteria:
                raise DecisionsValidationError(
                    f"decision {name!r} choice {choice!r} is not one of the "
                    f"offered criteria {sorted(criteria)}"
                )
            _validate_distribution(
                name,
                answer.get("probabilities"),
                frozenset(str(c) for c in criteria),
                "criterion",
            )
            if "confidence" in answer:
                _validate_confidence(name, answer)
        elif question_type == "score":
            levels = question.get("criteria") or []
            top_level = len(levels) - 1
            score = answer.get("score")
            if (
                isinstance(score, bool)
                or not isinstance(score, int | float)
                or not 0.0 <= float(score) <= float(top_level)
            ):
                raise DecisionsValidationError(
                    f"decision {name!r} score {score!r} lies outside [0, {top_level}]"
                )
            _validate_distribution(
                name,
                answer.get("probabilities"),
                frozenset(str(i) for i in range(len(levels))),
                "level",
            )
            if "confidence" in answer:
                _validate_confidence(name, answer)
        else:
            raise DecisionsValidationError(
                f"decision {name!r} declares unknown type {question_type!r}"
            )


def _parse_decisions_response(
    response: Any, questions: Mapping[str, Any]
) -> tuple[dict[str, Any], float, str | None]:
    """Validate one decisions HTTP response; return ``(answers, cost, release)``.

    A non-2xx status or an unreadable body raises :class:`DecisionsError` for
    the caller's retry loop. A contract violation raises
    :class:`DecisionsValidationError` directly. A missing or non-numeric
    ``usage.cost`` is refused rather than reported as a silent zero.

    ``release`` is the dated build the endpoint says answered, taken from the
    response's own ``model`` field (e.g. ``typesafe/jev-1.14-20261014``). A
    pinned model id does not imply a fixed build, so this is the only value
    that shows a silent re-point under the same id; it is ``None`` when the
    response carries no model field.
    """
    status = getattr(response, "status_code", None)
    if isinstance(status, int) and status >= 400:
        raise DecisionsError(
            f"decisions endpoint returned HTTP {status}: "
            f"{str(getattr(response, 'text', ''))[:200]}",
            status=status,
        )
    try:
        payload = response.json()
    except ValueError as exc:
        raise DecisionsError(f"decisions response was not JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise DecisionsError("decisions response was not a JSON object")
    answers = payload.get("answers")
    if not isinstance(answers, Mapping):
        raise DecisionsError("decisions response carried no answers object")
    _validate_decisions_answers(questions, answers)
    usage = payload.get("usage")
    raw_cost = usage.get("cost") if isinstance(usage, Mapping) else None
    if (
        isinstance(raw_cost, bool)
        or not isinstance(raw_cost, int | float)
        or not math.isfinite(float(raw_cost))
        or raw_cost < 0
    ):
        raise DecisionsValidationError(
            f"decisions usage cost {raw_cost!r} is not a finite non-negative number"
        )
    raw_model = payload.get("model")
    release = raw_model if isinstance(raw_model, str) and raw_model else None
    return dict(answers), float(raw_cost), release


def _post_decisions(
    headers: Mapping[str, str], body: Mapping[str, Any], timeout: float
) -> Any:
    """POST one decisions request synchronously (the HTTP seam tests replace)."""
    import httpx

    return httpx.post(
        DECISIONS_ENDPOINT, headers=dict(headers), json=dict(body), timeout=timeout
    )


async def _apost_decisions(
    headers: Mapping[str, str], body: Mapping[str, Any], timeout: float
) -> Any:
    """POST one decisions request asynchronously (the HTTP seam tests replace)."""
    import httpx

    async with httpx.AsyncClient(timeout=timeout) as client:
        return await client.post(
            DECISIONS_ENDPOINT, headers=dict(headers), json=dict(body)
        )


def call_decisions(
    model: str,
    state: Mapping[str, Any],
    questions: Mapping[str, Any],
    *,
    service: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    record_release: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], float]:
    """Ask a decisions model for typed judgements; return ``(answers, cost)``.

    Posts ``{model, state, questions}`` to the OpenRouter decisions endpoint
    with the key from :func:`get_api_key_for_service` and the service headers
    from :func:`_service_headers`. 429 and 5xx responses retry with backoff
    through :func:`_is_retryable` and :data:`DEFAULT_RETRY_BASE_DELAY`; every
    answer is validated against its question type, and any violation raises
    :class:`DecisionsValidationError` without retry. The returned cost is the
    value reported in ``usage.cost``.

    Args:
        model: Decisions model id (e.g. ``typesafe/jev-1.14``).
        state: The judgement context (facility, file, optional content).
        questions: Question definitions keyed by question name.
        service: Service tag for the API key and the ``X-Title`` header.
        record_release: Optional sink for the dated build the endpoint reports
            answering this call, so a cost record can carry it.

    Returns:
        ``(answers, cost)`` — the validated answers keyed by question name,
        and the USD cost reported in ``usage.cost``. The served build reaches
        the caller through ``record_release`` rather than the return value, so
        every existing two-value unpack keeps working.

    Raises:
        DecisionsValidationError: An answer violated its question contract.
        DecisionsError: The endpoint failed after all retries.
    """
    api_key = get_api_key_for_service(service)
    request_headers = {
        "Authorization": "Bearer " + api_key,
        **_service_headers(service),
    }
    body = {"model": model, "state": dict(state), "questions": dict(questions)}
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = provider_call(
                body,
                lambda: _post_decisions(request_headers, body, DECISIONS_TIMEOUT),
                decisions=True,
            )
            answers, cost, release = _parse_decisions_response(response, questions)
            if record_release is not None and release is not None:
                record_release(release)
            return answers, cost
        except DecisionsValidationError:
            raise
        except Exception as exc:  # noqa: BLE001 - the retry policy decides
            last_error = exc
            if attempt < max_retries - 1 and _decisions_retryable(exc):
                delay = retry_base_delay * (2**attempt)
                logger.debug(
                    "decisions error (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    fault_text(exc)[:100],
                    delay,
                )
                time.sleep(delay)
                continue
            raise
    assert last_error is not None  # unreachable: max_retries >= 1
    raise last_error


async def acall_decisions(
    model: str,
    state: Mapping[str, Any],
    questions: Mapping[str, Any],
    *,
    service: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
    record_release: Callable[[str], None] | None = None,
) -> tuple[dict[str, Any], float]:
    """Async counterpart of :func:`call_decisions`.

    Identical request, validation and retry semantics, using the async
    transport seam and non-blocking backoff.
    """
    api_key = get_api_key_for_service(service)
    request_headers = {
        "Authorization": "Bearer " + api_key,
        **_service_headers(service),
    }
    body = {"model": model, "state": dict(state), "questions": dict(questions)}
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = await aprovider_call(
                body,
                lambda: _apost_decisions(request_headers, body, DECISIONS_TIMEOUT),
                decisions=True,
            )
            answers, cost, release = _parse_decisions_response(response, questions)
            if record_release is not None and release is not None:
                record_release(release)
            return answers, cost
        except DecisionsValidationError:
            raise
        except Exception as exc:  # noqa: BLE001 - the retry policy decides
            last_error = exc
            if attempt < max_retries - 1 and _decisions_retryable(exc):
                delay = retry_base_delay * (2**attempt)
                logger.debug(
                    "decisions error (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    max_retries,
                    fault_text(exc)[:100],
                    delay,
                )
                await asyncio.sleep(delay)
                continue
            raise
    assert last_error is not None  # unreachable: max_retries >= 1
    raise last_error
