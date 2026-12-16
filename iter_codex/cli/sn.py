"""Standard name generation commands."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click
from rich.console import Console

from iter_codex.core.physics_domain import PhysicsDomain
from iter_codex.graph.models import (
    DDGapKind,
    DDGapStatus,
    EditScope,
    StandardNameOrigin,
)
from iter_codex.standard_names.defaults import (
    DEFAULT_ESCALATION_MODEL,
    DEFAULT_MIN_SCORE,
    DEFAULT_REFINE_ROTATIONS,
    REVIEW_DOCS_BACKLOG_CAP,
    REVIEW_NAME_BACKLOG_CAP,
)
from iter_codex.standard_names.pipeline import (
    GRAPH_WIDE_ONLY_PHASES,
    resolve_scope_maintenance,
)
from iter_codex.standard_names.turn import TURN_PHASES

logger = logging.getLogger(__name__)
console = Console()


CYPHER_LITERAL_OR_COMMENT = re.compile(
    r"/\*.*?\*/|//[^\n]*|'(?:\\.|''|[^'])*'|\"(?:\\.|\"\"|[^\"])*\"|`(?:``|[^`])*`",
    re.DOTALL,
)
_CYPHER_MUTATION_CLAUSE = re.compile(
    r"\b(?:CREATE|DELETE|DROP|MERGE|REMOVE|SET)\b",
    re.IGNORECASE,
)


def cypher_mutation_clause(cypher: str) -> str | None:
    """Return the first graph-mutating Cypher clause outside literals/comments.

    The clause is returned in upper case for reporting; ``None`` means the
    statement only reads.

    The keyword is matched on word boundaries, and an underscore is a word
    character, so a boundary cannot open part-way through an identifier:
    ``catalog_merge_commit_sha`` carries no ``MERGE`` clause, and a read-only
    statement projecting it is not reported as a mutation.
    """
    executable = CYPHER_LITERAL_OR_COMMENT.sub(" ", cypher)
    match = _CYPHER_MUTATION_CLAUSE.search(executable)
    return match.group(0).upper() if match else None


#: The stale-stamp clear a focus run issues before seeding. Bounded by the
#: run's own source ids, so a run given a focus set never clears a run id on a
#: name or source outside it.
FOCUS_STAMP_CLEAR_CYPHER = (
    "UNWIND $source_ids AS source_id "
    "MATCH (source:StandardNameSource {id: source_id}) "
    "OPTIONAL MATCH (source)-[:PRODUCED_NAME]->(name:StandardName) "
    "WITH "
    "[x IN collect(DISTINCT source) WHERE x IS NOT NULL] AS sources, "
    "[x IN collect(DISTINCT name) WHERE x IS NOT NULL] AS names "
    "FOREACH (sns IN sources | SET sns.run_id = NULL) "
    "FOREACH (sn IN names | SET sn.run_id = NULL)"
)


class _SuppressedWriteResult:
    """The Result-shaped return for a statement the guard dropped.

    A dropped mutation still hands its value to a caller that reads a receipt:
    ``GraphClient``'s count helpers read ``.single()`` and the DD resolution
    port writes read ``.consume()``. A bare empty list satisfies neither, so a
    report-only run reaching such a caller raises ``AttributeError`` instead of
    reporting that nothing was written. This object reads as a statement that
    matched no rows.
    """

    def single(self) -> None:
        return None

    def consume(self) -> None:
        return None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(())


class _WriteSuppressingRun:
    """Drop mutating statements before they reach the driver.

    ``run`` is the single statement entry point shared by a session and a
    transaction, so suppressing it covers every method that reaches the graph
    through a session rather than one method per write helper.
    """

    _target: Any
    _suppressed: list[str]

    def run(self, cypher: str, *args: Any, **params: Any) -> Any:
        clause = cypher_mutation_clause(cypher)
        if clause is not None:
            self._suppressed.append(clause)
            return _SuppressedWriteResult()
        return self._target.run(cypher, *args, **params)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


class _WriteSuppressingSession(_WriteSuppressingRun):
    """Session proxy that refuses graph mutations."""

    def __init__(self, session: Any, suppressed: list[str]) -> None:
        self._target = session
        self._suppressed = suppressed

    def begin_transaction(self, *args: Any, **kwargs: Any) -> Any:
        transaction = self._target.begin_transaction(*args, **kwargs)
        return _WriteSuppressingTransaction(transaction, self._suppressed)


class _WriteSuppressingTransaction(_WriteSuppressingRun):
    """Transaction proxy that refuses graph mutations."""

    def __init__(self, transaction: Any, suppressed: list[str]) -> None:
        self._target = transaction
        self._suppressed = suppressed


@contextmanager
def _suppress_review_graph_writes() -> Iterator[list[str]]:
    """Run review graph reads while every Cypher mutation becomes a no-op.

    The guard replaces :meth:`GraphClient.session`, the one route every
    write-capable client method takes to a Neo4j session, rather than a single
    convenience method on it. Intercepting the boundary means a method added to
    the client, or a caller that opens a session block directly, is covered
    without being named here; a narrower aperture silently writes through.

    The yielded list collects the mutation clauses that were dropped, in order,
    so a caller can report that the run persists nothing.
    """
    from iter_codex.graph.client import GraphClient

    original_session = GraphClient.session
    suppressed: list[str] = []

    @contextmanager
    def _suppressing_session(client: Any) -> Iterator[Any]:
        with original_session(client) as session:
            yield _WriteSuppressingSession(session, suppressed)

    GraphClient.session = _suppressing_session
    try:
        yield suppressed
    finally:
        GraphClient.session = original_session


def _suppress_console_handlers() -> None:
    """Remove or silence all console StreamHandlers across all loggers.

    LiteLLM registers loggers with CamelCase names (``LiteLLM``,
    ``LiteLLM Router``) that leak DEBUG messages
    to stderr.  A targeted name list can't keep up with third-party
    loggers, so this sweeps **every** registered logger.
    """
    for name in list(logging.Logger.manager.loggerDict):
        lg = logging.getLogger(name)
        for handler in list(lg.handlers):
            if isinstance(handler, logging.StreamHandler) and not isinstance(
                handler, logging.FileHandler
            ):
                lg.removeHandler(handler)

    # Root logger — remove any StreamHandler that isn't a FileHandler
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.StreamHandler) and not isinstance(
            handler, logging.FileHandler
        ):
            root.removeHandler(handler)


class _SpaceSplitMultiple(click.Option):
    """Click option that splits quoted space-separated values.

    ``--focus "a b c" --focus d`` produces ``('a', 'b', 'c', 'd')``.
    Each flag invocation may contain whitespace-separated tokens that are
    flattened into the final tuple.
    """

    def type_cast_value(self, ctx: click.Context, value: Any) -> tuple[str, ...]:
        if not value:
            return ()
        flat: list[str] = []
        for v in value:
            flat.extend(v.split())
        return tuple(flat)


def _check_local_llm() -> tuple[bool, str]:
    """Probe the local GPU model server configured for SN compose.

    Sends an **authenticated** ``GET {api-base}/models`` — vLLM launched
    with ``--api-key`` returns 401 on every unauthenticated route, so the
    probe must carry the key from ``api-key-env`` or a healthy server is
    misreported as unreachable.

    A reachable server is not a usable one: the endpoint serves a fixed set
    of model names, and a request naming one it does not serve is refused
    with a 404 at generation time. So the probe compares the configured
    seat against the ``/models`` listing and reports a mismatch as
    unhealthy, naming both sides.

    Returns ``(healthy, detail)``:
      - healthy   → detail is the served model's short name (e.g.
        ``"deepseek-v4.1-flash"``)
      - unhealthy → detail is a concise reason: ``"down"`` (connection
        refused), ``"timeout"``, ``"unreachable"``, ``"auth error"``
        (server up, key rejected), ``"key missing"`` (server up, no key
        in the environment), ``"HTTP <code>"``, or ``"serves <a, b>, not
        <configured>"`` when the seat names a model the server does not
        offer.
    """
    import json
    import os
    import urllib.error
    import urllib.request

    from iter_codex.settings import get_model_config

    cfg = get_model_config("sn-compose")
    api_base = cfg.get("api_base")
    if not api_base:
        return False, "not configured"

    model_label = (cfg.get("model") or "").rsplit("/", 1)[-1] or "local"
    key_env = cfg.get("api_key_env") or ""
    key = os.getenv(key_env, "") if key_env else ""
    headers = {"Authorization": f"Bearer {key}"} if key else {}

    url = f"{api_base.rstrip('/')}/models"
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = resp.read()
    except urllib.error.HTTPError as exc:
        # The server responded — it is up.  4xx here is a key problem,
        # not an availability problem.
        if exc.code in (401, 403):
            return False, "auth error" if key else "key missing"
        return False, f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        reason = str(exc.reason).lower()
        if "connection refused" in reason or "actively refused" in reason:
            return False, "down"
        if "timed out" in reason or "timeout" in reason:
            return False, "timeout"
        return False, "unreachable"
    except Exception:
        return False, "unreachable"

    # The server answered. Whether it can serve THIS seat is a separate
    # question, and the one that decides whether generation can run.
    # Read the listing before judging it. Every branch that does NOT establish
    # what the server offers must say so in the detail: reporting the CONFIGURED
    # name on a branch that never read one is the failure this probe exists to
    # prevent, and it is indistinguishable from a real observation downstream.
    try:
        payload = json.loads(body)
    except ValueError:
        return True, "listing unreadable"
    if not isinstance(payload, dict):
        return True, "listing unreadable"
    entries = payload.get("data")
    if not isinstance(entries, list):
        # An absent or non-list `data` is an unread listing, not an empty one.
        return True, "listing unreadable"

    served: list[str] = []
    for entry in entries:
        # vLLM returns objects; some OpenAI-compatible servers return bare
        # strings. Anything else is not a model id.
        if isinstance(entry, dict):
            entry_id = entry.get("id")
        elif isinstance(entry, str):
            entry_id = entry
        else:
            continue
        if isinstance(entry_id, str) and entry_id:
            served.append(entry_id)

    if not served:
        return True, "listing carried no model"

    # Compare on the bare model name at both ends: the configured seat is
    # already stripped of its provider prefix, and a server may or may not
    # qualify the ids it publishes. Comparing a stripped name against an
    # unstripped id refuses a server that does serve the seat.
    if model_label in {entry_id.rsplit("/", 1)[-1] for entry_id in served}:
        return True, model_label
    shown = ", ".join(sorted(entry_id.rsplit("/", 1)[-1] for entry_id in served)[:3])
    return False, f"serves {shown}, not {model_label}"


def _run_can_generate_names(
    *,
    skip_generate: bool = False,
    docs_only: bool = False,
    flush: bool = False,
    only: str | None = None,
) -> bool:
    """Return whether an SN run can dispatch the configured compose seat."""
    if skip_generate or docs_only or flush:
        return False
    if only is None:
        return True

    from iter_codex.standard_names.turn import skip_flags_from_only

    return not skip_flags_from_only(only).get("skip_generate", False)


def _configured_local_compose_required(compose_model: str | None = None) -> bool:
    """Return whether the effective compose model uses its configured endpoint."""
    from iter_codex.settings import get_model_config, get_model_endpoint

    config = get_model_config("sn-compose")
    model = compose_model or config["model"]
    if model == config["model"] and config.get("api_base"):
        return True
    endpoint = get_model_endpoint(model or "")
    return bool(endpoint and endpoint.get("api_base"))


def _require_local_compose_ready(compose_model: str | None = None) -> None:
    """Fail before generation when the effective local compose route is down."""
    if not _configured_local_compose_required(compose_model):
        return
    healthy, detail = _check_local_llm()
    if healthy:
        return
    if detail.startswith("serves "):
        # The service is up; the seat names a model it does not offer, so
        # restarting it changes nothing — the configuration is what moved.
        raise click.ClickException(
            "The local Standard Names compose endpoint is reachable but "
            f"{detail}. Point [tool.iter-codex.sn-compose] at a served model, "
            "or serve the configured one; no paid provider fallback will be "
            "used."
        )
    raise click.ClickException(
        "The configured local Standard Names compose endpoint is required for "
        f"generation but is unavailable ({detail or 'unknown error'}). "
        "Restore the Ambix vLLM service and retry; no paid provider fallback "
        "will be used."
    )


def _sn_llm_service_checks(
    *,
    use_rich: bool,
    dry_run: bool,
    can_generate_names: bool,
    compose_model: str | None = None,
) -> list[tuple[str, Any, dict[str, Any]]]:
    """Build health checks for only the LLM endpoints this run can invoke."""
    if not use_rich or dry_run:
        return []

    checks: list[tuple[str, Any, dict[str, Any]]] = []
    if can_generate_names and _configured_local_compose_required(compose_model):
        checks.append(
            ("gpu", _check_local_llm, {"poll_interval": 30.0, "critical": True})
        )
    checks.append(
        (
            "openrouter",
            _check_openrouter,
            {"poll_interval": 60.0, "critical": False},
        )
    )
    return checks


async def _await_services_or_stop(service_monitor: Any, stop_event: Any) -> bool:
    """Wait for critical readiness while still honoring the run stop signal."""
    import asyncio

    ready_task = asyncio.create_task(service_monitor.await_services_ready())
    stop_task = asyncio.create_task(stop_event.wait())
    done, _ = await asyncio.wait(
        {ready_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
    )
    if stop_task in done:
        ready_task.cancel()
        await asyncio.gather(ready_task, return_exceptions=True)
        return False
    stop_task.cancel()
    await asyncio.gather(stop_task, return_exceptions=True)
    return bool(ready_task.result())


def _check_openrouter() -> tuple[bool, str]:
    """Probe OpenRouter key validity and remaining credit.

    The SN pipeline routes docs, refine, and the review quorum through
    OpenRouter regardless of where compose runs, so this check is always
    registered.  Uses the free ``/auth/key`` endpoint (no completion
    request, no cost).

    Returns ``(healthy, detail)``:
      - healthy   → ``"ok"``, with remaining credit appended when the
        account reports a limit (e.g. ``"ok $123"``)
      - unhealthy → ``"no key"``, ``"no credit"``, ``"rate limited"``,
        ``"auth error"``, ``"unreachable"``, or ``"HTTP <code>"``.
    """
    import json
    import os
    import urllib.error
    import urllib.request

    key = os.getenv("OPENROUTER_API_KEY_ITER_CODEX")
    if not key:
        return False, "no key"
    try:
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/auth/key",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            data = json.loads(resp.read()).get("data") or {}
            remaining = data.get("limit_remaining")
            if isinstance(remaining, int | float):
                return True, f"ok ${remaining:,.0f}"
            return True, "ok"
    except urllib.error.HTTPError as exc:
        if exc.code == 402:
            return False, "no credit"
        if exc.code == 429:
            return False, "rate limited"
        if exc.code == 401:
            return False, "auth error"
        return False, f"HTTP {exc.code}"
    except urllib.error.URLError:
        return False, "unreachable"
    except Exception:
        return False, "unreachable"


def _require_embed_ready(command_label: str) -> None:
    """Raise a user-facing error when the embedding service is unavailable."""
    from iter_codex.discovery.base.services import embed_health_check

    healthy, detail = embed_health_check()
    if healthy:
        return
    raise click.ClickException(
        f"Embedding server is required for `{command_label}` but is unavailable"
        f" ({detail or 'unknown error'}). "
        "Run `uv run iter-codex embed status` and, if needed, "
        "`uv run iter-codex embed start`."
    )


_PHYSICS_DOMAIN_CHOICE = click.Choice(
    [d.value for d in PhysicsDomain], case_sensitive=False
)
_DD_GAP_KIND_CHOICE = click.Choice(
    [kind.value for kind in DDGapKind], case_sensitive=False
)
_DD_GAP_STATUS_CHOICE = click.Choice(
    [status.value for status in DDGapStatus], case_sensitive=False
)


@click.group()
def sn() -> None:
    """Standard name generation and management.

    \b
    Pipeline:
      sn run --source dd [--domain NAME ...]
      sn run --source signals --facility NAME
      sn status

    \b
    Catalog workflow:
      sn release --export-only            # graph → staging YAML
      sn preview                          # auto-export + local MkDocs
      sn release -m "msg"                 # auto-export + tag RC + push
      sn release --final -m "msg"         # finalize RC → stable
      sn release status                   # show ISNC state and tags

    \b
    Housekeeping:
      sn clear | sn prune | sn bench
    """
    pass


def _split_whitespace(
    ctx: click.Context, param: click.Parameter, value: tuple[str, ...]
) -> tuple[str, ...]:
    """Split each value on whitespace so ``--domain "a b"`` works."""
    out: list[str] = []
    for v in value or ():
        out.extend(v.split())
    return tuple(out)


def _compute_pool_progress(
    gc: object,
    domains: list[str] | None,
    rotation_cap: int,
    min_score: float,
    scope_run_id: str | None = None,
    drain_scope_id: str | None = None,
    edits_only: bool = False,
) -> dict[str, dict[str, int]]:
    """Return per-pool ``{"pending": int, "done": int}`` from one query.

    ``pending`` mirrors the ``claim_*_batch`` predicates (work the loop
    can still claim).  ``done`` counts work already persisted in the
    graph — across *all* runs — so the display can show true pipeline
    position instead of restarting at 0 % each session:

    - ``generate_name``: sources processed (composed/attached/vocab_gap/failed)
    - ``review_name``:   names with a reviewer score
    - ``refine_name``:   refined name nodes (``chain_length > 0``)
    - ``generate_docs``: names whose docs left ``pending``
    - ``review_docs``:   names with a docs reviewer score
    - ``refine_docs``:   total docs refine operations (Σ ``docs_chain_length``)
    - ``enrich_parents``: derived parents whose placeholder description has been
      replaced (``parent_enriched_at`` set)

    Keys: ``generate_name``, ``review_name``, ``refine_name``,
    ``generate_docs``, ``review_docs``, ``refine_docs``, ``enrich_parents``.

    Parameters
    ----------
    gc:
        An open :class:`~iter_codex.graph.client.GraphClient` session.
    domains:
        When non-empty, restrict counts to these physics domains.
        ``physics_domain`` on ``StandardName`` is a *string*, so the
        filter uses ``sn.physics_domain IN $domains``.
    rotation_cap:
        Refinement rotations a name may spend — mirrors
        ``claim_refine_name_batch``. The refine predicate reads the rotations
        already spent, exactly as the claim does: counting lineage depth here
        would report names the loop can no longer claim as pending, which
        keeps the idle watchdog open on work that will never be done.
    min_score:
        Reviewer threshold — mirrors ``claim_refine_name_batch``.
    scope_run_id:
        When set (``--focus`` mode), restrict counts to sources/names
        with ``run_id = $scope_run_id``.  Without this filter the
        pending count can see stale sources from previous runs that
        the scoped claim query will never pick up, causing the exit
        watchdog to spin forever.
    edits_only:
        Restrict pending StandardName work to ``edit_status='open'`` and report
        no pending source-generation work, matching the claim adapters used by
        ``sn run --edits``.
    """
    domain_filter_sn = "AND sn.physics_domain IN $domains" if domains else ""
    domain_filter_src = "AND s.physics_domain IN $domains" if domains else ""
    scope_filter_src = "AND s.run_id = $scope_run_id" if scope_run_id else ""
    scope_filter_sn = "AND sn.run_id = $scope_run_id" if scope_run_id else ""
    if drain_scope_id:
        scope_filter_src = (
            "AND s.drain_scope_id = $drain_scope_id AND s.drain_scope_actionable = true"
        )
        scope_filter_sn = "AND sn.drain_scope_id = $drain_scope_id"
    pending_filter_src = scope_filter_src + (" AND false" if edits_only else "")
    pending_filter_sn = scope_filter_sn + (
        " AND coalesce(sn.edit_status, '') = 'open'" if edits_only else ""
    )
    from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
        _MAX_COMPOSE_CLAIM_ATTEMPTS,
        _PIPELINE_FROZEN_NAME_STAGES,
        source_claim_predicate,
    )
    from iter_codex.standard_names.pools import (
        pool_admission_params,
        pool_admission_where,
    )

    rules = {
        pool: pool_admission_where(pool, scoped_docs=bool(scope_run_id or edits_only))
        for pool in (
            "review_name",
            "refine_name",
            "generate_docs",
            "review_docs",
            "refine_docs",
            "enrich_parents",
        )
    }

    # Count only the sources the generate_name claim can select: a source with
    # no DD path, or already bound to a frozen produced name, is never claimed,
    # and counting it keeps the exit watchdog open until the stall timer fires.
    source_claim_where = "AND " + source_claim_predicate(alias="s")

    query = f"""
    CALL {{
      MATCH (s:StandardNameSource {{status: 'extracted'}})
      WHERE coalesce(s.attempt_count, 0) < $max_compose_attempts
        {source_claim_where}
        {domain_filter_src}
        {pending_filter_src}
      RETURN count(s) AS generate_name
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE {rules["review_name"]}
        {domain_filter_sn}
        {pending_filter_sn}
      RETURN count(sn) AS review_name
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE {rules["refine_name"]}
        {domain_filter_sn}
        {pending_filter_sn}
      RETURN count(sn) AS refine_name
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE {rules["generate_docs"]}
        {domain_filter_sn}
        {pending_filter_sn}
      RETURN count(sn) AS generate_docs
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE {rules["review_docs"]}
        {domain_filter_sn}
        {pending_filter_sn}
      RETURN count(sn) AS review_docs
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE {rules["refine_docs"]}
        {domain_filter_sn}
        {pending_filter_sn}
      RETURN count(sn) AS refine_docs
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE {rules["enrich_parents"]}
        {domain_filter_sn}
        {pending_filter_sn}
      RETURN count(sn) AS enrich_parents
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE sn.origin = 'derived'
        AND sn.parent_enriched_at IS NOT NULL
        {domain_filter_sn}
        {scope_filter_sn}
      RETURN count(sn) AS enrich_parents_done
    }}
    CALL {{
      MATCH (s:StandardNameSource)
      WHERE s.status IN ['composed', 'attached', 'vocab_gap', 'failed']
        {domain_filter_src}
        {scope_filter_src}
      RETURN count(s) AS generate_name_done
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE sn.reviewer_score_name IS NOT NULL
        {domain_filter_sn}
        {scope_filter_sn}
      RETURN count(sn) AS review_name_done
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE coalesce(sn.chain_length, 0) > 0
        {domain_filter_sn}
        {scope_filter_sn}
      RETURN count(sn) AS refine_name_done
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE sn.docs_stage IS NOT NULL AND sn.docs_stage <> 'pending'
        {domain_filter_sn}
        {scope_filter_sn}
      RETURN count(sn) AS generate_docs_done
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE sn.reviewer_score_docs IS NOT NULL
        {domain_filter_sn}
        {scope_filter_sn}
      RETURN count(sn) AS review_docs_done
    }}
    CALL {{
      MATCH (sn:StandardName)
      WHERE coalesce(sn.docs_chain_length, 0) > 0
        {domain_filter_sn}
        {scope_filter_sn}
      RETURN coalesce(sum(sn.docs_chain_length), 0) AS refine_docs_done
    }}
    RETURN generate_name, review_name, refine_name,
           generate_docs, review_docs, refine_docs, enrich_parents,
           generate_name_done, review_name_done, refine_name_done,
           generate_docs_done, review_docs_done, refine_docs_done,
           enrich_parents_done
    """
    params: dict[str, object] = pool_admission_params(
        min_score=min_score, rotation_cap=rotation_cap
    )
    params["drain_scope_id"] = drain_scope_id

    params["max_compose_attempts"] = _MAX_COMPOSE_CLAIM_ATTEMPTS
    params["frozen_name_stages"] = list(_PIPELINE_FROZEN_NAME_STAGES)
    if domains:
        params["domains"] = list(domains)
    if scope_run_id:
        params["scope_run_id"] = scope_run_id
    if drain_scope_id:
        params["drain_scope_id"] = drain_scope_id
    pools = (
        "generate_name",
        "review_name",
        "refine_name",
        "generate_docs",
        "review_docs",
        "refine_docs",
        "enrich_parents",
    )
    rows = list(gc.query(query, **params))  # type: ignore[attr-defined]
    if not rows:
        raise RuntimeError("pending-count query returned no progress row")
    r = rows[0]
    required = {field for pool in pools for field in (pool, f"{pool}_done")}
    missing = required.difference(r)
    if missing:
        raise RuntimeError(
            f"pending-count query omitted required fields: {sorted(missing)}"
        )
    progress = {
        pool: {
            "pending": int(r[pool]),
            "done": int(r[f"{pool}_done"] or 0),
        }
        for pool in pools
    }
    if any(value < 0 for counts in progress.values() for value in counts.values()):
        raise RuntimeError("pending-count query returned a negative count")
    return progress


def _compute_pool_pending(
    gc: object,
    domains: list[str] | None,
    rotation_cap: int,
    min_score: float,
    scope_run_id: str | None = None,
    drain_scope_id: str | None = None,
    edits_only: bool = False,
) -> dict[str, int]:
    """Per-pool pending counts mirroring ``claim_*_batch`` predicates.

    Thin projection of :func:`_compute_pool_progress` — used by the run
    loop's exit watchdog and pool weighting, which only need the
    claimable backlog.
    """
    progress = _compute_pool_progress(
        gc,
        domains=domains,
        rotation_cap=rotation_cap,
        min_score=min_score,
        scope_run_id=scope_run_id,
        drain_scope_id=drain_scope_id,
        edits_only=edits_only,
    )
    return {k: v["pending"] for k, v in progress.items()}


def _docs_drain_factory(**run_kwargs: Any) -> Callable[[str, float], float | None]:
    """Build a campaign drain that runs one docs-only flush and returns its spend.

    Both the six-pool campaign drain and the harmonize apply drain invoke the
    same ``_run_sn_cmd`` docs-only flush; only their run-command kwargs differ
    (the campaign forwards the CLI's review caps, harmonize keeps the defaults).
    """

    def _drain(run_id: str, batch_cost_cap: float) -> float | None:
        row = _run_sn_cmd(
            cost_limit=batch_cost_cap,
            per_domain_limit=None,
            dry_run=False,
            skip_generate=True,
            docs_only=True,
            flush=True,
            source="dd",
            scope_run_id=run_id,
            **run_kwargs,
        )
        # The pool session bills LLMCost under its own run_id, not the campaign
        # scope run_id — return the session's measured spend so the ceiling
        # accounts real dollars.
        if row is None:
            return None
        cost = row.get("cost_spent")
        return float(cost) if cost is not None else None

    return _drain


def _run_sn_cmd(
    *,
    cost_limit: float,
    time_limit: float | None = None,
    compose_model: str | None = None,
    per_domain_limit: int | None,
    dry_run: bool,
    quiet: bool,
    domains: tuple[str, ...] = (),
    verbose: bool = False,
    min_score: float | None = None,
    rotation_cap: int | None = None,
    escalation_model: str | None = None,
    review_name_backlog_cap: int | None = None,
    review_docs_backlog_cap: int | None = None,
    skip_generate: bool = False,
    skip_review: bool = False,
    names_only: bool = False,
    docs_only: bool = False,
    flush: bool = False,
    source: str = "dd",
    override_edits: list[str] | None = None,
    only: str | None = None,
    max_sources: int | None = None,
    scope_run_id: str | None = None,
    scope_size_hint: int | None = None,
    drain_scope_id: str | None = None,
    drain_paths: tuple[str, ...] = (),
    drain_dd_version: str | None = None,
    edits_only: bool = False,
    skip_global_maintenance: bool = False,
    scope_started_callback: Callable[[], None] | None = None,
    preview_focus_paths: tuple[str, ...] = (),
) -> dict[str, Any] | None:
    """Execute the pool-based SN orchestrator with Rich progress display.

    Uses the ``run_discovery()`` harness for 3-press shutdown,
    periodic ticker, graph-refresh, and service monitoring.
    Falls back to plain-mode logging when Rich is unavailable.

    Returns the flattened run summary (:func:`summary_table` row — session
    ``run_id``, measured ``cost_spent``, counters) so callers such as the
    campaign runner can account spend billed under the pool session's own
    run id; ``None`` when no summary was produced (e.g. dry-run).
    """
    import uuid as _uuid

    from rich.console import Console
    from rich.table import Table

    from iter_codex.cli.discover.common import (
        DiscoveryConfig,
        run_discovery,
        setup_logging,
        use_rich_output,
    )
    from iter_codex.standard_names.loop import (
        run_sn_pools,
        summary_table,
    )

    # A run that carries a scope changes nothing outside it. The scope reaches
    # this boundary as a run id (focus, exact-name and edit launches all stamp
    # one) or as the edits predicate, so the graph-wide maintenance passes are
    # dropped here whichever caller assembled the run and whether or not it
    # repeated the explicit flag.  An edits-only run names its scope by
    # predicate and the loop accepts a bypass only for a run id, so bind its
    # pending successors here: every caller then hands the loop a scope it can
    # honour, and no pending successor means there is nothing to run.
    if edits_only and scope_run_id is None:
        scope_run_id = _bind_pending_edit_scope(dry_run=dry_run)
        if scope_run_id is None:
            logger.info("sn run: --edits found no pending edit successors")
            return None

    maintenance_policy = resolve_scope_maintenance(
        scope_run_id=scope_run_id,
        edits_only=edits_only,
        only_phase=only,
    )
    if maintenance_policy.refusal is not None:
        raise ValueError(maintenance_policy.refusal)
    if maintenance_policy.bypass_global_maintenance:
        skip_global_maintenance = True

    run_id = str(_uuid.uuid4())
    use_rich = not quiet and not dry_run and use_rich_output()
    can_generate_names = _run_can_generate_names(
        skip_generate=skip_generate,
        docs_only=docs_only,
        flush=flush,
        only=only,
    )
    local_compose_required = can_generate_names and _configured_local_compose_required(
        compose_model
    )

    # Pre-suppress console output BEFORE any heavy imports/inits so
    # rich-mode startup is silent.  Sweeps ALL registered loggers to
    # catch CamelCase LiteLLM names and any other third-party leaks.
    if use_rich:
        _suppress_console_handlers()

    # Build Rich display or fall back to plain logging
    display = None
    cli_console: Console | None = None
    _on_event: Callable[[dict[str, Any]], None] | None = None

    # Shared progress callable for both Rich and headless modes.  One
    # Cypher query returns pending (mirroring claim predicates) and done
    # (cross-run graph baseline) per pool; a 1 s cache serves both the
    # display ticker and the loop's exit watchdog.
    from iter_codex.graph.client import GraphClient as _GC

    _domains_list: list[str] | None = list(domains) if domains else None
    _rc = rotation_cap if rotation_cap is not None else 3
    _ms = min_score if min_score is not None else DEFAULT_MIN_SCORE
    _scope_run_id = scope_run_id
    _drain_scope_id = drain_scope_id
    _progress_cache: dict[str, tuple[float, dict[str, dict[str, int]]]] = {
        "v": (0.0, {})
    }

    def _query_pool_progress() -> dict[str, dict[str, int]]:
        """Read one uncached graph snapshot for terminality or display."""
        with _GC() as gc:
            return _compute_pool_progress(
                gc,
                domains=_domains_list,
                rotation_cap=_rc,
                min_score=_ms,
                scope_run_id=_scope_run_id,
                drain_scope_id=_drain_scope_id,
                edits_only=edits_only,
            )

    def _pool_progress_fn() -> dict[str, dict[str, int]]:
        """Cached per-pool counts for display refreshes."""
        import time as _t

        now = _t.monotonic()
        ts, val = _progress_cache["v"]
        if not val or (now - ts) > 1.0:
            val = _query_pool_progress()
            _progress_cache["v"] = (now, val)
        return val

    def _pool_pending_fn() -> dict[str, int]:
        # Terminality must never inherit a display cache entry observed before
        # the latest completion epoch.
        return {k: v["pending"] for k, v in _query_pool_progress().items()}

    if dry_run:
        from iter_codex.cli.utils import run_async
        from iter_codex.standard_names.loop import preview_sn_pools
        from iter_codex.standard_names.turn import exact_pool_from_only

        plan = run_async(
            preview_sn_pools(
                source=source,
                domains=domains,
                max_sources=max_sources,
                focus_paths=preview_focus_paths,
                names_only=names_only,
                docs_only=docs_only,
                flush=flush,
                skip_review=skip_review,
                skip_generate=skip_generate,
                only_pool=exact_pool_from_only(only),
                pending_fn=_pool_pending_fn,
            )
        )
        preview_console = Console(quiet=quiet)
        preview_console.print("[bold green]Standard Names dry-run plan[/bold green]")
        preview_console.print(
            f"Extraction candidates: {plan['extraction_candidates']} ({plan['source']})"
        )
        domain_label = ", ".join(plan["domains"]) or "none"
        preview_console.print(f"Domains: {domain_label}")
        pool_rows = [
            f"{pool} (pending={plan['pending'].get(pool, 0)})" for pool in plan["pools"]
        ]
        preview_console.print("Pools: " + (", ".join(pool_rows) or "none"))
        preview_console.print(
            "Graph writes: 0; claims: 0; LLM calls: 0; planned spend: $0.00"
        )
        return plan

    if use_rich:
        cli_console = Console()
        setup_logging("sn", "sn-compose", use_rich=True, verbose=verbose)

        # Cost gauge: graph-backed when available, else returns 0.0
        try:
            from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
                aggregate_spend_for_run,
            )

            def _cost_fn() -> float:
                return aggregate_spend_for_run(run_id)

        except ImportError:

            def _cost_fn() -> float:
                return 0.0

        from iter_codex.standard_names.display import SN6PoolDisplay

        display = SN6PoolDisplay(
            cost_limit=cost_limit,
            console=cli_console,
            progress_fn=_pool_progress_fn,
            accumulated_cost_fn=_cost_fn,
            flush=flush,
        )
        _on_event = display.on_event
    else:
        setup_logging("sn", "sn-compose", use_rich=False, verbose=verbose)
        cli_console = Console(quiet=quiet)
        if not quiet:
            cli_console.print(
                f"[bold]SN pipeline[/bold] "
                f"(budget=${cost_limit:.2f}"
                f"{f', time={time_limit:.0f}m' if time_limit else ''}"
                f"{f', min_score={min_score}' if min_score is not None else ''}"
                f"{', dry-run' if dry_run else ''})"
            )

    if not dry_run and not drain_scope_id:
        _require_embed_ready("sn run")

    # Build harness config — the SERVERS row mirrors the endpoints this
    # run actually uses: graph, the local embedding server, the local GPU
    # compose endpoint (when [sn-compose].api-base is set), and OpenRouter
    # (docs / refine / review quorum). Each seat uses its own configured route.
    _llm_checks = _sn_llm_service_checks(
        use_rich=use_rich,
        dry_run=dry_run,
        can_generate_names=can_generate_names,
        compose_model=compose_model,
    )

    disc_config = DiscoveryConfig(
        domain="standard-names",
        facility="sn",
        facility_config={},  # SN has no facility YAML
        model_section="sn-compose",
        display=display,
        check_graph=not dry_run,
        check_embed=not dry_run and not drain_scope_id,
        check_ssh=False,
        check_auth=False,
        check_model=False,  # The seat probes below check each configured route.
        verbose=verbose,
        suppress_loggers=[
            "iter_codex.standard_names",
            "iter_codex.graph",
            "iter_codex.embeddings",
            "iter_codex.discovery",
            "iter_codex.llm",
            "iter_codex.remote",
            "iter_codex.cli",
            "litellm",
            "httpx",
            "httpcore",
            "openai",
            "urllib3",
            "neo4j",
        ]
        if use_rich
        else [],
        extra_service_checks=_llm_checks,
    )

    async def async_main(stop_event, service_monitor):
        from iter_codex.standard_names.turn import exact_pool_from_only

        if local_compose_required:
            if service_monitor is None and not drain_scope_id:
                _require_local_compose_ready(compose_model)
            elif service_monitor is not None and not await _await_services_or_stop(
                service_monitor, stop_event
            ):
                return {"summary": None}

        summary = await run_sn_pools(
            cost_limit=cost_limit,
            time_limit_s=time_limit * 60 if time_limit else None,
            compose_model=compose_model,
            min_score=min_score,
            rotation_cap=rotation_cap,
            escalation_model=escalation_model,
            review_name_backlog_cap=review_name_backlog_cap,
            review_docs_backlog_cap=review_docs_backlog_cap,
            source=source,
            domains=domains,
            max_sources=max_sources,
            stop_event=stop_event,
            pending_fn=_pool_pending_fn,
            on_event=_on_event,
            display=display,
            scope_run_id=scope_run_id,
            scope_size_hint=scope_size_hint,
            drain_scope_id=drain_scope_id,
            drain_paths=drain_paths,
            drain_dd_version=drain_dd_version,
            edits_only=edits_only,
            names_only=names_only,
            docs_only=docs_only,
            flush=flush,
            skip_review=skip_review,
            skip_generate=skip_generate,
            only_pool=exact_pool_from_only(only),
            attach_only=(only == "attach"),
            reconcile_only=(only == "reconcile"),
            skip_global_maintenance=skip_global_maintenance,
            scope_started_callback=scope_started_callback,
        )
        return {"summary": summary}

    result = run_discovery(disc_config, async_main)
    summary = result.get("summary")
    if summary is None:
        return None

    row = summary_table(summary)

    if quiet:
        if not dry_run:
            _require_terminal_drain(
                str(row.get("stop_reason") or ""),
                maintenance_only=only in {"attach", "reconcile"},
            )
        return row

    # Print summary table (in both rich and plain mode, after display exits)
    out_console = cli_console or Console()
    table = Table(title=f"Run {row['run_id'][:8]}…")
    table.add_column("field", style="cyan")
    table.add_column("value", style="white")
    for key in (
        "stop_reason",
        "cost_spent",
        "cost_limit",
        "names_composed",
        "names_enriched",
        "names_reviewed",
        "names_regenerated",
        "elapsed_s",
    ):
        if key in row:
            table.add_row(key, str(row[key]))
    out_console.print(table)

    # Surface provider-exhaustion as an actionable error and non-zero exit:
    # this is an external (account-level) issue, not a code bug, but the
    # operator needs to know the run did not complete its intended work.
    if row.get("stop_reason") == "provider_budget_exhausted":
        out_console.print(
            "\n[red bold]Upstream LLM provider exhausted.[/red bold]\n"
            "  The configured OpenRouter account has insufficient credits "
            "for the docs / review models.\n"
            "  Top up the account or raise the spending cap, then re-run "
            "[bold]sn run[/bold] to resume the queued work.\n"
            "  Existing partial progress is preserved in the graph; the "
            "next run picks up where this one stopped."
        )
    if not dry_run:
        _require_terminal_drain(
            str(row.get("stop_reason") or ""),
            maintenance_only=only in {"attach", "reconcile"},
        )

    return row


def _require_terminal_drain(
    stop_reason: str, *, maintenance_only: bool = False
) -> None:
    """Require a proven empty pool drain or completed maintenance-only run."""
    if stop_reason == "no_eligible_work" or (
        maintenance_only and stop_reason == "completed"
    ):
        return
    raise SystemExit(4 if stop_reason == "provider_budget_exhausted" else 1)


def _execute_rename_cascade(
    *,
    rename_spec: str,
    dry_run: bool,
    override_edits: list[str],
    include_accepted: bool,
) -> None:
    """Run the parent-rename cascade and exit.

    Parses ``OLD:NEW``, invokes
    :func:`iter_codex.standard_names.cascade.rename_cascade`, and reports
    the plan (or applied changes) to the console.  Raises ``SystemExit``
    on usage / cascade error.
    """
    if ":" not in rename_spec:
        raise click.UsageError(
            f"--rename expects 'OLD:NEW' (got --rename {rename_spec})"
        )
    old_name, _, new_name = rename_spec.partition(":")
    old_name = old_name.strip()
    new_name = new_name.strip()
    if not old_name or not new_name:
        raise click.UsageError("--rename: both OLD and NEW must be non-empty")

    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.cascade import rename_cascade

    # The override_edits flag in sn run is per-name; for the cascade
    # operation we treat it as a boolean (override any catalog_edit).
    override_flag = bool(override_edits)

    with GraphClient() as gc:
        result = rename_cascade(
            gc,
            old_name,
            new_name,
            dry_run=dry_run,
            override_edits=override_flag,
            include_accepted=include_accepted,
        )

    mode = (
        "[bold yellow]DRY RUN[/bold yellow]"
        if result.dry_run
        else "[bold green]APPLIED[/bold green]"
    )
    console.print(
        f"\n{mode} rename cascade: [cyan]{old_name}[/cyan] → [cyan]{new_name}[/cyan]"
    )
    console.print(f"  descendants discovered: {result.total_descendants}")
    console.print(f"  planned renames:        {len(result.renamed)}")
    console.print(f"  skipped (independent):  {len(result.skipped)}")
    console.print(f"  conflicts:              {len(result.conflicts)}")

    if result.conflicts:
        console.print("\n[bold red]Conflicts (cascade aborted):[/bold red]")
        for c in result.conflicts:
            console.print(f"  - {c}")
        raise SystemExit(2)

    if result.renamed:
        console.print("\n[bold]Renames:[/bold]")
        for r in result.renamed[:50]:
            console.print(f"  [dim]{r['from']}[/dim] → [green]{r['to']}[/green]")
        if len(result.renamed) > 50:
            console.print(f"  ... and {len(result.renamed) - 50} more")

    if result.skipped:
        console.print("\n[bold]Skipped (independent identity):[/bold]")
        for s in result.skipped[:20]:
            console.print(f"  [dim]{s['name']}[/dim] — {s['reason']}")
        if len(result.skipped) > 20:
            console.print(f"  ... and {len(result.skipped) - 20} more")


def _note_pipeline_version_drift() -> None:
    """Log (never block) when the pipeline version changed since the last run.

    The catalog is a curated, incrementally-refined asset: prompts and vocab
    evolve with the project, and existing names are corrected through edits
    and campaigns — never wiped and regenerated. The composite pipeline hash
    stamped on each ``SNRun`` therefore serves as provenance (which prompt
    generation produced a name), not as a wipe trigger. A one-line INFO note
    keeps the drift visible in run logs without stopping anyone.

    Best-effort: if the graph is unreachable or the import fails, the
    function returns silently.
    """
    try:
        import json as _json

        from iter_codex.graph.client import GraphClient
        from iter_codex.standard_names.pipeline_version import (
            compute_pipeline_hash,
            diff_pipeline_hashes,
        )
    except ImportError:
        return

    try:
        current = compute_pipeline_hash()
        current_composite = current["_composite"]

        with GraphClient() as gc:
            rows = list(
                gc.query(
                    """
                    MATCH (r:SNRun)
                    WHERE r.pipeline_hash IS NOT NULL
                    RETURN r.pipeline_hash          AS composite,
                           r.pipeline_hash_detail   AS detail
                    ORDER BY r.started_at DESC
                    LIMIT 1
                    """
                )
            )
            if not rows:
                return
            row = rows[0]
            if row["composite"] == current_composite:
                return
            prev_detail: dict[str, str] = {}
            if row["detail"]:
                try:
                    prev_detail = _json.loads(row["detail"])
                except Exception:  # noqa: BLE001
                    pass
            changed_keys = diff_pipeline_hashes(prev_detail, current)
            logger.info(
                "Pipeline version drift since last run (%s) — expected as "
                "prompts/vocab evolve; new hash is stamped on this run.",
                ", ".join(changed_keys) or "detail unavailable",
            )
    except Exception:  # noqa: BLE001
        return


def _auto_sync_grammar(*, quiet: bool = False) -> None:
    """Idempotently sync the ISN grammar spec into the graph if stale.

    Compares the graph's active grammar content digest against the installed
    grammar inputs. The package version remains a provenance label, while the
    digest detects editable-package vocabulary changes that retain a version.
    A missing digest is stale so existing graph snapshots refresh once.

    Best-effort: any failure (graph unreachable, ISN missing) is logged and
    swallowed so it degrades gracefully rather than crashing a run.
    """
    try:
        from iter_codex.graph.client import GraphClient
        from iter_codex.standard_names.grammar_sync import (
            grammar_content_digest,
            sync_isn_grammar_to_graph,
        )
    except Exception:  # noqa: BLE001 — ISN absent / import failure
        logger.debug("auto grammar sync skipped (import failed)", exc_info=True)
        return

    try:
        installed_digest = grammar_content_digest()
        with GraphClient() as gc:
            rows = list(
                gc.query(
                    "MATCH (v:ISNGrammarVersion {active: true}) "
                    "RETURN v.version AS version, v.content_digest AS content_digest "
                    "LIMIT 1"
                )
                or []
            )
            active = rows[0] if rows else None
            if active and active.get("content_digest") == installed_digest:
                return  # already in sync — no-op
            sync_isn_grammar_to_graph(gc=gc)
        if not quiet:
            active_version = active.get("version") if active else None
            console.print(
                f"[dim]Grammar synced to ISN content {installed_digest[:19]}"
                f" (was {active_version or 'unset'}).[/dim]"
            )
    except Exception as exc:  # noqa: BLE001 — degrade gracefully
        logger.warning("auto grammar sync failed (continuing): %s", exc)


def _reject_unscoped_accepted_reset(
    *,
    reset_to: str | None,
    include_accepted: bool,
    flat_focus: list[str],
    dry_run: bool,
    retry_quarantined: bool,
    below_score: float | None,
    since: str | None,
    before: str | None,
    tier: str | None,
) -> None:
    """Hard-error the unscoped graph-wide accepted-wipe footgun.

    ``sn run --reset-to … --include-accepted`` with no scope resets/deletes
    *every* accepted (catalog-committed) standard name in the graph, and the
    review scores that earned acceptance are not recoverable without re-running
    the whole pipeline. Require the operator to
    scope the reset before opting into accepted names: either a ``--focus``
    path list (exact-path scope, recommended) or a row-level narrowing filter
    (``--retry-quarantined`` / ``--below-score`` / ``--since`` / ``--before``
    / ``--tier``). A ``--dry-run`` touches nothing, so previewing is allowed.
    """
    if reset_to is None or not include_accepted or dry_run:
        return
    scoped = bool(
        flat_focus
        or retry_quarantined
        or below_score is not None
        or since
        or before
        or tier
    )
    if not scoped:
        raise click.UsageError(
            "--reset-to with --include-accepted and no scope would reset every "
            "accepted (catalog-committed) standard name in the graph. Scope the "
            "reset with --focus <dd-path …> (recommended), or a narrowing filter "
            "(--retry-quarantined / --below-score / --since / --before / --tier), "
            "or drop --include-accepted."
        )


#: StandardName edit successors awaiting review.  This set *is* the scope of an
#: edits-only run: no DD path, exact name or run id was supplied, so the run's
#: claim predicates select exactly these rows (``edit_status='open'``) once the
#: run id below is stamped on them.  Terminal successors are excluded: a stale
#: ``edit_status`` left on a superseded or exhausted name is not work, and
#: including it would refuse the whole run at the exact-name preflight.
PENDING_EDIT_SCOPE_QUERY = (
    "MATCH (sn:StandardName) "
    "WHERE coalesce(sn.edit_status, '') = 'open' "
    "  AND NOT coalesce(sn.name_stage, '') IN $terminal_name_stages "
    "  AND NOT coalesce(sn.status, '') IN $terminal_statuses "
    "RETURN sn.id AS id ORDER BY sn.id"
)


def _bind_pending_edit_scope(*, dry_run: bool = False) -> str | None:
    """Give an edits-only run a run id over its pending successors.

    ``sn run --edits`` is a scoped run whose scope is the edits predicate, and
    the loop accepts a maintenance bypass only for a run that names its scope
    by run id.  This reads the pending successors, binds exactly them to a
    fresh run id with the same preflight an exact-name run uses (so a run's
    provenance and stale-stamp handling apply), and returns that id.  Returns
    ``None`` when no edit successor is pending, which is a no-op rather than an
    empty scoped run.
    """
    import uuid as _uuid

    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.graph_store import (
        graph_claim_scope,
        graph_foundation,
    )
    from iter_codex.standard_names.graph_store.graph_claim_scope import (
        ExactNameScopeConflict,
        scope_exact_standard_names,
    )

    with GraphClient() as gc:
        name_ids = [
            str(row["id"])
            for row in gc.query(
                PENDING_EDIT_SCOPE_QUERY,
                terminal_name_stages=sorted(
                    graph_claim_scope._EXACT_SCOPE_TERMINAL_NAME_STAGES
                ),
                terminal_statuses=sorted(
                    graph_claim_scope._EXACT_SCOPE_TERMINAL_STATUSES
                ),
            )
        ]
    if not name_ids:
        return None

    scope_run_id = str(_uuid.uuid4())
    try:
        scope_exact_standard_names(
            name_ids,
            scope_run_id,
            dry_run=dry_run,
            services=graph_foundation.services_for_call(),
        )
    except ExactNameScopeConflict as exc:
        raise click.UsageError(str(exc)) from exc
    return scope_run_id


@sn.command("run")
@click.option(
    "--source",
    type=click.Choice(["dd", "signals"]),
    default="dd",
    show_default=True,
    help="Source to extract candidates from",
)
@click.option(
    "--domain",
    "-d",
    "domains",
    multiple=True,
    callback=_split_whitespace,
    help=(
        "Physics domain(s) to seed. Repeatable; whitespace-separated values "
        "also accepted. Default: seed all eligible domains from DD."
    ),
)
@click.option(
    "--facility",
    type=str,
    default=None,
    help="Facility ID (required for signals source)",
)
@click.option(
    "-c",
    "--cost-limit",
    type=float,
    default=5.0,
    help="Maximum LLM cost in USD",
)
@click.option(
    "-t",
    "--time",
    "time_limit",
    type=float,
    default=None,
    help="Maximum runtime in minutes (e.g., 5). Pipeline shuts down gracefully when time expires.",
)
@click.option("--dry-run", is_flag=True, help="Preview extraction without LLM calls")
@click.option(
    "--force", is_flag=True, help="Re-generate names for already-named sources"
)
@click.option(
    "--revalidate",
    is_flag=True,
    help=(
        "Before extraction, sweep StandardName nodes with validation_status "
        "'pending' or 'quarantined' in the current scope (source/domain/ids "
        "filters) and clear validated_at so validate_worker re-runs ISN checks "
        "against the current grammar. Use after an ISN vocab/grammar update to "
        "clear legacy quarantines without a full regen."
    ),
)
@click.option(
    "--limit",
    type=int,
    default=None,
    help="Maximum number of DD paths to process",
)
@click.option(
    "--max-sources",
    "max_sources",
    type=int,
    default=None,
    help=(
        "Cap on total StandardNameSource nodes to seed across all domains. "
        "Prevents runaway queue growth when auto-seeding without --domain."
    ),
)
@click.option(
    "--compose-model",
    type=str,
    default=None,
    help="LLM model for name composition (default: reasoning model)",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
@click.option("-q", "--quiet", is_flag=True, help="Suppress non-error output")
@click.option(
    "--name",
    "exact_names",
    multiple=True,
    cls=_SpaceSplitMultiple,
    default=(),
    help=(
        "Scope the normal worker pools to existing StandardName identities. "
        "Repeatable; quoted whitespace-separated values are accepted. The "
        "complete set is preflighted atomically and never seeds DD sources."
    ),
)
@click.option(
    "--focus",
    "focus_paths",
    multiple=True,
    cls=_SpaceSplitMultiple,
    default=(),
    help=(
        "Focus on specific DD paths for full-pipeline processing. "
        "Runs the complete 6-pool pipeline (generate → review → refine → docs) "
        "scoped to only these items via run_id filtering. "
        "Accepts multiple --focus flags and/or quoted space-separated values "
        '(e.g., --focus "path/a path/b" --focus path/c). A token that is a file '
        "on disk is loaded as a schema_version 1 sn-sources manifest "
        "(config/sn_sources.schema.json); its sources are validated and expanded "
        "to focus paths, and a malformed manifest raises. "
        "(e.g., --focus standard_names/manifests/west_production_dd_paths.yaml)."
    ),
)
@click.option(
    "--batch",
    "batch_name",
    type=str,
    default=None,
    help=(
        "Scope the run to a committed manifest by NAME or path — "
        "'--batch west_production_dd_paths' resolves to standard_names/manifests/"
        "west_production_dd_paths.yaml and behaves exactly like --focus <that file>. The "
        "same token drives sn release --batch, keeping one batch identity "
        "across mop-up, release, and approval."
    ),
)
@click.option(
    "--drain-batch",
    "drain_batch",
    type=str,
    default=None,
    help=(
        "Drain one validated sn-sources manifest through the ordinary pools "
        "under an exact ephemeral graph scope. Incompatible with all other "
        "focus, reset, maintenance, family, signal, and campaign modes."
    ),
)
@click.option(
    "--reseed",
    is_flag=True,
    default=False,
    help=(
        "With --focus: re-stage focused paths that already carry a live "
        "accepted/approved name, resetting them to 'pending' for a full "
        "re-run. The default is gap-only — such paths are left untouched and "
        "only paths lacking a live accepted name are seeded and processed."
    ),
)
@click.option(
    "--reset-to",
    type=click.Choice(["extracted", "drafted"]),
    default=None,
    help=(
        "Reset standard names before generating. "
        "'extracted' clears matching SN nodes (full re-run); "
        "'drafted' resets existing drafted names (re-compose only)."
    ),
)
@click.option(
    "--from-model",
    type=str,
    default=None,
    help=(
        "Regenerate names produced by a specific model (substring match). "
        "Example: --from-model gemini matches 'openrouter/google/gemini-3.5-flash-lite'. "
        "Implies --force."
    ),
)
@click.option(
    "--reset-only",
    is_flag=True,
    default=False,
    help=(
        "Perform --reset-to cleanup then exit without running generation. "
        "Requires --reset-to. Useful for housekeeping without recomposing."
    ),
)
@click.option(
    "--since",
    type=str,
    default=None,
    help=(
        "Only reset/regenerate names with generated_at >= this ISO timestamp "
        "(e.g. '2026-04-19T10:00'). Combines with --reset-to and filters."
    ),
)
@click.option(
    "--before",
    type=str,
    default=None,
    help=(
        "Only reset/regenerate names with generated_at < this ISO timestamp. "
        "Combines with --since for a window."
    ),
)
@click.option(
    "--below-score",
    type=float,
    default=None,
    help=(
        "Only reset/regenerate names with reviewer_score_name < this value "
        "(0.0-1.0 scale). Requires prior `sn review` run."
    ),
)
@click.option(
    "--tier",
    type=str,
    default=None,
    help=(
        "Only reset/regenerate names with review_tier in this comma-separated "
        "list (e.g. 'poor,inadequate'). Requires prior `sn review` run."
    ),
)
@click.option(
    "--retry-quarantined",
    is_flag=True,
    default=False,
    help=("Shortcut: select names with validation_status=quarantined for regen."),
)
@click.option(
    "--retry-skipped",
    is_flag=True,
    default=False,
    help=(
        "Select skipped sources for run scoping only; this does not make them "
        "claimable or change lifecycle state. Release exact paths explicitly "
        "with `sn retry --skipped ... --reason ...`."
    ),
)
@click.option(
    "--retry-vocab-gap",
    is_flag=True,
    default=False,
    help=(
        "Select names with validation_status=quarantined AND a vocab_gap cause "
        "(or StandardNameSource.status=vocab_gap) for regen after ISN vocab "
        "updates."
    ),
)
@click.option(
    "--min-score",
    "min_score",
    type=float,
    default=DEFAULT_MIN_SCORE,
    show_default=True,
    help=(
        "Reviewer-score threshold for the refine pools.  Names / docs with a "
        "score below this value are routed to refine_name / refine_docs.  "
        "Sourced from ``defaults.DEFAULT_MIN_SCORE`` (0.80) when not provided."
    ),
)
@click.option(
    "--rotation-cap",
    "rotation_cap",
    type=int,
    default=DEFAULT_REFINE_ROTATIONS,
    show_default=True,
    help=(
        "Refinement rotations one name or documentation record may spend "
        "before it is marked exhausted.  A rotation is a CLAIMED attempt: on "
        "the name axis it is charged even when the attempt persists no "
        "successor, so a proposal the graph cannot accept — an identity that "
        "already exists, an ungrammatical candidate — cannot re-claim "
        "indefinitely.  Sourced from "
        "``[tool.iter-codex.sn].refine-rotations`` when not provided."
    ),
)
@click.option(
    "--escalation-model",
    "escalation_model",
    type=str,
    default=DEFAULT_ESCALATION_MODEL,
    show_default=True,
    help=(
        "Higher-capability model used on the last rotation the cap allows "
        "(refine_attempts == rotation_cap).  Sourced from "
        "``defaults.DEFAULT_ESCALATION_MODEL`` when not provided."
    ),
)
@click.option(
    "--review-name-backlog-cap",
    "review_name_backlog_cap",
    type=int,
    default=REVIEW_NAME_BACKLOG_CAP,
    show_default=True,
    help=(
        "Maximum pending review_name items before generate_name / refine_name "
        "pause.  Sourced from ``defaults.REVIEW_NAME_BACKLOG_CAP`` (200)."
    ),
)
@click.option(
    "--review-docs-backlog-cap",
    "review_docs_backlog_cap",
    type=int,
    default=REVIEW_DOCS_BACKLOG_CAP,
    show_default=True,
    help=(
        "Maximum pending review_docs items before generate_docs / refine_docs "
        "pause.  Sourced from ``defaults.REVIEW_DOCS_BACKLOG_CAP`` (200)."
    ),
)
@click.option(
    "--skip-review",
    is_flag=True,
    default=False,
    help="Skip the review phase (6-dimensional scoring).",
)
@click.option(
    "--names-only",
    "names_only",
    is_flag=True,
    default=False,
    help=(
        "Skip all docs pools (generate_docs, review_docs, refine_docs). "
        "Use for faster name-only iteration cycles at lower cost."
    ),
)
@click.option(
    "--docs-only",
    "docs_only",
    is_flag=True,
    default=False,
    help=(
        "Run ONLY the docs pools (generate_docs, review_docs, refine_docs) on "
        "already name-accepted names; skip name compose/review and auto-seeding. "
        "Use for budget-capped docs rotations."
    ),
)
@click.option(
    "--flush",
    is_flag=True,
    default=False,
    help=(
        "Drain existing work without composing new names. "
        "Skips auto-seeding and only the generate_name pool; drains "
        "review_name, refine_name, generate_docs, review_docs, refine_docs, "
        "and enrich_parents. Incompatible with --focus."
    ),
)
@click.option(
    "--edits",
    "edits_only",
    is_flag=True,
    default=False,
    help=(
        "Scope the run to pending sn-edit successors (edit_status='open') — "
        "no --focus/DD-path needed; an edit is already focused. Pairs with "
        "--only review (the common case: `sn run --only review --edits`). "
        "If combined with --focus, the two scopes are ANDed."
    ),
)
@click.option(
    "--scope-run-id",
    "scope_run_id",
    default=None,
    help=(
        "Restrict ALL pool claims to StandardNames stamped with this run_id. "
        "Leaves the global backlog untouched."
    ),
)
@click.option(
    "--skip-global-maintenance",
    is_flag=True,
    default=False,
    help=(
        "For a run bounded by --focus/--batch, --name, or --scope-run-id, "
        "bypass all "
        "global startup, background, and post-drain maintenance writes while "
        "running the normal scoped worker pools. A scoped run bypasses that "
        "maintenance whether or not this flag is given, so the flag is only "
        "needed to state the intent explicitly. Invalid without an explicit "
        "scope and with reset/reseed/revalidate or maintenance-only modes. With "
        "--dry-run, validate and preview the scope without graph mutation."
    ),
)
@click.option(
    "--only",
    "only_phase",
    type=click.Choice(TURN_PHASES, case_sensitive=False),
    default=None,
    help=(
        "Run only this phase — all others are skipped. "
        "extract/compose/validate/consolidate/persist select generation plus "
        "parent enrichment; enrich selects only ENRICH_PARENTS. "
        "review_name and refine_name select exactly one name-axis action; "
        "review/review_names retain their broader multi-pool behavior. "
        "attach backfills the DD-side HAS_STANDARD_NAME edge from provenance "
        "(no LLM, no pools)."
    ),
)
@click.option(
    "--override-edits",
    multiple=True,
    help=(
        "Standard name IDs to bypass pipeline protection for. "
        "Allows overwriting catalog-edited fields on these names only. "
        "Repeatable: --override-edits foo --override-edits bar."
    ),
)
@click.option(
    "--skip-clear-gate",
    is_flag=True,
    default=False,
    hidden=True,
    help=(
        "Deprecated no-op, retained so existing scripts don't break. "
        "The pipeline-version change check no longer blocks runs — drift "
        "is logged and the new hash is stamped on the run."
    ),
)
@click.option(
    "--reviewer-profile",
    "reviewer_profile",
    type=click.Choice(
        ["default", "quality-cost-balanced", "opus-only"], case_sensitive=False
    ),
    default="default",
    show_default=True,
    envvar="ITER_CODEX_SN_REVIEW_PROFILE",
    help=(
        "Reviewer model chain profile for the review phase. "
        "'default' and 'quality-cost-balanced' use configured RD-quorum chains; "
        "'opus-only' uses the configured single reviewer without quorum. "
        "Also read from ITER_CODEX_SN_REVIEW_PROFILE env var."
    ),
)
@click.option(
    "--rename",
    "rename_spec",
    type=str,
    default=None,
    help=(
        "Rename a StandardName and cascade through HAS_PARENT descendants. "
        "Format: 'OLD:NEW' (e.g. 'elongation:elongation_of_closed_flux_surface'). "
        "Short-circuits the normal pool loop — no LLM work is performed. "
        "Use --dry-run to preview, --override-edits to override catalog-edited "
        "descendants, and --include-accepted to override accepted descendants."
    ),
)
@click.option(
    "--include-accepted",
    is_flag=True,
    default=False,
    help=(
        "When used with --rename, allow renaming descendants whose "
        "name_stage is 'accepted'. Without this flag, the cascade "
        "refuses to touch catalog-authoritative names."
    ),
)
@click.option(
    "--campaign",
    "campaign",
    default=None,
    help=(
        "Documentation-refinement campaign scope: a defect-predicate selector "
        "over accepted names. Comma-separated tokens: 'prose[:class]' "
        "(typical_values/estimator_recipe/procedural_padding), 'audit[:substr]' "
        "(e.g. audit:decomposition, audit:latex), 'quarantined', or 'all'. "
        "Snapshots each member's docs to a DocsRevision, resets its docs "
        "pipeline, and drains through the normal docs pools in budgeted batches "
        "with a per-batch convergence gate. Requires --include-accepted; pair "
        "with --dry-run to write a reviewable manifest without mutating anything."
    ),
)
@click.option(
    "--campaign-manifest",
    "campaign_manifest",
    type=click.Path(dir_okay=False),
    default=None,
    help=(
        "Path for the --campaign --dry-run manifest (JSON). Defaults to "
        "campaign-manifest.json under ~/.local/share/iter-codex/campaigns/ "
        "(a generated run output, beside the logs — never the working "
        "directory)."
    ),
)
@click.option(
    "--campaign-batch-size",
    "campaign_batch_size",
    type=int,
    default=100,
    show_default=True,
    help="Names per campaign batch.",
)
@click.option(
    "--campaign-batch-cost-cap",
    "campaign_batch_cost_cap",
    type=float,
    default=None,
    help=("Per-batch cost cap (USD) for the scoped drain. Defaults to -c/--cost."),
)
@click.option(
    "--campaign-cost-ceiling",
    "campaign_cost_ceiling",
    type=float,
    default=None,
    help=(
        "Campaign-level cost ceiling (USD); halts between batches once "
        "cumulative spend reaches it. Defaults to -c/--cost."
    ),
)
@click.option(
    "--campaign-accept-rate",
    "campaign_accept_rate",
    type=float,
    default=0.90,
    show_default=True,
    help=(
        "Convergence gate: minimum fraction of touched docs accepted per "
        "batch before the campaign halts for root-causing."
    ),
)
@click.option(
    "--campaign-resume-from",
    "campaign_resume_from",
    type=int,
    default=0,
    show_default=True,
    help="Resume a campaign from this batch index (batches are idempotent).",
)
@click.option(
    "--campaign-pilot",
    "campaign_pilot",
    type=int,
    default=None,
    help=(
        "Reduce the campaign selection to a deterministic stratified pilot "
        "of N names — round-robin across physics domains, rotating defect "
        "classes within each domain. Pair with --dry-run to write the pilot "
        "manifest; the same N in a live run drains exactly those names."
    ),
)
@click.argument("paths", nargs=-1)
def sn_run(
    source: str,
    domains: tuple[str, ...],
    facility: str | None,
    cost_limit: float,
    time_limit: float | None,
    dry_run: bool,
    force: bool,
    limit: int | None,
    max_sources: int | None,
    compose_model: str | None,
    verbose: bool,
    quiet: bool,
    exact_names: tuple[str, ...],
    focus_paths: tuple[str, ...],
    paths: tuple[str, ...],
    batch_name: str | None,
    drain_batch: str | None,
    reseed: bool,
    reset_to: str | None,
    from_model: str | None,
    revalidate: bool,
    reset_only: bool,
    since: str | None,
    before: str | None,
    below_score: float | None,
    tier: str | None,
    retry_quarantined: bool,
    retry_skipped: bool,
    retry_vocab_gap: bool,
    min_score: float,
    rotation_cap: int,
    escalation_model: str,
    review_name_backlog_cap: int,
    review_docs_backlog_cap: int,
    skip_review: bool,
    names_only: bool,
    docs_only: bool,
    flush: bool,
    edits_only: bool,
    scope_run_id: str | None,
    skip_global_maintenance: bool,
    only_phase: str | None,
    override_edits: tuple[str, ...],
    skip_clear_gate: bool,
    reviewer_profile: str,
    rename_spec: str | None,
    include_accepted: bool,
    campaign: str | None,
    campaign_manifest: str | None,
    campaign_batch_size: int,
    campaign_batch_cost_cap: float | None,
    campaign_cost_ceiling: float | None,
    campaign_accept_rate: float,
    campaign_resume_from: int,
    campaign_pilot: int | None,
) -> None:
    """Generate standard names from a source.

    \b
    Scope routing:
      - Default: all-pool completion loop (all 6 pools concurrent)
      - With --focus: full 6-pool pipeline scoped to specific DD paths

    \b
    Focus paths can be provided as trailing arguments or via --focus:
      iter-codex sn run eq/path/a eq/path/b eq/path/c       # positional (simplest)
      iter-codex sn run --focus "path/a path/b" --focus c    # quoted space-sep
      iter-codex sn run --focus path/a --focus path/b        # repeated flags

    \b
    Examples:
      iter-codex sn run -c 50                                 # all 6 pools, full run
      iter-codex sn run --domain equilibrium -c 5             # scoped to one domain
      iter-codex sn run --domain equilibrium --domain transport  # two domains
      iter-codex sn run --domain "equilibrium transport" --dry-run  # same, space-sep
      iter-codex sn run --source signals --facility tcv --domain magnetics
      iter-codex sn run --names-only -c 5 eq/time_slice/profiles_1d/psi eq/time_slice/profiles_1d/q
      iter-codex sn run --focus eq/.../psi --focus eq/.../q   # debug multiple paths
      iter-codex sn run --reset-to drafted --reset-only
      iter-codex sn run --reset-to drafted --below-score 0.6 --reset-only
      iter-codex sn run --only link                   # resolve links only
      iter-codex sn run --override-edits foo --override-edits bar  # bypass protection on foo, bar
      iter-codex sn run --reviewer-profile quality-cost-balanced -c 5
      iter-codex sn run --min-score 0.85 --rotation-cap 5    # tighter thresholds
    """

    from iter_codex.settings import (
        bind_sn_review_profile,
        release_sn_review_profile,
    )

    # Click has already resolved explicit option > environment > default. Bind
    # that resolved value for this invocation only: the pools and every thread
    # they dispatch inherit the binding through the context, and it is released
    # when the command closes so a second invocation in the same process starts
    # from its own resolution rather than this one's.
    reviewer_profile = reviewer_profile.lower()
    _profile_token = bind_sn_review_profile(reviewer_profile)
    click.get_current_context().call_on_close(
        lambda: release_sn_review_profile(_profile_token)
    )

    if exact_names:
        scope_conflicts = {
            "--focus/paths": bool(focus_paths or paths),
            "--batch": batch_name is not None,
            "--drain-batch": drain_batch is not None,
            "--scope-run-id": scope_run_id is not None,
            "--source/--facility": source != "dd" or facility is not None,
            "--reset/--reseed/--revalidate": (
                reset_to is not None or reset_only or reseed or revalidate
            ),
            "--retry-quarantined": retry_quarantined,
            "--retry-skipped": retry_skipped,
            "--retry-vocab-gap": retry_vocab_gap,
            "--rename": rename_spec is not None,
            "--campaign": campaign is not None or campaign_manifest is not None,
        }
        conflicts = [flag for flag, present in scope_conflicts.items() if present]
        if conflicts:
            raise click.UsageError(
                "--name is mutually exclusive with " + ", ".join(conflicts)
            )

    if drain_batch:
        from iter_codex.settings import get_sn_review_profile_models

        drain_review_models = get_sn_review_profile_models(reviewer_profile)
        if len(drain_review_models) < 2:
            raise click.UsageError(
                "--drain-batch requires a reviewer profile resolving to at least "
                "two reviewer models"
            )
        incompatible = {
            "--source": source != "dd",
            "--domain": bool(domains),
            "--facility": facility is not None,
            "--focus/paths": bool(focus_paths or paths),
            "--batch": batch_name is not None,
            "--scope-run-id": scope_run_id is not None,
            "--skip-global-maintenance": skip_global_maintenance,
            "--reseed": reseed,
            "--reset-to/--reset-only": reset_to is not None or reset_only,
            "--force": force,
            "--revalidate": revalidate,
            "--selection filters": any(
                value is not None
                for value in (from_model, since, before, below_score, tier)
            ),
            "--retry selectors": any(
                (retry_quarantined, retry_skipped, retry_vocab_gap)
            ),
            "--pool modes": any(
                (skip_review, names_only, docs_only, flush, edits_only)
            ),
            "--maintenance mode": only_phase is not None,
            "--rename": rename_spec is not None,
            "--campaign": campaign is not None or campaign_manifest is not None,
            "--accepted/edit overrides": include_accepted or bool(override_edits),
            "--source limits": limit is not None or max_sources is not None,
        }
        conflicts = [flag for flag, present in incompatible.items() if present]
        if conflicts:
            raise click.UsageError(
                "--drain-batch is incompatible with " + ", ".join(conflicts)
            )

        from collections import Counter

        from iter_codex.settings import get_dd_version
        from iter_codex.standard_names.graph_store.graph_claim_scope import (
            ManifestDrainConflict,
            build_manifest_drain_plan,
            canonicalize_manifest_drain_paths,
            clear_manifest_drain_scope,
            prepare_manifest_drain_scope,
        )
        from iter_codex.standard_names.sources_manifest import (
            SourcesManifestError,
            load_sources_file,
            resolve_batch_token,
        )

        resolved = resolve_batch_token(drain_batch)
        if resolved is None:
            raise click.UsageError(
                f"--drain-batch {drain_batch!r}: no such sn-sources manifest"
            )
        try:
            drain_paths = canonicalize_manifest_drain_paths(load_sources_file(resolved))
        except (SourcesManifestError, ValueError) as exc:
            raise click.UsageError(str(exc)) from exc
        dd_version = get_dd_version()

        if dry_run:
            plan = build_manifest_drain_plan(drain_paths, dd_version=dd_version)
            counts = Counter(item["disposition"] for item in plan)
            console.print(
                "[bold]Bounded drain dry run[/bold]: "
                f"{len(plan)} exact DD path(s), DD {dd_version}; "
                + ", ".join(
                    f"{key}={counts[key]}"
                    for key in (
                        "accepted",
                        "active_in_flight",
                        "genuine_gap",
                        "non_nameable",
                        "ambiguous",
                    )
                )
            )
            return

        _require_local_compose_ready(compose_model)
        scope_id: str | None = None
        scope_owned_by_loop = False

        def mark_scope_started() -> None:
            nonlocal scope_owned_by_loop
            scope_owned_by_loop = True

        try:
            scope_id, initial_plan = prepare_manifest_drain_scope(
                drain_paths, dd_version=dd_version
            )
            initial_counts = Counter(item["disposition"] for item in initial_plan)
            console.print(
                "[bold]Bounded drain[/bold]: "
                f"{len(initial_plan)} exact DD path(s); "
                + ", ".join(
                    f"{key}={initial_counts[key]}"
                    for key in (
                        "accepted",
                        "active_in_flight",
                        "genuine_gap",
                        "non_nameable",
                        "ambiguous",
                    )
                )
            )
            final_row = _run_sn_cmd(
                cost_limit=cost_limit,
                time_limit=time_limit,
                compose_model=compose_model,
                per_domain_limit=None,
                dry_run=False,
                quiet=quiet,
                verbose=verbose,
                min_score=min_score,
                rotation_cap=rotation_cap,
                escalation_model=escalation_model,
                review_name_backlog_cap=review_name_backlog_cap,
                review_docs_backlog_cap=review_docs_backlog_cap,
                source="dd",
                drain_scope_id=scope_id,
                drain_paths=tuple(drain_paths),
                drain_dd_version=dd_version,
                skip_global_maintenance=True,
                scope_started_callback=mark_scope_started,
            )
            final_report = (final_row or {}).get("drain_report") or []
            final_counts = Counter(item["disposition"] for item in final_report)
            if final_report:
                console.print(
                    "[bold]Bounded drain final[/bold]: "
                    f"{len(final_report)} exact DD path(s); "
                    + ", ".join(
                        f"{key}={final_counts[key]}"
                        for key in (
                            "accepted",
                            "active_in_flight",
                            "genuine_gap",
                            "non_nameable",
                            "ambiguous",
                        )
                    )
                )
        except ManifestDrainConflict as exc:
            raise click.UsageError(str(exc)) from exc
        finally:
            if scope_id and not scope_owned_by_loop:
                import sys

                primary_exc = sys.exc_info()[1]
                try:
                    clear_manifest_drain_scope(scope_id)
                except Exception as cleanup_exc:  # noqa: BLE001
                    if primary_exc is None:
                        raise
                    logger.error(
                        "bounded drain pre-loop cleanup failed: %s", cleanup_exc
                    )
        return

    if skip_global_maintenance and rename_spec is not None:
        raise click.UsageError(
            "--skip-global-maintenance cannot be combined with --rename"
        )

    # --- Rename short-circuit ---
    # When --rename OLD:NEW is provided, run the parent-rename cascade and
    # exit immediately.  No LLM work is performed; the pool loop is bypassed.
    if rename_spec is not None:
        _execute_rename_cascade(
            rename_spec=rename_spec,
            dry_run=dry_run,
            override_edits=list(override_edits),
            include_accepted=include_accepted,
        )
        return

    # --- Apply --only overrides ---
    if only_phase:
        from iter_codex.standard_names.turn import skip_flags_from_only

        overrides = skip_flags_from_only(only_phase)
        if overrides.get("skip_generate", False):
            # When --only skips generate, also skip related pre-processing
            force = False
        if overrides.get("skip_review", False):
            skip_review = True
        if only_phase == "enrich":
            # The existing pool filters can express an enrich-only run without
            # adding another orchestrator flag: names-only removes docs,
            # skip-generate removes compose, and skip-review removes both review
            # and refine axes, leaving ENRICH_PARENTS alone.
            names_only = True
        # skip_generate handled via the overrides dict below
        skip_generate_from_only = overrides.get("skip_generate", False)
    else:
        skip_generate_from_only = False

    # Flatten --focus values (handled by _SpaceSplitMultiple.type_cast_value).
    # Merge with trailing positional paths argument.
    flat_focus = list(focus_paths) + list(paths)

    # --batch <name-or-path>: resolve against the committed manifest homes and
    # feed the file through the same focus machinery — one batch identity
    # across sn run / sn release / sn approve.
    if batch_name:
        from iter_codex.standard_names.sources_manifest import resolve_batch_token

        resolved_batch = resolve_batch_token(batch_name)
        if resolved_batch is None:
            raise click.UsageError(
                f"--batch {batch_name!r}: no such file, and no manifest named "
                f"'{batch_name}.yaml' under standard_names/manifests/ "
                "(or reviews/)."
            )
        flat_focus.append(str(resolved_batch))

    # A focus token that is a file on disk is an sn-sources manifest: validate it
    # against the schema and expand its sources to <ids>/<path> focus paths.
    # Bare DD paths pass through unchanged; a malformed manifest fails fast.
    if flat_focus:
        from iter_codex.standard_names.sources_manifest import (
            SourcesManifestError,
            expand_focus_tokens,
        )

        try:
            flat_focus = expand_focus_tokens(flat_focus)
        except SourcesManifestError as exc:
            raise click.UsageError(str(exc)) from exc

    # Coerce override_edits tuple to list for downstream
    _override_edits = list(override_edits) if override_edits else None

    # A scope is a promise about that scope's names: the graph-wide
    # maintenance passes are resolved here, once, from the concrete scope the
    # flags produced. Actions that cannot be bounded by a scope refuse with a
    # reason instead of quietly widening it.
    maintenance_policy = resolve_scope_maintenance(
        scope_run_id=scope_run_id,
        focus_paths=tuple(flat_focus),
        exact_names=tuple(exact_names),
        edits_only=edits_only,
        only_phase=only_phase,
        reset_to=reset_to,
        revalidate=revalidate,
    )

    # ── Validate --flush constraints ──────────────────────────────────
    if flush and flat_focus:
        raise click.UsageError("--flush and --focus are mutually exclusive")
    if docs_only and names_only:
        raise click.UsageError("--docs-only and --names-only are mutually exclusive")

    # Global-maintenance bypass is an explicit contract for a bounded pool run,
    # not a general way to suppress safety work. Keep it fail-closed at the CLI
    # boundary so a typo cannot turn an intended scoped operation into a global
    # drain. Reset/reseed and maintenance-only modes have their own graph-write
    # semantics and therefore cannot claim this contract.
    if skip_global_maintenance:
        if source != "dd":
            raise click.UsageError(
                "--skip-global-maintenance requires the DD pool orchestrator"
            )
        if not flat_focus and not scope_run_id and not exact_names:
            raise click.UsageError(
                "--skip-global-maintenance requires --focus/--batch, --name, "
                "or --scope-run-id"
            )
        if reseed:
            raise click.UsageError(
                "--skip-global-maintenance cannot be combined with --reseed"
            )
        if reset_to is not None or reset_only:
            raise click.UsageError(
                "--skip-global-maintenance cannot be combined with "
                "--reset-to/--reset-only"
            )
        if revalidate:
            raise click.UsageError(
                "--skip-global-maintenance cannot be combined with --revalidate"
            )
        if only_phase in GRAPH_WIDE_ONLY_PHASES:
            raise click.UsageError(
                f"--skip-global-maintenance cannot be combined with --only {only_phase}"
            )
        if campaign or campaign_manifest:
            raise click.UsageError(
                "--skip-global-maintenance cannot be combined with campaign modes"
            )
        if dry_run and not exact_names:
            scope_label = (
                f"{len(flat_focus)} focused DD path(s)"
                if flat_focus
                else f"run_id {scope_run_id}"
            )
            console.print(
                "[yellow]--skip-global-maintenance --dry-run:[/yellow] "
                f"would run normal worker pools for {scope_label}; "
                "no graph writes performed"
            )
            return

    # The bypass is a property of a scoped run, not an opt-in. The pool
    # orchestrator applies the same policy at its own boundary, so the scope's
    # promise holds whether the run arrives through this command or a direct
    # caller. A scoped run whose action cannot be bounded refuses here.
    if maintenance_policy.refusal is not None:
        raise click.UsageError(maintenance_policy.refusal)
    if maintenance_policy.bypass_global_maintenance:
        logger.info(
            "sn run: scope supplied — graph-wide maintenance is bypassed "
            "(scope_run_id=%s, focus=%d, exact=%d, edits=%s)",
            scope_run_id,
            len(flat_focus),
            len(exact_names),
            edits_only,
        )
        if not quiet:
            console.print(
                "[dim]Scoped run: graph-wide maintenance is bypassed; "
                "only this scope's names are touched.[/dim]"
            )

    # ── Guard the unscoped graph-wide accepted-wipe footgun ───────────
    # Fires before either reset branch so it covers --reset-only and the
    # default DD/signals reset path alike.
    _reject_unscoped_accepted_reset(
        reset_to=reset_to,
        include_accepted=include_accepted,
        flat_focus=flat_focus,
        dry_run=dry_run,
        retry_quarantined=retry_quarantined,
        below_score=below_score,
        since=since,
        before=before,
        tier=tier,
    )

    # ── --reset-only: execute reset then exit (all source types) ──────
    if reset_only:
        if reset_to is None:
            raise click.UsageError("--reset-only requires --reset-to")
        source_arg = "dd" if source == "dd" else "signals"
        ids_filter: str | None = None
        _tiers = [t.strip() for t in tier.split(",")] if tier else None
        _validation_status: str | None = None
        if retry_quarantined:
            _validation_status = "quarantined"
        _reset_filter_kwargs: dict[str, Any] = {
            "since": since,
            "before": before,
            "below_score": below_score,
            "tiers": _tiers,
            "validation_status": _validation_status,
        }
        from iter_codex.standard_names.graph_store.graph_catalog_reset import (
            clear_standard_names,
            reset_standard_names,
        )

        if reset_to == "extracted":
            n = clear_standard_names(
                source_filter=source_arg,
                ids_filter=ids_filter,
                path_allowlist=flat_focus or None,
                include_accepted=include_accepted,
                dry_run=dry_run,
                **_reset_filter_kwargs,
            )
            action = "would clear" if dry_run else "cleared"
            console.print(
                f"[yellow]--reset-to extracted:[/yellow] {action} {n} SN nodes"
            )
        elif reset_to == "drafted":
            # With --retry-quarantined the targets sit at any live stage
            # (reviewed/refining/accepted); select by the filter set and
            # re-stage them to 'drafted' for recompose.
            n = reset_standard_names(
                from_stage=None if retry_quarantined else "drafted",
                to_stage="drafted" if retry_quarantined else None,
                include_accepted=include_accepted,
                source_filter=source_arg,
                ids_filter=ids_filter,
                path_allowlist=flat_focus or None,
                dry_run=dry_run,
                **_reset_filter_kwargs,
            )
            action = "would reset" if dry_run else "reset"
            console.print(f"[yellow]--reset-to drafted:[/yellow] {action} {n} SN nodes")
        console.print(
            "[green]--reset-only:[/green] "
            f"{'preview' if dry_run else 'reset'} complete, "
            "exiting without generation"
        )
        return

    if not dry_run:
        _require_embed_ready("sn run")
        # Auto-sync the ISN grammar into the graph when the active grammar
        # version differs from the installed ISN package. Idempotent — a
        # no-op when already in sync — and best-effort (a sync failure logs
        # and continues rather than crashing the run). Runs once at startup,
        # before any pool launches; never on the per-name hot path.
        if not skip_global_maintenance:
            _auto_sync_grammar(quiet=quiet)
            # Pipeline-version drift note: the catalog is never wiped and
            # regenerated; prompt/vocab evolution is normal. Log drift for
            # provenance and carry on. Placed after the embed preflight so a
            # failed preflight aborts before ANY graph access, even reads
            # (--skip-clear-gate is a deprecated no-op kept for compatibility).
            _note_pipeline_version_drift()

    # Existing-name routing: one protected-aware preflight, then the ordinary
    # run_id-scoped worker predicates. No source is seeded or stamped, so the
    # generate pool has no eligible source and unrelated graph work remains
    # outside every claim query. --edits is passed through as an additional AND
    # predicate at the shared claim layer.
    if exact_names:
        import uuid as _uuid

        from iter_codex.standard_names.graph_store import graph_foundation
        from iter_codex.standard_names.graph_store.graph_claim_scope import (
            ExactNameScopeConflict,
            scope_exact_standard_names,
        )

        exact_scope_run_id = str(_uuid.uuid4())
        try:
            scoped = scope_exact_standard_names(
                list(exact_names),
                exact_scope_run_id,
                dry_run=dry_run,
                services=graph_foundation.services_for_call(),
            )
        except ExactNameScopeConflict as exc:
            raise click.UsageError(str(exc)) from exc
        if dry_run:
            console.print(
                "[green]Exact-name dry run:[/green] "
                f"{len(scoped['name_ids'])} existing name(s) eligible; "
                "no graph writes performed"
            )
            return
        _run_sn_cmd(
            cost_limit=cost_limit,
            time_limit=time_limit,
            compose_model=compose_model,
            per_domain_limit=limit,
            dry_run=False,
            quiet=quiet,
            domains=domains,
            verbose=verbose,
            min_score=min_score,
            rotation_cap=rotation_cap,
            escalation_model=escalation_model,
            review_name_backlog_cap=review_name_backlog_cap,
            review_docs_backlog_cap=review_docs_backlog_cap,
            skip_generate=skip_generate_from_only,
            skip_review=skip_review,
            names_only=names_only,
            docs_only=docs_only,
            flush=flush,
            source="dd",
            override_edits=_override_edits,
            only=only_phase,
            max_sources=max_sources,
            scope_run_id=exact_scope_run_id,
            scope_size_hint=len(scoped["name_ids"]),
            edits_only=edits_only,
            skip_global_maintenance=skip_global_maintenance,
        )
        return

    # ── --focus routing: full 6-pool pipeline scoped by run_id ────────
    if flat_focus:
        import uuid as _uuid

        from iter_codex.graph.client import GraphClient
        from iter_codex.standard_names.graph_store.graph_claim_scope import (
            partition_focus_by_accepted,
        )
        from iter_codex.standard_names.graph_store.graph_source_bindings import (
            merge_standard_name_sources,
        )

        scope_run_id = str(_uuid.uuid4())

        if dry_run:
            _run_sn_cmd(
                cost_limit=cost_limit,
                time_limit=time_limit,
                compose_model=compose_model,
                per_domain_limit=limit,
                dry_run=True,
                quiet=quiet,
                domains=domains,
                verbose=verbose,
                min_score=min_score,
                rotation_cap=rotation_cap,
                escalation_model=escalation_model,
                review_name_backlog_cap=review_name_backlog_cap,
                review_docs_backlog_cap=review_docs_backlog_cap,
                skip_generate=skip_generate_from_only,
                skip_review=skip_review,
                names_only=names_only,
                docs_only=docs_only,
                source=source,
                override_edits=_override_edits,
                only=only_phase,
                max_sources=max_sources,
                edits_only=edits_only,
                skip_global_maintenance=skip_global_maintenance,
                preview_focus_paths=tuple(flat_focus),
            )
            return

        # 1. Clear stale run_ids from previous focused runs of *these* paths.
        #    Both legs are bounded by the focus set: a run scoped to these paths
        #    does not own the rest of the catalogue, and its own claim predicates
        #    read this run's id, not the absence of other runs' stamps. An
        #    explicitly bypassed run leaves even these stamps alone.
        if not skip_global_maintenance:
            focus_source_ids = [f"dd:{path}" for path in flat_focus]
            with GraphClient() as gc:
                gc.query(
                    FOCUS_STAMP_CLEAR_CYPHER,
                    source_ids=focus_source_ids,
                )

        # Gap-only default: a focused path that already carries a live
        # accepted/approved name is left untouched — a focus mop-up must not
        # churn names the catalog already holds. --reseed opts back into the
        # reset-all behaviour (re-stage every focused path to 'pending').
        if not reseed:
            with GraphClient() as _pgc:
                gap_focus, accepted_focus = partition_focus_by_accepted(
                    flat_focus, gc=_pgc
                )
            if accepted_focus and not quiet:
                click.echo(
                    f"Gap-only: skipping {len(accepted_focus)} focused path(s) "
                    "with a live accepted name (use --reseed to re-stage them)"
                )
            flat_focus = gap_focus
            if not flat_focus:
                if not quiet:
                    click.echo(
                        "Gap-only: all focused paths already carry an accepted "
                        "name — nothing to do"
                    )
                return

        # 2. Seed StandardNameSource nodes for each focused path. A genuinely
        #    new DD source must be pinned to an exact DD version (the seed guard
        #    refuses to infer 'latest'), while a re-seed keeps its immutable
        #    stored pin. The focus set mixes both, so pass the current version
        #    as the batch default — it pins only the new sources; re-seeds
        #    ignore it. Per-source dicts carry no version, matching the re-seed
        #    contract.
        from iter_codex.settings import get_dd_version

        dd_ver = get_dd_version()
        sources = []
        for path in flat_focus:
            sources.append(
                {
                    "id": f"dd:{path}",
                    "source_type": "dd",
                    "source_id": path,
                    "dd_path": path,
                    "batch_key": "focus",
                    "status": "extracted",
                    "description": None,
                }
            )
        # Default (no --reseed) preserves each existing source's status so an
        # already-composed/attached source is not re-staged to 'extracted' and
        # re-composed; only genuinely-new sources are created (ON CREATE). Under
        # --reseed the whole focus set is re-staged for a full re-compose.
        written = merge_standard_name_sources(
            sources, force=reseed, default_dd_version=dd_ver
        )
        if not quiet:
            click.echo(f"Seeded {written} focus source(s) (run_id={scope_run_id[:8]}…)")

        # 3. Post-stamp run_id on the seeded SNS nodes.
        sns_ids = [f"dd:{p}" for p in flat_focus]
        with GraphClient() as gc:
            gc.query(
                "UNWIND $ids AS sid "
                "MATCH (sns:StandardNameSource {id: sid}) "
                "SET sns.run_id = $run_id",
                ids=sns_ids,
                run_id=scope_run_id,
            )

        # 4. Bind existing StandardNames for these paths to this run. Default is
        #    NO-RESET: names keep their stage/scores and cycle from where they
        #    are (drafted→review, reviewed→refine, extracted sources→compose) —
        #    re-staging in-flight items churns the hard tail (each pass re-shoots
        #    exhausted names). --reseed opts into the blunt re-stage-to-pending;
        #    targeted resets use --reset-to (handled above, before scope routing).
        from iter_codex.standard_names.graph_store import graph_foundation
        from iter_codex.standard_names.graph_store.graph_claim_scope import (
            scope_focus_names,
        )

        with GraphClient() as gc:
            scope_focus_names(
                sns_ids,
                scope_run_id,
                reset=reseed,
                gc=gc,
                services=graph_foundation.services_for_call(),
            )

        # 5. Route through the pool orchestrator with scope_run_id.
        _run_sn_cmd(
            cost_limit=cost_limit,
            time_limit=time_limit,
            compose_model=compose_model,
            per_domain_limit=limit,
            dry_run=dry_run,
            quiet=quiet,
            domains=domains,
            verbose=verbose,
            min_score=min_score,
            rotation_cap=rotation_cap,
            escalation_model=escalation_model,
            review_name_backlog_cap=review_name_backlog_cap,
            review_docs_backlog_cap=review_docs_backlog_cap,
            skip_generate=skip_generate_from_only,
            skip_review=skip_review,
            names_only=names_only,
            docs_only=docs_only,
            source=source,
            override_edits=_override_edits,
            only=only_phase,
            max_sources=max_sources,
            scope_run_id=scope_run_id,
            edits_only=edits_only,
            skip_global_maintenance=skip_global_maintenance,
        )
        return

    # Handle --reset-to BEFORE scope routing so it applies to BOTH the DD
    # pool-orchestrator path and the signals single-pass path; placing it after
    # the use_pools early-return would make --reset-to a silent no-op on the
    # default DD path. clear_standard_names rewinds orphaned
    # StandardNameSources to 'extracted' so the pool orchestrator's extract
    # phase re-composes them.
    if reset_to is not None and not dry_run:
        _tiers = [t.strip() for t in tier.split(",")] if tier else None
        _reset_filter_kwargs: dict[str, Any] = {
            "since": since,
            "before": before,
            "below_score": below_score,
            "tiers": _tiers,
            "validation_status": "quarantined" if retry_quarantined else None,
        }
        source_arg = "dd" if source == "dd" else "signals"
        from iter_codex.standard_names.graph_store.graph_catalog_reset import (
            clear_standard_names,
            reset_standard_names,
        )

        if reset_to == "extracted":
            # --reset-to extracted deletes matching SN nodes so they recompose
            # from their (authoritative) DD source. clear_standard_names deletes
            # only drafted-stage nodes unless include_accepted is set — thread
            # the flag through so a migration can re-derive accepted/quarantined
            # names (e.g. sn run --retry-quarantined --reset-to extracted
            # --include-accepted).
            n = clear_standard_names(
                source_filter=source_arg,
                path_allowlist=flat_focus or None,
                include_accepted=include_accepted,
                **_reset_filter_kwargs,
            )
            console.print(
                f"[yellow]--reset-to extracted:[/yellow] cleared {n} SN nodes"
            )
        elif reset_to == "drafted":
            n = reset_standard_names(
                from_stage=None if retry_quarantined else "drafted",
                to_stage="drafted" if retry_quarantined else None,
                include_accepted=include_accepted,
                source_filter=source_arg,
                path_allowlist=flat_focus or None,
                **_reset_filter_kwargs,
            )
            console.print(f"[yellow]--reset-to drafted:[/yellow] reset {n} SN nodes")

    # --campaign: budgeted, gated documentation-refinement campaign scoped by a
    # defect predicate. Dry-run writes a reviewable manifest and exits; a live
    # run drains the selection through the normal docs pools batch by batch,
    # snapshotting each member's docs to a DocsRevision and halting on the first
    # batch that fails the convergence gate.
    if campaign:
        from iter_codex.graph.client import GraphClient
        from iter_codex.standard_names.campaign import (
            CampaignBudget,
            CampaignRunner,
            CampaignSpec,
            ConvergenceThresholds,
            build_manifest,
            select_targets,
            stratified_pilot,
            write_manifest,
        )

        try:
            spec = CampaignSpec.parse(campaign)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

        if not include_accepted and not dry_run:
            raise click.UsageError(
                "--campaign refreshes docs on accepted (catalog-authoritative) "
                "names — pass --include-accepted to authorize, or --dry-run to "
                "write a manifest and preview."
            )

        with GraphClient() as gc:
            selection = select_targets(gc, spec, limit=limit)

        pilot_from: int | None = None
        if campaign_pilot is not None:
            pilot_from = selection.total
            selection = stratified_pilot(selection, campaign_pilot)

        if dry_run:
            manifest = build_manifest(
                selection,
                batch_size=campaign_batch_size,
                sample_size=(selection.total if campaign_pilot is not None else 20),
                pilot_from=pilot_from,
            )
            path = write_manifest(manifest, campaign_manifest)
            pilot_note = (
                f" (stratified pilot of {selection.total} from {pilot_from})"
                if pilot_from is not None
                else ""
            )
            console.print(
                f"[green]Campaign manifest[/green] ({spec.describe()}){pilot_note}: "
                f"{selection.total} accepted name(s), "
                f"{manifest['batch_plan']['n_batches']} batch(es) of "
                f"{campaign_batch_size}. Per-predicate: "
                f"{manifest['per_predicate']}. Per-domain: "
                f"{manifest['per_domain']}. Written to {path}"
            )
            return

        if selection.total == 0:
            console.print(
                "[yellow]Campaign selected no names — nothing to do.[/yellow]"
            )
            return

        budget = CampaignBudget(
            batch_size=campaign_batch_size,
            per_batch_cost_cap=(
                campaign_batch_cost_cap
                if campaign_batch_cost_cap is not None
                else cost_limit
            ),
            campaign_cost_ceiling=(
                campaign_cost_ceiling
                if campaign_cost_ceiling is not None
                else cost_limit
            ),
        )
        thresholds = ConvergenceThresholds(min_docs_accept_rate=campaign_accept_rate)
        # Gate adjudication spend is billed under its own scope id so it is
        # attributable without being mistaken for a drain's measured cost.
        campaign_gate_run_id = str(_uuid.uuid4())

        _campaign_drain = _docs_drain_factory(
            time_limit=time_limit,
            compose_model=compose_model,
            quiet=quiet,
            domains=domains,
            verbose=verbose,
            min_score=min_score,
            rotation_cap=rotation_cap,
            escalation_model=escalation_model,
            review_name_backlog_cap=review_name_backlog_cap,
            review_docs_backlog_cap=review_docs_backlog_cap,
            skip_review=skip_review,
        )

        from iter_codex.standard_names.campaign import default_audit_revalidate
        from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
            aggregate_spend_for_run,
        )

        console.print(
            f"[green]Campaign[/green] ({spec.describe()}): draining "
            f"{selection.total} name(s) in batches of {campaign_batch_size}…"
        )
        runner = CampaignRunner(spec, budget, thresholds)
        # The banned-prose grep is an over-inclusive candidate pre-filter; a
        # light LLM adjudicates each flagged refined doc so the convergence gate
        # halts on genuine reintroductions, not on legitimate definitional prose
        # (mathematical definitions, provenance/derivation among catalogued
        # quantities, taxonomy links) that good docs legitimately contain.
        from iter_codex.standard_names.prose_adjudicator import (
            make_prose_adjudicator,
        )

        # Model + effort come from [tool.iter-codex.sn-prose-adjudicator].
        # The gate contacts a provider, so it draws on the same per-batch cost
        # cap as the drain it adjudicates and records its spend under the
        # campaign scope rather than beside the budget.
        adjudicate_prose_fn = make_prose_adjudicator(
            cost_ceiling=budget.per_batch_cost_cap,
            run_id=campaign_gate_run_id,
        )
        with GraphClient() as gc:
            result = runner.run(
                gc=gc,
                target_ids=selection.ids,
                drain_fn=_campaign_drain,
                cost_fn=aggregate_spend_for_run,
                # Re-run the deterministic ISN audit on each refreshed batch so a
                # genuine defect re-quarantines instead of washing to 'valid'.
                audit_fn=default_audit_revalidate,
                start_batch=campaign_resume_from,
                adjudicate_prose_fn=adjudicate_prose_fn,
            )
        if result.halted:
            console.print(
                f"[red]Campaign halted[/red] after {result.batches_run} batch(es): "
                + "; ".join(result.halt_reasons)
                + (
                    f"  Resume with --campaign-resume-from {result.resume_from}"
                    if result.resume_from is not None
                    else ""
                )
            )
        else:
            console.print(
                f"[green]Campaign complete[/green]: {result.batches_run} batch(es), "
                f"{result.total_accepted}/{result.total_touched} docs accepted, "
                f"re-audit {result.total_audit_requarantined} re-quarantined / "
                f"{result.total_audit_cleared} cleared, "
                f"prose-adjudicator cleared {result.total_prose_adjudicated_clear} "
                f"grep flag(s) as legitimate, "
                f"spend ${result.total_cost:.2f}."
            )
        return

    # Handle --revalidate: clear validated_at on pending/quarantined SNs in the
    # current scope so validate_worker re-runs ISN checks without a full regen.
    # Quarantined names are included because a quarantine stamped under an older
    # grammar or gate is exactly what a re-validation is asked to reassess; a
    # genuine defect re-quarantines with the same finding. Must run BEFORE the
    # scope-routing below — both the pool orchestrator and the single-pass path
    # pick the cleared names up via claim_names_for_validation.
    if revalidate and not dry_run:
        from iter_codex.graph.client import GraphClient

        revalidate_domain: str | None = domains[0] if len(domains) == 1 else None
        with GraphClient() as gc:
            where_clauses = [
                "sn.validation_status IN ['pending', 'quarantined']",
                "sn.validated_at IS NOT NULL",
            ]
            params: dict[str, Any] = {}
            if revalidate_domain:
                where_clauses.append("sn.physics_domain = $domain")
                params["domain"] = revalidate_domain
            # No source scoping: provenance rides StandardNameSource /
            # PRODUCED_NAME (direct IMASNode / FacilitySignal HAS_STANDARD_NAME
            # links are legacy and sparse — a source-scoped EXISTS silently
            # excludes most of the backlog, e.g. every derived family parent),
            # and the validation drain that picks the cleared names up is
            # source-agnostic anyway.
            q = f"""
                MATCH (sn:StandardName)
                WHERE {" AND ".join(where_clauses)}
                WITH sn, sn.id AS id
                SET sn.validated_at = NULL, sn.claimed_at = NULL, sn.claim_token = NULL
                RETURN count(sn) AS n
            """
            rows = list(gc.query(q, **params))
            n = rows[0]["n"] if rows else 0
            console.print(
                f"[yellow]--revalidate:[/yellow] cleared validated_at on {n} "
                "pending/quarantined SN node(s)"
            )

    # --only validate is a maintenance drain, not a pipeline run: the pool
    # orchestrator carries no validation worker (pool-composed names are
    # admission-gated inline at persist time), so routing it into the pools
    # would compose new names and never re-stamp the cleared ones. Drain the
    # validation backlog directly — deterministic ISN checks, no LLM cost.
    if only_phase == "validate":
        from iter_codex.cli.utils import run_async
        from iter_codex.standard_names.worker_tasks.worker_compose_and_validate import (
            drain_validation_backlog,
        )

        if dry_run:
            console.print("[yellow]--only validate --dry-run:[/yellow] no-op")
            return
        totals = run_async(drain_validation_backlog())
        console.print(
            f"[green]Validation drain:[/green] {totals['validated']} name(s) "
            f"re-stamped, {totals['quarantined']} quarantined."
        )
        return

    # Scope-routing: default (DD source) → pool orchestrator.
    # Runs all 6 pools concurrently, sampling globally from the available
    # pool of StandardNameSource / StandardName nodes.
    # --domain is forwarded to scope the extract_phase seeding only;
    # the pools themselves are domain-agnostic.
    use_pools = source == "dd"

    if use_pools:
        _run_sn_cmd(
            cost_limit=cost_limit,
            time_limit=time_limit,
            compose_model=compose_model,
            per_domain_limit=limit,
            dry_run=dry_run,
            quiet=quiet,
            domains=domains,
            verbose=verbose,
            min_score=min_score,
            rotation_cap=rotation_cap,
            escalation_model=escalation_model,
            review_name_backlog_cap=review_name_backlog_cap,
            review_docs_backlog_cap=review_docs_backlog_cap,
            skip_generate=skip_generate_from_only,
            skip_review=skip_review,
            names_only=names_only,
            docs_only=docs_only,
            flush=flush,
            source=source,
            override_edits=_override_edits,
            only=only_phase,
            max_sources=max_sources,
            scope_run_id=scope_run_id,
            edits_only=edits_only,
            skip_global_maintenance=skip_global_maintenance,
        )
        return

    # Scope narrowing is domain-based rather than per-IDS, so it applies
    # uniformly to both DD and facility-signals sources.
    ids_filter_sp: str | None = None

    # Single-pass path uses a scalar domain_filter; derive from --domain tuple.
    domain_filter: str | None = domains[0] if len(domains) == 1 else None

    # Validate: signals source requires facility
    if source == "signals" and not facility:
        raise click.UsageError("--facility is required when --source is signals")

    # --from-model implies --force (selecting by model only makes sense for regeneration)
    if from_model:
        force = True

    # Surface accepted selectors that do not yet change source eligibility.
    if retry_skipped:
        logger.info("--retry-skipped set (source eligibility unchanged)")
    if retry_vocab_gap:
        logger.info("--retry-vocab-gap set (source eligibility unchanged)")

    from iter_codex.discovery.base.llm import set_litellm_offline_env

    set_litellm_offline_env()

    from iter_codex.cli.discover.common import (
        DiscoveryConfig,
        make_log_print,
        run_discovery,
        setup_logging,
        use_rich_output,
    )

    use_rich = use_rich_output()
    console_obj = setup_logging("sn", "sn", use_rich, verbose=verbose)
    log_print = make_log_print("sn", console_obj)

    # Suppress noisy loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    # Determine effective facility for state
    effective_facility = facility if source == "signals" else "dd"

    log_print("\n[bold]Standard Name Build[/bold]")
    log_print(f"  Source: {source}")
    if domain_filter:
        log_print(f"  Domain filter: {domain_filter}")
    if facility:
        log_print(f"  Facility: {facility}")
    if dry_run:
        log_print("  Mode: dry run")
    if force:
        log_print("  Force: re-generating all names")
    if from_model:
        log_print(f"  From model: {from_model} (substring match)")
    if limit:
        log_print(f"  Limit: {limit} paths")
    if compose_model:
        log_print(f"  Compose model: {compose_model}")
    log_print(f"  Cost limit: ${cost_limit:.2f}")
    log_print("")

    from iter_codex.standard_names.budget import BudgetManager
    from iter_codex.standard_names.pool_adapter import run_explicit_paths
    from iter_codex.standard_names.state import StandardNameBuildState

    # Build progress display
    display = None
    if use_rich and not quiet:
        try:
            from iter_codex.standard_names.progress import StandardNameProgressDisplay

            display = StandardNameProgressDisplay(
                source=source,
                console=console_obj,
                cost_limit=cost_limit,
                mode_label="DRY RUN" if dry_run else None,
            )
        except Exception:
            logger.debug("Could not create progress display", exc_info=True)

    # Resolve name-only batch size from pyproject default when unspecified.
    # Dense (physics_domain × unit) bins are the default: a (cluster × unit)
    # batch leaves about a third of paths alone in their own call, and a
    # quantity whose paths meet no sibling can leave a run with several
    # spellings of itself.
    name_only: bool = True
    name_only_batch_size: int = 50
    try:
        from iter_codex.settings import _get_section

        name_only_batch_size = int(
            _get_section("sn-compose").get("name-only-batch-size", 50)
        )
    except Exception:
        pass

    # Regeneration mode recomposes existing names and must only engage when the
    # operator explicitly asks for it via --min-score. Because the option carries
    # a non-None default (DEFAULT_MIN_SCORE), ``min_score is not None`` is always
    # true and would silently flip every ``sn run`` into regen. Gate on the click
    # parameter source so the default value does not count as an explicit request.
    try:
        from click.core import ParameterSource

        _score_source = click.get_current_context().get_parameter_source("min_score")
        regen = _score_source is not None and _score_source != ParameterSource.DEFAULT
    except Exception:
        # No active click context (direct call in tests) — fall back to the
        # presence check so an explicitly-passed score still engages regen.
        regen = min_score is not None

    state = StandardNameBuildState(
        facility=effective_facility,
        source=source,
        ids_filter=ids_filter_sp,
        domain_filter=domain_filter,
        facility_filter=facility,
        cost_limit=cost_limit,
        dry_run=dry_run,
        force=force,
        regen=regen,
        min_score=min_score,
        limit=limit,
        compose_model=compose_model,
        from_model=from_model,
        name_only=name_only,
        name_only_batch_size=name_only_batch_size,
        budget_manager=BudgetManager(cost_limit),
    )

    if display:
        display.set_engine_state(state)

    async def _run(stop_event, service_monitor):
        if service_monitor:
            state.service_monitor = service_monitor
        await run_explicit_paths(
            state,
            stop_event=stop_event,
            on_worker_status=display.on_worker_status if display else None,
        )
        return state.stats

    config = DiscoveryConfig(
        facility=effective_facility,
        domain="sn",
        facility_config={},
        display=display,
        check_graph=True,
        check_embed=False,
        check_ssh=False,
        check_auth=source != "dd",  # signals source might need auth
        check_model=not dry_run,
        model_section="sn-compose",
        suppress_loggers=[
            "iter_codex.standard_names",
        ],
        verbose=verbose,
    )

    result = run_discovery(config, _run)

    # Print summary
    if result:
        extracted = result.get("extract_count", 0)
        composed = result.get("generate_name_count", 0)
        attached = result.get("attachments", 0)
        validated = result.get("validate_valid", 0)
        compose_cost = result.get("compose_cost", 0.0)
        compose_model_name = result.get("compose_model", "")
        parts = [
            f"Extracted: {extracted}",
            f"Composed: {composed}",
        ]
        if attached:
            parts.append(f"Attached: {attached}")
        parts.append(f"Validated: {validated}")
        if compose_cost > 0:
            parts.append(f"Cost: ${compose_cost:.4f}")
        log_print(", ".join(parts))
        if compose_model_name:
            log_print(f"Model: {compose_model_name}")
        if dry_run:
            log_print("(dry run — no LLM calls or graph writes)")


def _run_role_bench(
    *,
    role: str,
    models: tuple[str, ...],
    sample: int | None,
    seed: int,
    reviewer_model: str | None,
    reasoning_effort: str | None,
    review_reasoning_effort: str | None,
    output: str | None,
    efforts: str | None = None,
) -> None:
    """Resolve seat defaults and dispatch to the matching role runner.

    Candidate defaults per seat are the incumbent plus the GPT-5.6 tiers the
    plan lists for that seat; --models overrides them. The held-out judge and
    the seat's production reasoning-effort are resolved from config so a bench
    reflects how the seat actually runs.
    """
    from datetime import UTC, datetime
    from pathlib import Path

    from iter_codex.cli.utils import run_async
    from iter_codex.settings import (
        get_model,
        get_reasoning_effort,
        get_sn_benchmark_candidate_models,
        get_sn_benchmark_reviewer_model,
        get_sn_review_docs_models,
        get_sn_review_names_models,
    )
    from iter_codex.standard_names import benchmark_roles as br

    def _dedup(seq: list[str | None]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for x in seq:
            if x and x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def _safe(fn, *a):
        try:
            return fn(*a)
        except Exception:
            return None

    # Incumbent = the seat's LIVE production model, read from its own pyproject
    # config so the bench always compares against what actually runs. No model
    # IDs are hardcoded here — the candidate slate comes from pyproject
    # [sn-benchmark].candidate-models.
    def _seat_incumbent(seat: str) -> str | None:
        if seat == "refine":
            return _safe(get_model, "sn-refine")
        if seat == "docs":
            return _safe(get_model, "sn-docs")
        if seat == "breaker-names":
            chain = _safe(get_sn_review_names_models) or []
            return chain[-1] if chain else None
        if seat == "breaker-docs":
            chain = _safe(get_sn_review_docs_models) or []
            return chain[-1] if chain else None
        if seat == "classifier":
            return _safe(get_model, "sn-classifier")
        # review-*/concurrency: no single production model to mark.
        return None

    candidates = list(get_sn_benchmark_candidate_models())
    incumbent = _seat_incumbent(role)

    if models:
        model_list: list[str] = []
        for m in models:
            model_list.extend(p.strip() for p in m.split(",") if p.strip())
    else:
        # Default slate = the seat's live incumbent (if any) + the candidates.
        model_list = _dedup([incumbent, *candidates])

    judge = reviewer_model or get_sn_benchmark_reviewer_model()
    refine_effort = get_reasoning_effort("sn-refine") or "high"
    review_effort = review_reasoning_effort or "high"

    # Effort dimension: sweep reasoning-effort so overthinking is measured, not
    # assumed. Only roles that thread effort into their LLM calls are swept;
    # each (model, effort) becomes its own row tagged `@effort`.
    sweep_roles = {
        "refine",
        "breaker-names",
        "breaker-docs",
        "review-names",
        "review-docs",
    }
    effort_sweep: list[str | None] = [
        e.strip() for e in (efforts or "").split(",") if e.strip()
    ]
    if not effort_sweep or role not in sweep_roles:
        effort_sweep = [None]

    def _dispatch(eff: str | None):
        r_eff = eff or review_effort
        f_eff = eff or reasoning_effort or refine_effort
        if role == "refine":
            corpus = br.load_refine_corpus(sample or 20, seed)
            return run_async(
                br.run_refine_bench(model_list, corpus, judge, incumbent, f_eff)
            )
        if role in ("breaker-names", "breaker-docs"):
            axis = "names" if role == "breaker-names" else "docs"
            corpus = br.load_breaker_corpus(sample or 30, seed, axis=axis)
            return run_async(
                br.run_breaker_bench(
                    model_list,
                    corpus,
                    axis=axis,
                    incumbent=incumbent,
                    reasoning_effort=r_eff,
                )
            )
        if role in ("review-names", "review-docs"):
            axis = "names" if role == "review-names" else "docs"
            corpus = br.load_discrimination_corpus(sample or 24, seed, axis=axis)
            return run_async(
                br.run_review_discrimination_bench(
                    model_list,
                    corpus,
                    axis=axis,
                    incumbent=incumbent,
                    reasoning_effort=r_eff,
                )
            )
        if role == "concurrency":
            return run_async(
                br.run_concurrency_bench(
                    model_list, concurrency=sample or 16, reasoning_effort=review_effort
                )
            )
        if role == "docs":
            docs_sample = br.load_docs_sample(sample or 20, seed)
            return run_async(
                br.run_docs_bench(model_list, docs_sample, judge, incumbent)
            )
        if role == "classifier":
            gold = br.load_classifier_gold()
            if sample:
                gold = gold[:sample]
            return run_async(br.run_classifier_bench(model_list, gold, incumbent))
        raise click.UsageError(f"Unknown role {role!r}")  # pragma: no cover

    if effort_sweep == [None]:
        report = _dispatch(None)
    else:
        report = None
        for eff in effort_sweep:
            rep = _dispatch(eff)
            for r in rep.results:
                r.model = f"{r.model} @{eff}"
            if report is None:
                report = rep
            else:
                report.results.extend(rep.results)
        report.provenance["efforts"] = [e for e in effort_sweep if e]

    br.render_role_report(report)

    if output is None:
        bench_dir = Path.home() / ".local" / "share" / "iter-codex" / "benchmarks"
        ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S")
        out_path = bench_dir / f"sn_rolebench_{role}_{ts}.json"
    else:
        out_path = Path(output)
    report.save_atomic(str(out_path))
    console.print(f"\n[green]Role report saved:[/green] {out_path}")


def _benchmark_fixture(physics: bool) -> tuple[str, list[str]]:
    """The reference fixture the extractor will read, and the paths it holds.

    One population per run: under ``--physics`` the extractor composes the
    hard-case set, otherwise the curated reference set. Both fixtures are
    committed, so the banner reports which one produced a run's figures.
    """
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    if physics:
        from iter_codex.standard_names.physics_judge import load_bench_paths

        fixture = repo_root / "research" / "physics_bench_paths.json"
        return (
            str(fixture.relative_to(repo_root)),
            [entry["path"] for entry in load_bench_paths()],
        )

    import iter_codex.standard_names.benchmark_reference as benchmark_reference

    fixture = Path(benchmark_reference.__file__).resolve()
    return (
        str(fixture.relative_to(repo_root)),
        list(benchmark_reference.REFERENCE_NAMES),
    )


@sn.command("bench")
@click.option(
    "--models",
    type=str,
    multiple=True,
    help="Model(s) to benchmark. Repeat for multiple or use commas. "
    "Defaults to [sn-benchmark].compose-models.",
)
@click.option(
    "--max-candidates",
    type=int,
    default=None,
    help="Limit to first N reference paths (default: the whole fixture in use)",
)
@click.option(
    "--runs",
    type=int,
    default=1,
    help="Runs per model for consistency check",
)
@click.option(
    "--temperature",
    type=float,
    default=0.0,
    help="LLM temperature (0.0 for reproducibility)",
)
@click.option(
    "--output",
    type=click.Path(),
    default=None,
    help="JSON report output path",
)
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
@click.option(
    "--reviewer-model",
    type=str,
    default=None,
    help="Single judge model for quality scoring (backward compat). "
    "Defaults to [sn-benchmark].reviewer-model.",
)
@click.option(
    "--reviewer-models",
    type=str,
    multiple=True,
    help="Reviewer model(s) for multi-reviewer matrix. Repeat or use commas. "
    "Defaults to [sn-benchmark].reviewer-models.",
)
@click.option(
    "--include-docs/--names-only",
    "include_docs",
    default=False,
    help="--include-docs: benchmark names + docs. "
    "--names-only: benchmark name generation only (default).",
)
@click.option(
    "--physics",
    is_flag=True,
    help="Run the physics-correctness judge (gold-set gated).",
)
@click.option(
    "--gold-set",
    "gold_set",
    type=click.Path(exists=True),
    default=None,
    help="Path to human gold labels (research/physics_bench_gold.json).",
)
@click.option(
    "--physics-judge-model",
    "physics_judge_model",
    default=None,
    help="Judge model (default: the calibrated sn-benchmark reviewer model).",
)
@click.option(
    "--reasoning-effort",
    "reasoning_effort",
    type=click.Choice(["low", "medium", "high", "max", "none"]),
    default=None,
    help="Override the compose reasoning effort (default: [sn-compose] config). "
    "Use to scan the effort axis with a fixed model: vary this and compare "
    "accuracy vs speed vs cost across runs.",
)
@click.option(
    "--review-reasoning-effort",
    "review_reasoning_effort",
    type=click.Choice(["low", "medium", "high", "max", "none"]),
    default=None,
    help="Override the REVIEWER reasoning effort (default: provider default). "
    "Use to scan the review-effort axis with a fixed reviewer set: measure "
    "bad-name catching vs cost across effort levels.",
)
@click.option(
    "--efforts",
    type=str,
    default=None,
    help="Comma-separated reasoning-effort sweep for --role (e.g. "
    "'minimal,low,medium,high'). Each (model, effort) becomes its own row "
    "(tagged @effort) so overthinking is measured, not assumed. Applies to the "
    "refine / breaker-* / review-* roles that thread effort into their calls.",
)
@click.option(
    "--rescore",
    type=click.Path(exists=True, dir_okay=False),
    default=None,
    help="Load an EXISTING benchmark report JSON and run ONLY the compose-time "
    "description-scoring pass on its stored candidates, then merge + write back "
    "(to --output if given, else in place). Does not re-run composition or "
    "names review.",
)
@click.option(
    "--role",
    type=click.Choice(
        [
            "refine",
            "breaker-names",
            "breaker-docs",
            "review-names",
            "review-docs",
            "docs",
            "classifier",
            "concurrency",
        ]
    ),
    default=None,
    help="Benchmark a specific PIPELINE SEAT instead of compose. Each role uses "
    "its production prompt, real graph fixtures, and the seat's reasoning-effort. "
    "--max-candidates bounds the fixture sample; --reviewer-model is the held-out "
    "judge where a role needs one.",
)
@click.option(
    "--seed",
    type=int,
    default=1729,
    help="Deterministic sample seed for --role fixture selection.",
)
def sn_bench(
    models: tuple[str, ...],
    max_candidates: int | None,
    runs: int,
    temperature: float,
    output: str | None,
    verbose: bool,
    reviewer_model: str | None,
    reviewer_models: tuple[str, ...],
    include_docs: bool,
    physics: bool,
    gold_set: str | None,
    physics_judge_model: str | None,
    reasoning_effort: str | None,
    review_reasoning_effort: str | None,
    efforts: str | None,
    rescore: str | None,
    role: str | None,
    seed: int,
) -> None:
    """Benchmark LLM models on standard name generation.

    Uses a fixed reference fixture for reproducible cross-model comparison:
    the curated DD paths, or the physics hard-case set under ``--physics``.
    The banner names the fixture in use. Results include grammar validity, reference
    overlap, reviewer quality scores, cost, and speed.

    When --models is omitted, loads the model list from
    [tool.iter-codex.sn-benchmark].compose-models in pyproject.toml.

    \b
    Examples:
      iter-codex sn bench
      iter-codex sn bench --max-candidates 5
      iter-codex sn bench --models anthropic/claude-sonnet-5.5 --models openai/gpt-6.1-sol
      iter-codex sn bench --models anthropic/claude-sonnet-5.5,openai/gpt-6.1-sol
      iter-codex sn bench --include-docs
    """
    from iter_codex.cli.discover.common import setup_logging

    setup_logging("sn", "sn-bench", use_rich=True)

    if verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.WARNING)

    # --- Per-role seat benchmark (production prompt + real graph fixtures) ---
    if role:
        _run_role_bench(
            role=role,
            models=models,
            sample=max_candidates,
            seed=seed,
            reviewer_model=reviewer_model,
            reasoning_effort=reasoning_effort,
            review_reasoning_effort=review_reasoning_effort,
            efforts=efforts,
            output=output,
        )
        return

    # --- Standalone description rescore of an existing report ---
    if rescore:
        from pathlib import Path

        from iter_codex.cli.utils import run_async
        from iter_codex.standard_names.benchmark import (
            BenchmarkReport,
            render_comparison_table,
            rescore_descriptions_report,
        )

        src_path = Path(rescore)
        report = BenchmarkReport.from_json(src_path.read_text())

        # Optional reviewer override for the rescore pass
        if reviewer_models:
            rev_list = []
            for m in reviewer_models:
                rev_list.extend(part.strip() for part in m.split(",") if part.strip())
            report.config.reviewer_models = rev_list
            report.config.reviewer_model = rev_list[0] if rev_list else None
        elif reviewer_model:
            report.config.reviewer_models = [reviewer_model]
            report.config.reviewer_model = reviewer_model

        rev_display = ", ".join(m.split("/")[-1] for m in report.config.reviewer_models)
        console.print("[bold]SN Benchmark — description rescore[/bold]")
        console.print(f"  Source report: {src_path}")
        console.print(f"  Reviewer(s): {rev_display}")
        console.print()

        report = run_async(rescore_descriptions_report(report))
        render_comparison_table(report)

        dest = Path(output) if output else src_path
        report.save_atomic(str(dest))
        console.print(f"\n[green]Report saved:[/green] {dest}")
        return

    from iter_codex.settings import (
        get_sn_benchmark_compose_models,
        get_sn_benchmark_reviewer_model,
        get_sn_benchmark_reviewer_models,
    )

    # Resolve model list: CLI flag → pyproject.toml → built-in defaults
    if models:
        # Support both --models a,b and --models a --models b
        model_list = []
        for m in models:
            model_list.extend(part.strip() for part in m.split(",") if part.strip())
    else:
        model_list = get_sn_benchmark_compose_models()

    if not model_list:
        raise click.UsageError(
            "No models configured. Pass --models or set "
            "[tool.iter-codex.sn-benchmark].compose-models in pyproject.toml."
        )

    # Resolve reviewer models: --reviewer-models → --reviewer-model → pyproject
    if reviewer_models:
        rev_list = []
        for m in reviewer_models:
            rev_list.extend(part.strip() for part in m.split(",") if part.strip())
    elif reviewer_model:
        rev_list = [reviewer_model]
    else:
        rev_list = get_sn_benchmark_reviewer_models()

    # Keep backward-compat reviewer_model as first in list
    rev_model_single = rev_list[0] if rev_list else get_sn_benchmark_reviewer_model()

    from iter_codex.standard_names.benchmark import (
        BenchmarkConfig,
        render_comparison_table,
        run_benchmark,
    )

    names_only = not include_docs
    fixture_label, reference_paths = _benchmark_fixture(physics)
    total_ref = len(reference_paths)
    effective_max = max_candidates if max_candidates else total_ref

    # Resolve output path early so run_benchmark can save incrementally
    from pathlib import Path

    if output is None:
        bench_dir = Path.home() / ".local" / "share" / "iter-codex" / "benchmarks"
        bench_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S")
        out_path = bench_dir / f"sn_benchmark_{ts}.json"
    else:
        out_path = Path(output)

    # "none" → explicit no-reasoning-budget; map to None-effort sentinel handled
    # downstream (config.reasoning_effort stays the literal string the override
    # passes through to acall_llm_structured).
    config = BenchmarkConfig(
        models=model_list,
        max_candidates=effective_max,
        runs_per_model=runs,
        temperature=temperature,
        reviewer_model=rev_model_single,
        reviewer_models=rev_list,
        names_only=names_only,
        output_path=str(out_path),
        physics_judge=physics,
        gold_set_path=gold_set,
        physics_judge_model=physics_judge_model,
        reasoning_effort=reasoning_effort,
        review_reasoning_effort=review_reasoning_effort,
    )

    mode_str = "names + docs" if include_docs else "names-only"
    rev_display = ", ".join(m.split("/")[-1] for m in rev_list)
    console.print("[bold]SN Benchmark[/bold]")
    console.print(f"  Models: {', '.join(model_list)}")
    console.print(
        f"  Reference paths: {min(effective_max, total_ref)}/{total_ref}"
        f"  ({fixture_label})"
    )
    console.print(f"  Runs per model: {runs}")
    console.print(f"  Temperature: {temperature}")
    console.print(f"  Reviewer(s): {rev_display}")
    console.print(f"  Mode: {mode_str}")
    console.print(f"  Output: {out_path}")
    console.print()

    from iter_codex.cli.utils import run_async

    # Gold-set calibration gate: validate the judge before trusting its scores.
    if physics and gold_set:
        import json as _json
        from functools import partial

        from iter_codex.settings import get_sn_benchmark_reviewer_model
        from iter_codex.standard_names.physics_judge import (
            judge_name_physics,
            run_calibration_gate,
        )

        gold = _json.loads(open(gold_set).read())
        jmodel = physics_judge_model or get_sn_benchmark_reviewer_model()
        cal = run_async(
            run_calibration_gate(gold, partial(judge_name_physics, model=jmodel))
        )
        console.print(
            f"[bold]Judge calibration:[/] trusted={cal['trusted']} "
            f"overall={cal['overall_agreement']} "
            f"hardcase={cal['hardcase_errors_caught']}/{cal['hardcase_errors_total']}"
        )
        if not cal["trusted"]:
            console.print(
                "[red]Judge FAILED calibration — physics scores are advisory; "
                f"hardcase misses: {cal['hardcase_misses']}. "
                "Fall back to human scoring.[/]"
            )

    report = run_async(run_benchmark(config))

    # Display comparison table
    render_comparison_table(report)

    # Display provenance
    prov = report.provenance
    if prov.codex_version or prov.codex_commit:
        console.print(
            f"\nProvenance: codex={prov.codex_version} ({prov.codex_commit}), "
            f"ISN={prov.isn_version}, DD={prov.dd_version}"
        )
    if report.dataset_hash:
        console.print(f"Dataset hash: {report.dataset_hash}")
    console.print(
        f"Source paths ({report.extraction_count}): "
        + ", ".join(report.extraction_source_ids[:5])
        + ("…" if len(report.extraction_source_ids) > 5 else "")
    )

    # Final atomic save (run_benchmark already saved incrementally)
    report.save_atomic(str(out_path))
    console.print(f"\n[green]Report saved:[/green] {out_path}")


@sn.command("coverage")
@click.option(
    "--physics-domain",
    "physics_domain",
    type=_PHYSICS_DOMAIN_CHOICE,
    default=None,
    help="Restrict eligibility counts to this physics domain.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON instead of rich tables.",
)
def sn_coverage(physics_domain: str | None, as_json: bool) -> None:
    """Pre-run coverage report: how many names do we expect to mint?

    Prints a three-section report:

    \b
      1. DD extract eligibility — leaves admitted by the naming rules.
      2. Already-minted coverage — existing StandardName catalog.
      3. Work remaining — uncovered paths + rough LLM cost estimate.

    \b
    Examples:
      iter-codex sn coverage
      iter-codex sn coverage --physics-domain equilibrium
      iter-codex sn coverage --json | jq .to_compose
    """
    from iter_codex.standard_names.coverage import compute_coverage

    try:
        report = compute_coverage(physics_domain=physics_domain)
    except Exception as exc:  # pragma: no cover
        console.print(f"[red]Error computing coverage:[/red] {exc}")
        raise SystemExit(1) from exc

    if as_json:
        click.echo(report.to_json())
        return

    # --- Rich output --------------------------------------------------------
    from rich.table import Table

    scope_label = (
        f"[bold cyan]{physics_domain}[/bold cyan]"
        if physics_domain
        else "[bold cyan]all domains[/bold cyan]"
    )
    console.print(f"\n[bold]SN Coverage Report[/bold] — scope: {scope_label}\n")

    # Section 1: DD eligibility
    elig_table = Table(title="1 · DD Extract Eligibility", show_header=True)
    elig_table.add_column("Metric", style="cyan")
    elig_table.add_column("Count", justify="right")
    elig_table.add_row(
        "[bold]Total eligible leaves[/bold]", f"[bold]{report.eligible_total:,}[/bold]"
    )
    elig_table.add_row("  … with HAS_ERROR edges", f"{report.eligible_with_errors:,}")
    console.print(elig_table)

    cat_table = Table(title="By node_category", show_header=True)
    cat_table.add_column("node_category", style="dim")
    cat_table.add_column("Count", justify="right")
    for k, v in sorted(report.eligible_by_category.items(), key=lambda x: -x[1]):
        cat_table.add_row(k, f"{v:,}")
    console.print(cat_table)

    nt_table = Table(title="By node_type", show_header=True)
    nt_table.add_column("node_type", style="dim")
    nt_table.add_column("Count", justify="right")
    for k, v in sorted(report.eligible_by_node_type.items(), key=lambda x: -x[1]):
        nt_table.add_row(k, f"{v:,}")
    console.print(nt_table)

    # Only show domain table when not filtered (it's redundant when filtered)
    if not physics_domain:
        dom_table = Table(title="By physics_domain (top 15)", show_header=True)
        dom_table.add_column("physics_domain", style="dim")
        dom_table.add_column("Count", justify="right")
        for k, v in sorted(report.eligible_by_domain.items(), key=lambda x: -x[1])[:15]:
            dom_table.add_row(k, f"{v:,}")
        console.print(dom_table)

    # Section 2: Already-minted
    console.print()
    minted_table = Table(title="2 · Already-Minted Coverage", show_header=True)
    minted_table.add_column("Metric", style="cyan")
    minted_table.add_column("Count", justify="right")
    minted_table.add_row(
        "[bold]Total StandardName nodes[/bold]", f"[bold]{report.sn_total:,}[/bold]"
    )
    minted_table.add_row(
        "  Error-sibling names (deterministic:dd_error_modifier)",
        f"{report.error_siblings_minted:,}",
    )
    minted_table.add_row(
        "  IMASNodes covered (HAS_STANDARD_NAME)", f"{report.covered_parents:,}"
    )
    console.print(minted_table)

    ps_table = Table(title="By name_stage", show_header=True)
    ps_table.add_column("name_stage", style="dim")
    ps_table.add_column("Count", justify="right")
    for k, v in sorted(report.sn_by_name_stage.items(), key=lambda x: -x[1]):
        ps_table.add_row(k, f"{v:,}")
    console.print(ps_table)

    vs_table = Table(title="By validation_status", show_header=True)
    vs_table.add_column("validation_status", style="dim")
    vs_table.add_column("Count", justify="right")
    for k, v in sorted(report.sn_by_validation_status.items(), key=lambda x: -x[1]):
        vs_table.add_row(k, f"{v:,}")
    console.print(vs_table)

    # Section 3: Work remaining
    console.print()
    work_table = Table(title="3 · Work Remaining", show_header=True)
    work_table.add_column("Metric", style="cyan")
    work_table.add_column("Value", justify="right")
    work_table.add_row(
        "[bold]To compose (uncovered leaves)[/bold]",
        f"[bold]{report.to_compose:,}[/bold]",
    )
    work_table.add_row("  … with HAS_ERROR edges", f"{report.to_compose_with_errors:,}")
    work_table.add_row(
        "  Expected error siblings (3×)", f"{report.expected_error_siblings:,}"
    )

    if report.cost_per_name is not None:
        work_table.add_row(
            "Avg cost/name (from SNRun telemetry)",
            f"${report.cost_per_name:.5f}",
        )
        if report.estimated_compose_cost is not None:
            work_table.add_row(
                "Estimated total compose cost",
                f"${report.estimated_compose_cost:.2f}",
            )
    else:
        work_table.add_row(
            "Cost estimate",
            "[dim]unknown — no prior SNRun telemetry[/dim]",
        )
    console.print(work_table)
    console.print()


@sn.command("sourceless")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON instead of rich tables.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write the JSON report to this path.",
)
def sn_sourceless(as_json: bool, output_path: Path | None) -> None:
    """Count live names that no source produces, under one rule and no exemption.

    The rule is the source invariant's, and the enumeration is its too: a name
    is counted when neither its status nor its name stage reads superseded and
    no non-stale ``PRODUCED_NAME`` source produces it. A name whose only
    producers are stale therefore reads as sourceless here, exactly as name
    search, ``read_source_paths`` and the write guard read it. No name is
    exempted from the count, and the ``source_paths`` list copied onto a name is
    never consulted: a count taken from it answered 2,609 where the producer
    edges answered 10.

    A name of derived origin whose children are its producer is counted like
    any other and carries ``derived_parent`` beside its ``live_children``, so a
    reader that exempts a derived parent does so from a listed attribute rather
    than from a count that has already removed it.

    ``--output`` writes the report — the same keys the command emits — to a
    file, so an evidence record of the population is regenerated by the command
    that measures it rather than transcribed from its output.

    \b
    Examples:
      iter-codex sn sourceless
      iter-codex sn sourceless --json
      iter-codex sn sourceless --output path/to/population.json
    """
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.source_reads import (
        count_live_names_without_source,
    )

    with GraphClient() as gc:
        report = count_live_names_without_source(gc)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        click.echo(f"wrote {output_path}")

    if as_json:
        click.echo(json.dumps(report, indent=2))
        return

    from rich.table import Table

    console.print(
        f"\n[bold]{report['count']}[/bold] live names have no live producer.\n"
    )
    if report["names"]:
        table = Table(title="Live names without a source", show_header=True)
        table.add_column("name", style="cyan")
        table.add_column("origin")
        table.add_column("name_stage")
        table.add_column("live children", justify="right")
        table.add_column("derived parent")
        for entry in report["names"]:
            table.add_row(
                entry["id"],
                entry["origin"] or "[dim]—[/dim]",
                entry["name_stage"] or "[dim]—[/dim]",
                str(entry["live_children"]),
                "yes" if entry["derived_parent"] else "",
            )
        console.print(table)
    console.print()


@sn.command("status")
@click.option(
    "--family",
    "family_seed",
    default=None,
    help="Show one sibling family (parent, anchor, members, drift) for a seed name.",
)
@click.option(
    "--contested",
    "show_contested",
    is_flag=True,
    default=False,
    help="List names in the 'contested' stage (failed re-review) awaiting "
    "adjudication, with their failing verdict.",
)
def sn_status(family_seed: str | None, show_contested: bool) -> None:
    """Show standard name statistics."""
    if show_contested:
        from iter_codex.standard_names.promote import list_contested

        rows = list_contested()
        if not rows:
            console.print("[green]No contested names.[/green]")
            return
        from rich.table import Table as RichTable

        console.print(f"[bold]Contested names:[/bold] {len(rows)}")
        ctable = RichTable(show_header=True)
        ctable.add_column("id")
        ctable.add_column("contested at")
        ctable.add_column("reason")
        for r in rows:
            ctable.add_row(
                str(r.get("id")),
                str(r.get("at") or "—"),
                str(r.get("reason") or "—"),
            )
        console.print(ctable)
        return
    if family_seed:
        from iter_codex.standard_names.harmonize import assemble_family

        family = assemble_family(family_seed)
        if family is None:
            console.print(f"[red]No family found for[/red] {family_seed!r}")
            raise SystemExit(1)
        console.print(f"[bold]Family for[/bold] {family_seed!r}")
        console.print(f"  Parent: {family.get('parent') or '—'}")
        console.print(f"  Grouping: {family['grouping']}")
        console.print(
            f"  Anchor: {family['anchor'] or '[yellow]none (deferred)[/yellow]'}"
        )
        for m in family["members"]:
            marker = " [cyan](anchor)[/cyan]" if m.get("id") == family["anchor"] else ""
            console.print(f"    - {m.get('id')}{marker}")
        return
    from iter_codex.graph.client import GraphClient

    try:
        from rich.table import Table as RichTable

        with GraphClient() as gc:
            result = gc.query(
                """
                MATCH (sn:StandardName)
                RETURN count(sn) AS total,
                       count(CASE WHEN 'dd' IN sn.source_types THEN 1 END) AS from_dd,
                       count(CASE WHEN 'signals' IN sn.source_types THEN 1 END) AS from_signals,
                       count(CASE WHEN 'derived' IN sn.source_types THEN 1 END) AS from_derived
            """
            )
            row = next(iter(result), None)
            if row:
                console.print(f"[bold]Standard Names:[/bold] {row['total']}")
                console.print(f"  From DD: {row['from_dd']}")
                console.print(f"  From signals: {row['from_signals']}")
                console.print(f"  From derived: {row['from_derived']}")
            else:
                console.print("No standard names in graph")

            # Validation status breakdown
            vstatus_result = gc.query(
                """
                MATCH (sn:StandardName)
                RETURN coalesce(sn.validation_status, 'unset') AS status,
                       count(sn) AS cnt
                ORDER BY cnt DESC
            """
            )
            if vstatus_result:
                console.print()
                console.print("[bold]Validation Status[/bold]")
                vtable = RichTable(show_header=True)
                vtable.add_column("Status")
                vtable.add_column("Count", justify="right")
                for vrow in vstatus_result:
                    vtable.add_row(vrow["status"], str(vrow["cnt"]))
                console.print(vtable)

            # Name stage breakdown
            name_stage_rows = list(
                gc.query("""
                MATCH (sn:StandardName)
                RETURN sn.name_stage AS stage, count(*) AS n
                ORDER BY n DESC
            """)
            )
            if name_stage_rows:
                console.print()
                console.print("[bold]Name Stage[/bold]")
                ns_table = RichTable(show_header=True)
                ns_table.add_column("Stage")
                ns_table.add_column("Count", justify="right")
                for ns_row in name_stage_rows:
                    ns_table.add_row(ns_row["stage"] or "—", str(ns_row["n"]))
                console.print(ns_table)

                # Acceptance rate
                ns = {r["stage"] or "—": r["n"] for r in name_stage_rows}
                accepted = ns.get("accepted", 0)
                superseded = ns.get("superseded", 0)
                total_incl = sum(ns.values())
                total_excl = total_incl - superseded
                rate_excl = 100 * accepted / max(total_excl, 1)
                rate_incl = 100 * accepted / max(total_incl, 1)
                console.print(
                    f"Acceptance rate (excl. superseded): "
                    f"[bold]{rate_excl:.1f}%[/bold] ({accepted} / {total_excl})"
                )
                console.print(
                    f"Acceptance rate (incl. superseded): "
                    f"[bold]{rate_incl:.1f}%[/bold] ({accepted} / {total_incl})"
                )

            # Docs stage breakdown
            docs_stage_rows = list(
                gc.query("""
                MATCH (sn:StandardName)
                RETURN sn.docs_stage AS stage, count(*) AS n
                ORDER BY n DESC
            """)
            )
            if docs_stage_rows:
                console.print()
                console.print("[bold]Docs Stage[/bold]")
                ds_table = RichTable(show_header=True)
                ds_table.add_column("Stage")
                ds_table.add_column("Count", justify="right")
                for ds_row in docs_stage_rows:
                    ds_table.add_row(ds_row["stage"] or "—", str(ds_row["n"]))
                console.print(ds_table)

            # Edit lifecycle (sn edit proposals riding the pipeline)
            edit_status_rows = list(
                gc.query("""
                MATCH (sn:StandardName)
                WHERE sn.edit_status IS NOT NULL
                RETURN sn.edit_status AS status, count(*) AS n
                ORDER BY n DESC
            """)
            )
            if edit_status_rows:
                console.print()
                console.print("[bold]Edits[/bold]")
                edit_table = RichTable(show_header=True)
                edit_table.add_column("Status")
                edit_table.add_column("Count", justify="right")
                for er in edit_status_rows:
                    edit_table.add_row(er["status"] or "—", str(er["n"]))
                console.print(edit_table)

                open_edit_rows = list(
                    gc.query("""
                    MATCH (sn:StandardName)
                    WHERE sn.edit_status = 'open'
                    RETURN sn.id AS id, sn.edit_mode AS edit_mode,
                           sn.edit_origin AS edit_origin,
                           sn.edit_requested_at AS edit_requested_at
                    ORDER BY sn.edit_requested_at DESC
                    LIMIT 10
                """)
                )
                if open_edit_rows:
                    open_table = RichTable(show_header=True)
                    open_table.add_column("ID")
                    open_table.add_column("Mode")
                    open_table.add_column("Origin")
                    open_table.add_column("Requested")
                    for oer in open_edit_rows:
                        requested = str(oer.get("edit_requested_at") or "—")[:19]
                        open_table.add_row(
                            oer["id"] or "—",
                            oer.get("edit_mode") or "—",
                            oer.get("edit_origin") or "—",
                            requested,
                        )
                    console.print("  [dim]open edits (most recent 10):[/dim]")
                    console.print(open_table)

            from iter_codex.standard_names.dd_gaps import get_dd_gap_stats

            dd_gap_stats = get_dd_gap_stats(gc)
            console.print()
            console.print("[bold]Data Dictionary Gaps[/bold]")
            gap_table = RichTable(show_header=True)
            gap_table.add_column("Status")
            gap_table.add_column("Count", justify="right")
            for status_name, count in sorted(dd_gap_stats["by_status"].items()):
                gap_table.add_row(status_name, str(count))
            gap_table.add_row("[bold]Total[/bold]", str(dd_gap_stats["total"]))
            console.print(gap_table)

            # Sibling-family harmonization state (stamped vs stale vs waiting)
            try:
                from iter_codex.standard_names.harmonize import (
                    build_worklist,
                )

                fam_rows = gc.query(
                    """
                    MATCH (c:StandardName)-[r:HAS_PARENT]->(p:StandardName)
                    WHERE r.operator_kind IN
                          ['projection', 'qualifier', 'coordinate', 'locus']
                      AND coalesce(c.name_stage, '') <> 'superseded'
                    WITH p, count(c) AS n,
                         sum(CASE WHEN c.docs_stage = 'accepted'
                             THEN 0 ELSE 1 END) AS waiting
                    WHERE n >= 2
                    RETURN count(p) AS families,
                           sum(CASE WHEN p.harmonized_group_signature IS NOT NULL
                               THEN 1 ELSE 0 END) AS stamped,
                           sum(CASE WHEN waiting > 0 THEN 1 ELSE 0 END)
                               AS awaiting_docs
                    """
                )
                fr = next(iter(fam_rows), None)
                if fr and fr["families"]:
                    drifted = build_worklist(gc=gc)
                    console.print()
                    console.print("[bold]Sibling Families[/bold]")
                    fam_table = RichTable(show_header=True)
                    fam_table.add_column("Metric")
                    fam_table.add_column("Count", justify="right")
                    fam_table.add_row("Families (n≥2)", str(fr["families"]))
                    fam_table.add_row("Harmonization-stamped", str(fr["stamped"]))
                    fam_table.add_row("Awaiting member docs", str(fr["awaiting_docs"]))
                    fam_table.add_row(
                        "Drift worklist (unstamped, n≥3, drift≥0.5)",
                        str(len(drifted)),
                    )
                    console.print(fam_table)
                    if drifted:
                        top = drifted[:5]
                        console.print(
                            "  [dim]top drifted:[/dim] "
                            + ", ".join(
                                f"{f.get('parent') or f.get('physical_base')}"
                                f" ({f['drift']:.2f})"
                                for f in top
                            )
                        )
                        console.print(
                            "  [dim]family report: sn harmonize --family <seed>[/dim]"
                        )
            except Exception:
                logger.debug("sn status: family block failed", exc_info=True)

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")

    # StandardNameSource status
    from rich.table import Table

    from iter_codex.standard_names.graph_store.graph_audits import (
        get_standard_name_source_stats,
    )

    source_stats = get_standard_name_source_stats()
    if source_stats:
        console.print()
        console.print("[bold]StandardNameSource Pipeline Status[/bold]")
        source_table = Table(show_header=True)
        source_table.add_column("Status")
        source_table.add_column("Count", justify="right")
        total = 0
        for status_name in [
            "extracted",
            "composed",
            "attached",
            "vocab_gap",
            "failed",
            "stale",
            "skipped",
        ]:
            count = source_stats.get(status_name, 0)
            total += count
            if count > 0:
                source_table.add_row(status_name, str(count))
        source_table.add_row("[bold]Total[/bold]", f"[bold]{total}[/bold]")
        console.print(source_table)

    # Skipped sources breakdown by reason (DD unit overrides, etc.)
    try:
        from iter_codex.standard_names.graph_store.graph_source_bindings import (
            get_skipped_source_counts,
        )

        skip_counts = get_skipped_source_counts()
    except Exception as exc:  # pragma: no cover — graph connection issues
        skip_counts = {}
        logger.debug("Could not fetch skipped source counts: %s", exc)

    if skip_counts:
        console.print()
        console.print("[bold]Skipped sources (by reason)[/bold]")
        skip_table = Table(show_header=True)
        skip_table.add_column("Skip Reason")
        skip_table.add_column("Count", justify="right")
        skip_total = 0
        for reason, count in skip_counts.items():
            skip_table.add_row(reason, str(count))
            skip_total += count
        skip_table.add_row("[bold]Total[/bold]", f"[bold]{skip_total}[/bold]")
        console.print(skip_table)

    # Latest SNRun (from sn run rotator)
    try:
        from iter_codex.graph.client import GraphClient

        with GraphClient() as gc:
            rr_rows = list(
                gc.query(
                    """
                MATCH (rr:SNRun)
                RETURN rr.id AS id,
                       rr.started_at AS started_at,
                       rr.stopped_at AS stopped_at,
                       rr.stop_reason AS stop_reason,
                       rr.elapsed_s AS elapsed_s,
                       rr.cost_spent AS cost_spent,
                       rr.cost_limit AS cost_limit,
                       rr.names_composed AS names_composed,
                       rr.names_enriched AS names_enriched,
                       rr.names_reviewed AS names_reviewed,
                       rr.names_regenerated AS names_regenerated,
                       rr.domains_touched AS domains_touched
                ORDER BY rr.started_at DESC
                LIMIT 1
                """
                )
            )
    except Exception as exc:  # pragma: no cover
        rr_rows = []
        logger.debug("Could not fetch latest SNRun: %s", exc)

    if rr_rows:
        rr = rr_rows[0]
        console.print()
        console.print("[bold]Latest Rotation (sn run)[/bold]")
        rr_table = Table(show_header=True)
        rr_table.add_column("Field")
        rr_table.add_column("Value")
        rr_table.add_row("id", str(rr["id"]))
        rr_table.add_row("started_at", str(rr["started_at"]))
        rr_table.add_row("stopped_at", str(rr["stopped_at"] or "—"))
        rr_table.add_row("stop_reason", str(rr["stop_reason"] or "—"))
        _elapsed = rr.get("elapsed_s")
        if _elapsed is not None:
            _es = float(_elapsed)
            if _es >= 3600:
                _elapsed_str = f"{int(_es // 3600)}h {int((_es % 3600) // 60)}m"
            elif _es >= 60:
                _elapsed_str = f"{int(_es // 60)}m {int(_es % 60)}s"
            else:
                _elapsed_str = f"{_es:.1f}s"
            rr_table.add_row("elapsed", _elapsed_str)
        rr_table.add_row(
            "cost",
            f"${float(rr['cost_spent'] or 0):.4f} / ${float(rr['cost_limit'] or 0):.2f}",
        )
        rr_table.add_row("names_composed", str(rr["names_composed"] or 0))
        rr_table.add_row("names_enriched", str(rr["names_enriched"] or 0))
        rr_table.add_row("names_reviewed", str(rr["names_reviewed"] or 0))
        rr_table.add_row("names_regenerated", str(rr["names_regenerated"] or 0))
        console.print(rr_table)

    # --- Linking integrity & review cost --------------------------------
    try:
        from iter_codex.graph.client import GraphClient

        with GraphClient() as gc:
            integrity = next(
                iter(
                    gc.query(
                        """
                        MATCH (sn:StandardName)
                        WITH count(sn) AS total_sn,
                             count(CASE WHEN NOT (sn)<-[:PRODUCED_NAME]-()
                                         AND sn.model <> 'deterministic:dd_error_modifier'
                                         AND sn.name_stage <> 'superseded'
                                   THEN 1 END) AS orphan_sn,
                             count(CASE WHEN sn.model = 'deterministic:dd_error_modifier'
                                   THEN 1 END) AS error_siblings
                        MATCH (s:StandardNameSource)
                        WITH total_sn, orphan_sn, error_siblings,
                             count(CASE WHEN s.status IN ['composed','attached']
                                         AND NOT (s)-[:PRODUCED_NAME]->()
                                   THEN 1 END) AS orphan_src
                        RETURN total_sn, orphan_sn, orphan_src, error_siblings
                        """
                    )
                ),
                None,
            )
    except Exception as exc:  # pragma: no cover — graph connection issues
        integrity = None
        logger.debug("Could not fetch linking integrity: %s", exc)

    if integrity:
        console.print()
        console.print("[bold]Linking Integrity[/bold]")
        li_table = Table(show_header=True)
        li_table.add_column("Metric")
        li_table.add_column("Count", justify="right")
        li_table.add_row(
            "Orphan StandardName (no PRODUCED_NAME edge, excl. error siblings & superseded)",
            str(integrity.get("orphan_sn", 0)),
        )
        li_table.add_row(
            "Error-sibling StandardNames (deterministic, no source link expected)",
            str(integrity.get("error_siblings", 0)),
        )
        li_table.add_row(
            "Orphan composed/attached source (no PRODUCED_NAME edge)",
            str(integrity.get("orphan_src", 0)),
        )
        console.print(li_table)

    try:
        from iter_codex.graph.client import GraphClient

        with GraphClient() as gc:
            review_totals = next(
                iter(
                    gc.query(
                        """
                        MATCH (r:StandardNameReview)
                        RETURN count(r) AS total_reviews,
                               count(r.llm_cost) AS reviews_with_cost,
                               coalesce(sum(r.llm_cost), 0.0) AS total_cost,
                               coalesce(sum(r.llm_tokens_in), 0) AS total_tokens_in,
                               coalesce(sum(r.llm_tokens_out), 0) AS total_tokens_out
                        """
                    )
                ),
                None,
            )
            cost_by_model = list(
                gc.query(
                    """
                    MATCH (r:StandardNameReview)
                    WHERE r.llm_cost IS NOT NULL
                    RETURN r.llm_model AS model,
                           count(r) AS n,
                           sum(r.llm_cost) AS cost_usd,
                           sum(r.llm_tokens_in) AS tokens_in,
                           sum(r.llm_tokens_out) AS tokens_out
                    ORDER BY cost_usd DESC
                    """
                )
            )
    except Exception as exc:  # pragma: no cover
        review_totals = None
        cost_by_model = []
        logger.debug("Could not fetch review cost: %s", exc)

    if review_totals:
        console.print()
        console.print("[bold]Review Cost[/bold]")
        rc_table = Table(show_header=True)
        rc_table.add_column("Metric")
        rc_table.add_column("Value", justify="right")
        total_reviews = review_totals.get("total_reviews", 0) or 0
        with_cost = review_totals.get("reviews_with_cost", 0) or 0
        rc_table.add_row("Review nodes", str(total_reviews))
        rc_table.add_row(
            "With cost recorded",
            f"{with_cost} ({100 * with_cost / max(total_reviews, 1):.1f}%)",
        )
        rc_table.add_row(
            "Total cost (USD)", f"${float(review_totals.get('total_cost') or 0):.4f}"
        )
        rc_table.add_row(
            "Total tokens in", str(review_totals.get("total_tokens_in") or 0)
        )
        rc_table.add_row(
            "Total tokens out", str(review_totals.get("total_tokens_out") or 0)
        )
        console.print(rc_table)

    if cost_by_model:
        console.print()
        console.print("[bold]Review Cost by Reviewer Model[/bold]")
        cm_table = Table(show_header=True)
        cm_table.add_column("Model")
        cm_table.add_column("Reviews", justify="right")
        cm_table.add_column("Cost (USD)", justify="right")
        cm_table.add_column("Tokens in", justify="right")
        cm_table.add_column("Tokens out", justify="right")
        for row in cost_by_model:
            cm_table.add_row(
                str(row.get("model") or "—"),
                str(row.get("n") or 0),
                f"${float(row.get('cost_usd') or 0):.4f}",
                str(row.get("tokens_in") or 0),
                str(row.get("tokens_out") or 0),
            )
        console.print(cm_table)


# =============================================================================
# Export / Preview / Release / Import — catalog workflow
# =============================================================================


def _run_export_cli(
    *,
    staging: str | None,
    min_score: float,
    include_unreviewed: bool,
    min_description_score: float | None,
    force: bool,
    skip_gate: bool,
    gate_only: bool,
    gate_scope: str,
    domain: str | None,
    override_edits: tuple[str, ...],
    include_sources: bool,
    names_only: bool,
) -> None:
    """Run the graph→staging export leg and render the CLI summary.

    Shared by ``sn release --export-only`` (graph → staging YAML, then
    stop — no tag/push). Reads StandardName nodes, applies quality gates
    (A/B/C/D), and writes YAML files to
    ``<staging>/standard_names/<domain>/<name>.yml``.

    Exit codes mirror the export semantics: 1 on blocking gate failure,
    2 on precondition (FileExists) error, 3 on internal error.
    """
    from pathlib import Path

    from rich.table import Table

    from iter_codex.settings import get_sn_staging_dir
    from iter_codex.standard_names.export import run_export

    staging_path = Path(staging) if staging else get_sn_staging_dir()
    staging_path.mkdir(parents=True, exist_ok=True)

    edits_list = list(override_edits) if override_edits else None

    console.print("\n[bold]Standard Name Export[/bold]")
    console.print(f"  Staging: {staging_path}")
    console.print(f"  Min score: {min_score}")
    if domain:
        console.print(f"  Domain: {domain}")
    if gate_only:
        console.print("  Mode: [yellow]gate-only (no YAML output)[/yellow]")
    if skip_gate:
        console.print("  Gates: [yellow]skipped[/yellow]")
    if not include_sources:
        console.print("  Sources: [dim]excluded (--no-include-sources)[/dim]")
    if edits_list:
        console.print(f"  Override edits: {', '.join(edits_list)}")
    console.print("")

    try:
        report = run_export(
            staging_dir=staging_path,
            min_score=min_score,
            include_unreviewed=include_unreviewed,
            min_description_score=min_description_score,
            domain=domain,
            force=force,
            skip_gate=skip_gate,
            gate_only=gate_only,
            gate_scope=gate_scope,
            override_edits=edits_list,
            include_sources=include_sources,
            names_only=names_only,
        )
    except FileExistsError as exc:
        console.print(f"[red]Precondition failure:[/red] {exc}")
        console.print("[dim]Use --force to overwrite.[/dim]")
        raise SystemExit(2) from exc
    except Exception as exc:
        console.print(f"[red]Export error:[/red] {exc}")
        raise SystemExit(3) from exc

    # ── Summary table ──────────────────────────────────────
    table = Table(title="Export Summary")
    table.add_column("metric", style="cyan")
    table.add_column("value", style="white")
    table.add_row("total candidates", str(report.total_candidates))
    table.add_row("exported", str(report.exported_count))
    table.add_row("excluded (below score)", str(report.excluded_below_score))
    table.add_row("excluded (unreviewed)", str(report.excluded_unreviewed))
    table.add_row("excluded (domain)", str(report.excluded_by_domain))
    console.print(table)

    # ── Gate results ───────────────────────────────────────
    if report.gate_results:
        console.print("\n[bold]Gate Results[/bold]")
        for gr in report.gate_results:
            status = "[green]PASS[/green]" if gr.passed else "[red]FAIL[/red]"
            if gr.skipped:
                status = "[dim]SKIP[/dim]"
            issues = f" ({len(gr.issues)} issue(s))" if gr.issues else ""
            console.print(f"  {gr.gate}: {status}{issues}")
            if not gr.passed and gr.issues:
                # Name the cause, not only the count: a refusal a reader cannot
                # name is a refusal they have to re-derive from the report.
                causes = sorted({str(issue.get("type")) for issue in gr.issues})
                console.print(f"    refused: {', '.join(causes)}")

    # ── Divergence entries ─────────────────────────────────
    if report.divergence_entries:
        console.print(
            f"\n[yellow]Divergence:[/yellow] {len(report.divergence_entries)} entries"
        )
        for de in report.divergence_entries[:10]:
            console.print(f"  ~ {de.name} ({de.field}): {de.detail}")
        if len(report.divergence_entries) > 10:
            console.print(f"  ... and {len(report.divergence_entries) - 10} more")

    # ── Exit code ──────────────────────────────────────────
    if not report.all_gates_passed:
        failed_gates = [g.gate for g in report.gate_results if not g.passed]
        console.print(
            f"\n[red]✗ Blocking gate failure(s):[/red] {', '.join(failed_gates)}"
        )
        raise SystemExit(1)

    console.print("\n[green]✓ Export complete[/green]")


@sn.command("preview")
@click.option(
    "--staging",
    type=click.Path(),
    default=None,
    help="Staging directory to preview (default: ~/.cache/iter-codex/staging)",
)
@click.option(
    "--export/--no-export",
    "do_export",
    default=True,
    help="Run sn export before serving (default: on). Use --no-export to serve an existing staging dir.",
)
@click.option(
    "--port",
    type=int,
    default=None,
    help="Port for the local preview server (default: 8000)",
)
@click.option(
    "--host",
    type=str,
    default=None,
    help=(
        "Host to bind to (default: 127.0.0.1). Pass 0.0.0.0 to expose "
        "the dev server to other machines on the network — useful when "
        "previewing over an SSH tunnel that other collaborators on the "
        "same cluster can reach."
    ),
)
def sn_preview(
    staging: str | None,
    port: int | None,
    host: str | None,
    do_export: bool,
) -> None:
    """Preview standard names via ISN catalog-site.

    \b
    Exports from graph and launches a local MkDocs dev server.
    Press Ctrl-C to stop. Use --no-export to serve an existing
    staging directory without re-exporting.

    \b
    SSH tunnel (required for remote access):
      ssh -L 8000:localhost:8000 <host>

    \b
    Examples:
      iter-codex sn preview
      iter-codex sn preview --no-export
      iter-codex sn preview --staging ./staging --no-export
      iter-codex sn preview --port 9090
    """
    from pathlib import Path

    from iter_codex.settings import get_sn_staging_dir
    from iter_codex.standard_names.preview import run_preview

    staging_path = Path(staging) if staging else get_sn_staging_dir()

    if do_export:
        from iter_codex.standard_names.export import run_export

        staging_path.mkdir(parents=True, exist_ok=True)
        console.print(f"  Exporting to [cyan]{staging_path}[/cyan]...")
        try:
            report = run_export(staging_dir=staging_path, force=True)
        except Exception as exc:
            console.print(f"[red]Export error:[/red] {exc}")
            raise SystemExit(3) from exc
        console.print(f"  Exported [green]{report.exported_count}[/green] names\n")

    catalog = staging_path / "catalog.yml"
    if not catalog.is_file():
        console.print(
            f"[red]No catalog.yml found at {staging_path}[/red]\n"
            "  Run [bold]sn export[/bold] first, or remove [bold]--no-export[/bold] flag."
        )
        raise SystemExit(2)

    console.print("\n[bold]Standard Name Preview[/bold]")
    console.print(f"  Staging: {staging_path}")
    if host:
        console.print(f"  Host: {host}")
    if port:
        console.print(f"  Port: {port}")
    console.print("")

    try:
        handle = run_preview(str(staging_path), port=port, host=host)
    except FileNotFoundError as exc:
        console.print(f"[red]Precondition failure:[/red] {exc}")
        raise SystemExit(2) from exc
    except Exception as exc:
        console.print(f"[red]Preview error:[/red] {exc}")
        raise SystemExit(3) from exc

    if handle.process is None:
        console.print(
            "[red]Could not start preview server.[/red]\n"
            "Ensure imas-standard-names is installed: "
            "uv pip install imas-standard-names"
        )
        raise SystemExit(3)

    console.print(f"  Preview URL: [link={handle.url}]{handle.url}[/link]")
    console.print("  Press [bold]Ctrl-C[/bold] to stop.\n")

    try:
        handle.process.wait()
    except KeyboardInterrupt:
        console.print("\n[dim]Shutting down preview server...[/dim]")
    finally:
        handle.stop()


@sn.command("release")
@click.argument("action", required=False, default=None)
@click.option(
    "-m",
    "--message",
    type=str,
    default=None,
    help="Release message (used for git tag annotation and commit)",
)
@click.option(
    "--bump",
    type=click.Choice(["major", "minor", "patch"], case_sensitive=False),
    default=None,
    help="Version bump type. Required when on a stable tag to start a new series.",
)
@click.option(
    "--final",
    "is_final",
    is_flag=True,
    help=(
        "Finalize the current RC through a fork-hosted release branch and "
        "upstream PR. The stable tag is created later by sn approve."
    ),
)
@click.option(
    "--remote",
    type=str,
    default=None,
    help=(
        "Git remote used for release-state reads. Review and final release "
        "branches always push to origin; this cannot redirect transport upstream."
    ),
)
@click.option(
    "--isnc",
    type=click.Path(),
    default=None,
    help="Path to ISNC git checkout (default: auto-discover)",
)
@click.option(
    "--staging",
    type=click.Path(),
    default=None,
    help="Staging directory (default: ~/.cache/iter-codex/staging)",
)
@click.option(
    "--skip-export",
    is_flag=True,
    help="Skip auto-export (use existing staging content). For custom filtering, run 'sn release --export-only' first.",
)
@click.option(
    "--skip-gate",
    is_flag=True,
    help="Skip export quality gates (ISN validation). Use during development.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate and report without making changes",
)
@click.option(
    "--names-only",
    "names_only",
    is_flag=True,
    help="Export names without requiring accepted docs (skip docs_stage gate)",
)
@click.option(
    "--batch",
    "batch_file",
    type=str,
    default=None,
    help=(
        "Cut a review-batch RC from a manifest (sn_sources or sn_names), given "
        "as a NAME ('west_production_dd_paths' resolves under standard_names/manifests/) or "
        "a path: mint the SN set, freeze it under manifests/reviews/"
        "<rc>.sn_names.yaml, export approved ∪ batch, branch + push to the "
        "fork, tag the branch head, and normally open a PR — all in one step. "
        "Use --no-pr for a tagged build without a PR. The same token drives "
        "sn run --batch for the mop-up half."
    ),
)
@click.option(
    "--target",
    "pr_target",
    type=click.Choice(["auto", "fork", "upstream"]),
    default="auto",
    show_default=True,
    help=(
        "[--batch] Where the review PR is raised. 'auto' follows the release "
        "mode: an RC batch targets the FORK (origin remote — safe rehearsal "
        "with the full gh review/merge flow); --final directs the PR UPSTREAM "
        "(the real catalog). The branch always pushes to the fork — upstream "
        "main is never pushed directly."
    ),
)
@click.option(
    "--pr-title",
    type=str,
    default=None,
    help=(
        "[--batch] Explicit review PR title. Requires --pr-body-file; the "
        "validated text takes precedence over generated notes."
    ),
)
@click.option(
    "--pr-body-file",
    type=click.Path(exists=True, dir_okay=False, readable=True),
    default=None,
    help=(
        "[--batch] File containing the explicit review PR body. Requires "
        "--pr-title; validated file bytes are published unchanged."
    ),
)
@click.option(
    "--notes/--no-notes",
    "llm_notes",
    default=True,
    show_default=True,
    help=(
        "[--batch] Synthesize a grounded PR description (release message + "
        "batch record + per-domain catalog diff) with the sn-release-notes "
        "model; --no-notes uses the deterministic static body."
    ),
)
@click.option(
    "--pr/--no-pr",
    "open_pr",
    default=True,
    show_default=True,
    help=(
        "[--batch] Open a catalog review PR after cutting the fork RC. "
        "--no-pr still pushes the review branch and RC tag for an in-work build."
    ),
)
@click.option(
    "--export-only",
    is_flag=True,
    help=(
        "Run only the graph→staging export leg and stop (no tag/push). "
        "Use the export-scoping flags below to control what is written; "
        "then 'sn release --skip-export -m ...' to publish the staged content."
    ),
)
@click.option(
    "--min-score",
    type=float,
    default=0.65,
    show_default=True,
    help="[export] Minimum reviewer_score_name for inclusion",
)
@click.option(
    "--include-unreviewed",
    is_flag=True,
    help="[export] Include names without a reviewer_score_name",
)
@click.option(
    "--min-description-score",
    type=float,
    default=None,
    help="[export] Secondary threshold on description sub-score",
)
@click.option(
    "--gate-only",
    is_flag=True,
    help="[export] Run quality gates and report without emitting YAML",
)
@click.option(
    "--gate-scope",
    type=click.Choice(["all", "a", "b", "c", "d"], case_sensitive=False),
    default="all",
    show_default=True,
    help="[export] Which gates to run",
)
@click.option(
    "--domain",
    type=str,
    default=None,
    help="[export] Filter export to a single physics domain",
)
@click.option(
    "--override-edits",
    type=str,
    multiple=True,
    help="[export] Name(s) to reset from catalog_edit to pipeline origin (repeatable; or 'all')",
)
@click.option(
    "--include-sources/--no-include-sources",
    default=True,
    show_default=True,
    help="[export] Populate sources field in each entry with graph provenance (debug aid)",
)
@click.option(
    "--force",
    is_flag=True,
    help="[export] Overwrite non-empty staging directory without prompting (--export-only)",
)
def sn_release(
    action: str | None,
    message: str | None,
    bump: str | None,
    is_final: bool,
    remote: str | None,
    isnc: str | None,
    staging: str | None,
    skip_export: bool,
    skip_gate: bool,
    dry_run: bool,
    names_only: bool,
    batch_file: str | None,
    pr_target: str,
    pr_title: str | None,
    pr_body_file: str | None,
    llm_notes: bool,
    open_pr: bool,
    export_only: bool,
    min_score: float,
    include_unreviewed: bool,
    min_description_score: float | None,
    gate_only: bool,
    gate_scope: str,
    domain: str | None,
    override_edits: tuple[str, ...],
    include_sources: bool,
    force: bool,
) -> None:
    """Release standard names to the ISNC catalog.

    \b
    Auto-exports from graph and publishes to ISNC. RC releases retain the
    direct tag flow. Final releases push a release branch to the fork and open
    an upstream PR; the stable tag is owned by the later graph fold-back.

    \b
    Use ACTION 'status' to show current ISNC release state:
      iter-codex sn release status

    \b
    SSH tunnel (for verifying GitHub Pages after release):
      ssh -L 8000:localhost:8000 <host>

    \b
    For custom export filtering, run 'sn release --export-only' (with the
    [export] scoping flags) to stage the YAML, then use --skip-export to
    publish that existing staging content.

    \b
    Examples:
      iter-codex sn release status
      iter-codex sn release --bump minor -m "Initial catalog release"
      iter-codex sn release -m "Fix electron_temperature docs"
      iter-codex sn release --final -m "Production release v1.0.0"
      iter-codex sn release --dry-run --bump minor -m "Test release"
      iter-codex sn release --skip-export -m "Re-release with fixes"
      iter-codex sn release --export-only                       # graph → staging only
      iter-codex sn release --export-only --domain equilibrium --gate-only
      iter-codex sn release --export-only --min-score 0.8 --force
      iter-codex sn release --batch <manifest.yaml> --bump minor -m "WEST batch"
      iter-codex sn release --batch <manifest.yaml> --bump minor --no-pr -m "WEST batch"
      iter-codex sn release --batch <manifest.yaml> --pr-title "WEST review batch" --pr-body-file pr.md -m "WEST batch"
    """
    from iter_codex.cli.discover.common import setup_logging

    setup_logging("sn", "sn-release", use_rich=True)

    from pathlib import Path

    from rich.table import Table

    from iter_codex.settings import get_sn_isnc_dir, get_sn_staging_dir

    if (pr_title is not None or pr_body_file is not None) and not batch_file:
        raise click.UsageError("--pr-title and --pr-body-file require --batch")

    # ── --export-only: run the graph→staging export leg and stop ──
    # No ISNC / tag / push — just the export, with full export-scoping
    # flags. Exit codes match the export semantics (1 gate fail, 2
    # precondition, 3 internal).
    if export_only:
        if action is not None:
            raise click.ClickException(
                "--export-only does not take an ACTION argument."
            )
        _run_export_cli(
            staging=staging,
            min_score=min_score,
            include_unreviewed=include_unreviewed,
            min_description_score=min_description_score,
            force=force,
            skip_gate=skip_gate,
            gate_only=gate_only,
            gate_scope=gate_scope,
            domain=domain,
            override_edits=override_edits,
            include_sources=include_sources,
            names_only=names_only,
        )
        return

    # ── Resolve ISNC path ─────────────────────────────────
    if isnc:
        isnc_path = Path(isnc)
    else:
        resolved = get_sn_isnc_dir()
        if resolved is None:
            console.print(
                "[red]ISNC not found.[/red] Set [bold]ITER_CODEX_SN_ISNC[/bold] env var "
                "or clone imas-standard-names-catalog as a sibling directory."
            )
            raise SystemExit(2)
        isnc_path = resolved

    # ── --batch: mint → freeze → export → branch → PR → back-fill ──
    if batch_file:
        if action is not None:
            raise click.ClickException("--batch does not take an ACTION argument.")
        if (pr_title is None) != (pr_body_file is None):
            raise click.UsageError(
                "--pr-title and --pr-body-file must be supplied together"
            )
        if pr_title is not None and not open_pr:
            raise click.UsageError("--pr-title cannot be combined with --no-pr")
        from iter_codex.standard_names.catalog_release import run_review_release
        from iter_codex.standard_names.sources_manifest import resolve_batch_token

        resolved_batch = resolve_batch_token(batch_file)
        if resolved_batch is None:
            raise click.UsageError(
                f"--batch {batch_file!r}: no such file, and no manifest named "
                f"'{batch_file}.yaml' under standard_names/manifests/ "
                "(or reviews/)."
            )
        batch_file = str(resolved_batch)
        pr_body = (
            Path(pr_body_file).read_text(encoding="utf-8")
            if pr_body_file is not None
            else None
        )

        # auto target: RC batch → fork (safe rehearsal); --final → upstream
        # (the real expert-review PR). A batch is an RC version either way —
        # --final directs the PR, it never cuts a stable tag for a batch.
        if pr_target == "auto":
            pr_target = "upstream" if is_final else "fork"

        staging_path = Path(staging) if staging else get_sn_staging_dir()
        export_kwargs: dict[str, Any] = {}
        if skip_gate:
            export_kwargs["skip_gate"] = True
        if names_only:
            export_kwargs["names_only"] = True
        console.print("\n[bold]Standard-Name Review Batch[/bold]")
        console.print(f"  ISNC: {isnc_path}")
        console.print(f"  Batch: {batch_file}")
        console.print(f"  PR target: {pr_target}")
        if dry_run:
            console.print("  Mode: [yellow]dry run[/yellow]")
        console.print("")
        try:
            rr = run_review_release(
                isnc_path=isnc_path,
                focus_file=batch_file,
                message=message or "",
                staging_dir=staging_path,
                bump=bump,
                remote=remote,
                dry_run=dry_run,
                export_kwargs=export_kwargs or None,
                pr_target=pr_target,
                llm_notes=llm_notes,
                open_pr=open_pr,
                pr_title=pr_title,
                pr_body=pr_body,
            )
        except Exception as exc:
            console.print(f"[red]Review-batch error:[/red] {exc}")
            raise SystemExit(3) from exc
        if rr.errors:
            console.print(f"[red]Errors: {len(rr.errors)}[/red]")
            for err in rr.errors[:10]:
                console.print(f"  - {err}")
            raise SystemExit(1)
        console.print(f"[green]Review batch {rr.rc_version}[/green]")
        if rr.batch_label:
            console.print(f"  Batch label: +{rr.batch_label}")
        console.print(f"  Batch size: {rr.batch_size} name(s)")
        if rr.unmatched_sources:
            console.print(
                f"  [yellow]Unmatched sources: {len(rr.unmatched_sources)}[/yellow]"
            )
        console.print(f"  Artifact: {rr.artifact_path}")
        if not dry_run:
            console.print(f"  Branch: {rr.branch} → {rr.remote}")
            console.print(f"  RC tag: {rr.rc_version} → {rr.remote}")
            if rr.pr_url:
                console.print(f"  PR: {rr.pr_url}")
        return

    # ── Status subcommand ─────────────────────────────────
    if action == "status":
        from iter_codex.standard_names.catalog_release import get_release_status

        info = get_release_status(isnc_path)
        console.print("\n[bold]ISNC Release Status[/bold]")
        console.print(f"  Path: {info['isnc_path']}")
        console.print(f"  State: {info['state'] or '[dim]no releases yet[/dim]'}")
        if info["tag"]:
            console.print(f"  Latest tag: {info['tag']}")
            if info.get("build"):
                console.print(
                    f"  Batch RC: [cyan]+{info['build']}[/cyan] "
                    "[dim](cut against a review batch)[/dim]"
                )
            if info["commits_since"]:
                console.print(f"  Commits since: {info['commits_since']}")
        if info.get("isn_version"):
            console.print(f"  ISN dep: {info['isn_version']}")
        if info.get("remotes"):
            for name, url in info["remotes"].items():
                console.print(f"  Remote ({name}): {url}")
        pages = info.get("pages_enabled")
        if pages is not None:
            status = "[green]yes[/green]" if pages else "[red]no[/red]"
            console.print(f"  GitHub Pages: {status}")

        # Show available commands based on state
        console.print("\n[bold]Available commands:[/bold]")
        state = info["state"]
        if state is None:
            console.print("  sn release --bump minor -m 'Initial release'")
        elif state == "stable":
            console.print("  sn release --bump minor -m 'New feature release'")
            console.print("  sn release --bump patch -m 'Bug fix release'")
        else:
            console.print(f"  sn release -m 'Next RC'  (→ next RC of {info['tag']})")
            console.print("  sn release --final -m 'Finalize'  (→ stable)")
        console.print()
        return

    if action is not None:
        raise click.ClickException(
            f"Unknown action '{action}'. Only 'status' is supported."
        )

    # ── Validate message ──────────────────────────────────
    if not message:
        raise click.ClickException("Release message required: -m / --message")

    # ── Resolve staging ───────────────────────────────────
    staging_path = Path(staging) if staging else get_sn_staging_dir()

    # ── Display ───────────────────────────────────────────
    console.print("\n[bold]Standard Name Release[/bold]")
    console.print(f"  ISNC: {isnc_path}")
    console.print(f"  Staging: {staging_path}")
    if bump:
        console.print(f"  Bump: {bump}")
    if is_final:
        console.print("  Mode: [green]final release[/green]")
    if skip_export:
        console.print("  Export: [yellow]skipped[/yellow]")
    if names_only:
        console.print("  Export: [cyan]names-only (skip docs gate)[/cyan]")
    if dry_run:
        console.print("  Mode: [yellow]dry run[/yellow]")
    console.print("")

    # ── Run release ───────────────────────────────────────
    from iter_codex.standard_names.catalog_release import run_release

    try:
        export_kwargs = {}
        if skip_gate:
            export_kwargs["skip_gate"] = True
        if names_only:
            export_kwargs["names_only"] = True

        report = run_release(
            isnc_path=isnc_path,
            message=message,
            staging_dir=staging_path,
            bump=bump,
            final=is_final,
            remote=remote,
            dry_run=dry_run,
            skip_export=skip_export,
            export_kwargs=export_kwargs or None,
        )
    except Exception as exc:
        console.print(f"[red]Release error:[/red] {exc}")
        raise SystemExit(3) from exc

    # ── Errors ────────────────────────────────────────────
    if report.errors:
        console.print(f"[red]Errors: {len(report.errors)}[/red]")
        for err in report.errors[:10]:
            console.print(f"  - {err}")
        if len(report.errors) > 10:
            console.print(f"  ... and {len(report.errors) - 10} more")
        raise SystemExit(2)

    # ── Summary ───────────────────────────────────────────
    table = Table(title="Release Summary")
    table.add_column("metric", style="cyan")
    table.add_column("value", style="white")
    table.add_row("version", report.version)
    table.add_row("git tag", report.git_tag)
    table.add_row("remote", report.remote)
    table.add_row("exported", str(report.export_count))
    table.add_row("files copied", str(report.files_copied))
    table.add_row("commit SHA", report.commit_sha or "(no changes)")
    if report.branch:
        table.add_row("release branch", report.branch)
    if report.pr_url:
        table.add_row("PR", report.pr_url)
    table.add_row("pushed", "yes" if report.pushed else "no")
    table.add_row("dry run", "yes" if report.dry_run else "no")
    console.print(table)

    if report.pr_url:
        console.print(
            f"\n[green]✓ Release branch {report.branch} → {report.remote}; "
            f"upstream PR {report.pr_url}[/green]"
        )
        console.print(
            f"[dim]Tag {report.git_tag} remains deferred until sn approve folds "
            "the merged catalog back into the graph.[/dim]"
        )
    elif report.pushed:
        console.print(f"\n[green]✓ Released {report.git_tag} → {report.remote}[/green]")
    elif report.dry_run:
        console.print(
            f"\n[yellow]✓ Dry run complete — would release {report.git_tag}[/yellow]"
        )
    else:
        console.print(f"\n[green]✓ Tagged {report.git_tag} (not pushed)[/green]")


@sn.command("approve")
@click.option(
    "--isnc",
    type=click.Path(),
    default=None,
    help="Path to ISNC repository root (default: auto-discover)",
)
@click.option(
    "--pr",
    "pr_ref",
    default=None,
    help=(
        "Merged PR URL. Resolves the PR number, merge commit, and diff base "
        "automatically, and locates the frozen batch artifact from the "
        "review/<rc> branch name — no other flags needed."
    ),
)
@click.option(
    "--base",
    "base_ref",
    required=False,
    default=None,
    help=(
        "Base git ref to diff the reviewed PR against (the merge-base). "
        "Required unless --pr is given (then it defaults to <merge-commit>^1)."
    ),
)
@click.option(
    "--threshold",
    type=float,
    default=None,
    help="Review acceptance threshold (default: the configured min-score).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the would-be approval without writing to the graph.",
)
@click.option("--pr-number", type=int, default=None, help="Merged catalog PR number.")
@click.option("--pr-url", default=None, help="Merged catalog PR URL.")
@click.option("--merge-commit", default=None, help="Merged catalog PR commit SHA.")
@click.option(
    "--batch",
    "batch_file",
    type=str,
    default=None,
    help=(
        "Frozen sn-names batch artifact, by NAME (resolved under "
        "standard_names/manifests/reviews/) or path. Untouched batch names "
        "auto-promote accepted drafts to approved active names; edited names still "
        "re-trigger the full review. Auto-located from the PR's review/<rc> "
        "branch when --pr is given."
    ),
)
@click.option(
    "--undo",
    is_flag=True,
    default=False,
    help=(
        "Unwind a previously folded approval: names approved by this PR return "
        "to pipeline stage accepted and catalog status draft (provenance cleared); "
        "contested batch names revert to "
        "accepted. Accepted human edits are graph history and are NOT "
        "un-applied — revert wording via sn edit. Also deletes the fold-back "
        "tag (local + remote)."
    ),
)
@click.option(
    "--notes/--no-notes",
    "llm_notes",
    default=True,
    show_default=True,
    help=(
        "Append a grounded human summary (PR description + conversation + "
        "commit messages + review-delta diff, via the sn-release-notes model) "
        "below the deterministic contract block in the fold-back tag. "
        "--no-notes writes the contract block alone. A notes failure never "
        "blocks the fold-back."
    ),
)
def sn_approve(
    isnc: str | None,
    pr_ref: str | None,
    base_ref: str | None,
    threshold: float | None,
    dry_run: bool,
    pr_number: int | None,
    pr_url: str | None,
    merge_commit: str | None,
    batch_file: str | None,
    undo: bool,
    llm_notes: bool,
) -> None:
    """Fold a reviewed catalog PR back into the graph ledger (id-matched, review-only).

    \b
    Simplest form — the PR URL is the only input needed:
      iter-codex sn approve --pr https://github.com/<org>/<catalog>/pull/<n>
    The PR number, merge commit, diff base (<merge-commit>^1), and the frozen
    batch artifact (from the review/<rc> branch name) are all resolved from it.
    Pull the merged main into the ISNC checkout first.

    \b
    Reads the catalog-entry diff of the PR against the base, matches each changed
    entry to its graph StandardName BY ID, and re-attaches the human edit as a
    steered proposal exactly like ``sn edit`` (candidate + reason, no refine —
    a human-reviewed wording is never silently mutated). Names route through the
    rename cascade (carrying PRODUCED_NAME provenance). Each proposal is scored
    by the full review pipeline: ≥ threshold → approved; below → contested
    (frozen for human adjudication). Untouched batch names auto-promote
    accepted drafts become approved active names. --undo unwinds both lifecycle
    transitions of a folded approval.
    """
    from iter_codex.cli.discover.common import setup_logging

    setup_logging("sn", "sn-approve", use_rich=True)

    import subprocess as _subprocess
    from pathlib import Path

    from rich.table import Table

    from iter_codex.settings import get_sn_isnc_dir
    from iter_codex.standard_names.promote import (
        approval_tag_name,
        delete_fold_back_tag,
        has_contract_tag,
        resolve_merged_pr,
        resolve_tag_remote,
        run_approval,
        tag_fold_back,
        undo_approval,
    )
    from iter_codex.standard_names.sources_manifest import load_names_file

    # The PR's head branch (review/<rc> or release/<version>) names the version
    # tag that certifies this fold-back; captured from --pr resolution.
    resolved_head_ref: str | None = None
    reviewer_actor: str | None = None

    if isnc:
        isnc_path: Path | None = Path(isnc)
    else:
        isnc_path = get_sn_isnc_dir()
        if isnc_path is None:
            console.print(
                "[red]ISNC not found.[/red] Set [bold]ITER_CODEX_SN_ISNC[/bold] env "
                "var or clone imas-standard-names-catalog as a sibling directory."
            )
            raise SystemExit(2)

    # ── --pr <url>: the URL is the only input needed ──────────────────
    # PR number, merge commit, diff base, and the frozen batch artifact are
    # all recoverable from the PR itself.
    if pr_ref:
        try:
            resolved = resolve_merged_pr(pr_ref)
        except ValueError as exc:
            console.print(f"[red]--pr:[/red] {exc}")
            raise SystemExit(2) from exc
        pr_number = pr_number or resolved.number
        pr_url = pr_url or resolved.url
        merge_commit = merge_commit or resolved.merge_commit
        reviewer_actor = resolved.reviewer_actor
        resolved_head_ref = resolved.head_ref
        if base_ref is None:
            base_ref = f"{resolved.merge_commit}^1"
            # Make the merge commit resolvable locally for the content diff.
            _subprocess.run(
                ["git", "fetch", "--all", "--quiet"],
                cwd=str(isnc_path),
                capture_output=True,
                timeout=60,
            )
        if batch_file is None and resolved.head_ref.startswith("review/"):
            from iter_codex.standard_names.catalog_release import default_reviews_dir

            rc = resolved.head_ref.removeprefix("review/")
            candidate = default_reviews_dir() / f"{rc}.sn_names.yaml"
            if candidate.is_file():
                batch_file = str(candidate)
                console.print(f"  Batch artifact: {candidate.name} (from {rc})")

    batch: list[str] | None = None
    if batch_file:
        from iter_codex.standard_names.sources_manifest import resolve_batch_token

        resolved_artifact = resolve_batch_token(batch_file)
        if resolved_artifact is None:
            raise click.UsageError(
                f"--batch {batch_file!r}: no such file, and no artifact named "
                f"'{batch_file}.sn_names.yaml' under standard_names/manifests/"
                "reviews/."
            )
        batch_file = str(resolved_artifact)
        batch = load_names_file(batch_file)

    # ── --undo: unwind this PR's promotions and stop ───────────────────
    if undo:
        if not pr_number:
            raise click.UsageError("--undo requires --pr <url> or --pr-number")
        report = undo_approval(pr_number=pr_number, batch=batch)
        console.print(f"[green]✓ Approval of PR #{pr_number} unwound[/green]")
        console.print(f"  approved/active → accepted/draft: {len(report.demoted)}")
        console.print(f"  contested → accepted: {len(report.contested_reverted)}")
        # The fold-back receipt no longer holds — delete the version tag so the
        # tag's absence again means "merged but not folded back".
        tag = approval_tag_name(resolved_head_ref) if resolved_head_ref else None
        if tag and has_contract_tag(isnc_path, tag):
            remote = resolve_tag_remote(isnc_path, pr_url or "")
            ok, err = delete_fold_back_tag(isnc_path, tag=tag, remote=remote)
            if ok:
                console.print(f"  fold-back tag {tag} deleted ({remote})")
            else:
                console.print(f"  [yellow]⚠ could not delete tag {tag}: {err}[/yellow]")
        console.print(
            "  [dim]Accepted human edits remain graph history — revert wording "
            "via sn edit.[/dim]"
        )
        return

    # ── Idempotency guard: refuse a second fold-back ───────────────────
    # A contract tag on the merge commit means this version's PR has already
    # been folded into the graph; re-running would double-promote.
    fold_tag = approval_tag_name(resolved_head_ref) if resolved_head_ref else None
    if fold_tag and not dry_run and has_contract_tag(isnc_path, fold_tag):
        console.print(
            f"[red]Refusing:[/red] {fold_tag} already carries the fold-back "
            "contract tag — this PR has been folded back into the graph. "
            "Use [bold]sn approve --undo[/bold] first to re-fold."
        )
        raise SystemExit(1)

    if base_ref is None:
        raise click.UsageError("--base is required unless --pr is given")

    console.print("\n[bold]Standard Name Approval[/bold]")
    console.print(f"  ISNC: {isnc_path}")
    console.print(f"  Base ref: {base_ref}")
    if batch is not None:
        console.print(f"  Batch: {len(batch)} name(s)")
    if dry_run:
        console.print("  Mode: [yellow]dry run[/yellow]")
    console.print("")

    report = run_approval(
        isnc_dir=isnc_path,
        base_ref=base_ref,
        threshold=threshold,
        dry_run=dry_run,
        catalog_pr_number=pr_number,
        catalog_pr_url=pr_url,
        catalog_merge_commit_sha=merge_commit,
        catalog_reviewer_actor=reviewer_actor,
        batch=batch,
    )

    table = Table(title="Approval Summary")
    table.add_column("metric", style="cyan")
    table.add_column("value", style="white")
    table.add_row("changes seen", str(report.changes_seen))
    table.add_row("accepted", str(len(report.accepted)))
    table.add_row("staged for review", str(len(report.staged_for_review)))
    table.add_row("auto-approved", str(len(report.auto_approved)))
    table.add_row("promotion refused", str(len(report.promotion_refused)))
    table.add_row("contested", str(len(report.contested)))
    table.add_row("quarantined", str(len(report.quarantined)))
    table.add_row("blocked", str(len(report.blocked)))
    table.add_row("unmatched", str(len(report.unmatched)))
    console.print(table)

    if report.staged_for_review:
        console.print(
            f"\n[yellow]⏳ {len(report.staged_for_review)} docs edit(s) staged "
            "for complete quorum review; they remain excluded from full export "
            "until accepted.[/yellow]"
        )

    if report.contested:
        console.print(
            f"\n[yellow]⚠ {len(report.contested)} edit(s) contested "
            "(failed re-review) — resolve with sn edit / sn resolve --override / "
            "sn revert.[/yellow]"
        )
    if report.quarantined:
        console.print(
            f"\n[yellow]⚠ {len(report.quarantined)} edit(s) quarantined "
            "(below threshold) — flagged for human attention.[/yellow]"
        )
    if report.promotion_refused:
        console.print(
            f"\n[red]✗ {len(report.promotion_refused)} catalog promotion(s) "
            "refused:[/red]"
        )
        for refusal in report.promotion_refused[:10]:
            console.print(
                f"  - {refusal.get('target_id', refusal.get('sn_id', '?'))}: "
                f"{refusal.get('reason', '')}"
            )
    if report.blocked:
        console.print(
            f"\n[red]✗ {len(report.blocked)} edit(s) blocked (could not attach):[/red]"
        )
        for b in report.blocked[:10]:
            console.print(f"  - {b.get('sn_id', '?')}: {b.get('reason', '')}")
    if report.promotion_refused or report.blocked:
        raise SystemExit(1)

    # ── Write the fold-back receipt: tag the merge commit ──────────────
    # The tag on the merge commit (contract block + grounded human summary) is
    # the durable record that this version's PR was folded into the graph.
    if fold_tag and merge_commit and not dry_run:
        remote = resolve_tag_remote(isnc_path, pr_url or "")
        tag_report = tag_fold_back(
            isnc_dir=isnc_path,
            head_ref=resolved_head_ref or "",
            merge_commit=merge_commit,
            pr_number=pr_number,
            pr_url=pr_url,
            batch_artifact=Path(batch_file).name if batch_file else None,
            report=report,
            remote=remote,
            include_notes=llm_notes,
        )
        if tag_report.error:
            console.print(
                f"[yellow]⚠ fold-back tag {tag_report.tag or fold_tag} not "
                f"written: {tag_report.error}[/yellow]"
            )
        else:
            summary = "with summary" if tag_report.notes_included else "contract only"
            console.print(f"  fold-back tag {tag_report.tag} → {remote} ({summary})")

    console.print("\n[green]✓ Approval complete[/green]")


@sn.command("resolve")
@click.argument("name")
@click.option(
    "--override",
    is_flag=True,
    required=True,
    help="Required acknowledgement that this force-approves over the compliance "
    "rubric. Only a contested name can be approved this way.",
)
@click.option(
    "--reason",
    required=True,
    help="Justification recorded in the change ledger (contested_resolution).",
)
def sn_resolve(name: str, override: bool, reason: str) -> None:
    """Apply a contested proposal and approve it over the rubric, on the record.

    \b
    A contested name is a human-vs-machine conflict: the reviewer changed the
    wording but it failed the compliance re-review. `--override` accepts the
    human wording deliberately; the justification is stored on the node.
    """
    from iter_codex.standard_names.promote import resolve_contested_override

    if resolve_contested_override(name, reason=reason):
        console.print(
            f"[green]✓ {name} proposal applied → approved[/green] (override: {reason})"
        )
    else:
        console.print(
            f"[red]✗ {name} is not contested[/red] — override-approve only "
            "resolves a contested name."
        )
        raise SystemExit(1)


@sn.command("revert")
@click.argument("name")
@click.option(
    "--reason",
    required=True,
    help="Justification recorded in the change ledger (contested_resolution).",
)
def sn_revert(name: str, reason: str) -> None:
    """Drop a contested name back to 'accepted', re-opening it for a later batch.

    \b
    Discards the reviewer edit that failed re-review and returns the name to the
    accepted state so it rejoins a future review batch unchanged.
    """
    from iter_codex.standard_names.promote import revert_contested

    if revert_contested(name, reason=reason):
        console.print(f"[green]✓ {name} → accepted[/green] (reverted: {reason})")
    else:
        console.print(
            f"[red]✗ {name} is not contested[/red] — revert only resolves a "
            "contested name."
        )
        raise SystemExit(1)


@sn.command("clear")
@click.option("--dry-run", is_flag=True, help="Preview without modifying the graph")
@click.option("--force", "-f", is_flag=True, help="Skip confirmation prompt")
@click.option(
    "--no-comment-export",
    "no_comment_export",
    is_flag=True,
    default=False,
    help="Skip the pre-clear Review comment export to JSONL.",
)
@click.option(
    "--no-reseed",
    "no_reseed",
    is_flag=True,
    default=False,
    help="Skip the post-clear ISN grammar re-seed.",
)
def sn_clear(
    dry_run: bool, force: bool, no_comment_export: bool, no_reseed: bool
) -> None:
    """Wipe every Standard Name the pipeline has produced.

    Deletes the six pipeline-output labels: StandardName, StandardNameReview,
    StandardNameSource, VocabGap, SNRun, LLMCost. ISN grammar nodes
    (GrammarToken, GrammarSegment, GrammarTemplate, ISNGrammarVersion)
    are ISN-authoritative reference data and are automatically re-seeded
    from the installed ``imas_standard_names`` package after the wipe.
    Pass ``--no-reseed`` to leave the grammar nodes untouched.

    For scoped deletes (by status, source, IDS, score tier, …) use
    ``sn prune`` instead.

    Before deleting, any existing StandardNameReview nodes are exported to a JSONL
    file in ``research/`` so reviewer feedback survives across clear
    cycles.  Pass ``--no-comment-export`` to skip the dump (e.g. in
    automated tests).

    \b
    Examples:
      iter-codex sn clear --dry-run    # Preview the wipe
      iter-codex sn clear --force      # Full wipe + grammar re-seed
      iter-codex sn clear --force --no-reseed  # Wipe without re-seeding grammar
    """
    import datetime

    from iter_codex.standard_names.graph_store.graph_catalog_reset import (
        clear_sn_subsystem,
    )

    try:
        preview = clear_sn_subsystem(dry_run=True)
        total = sum(preview.values())
        if total == 0:
            console.print("No SN pipeline nodes to delete.")
            return

        console.print("[bold]SN pipeline wipe preview:[/bold]")
        for label, n in preview.items():
            if n:
                console.print(f"  {label}: {n}")
        console.print(f"[bold]Total: {total}[/bold]")

        if dry_run:
            return

        if not force:
            click.confirm(
                f"This will delete {total} SN pipeline nodes. Continue?",
                abort=True,
            )

        # Preserve review feedback before clearing its graph nodes.
        if not no_comment_export and preview.get("StandardNameReview", 0) > 0:
            import pathlib

            from iter_codex.standard_names.graph_store.graph_audits import (
                export_review_comments,
            )

            ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
            export_dir = pathlib.Path("research")
            export_path = export_dir / f"comments-{ts}.jsonl"
            try:
                n_exported = export_review_comments(export_path)
                if n_exported:
                    console.print(
                        f"[dim]Exported {n_exported} StandardNameReview records → {export_path}[/dim]"
                    )
            except Exception as exc:  # noqa: BLE001
                console.print(f"[yellow]Comment export skipped: {exc}[/yellow]")

        deleted = clear_sn_subsystem(dry_run=False)
        total_deleted = sum(deleted.values())
        console.print(f"[green]Deleted {total_deleted} nodes[/green]")
        for label, n in deleted.items():
            if n:
                console.print(f"  {label}: {n}")

        # Re-seed the ISN grammar so the graph is immediately usable for a
        # fresh pipeline run. Best-effort — a sync failure is logged and the
        # clear still succeeds.
        if not no_reseed:
            from iter_codex.standard_names.grammar_sync import (
                sync_isn_grammar_to_graph,
            )

            try:
                report = sync_isn_grammar_to_graph()
                console.print(
                    f"[green]Re-seeded ISN grammar → {report.isn_version}"
                    f" ({report.segments} segments, {report.templates} templates)"
                    f"[/green]"
                )
            except Exception as exc:  # noqa: BLE001 — clear already succeeded
                console.print(f"[yellow]Grammar re-seed skipped: {exc}[/yellow]")
    except click.Abort:
        raise
    except Exception as e:
        console.print(f"[red]Clear error:[/red] {e}")
        raise SystemExit(1) from e


@sn.command("prune")
@click.option(
    "--stage",
    default=None,
    help="Delete names with this name_stage (e.g. drafted)",
)
@click.option(
    "--all",
    "prune_all",
    is_flag=True,
    help="Delete all standard names (still respects --include-accepted)",
)
@click.option(
    "--source",
    type=click.Choice(["dd", "signals"]),
    default=None,
    help="Filter by source ('dd' or 'signals')",
)
@click.option("--ids", "ids_filter", default=None, help="Filter to specific IDS")
@click.option(
    "--include-accepted",
    is_flag=True,
    help="Also delete accepted names (dangerous — use with care)",
)
@click.option("--dry-run", is_flag=True, help="Preview without modifying the graph")
@click.option("--force", "-f", is_flag=True, help="Skip confirmation prompt")
@click.option(
    "--include-sources",
    is_flag=True,
    default=False,
    help="Also delete StandardNameSource nodes matching the same scope",
)
def sn_prune(
    stage: str | None,
    prune_all: bool,
    source: str | None,
    ids_filter: str | None,
    include_accepted: bool,
    dry_run: bool,
    force: bool,
    include_sources: bool,
) -> None:
    """Delete a subset of StandardName nodes (scoped by filters).

    Relationship-first safety model: HAS_STANDARD_NAME edges are removed
    before deleting nodes; scoped deletes only remove orphaned nodes.
    Review nodes attached to pruned StandardNames are deleted alongside
    them; a final sweep removes any orphan StandardNameReview nodes left by prior
    runs.

    Use this for targeted cleanup while iterating on generation. For a
    full subsystem wipe (all nodes + grammar re-seed), use ``sn clear``.

    \b
    Examples:
      iter-codex sn prune --stage drafted
      iter-codex sn prune --all --source dd --ids equilibrium
      iter-codex sn prune --all --include-accepted --dry-run
    """
    if not stage and not prune_all:
        raise click.UsageError("Provide --stage <value> or --all to select names.")

    stage_filter = None if prune_all else ([stage] if stage else None)

    from iter_codex.standard_names.graph_store.graph_catalog_reset import (
        clear_standard_names,
    )

    try:
        # Always preview first
        count = clear_standard_names(
            stage_filter=stage_filter,
            source_filter=source,
            ids_filter=ids_filter,
            include_accepted=include_accepted,
            dry_run=True,
        )

        if count == 0:
            console.print("No matching StandardName nodes to delete.")
            return

        # Build scope description for the confirmation message
        scope_parts: list[str] = []
        if stage:
            scope_parts.append(f"stage={stage}")
        if source:
            scope_parts.append(f"source={source}")
        if ids_filter:
            scope_parts.append(f"ids={ids_filter}")
        if include_accepted:
            scope_parts.append("including accepted")
        scope = f" ({', '.join(scope_parts)})" if scope_parts else ""

        if dry_run:
            console.print(f"Would delete {count} StandardName node(s){scope}")
            return

        if not force:
            click.confirm(
                f"This will delete {count} StandardName node(s){scope}. Continue?",
                abort=True,
            )

        deleted = clear_standard_names(
            stage_filter=stage_filter,
            source_filter=source,
            ids_filter=ids_filter,
            include_accepted=include_accepted,
            dry_run=False,
        )
        console.print(f"Deleted {deleted} StandardName node(s)")

        if include_sources:
            from iter_codex.graph.client import GraphClient

            with GraphClient() as gc:
                sns_where_clauses = []
                sns_params: dict = {}
                if source:
                    sns_where_clauses.append("sns.source_type = $source_type")
                    sns_params["source_type"] = source
                if ids_filter:
                    sns_where_clauses.append("sns.ids_name = $ids_filter")
                    sns_params["ids_filter"] = ids_filter
                where_clause = (
                    "WHERE " + " AND ".join(sns_where_clauses)
                    if sns_where_clauses
                    else ""
                )
                count_result = gc.query(
                    f"MATCH (sns:StandardNameSource) {where_clause} RETURN count(sns) AS count",
                    **sns_params,
                )
                sns_count = count_result[0]["count"] if count_result else 0
                if sns_count > 0:
                    gc.query(
                        f"MATCH (sns:StandardNameSource) {where_clause} DETACH DELETE sns",
                        **sns_params,
                    )
                    console.print(f"  Deleted {sns_count} StandardNameSource nodes")

    except click.Abort:
        raise
    except Exception as e:
        console.print(f"[red]Prune error:[/red] {e}")
        raise SystemExit(1) from e


@sn.command("provenance-cleanup")
@click.option(
    "--apply",
    is_flag=True,
    help="Compact safe rows after showing the manifest (default is read-only).",
)
@click.option(
    "--name",
    "names",
    multiple=True,
    help="Restrict the manifest and compaction to an exact candidate id. Repeatable.",
)
@click.option("--force", "-f", is_flag=True, help="Skip apply confirmation.")
def sn_provenance_cleanup(apply: bool, names: tuple[str, ...], force: bool) -> None:
    """Manifest or compact unapproved superseded candidate history."""
    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.provenance_lifecycle import (
        compact_unapproved_superseded,
    )

    with GraphClient() as gc:
        selected_names = list(names) or None
        manifest = compact_unapproved_superseded(
            gc,
            names=selected_names,
            apply=False,
        )
        safe = [row for row in manifest if row.get("safe_to_compact")]
        unresolved = len(manifest) - len(safe)
        console.print(
            f"Unapproved superseded candidates: {len(manifest)} "
            f"([green]{len(safe)} safe[/green], "
            f"[yellow]{unresolved} unresolved[/yellow])"
        )
        for row in manifest:
            tips = ", ".join(row.get("tips") or []) or "—"
            state = "safe" if row.get("safe_to_compact") else "review"
            console.print(
                f"  [{state}] {row['name']} -> {tips} "
                f"(sources={row.get('source_count', 0)})"
            )
        if not apply or not safe:
            return
        if not force:
            click.confirm(
                f"Compact {len(safe)} candidates? Unresolved rows remain untouched.",
                abort=True,
            )
        compact_unapproved_superseded(gc, names=selected_names, apply=True)
        console.print(f"Compacted {len(safe)} unapproved candidates.")


@sn.command("harmonize")
@click.option(
    "--batch",
    "batch_token",
    default=None,
    help="Roster batch token or path (an sn_names manifest), e.g. v0.4.0rc7+west-task-2e.",
)
@click.option(
    "--family",
    "family_seed",
    default=None,
    help="One pattern family, by any member's standard-name id.",
)
@click.option(
    "--concept",
    "concept_token",
    default=None,
    help="Every family containing a name whose grammar selects this registry concept.",
)
@click.option(
    "--all",
    "all_families",
    is_flag=True,
    default=False,
    help="Every live pattern family in the catalog.",
)
@click.option(
    "--min-size",
    type=int,
    default=1,
    show_default=True,
    help="Skip families smaller than this many members.",
)
@click.option(
    "--report",
    "report_mode",
    is_flag=True,
    default=False,
    help="Report mode (the default): list each family's members, anchor, drift and lint counts.",
)
@click.option(
    "--apply",
    "apply_mode",
    is_flag=True,
    default=False,
    help=(
        "Run the anchor-gated apply: drain each family's anchor first, then "
        "its members, halting a family whose anchor does not converge."
    ),
)
@click.option(
    "--finalize",
    "finalize_mode",
    is_flag=True,
    default=False,
    help="Reconcile and stamp a drained, accepted family without model calls.",
)
@click.option(
    "--dry-run",
    "dry_run",
    is_flag=True,
    help="With --apply or --finalize: preview the operation and write nothing.",
)
@click.option(
    "--force",
    "force_reason",
    default=None,
    help=(
        "With --apply: apply even to names recommended into a catalog pull "
        "request, recording REASON on the run. Without it such names are refused."
    ),
)
@click.option(
    "-c",
    "--cost-limit",
    "cost_limit",
    type=float,
    default=10.0,
    show_default=True,
    help="With --apply: per-family drain cost cap in USD.",
)
@click.option(
    "--break-reading",
    "break_reading",
    is_flag=True,
    default=False,
    help=(
        "With --report: read every family in scope through the measured "
        "family-break seat and list the families it flags for harmonization."
    ),
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON instead of the human report.",
)
def sn_harmonize(
    batch_token: str | None,
    family_seed: str | None,
    concept_token: str | None,
    all_families: bool,
    min_size: int,
    report_mode: bool,
    apply_mode: bool,
    finalize_mode: bool,
    dry_run: bool,
    force_reason: str | None,
    cost_limit: float,
    break_reading: bool,
    as_json: bool,
) -> None:
    """Pattern-family harmonization: report by default, apply with ``--apply``.

    In report mode (the default) it lists every pattern family in scope: its
    members, its documentation anchor, its description drift, and its lint
    finding counts by class, then a scope total. Writes nothing to the graph —
    the report runs the deterministic lint composition directly and never the
    embedding-writing audit preflight.

    With ``--apply`` it drains each family anchor-first through the
    anchor-gated campaign, halting a family whose anchor does not converge.
    An apply refuses any name already recommended into a catalog pull request
    (a member of an open frozen review roster, or a name at ``approved`` or
    ``contested``), naming each one, unless ``--force REASON`` records the
    operator's reason on the run. ``--dry-run`` prints the plan and writes
    nothing.

    Exactly one scope is required: ``--batch``, ``--family``, ``--concept``
    or ``--all``.

    \b
    Examples:
      iter-codex sn harmonize --batch v0.4.0rc7+west-task-2e
      iter-codex sn harmonize --family ion_temperature
      iter-codex sn harmonize --concept temperature
      iter-codex sn harmonize --all --json
      iter-codex sn harmonize --family ion_temperature --apply
      iter-codex sn harmonize --family ion_temperature --apply --force "typo in anchor"
    """
    from iter_codex.cli.discover.common import setup_logging

    setup_logging("sn", "sn-harmonize", use_rich=True)

    from iter_codex.graph.client import GraphClient
    from iter_codex.standard_names.harmonize import (
        concept_member_ids,
        report_family_rows,
    )

    scopes = [
        ("--batch", batch_token),
        ("--family", family_seed),
        ("--concept", concept_token),
    ]
    supplied = [name for name, value in scopes if value] + (
        ["--all"] if all_families else []
    )
    if len(supplied) != 1:
        raise click.UsageError(
            "exactly one scope is required: --batch, --family, --concept or --all "
            f"(got {len(supplied)}: {', '.join(supplied)})"
        )
    if sum((report_mode, apply_mode, finalize_mode)) > 1:
        raise click.UsageError(
            "--report, --apply and --finalize are mutually exclusive"
        )
    if dry_run and not (apply_mode or finalize_mode):
        raise click.UsageError("--dry-run requires --apply or --finalize")
    if force_reason and not apply_mode:
        raise click.UsageError("--force requires --apply")
    if break_reading and not report_mode:
        raise click.UsageError("--break-reading requires --report")

    seeds: list[str] | None = None
    family_ids: list[str] | None = None

    if batch_token:
        from iter_codex.standard_names.sources_manifest import (
            SourcesManifestError,
            load_focus_file,
            resolve_batch_token,
        )

        resolved = resolve_batch_token(batch_token)
        if resolved is None:
            raise click.UsageError(f"--batch: no manifest matches {batch_token!r}")
        try:
            kind, items = load_focus_file(resolved)
        except SourcesManifestError as exc:
            raise click.UsageError(f"--batch: {exc}") from exc
        if kind != "sn_names":
            raise click.UsageError(
                f"--batch {batch_token!r} is an {kind} manifest; "
                "a harmonization roster must list standard-name ids (kind: sn_names)"
            )
        seeds = items
    elif family_seed:
        seeds = [family_seed]
    elif concept_token:
        with GraphClient() as gc:
            family_ids = concept_member_ids(concept_token, gc)
        if not family_ids:
            raise click.UsageError(
                f"--concept {concept_token!r} selects no live standard name"
            )
        seeds = family_ids
    else:
        seeds = None  # --all

    if finalize_mode:
        from iter_codex.standard_names.harmonize import (
            HarmonizeFinalizeError,
            finalize_families,
        )

        try:
            with GraphClient() as gc:
                finalized = finalize_families(
                    gc, seeds=seeds, min_size=min_size, dry_run=dry_run
                )
        except HarmonizeFinalizeError as exc:
            raise click.ClickException(str(exc)) from exc
        if as_json:
            console.print(
                json.dumps(finalized, sort_keys=True), soft_wrap=True, markup=False
            )
        else:
            for family in finalized:
                state = "ready" if dry_run else "stamped"
                console.print(
                    f"family {family['physical_base']}  {state}  "
                    f"members={len(family['members'])}  "
                    f"missing_reverse_pairs={family.get('missing_reverse_pairs', 0)}  "
                    "calls=0"
                )
            console.print(
                f"finalize: {len(finalized)} family(ies) "
                + ("ready; wrote nothing." if dry_run else "stamped; 0 model calls.")
            )
        return

    if apply_mode:
        from iter_codex.standard_names.campaign import CampaignBudget
        from iter_codex.standard_names.harmonize import (
            apply_families,
            measure_doc_call_cost,
            plan_family_applies,
            preview_recommended_refusals,
        )
        from iter_codex.standard_names.protection import RecommendedNameError

        with GraphClient() as gc:
            plans = plan_family_applies(gc, seeds=seeds, min_size=min_size)

            if dry_run:
                # The same guard the apply runs, over the same targets, so the
                # dry run reports the refusals the apply would raise.
                refusals = preview_recommended_refusals(gc, plans)
                # Without --force a single refused family refuses the whole
                # apply: refuse_recommended_members raises before the first
                # batch, so no family runs. Report that whole-apply refusal
                # rather than the per-family calls the apply would never place.
                refusing = [
                    plan
                    for plan, held in zip(plans, refusals, strict=True)
                    if held and plan["decision"] == "apply"
                ]
                whole_apply_refused = bool(refusing) and force_reason is None
                total_calls = 0
                for plan, held in zip(plans, refusals, strict=True):
                    decision = plan["decision"]
                    calls = plan["planned_calls"]
                    if held and decision == "apply":
                        if force_reason is None:
                            decision, calls = "refused", 0
                        else:
                            decision = "forced"
                    elif whole_apply_refused and decision == "apply":
                        decision, calls = "apply (blocked by refusal)", 0
                    total_calls += calls
                    console.print(
                        f"family {plan['physical_base']}  "
                        f"decision={decision}  "
                        f"anchor={plan['anchor'] or '—'}  "
                        f"members={plan['n']}  calls={calls}"
                    )
                    for member, evidence in sorted(held.items()):
                        console.print(f"    {decision} {member} ({evidence})")
                if whole_apply_refused:
                    names = ", ".join(sorted(p["physical_base"] for p in refusing))
                    console.print(
                        f"[red]Dry run[/red]: the apply is refused without "
                        f"--force ({len(plans)} family(ies)); refusing "
                        f"famil(ies): {names}. 0 planned call(s), estimated "
                        f"cost $0.00. Wrote nothing."
                    )
                elif total_calls == 0:
                    console.print(
                        f"[green]Dry run[/green]: {len(plans)} family(ies), "
                        f"0 planned call(s), estimated cost $0.00. "
                        f"Wrote nothing."
                    )
                else:
                    # Estimate from what recent documentation-seat calls
                    # actually cost the pools, not from a fixed guess, and
                    # print the basis so the figure can be judged.
                    estimate = measure_doc_call_cost(gc)
                    if estimate is None:
                        console.print(
                            f"[yellow]Dry run[/yellow]: {len(plans)} family(ies), "
                            f"{total_calls} planned call(s), estimated cost "
                            f"unavailable — no measured per-call cost recorded "
                            f"in the recent ledger. Wrote nothing."
                        )
                    else:
                        console.print(
                            f"[green]Dry run[/green]: {len(plans)} family(ies), "
                            f"{total_calls} planned call(s), estimated cost "
                            f"${total_calls * estimate.mean_usd:.2f} from "
                            f"{estimate.runs} recent run(s) and "
                            f"{estimate.calls} call(s) at "
                            f"${estimate.mean_usd:.2f} per call. Wrote nothing."
                        )
                return

            from iter_codex.standard_names.graph_store.graph_cost_and_claims import (
                aggregate_spend_for_run,
            )

            _harmonize_drain = _docs_drain_factory(quiet=False)

            try:
                outcome = apply_families(
                    gc,
                    seeds=seeds,
                    min_size=min_size,
                    drain_fn=_harmonize_drain,
                    force=force_reason,
                    plan=plans,
                    budget=CampaignBudget(
                        per_batch_cost_cap=cost_limit,
                        campaign_cost_ceiling=cost_limit,
                    ),
                    # A batch whose drain cannot measure its own spend is charged
                    # this spend against the family cap, the same figure the
                    # runner falls back to. The stub default returns 0.00, so
                    # without it the batch is charged nothing.
                    runner_kwargs={"cost_fn": aggregate_spend_for_run},
                )
            except RecommendedNameError as exc:
                raise click.ClickException(str(exc)) from exc

        if as_json:
            summary = [
                {k: v for k, v in entry.items() if k != "result"}
                for entry in outcome["applied"]
            ]
            for entry, applied in zip(summary, outcome["applied"], strict=True):
                result = applied.get("result")
                if result is not None:
                    entry["result"] = result.summary()
            console.print(
                json.dumps(summary, sort_keys=True), soft_wrap=True, markup=False
            )
            return

        applied_n = sum(1 for e in outcome["applied"] if e["applied"])
        stamped_n = sum(1 for e in outcome["applied"] if e["stamped"])

        def _score(value: float | None) -> str:
            return "—" if value is None else f"{value:.3f}"

        scope_below: list[dict[str, Any]] = []
        scope_fell: list[dict[str, Any]] = []
        for entry in outcome["applied"]:
            result = entry.get("result")
            if result is None:
                console.print(
                    f"family {entry['physical_base']}  {entry['decision']}  (no apply)"
                )
                continue
            status = "halted" if result.halted else "converged"
            tail = ": " + "; ".join(result.halt_reasons) if result.halted else ""
            console.print(
                f"family {entry['physical_base']}  anchor={entry['anchor']}  "
                f"batches={result.batches_run}  "
                f"accepted={result.total_accepted}/{result.total_touched}  "
                f"{status}{tail}"
            )
            regressions = entry.get("score_regressions") or {}
            below = regressions.get("below_threshold") or []
            fell = regressions.get("fell") or []
            scope_below.extend({"family": entry["physical_base"], **i} for i in below)
            scope_fell.extend({"family": entry["physical_base"], **i} for i in fell)
            for item in below:
                console.print(
                    f"    below threshold {item['id']}  "
                    f"before={_score(item['before'])}  after={_score(item['after'])}"
                )
            for item in fell:
                console.print(
                    f"    fell {item['id']}  "
                    f"before={_score(item['before'])}  after={_score(item['after'])}"
                )
            if not below and not fell:
                console.print("    docs scores: no member below threshold, none fell")
        console.print(f"apply: {applied_n} family(ies) applied, {stamped_n} stamped.")
        console.print(
            f"docs scores: {len(scope_below)} member(s) below the acceptance "
            f"threshold, {len(scope_fell)} fell."
        )
        for item in scope_below:
            console.print(
                f"    below threshold [{item['family']}] {item['id']}  "
                f"before={_score(item['before'])}  after={_score(item['after'])}"
            )
        for item in scope_fell:
            console.print(
                f"    fell [{item['family']}] {item['id']}  "
                f"before={_score(item['before'])}  after={_score(item['after'])}"
            )
        return

    break_rows: list[dict] = []
    with GraphClient() as gc:
        rows = report_family_rows(gc, seeds=seeds, min_size=min_size)
        if break_reading:
            from iter_codex.standard_names.harmonize import (
                family_break_readings,
            )

            break_rows = family_break_readings(gc, seeds=seeds)

    if as_json:
        payload = (
            rows
            if not break_reading
            else {"families": rows, "break_readings": break_rows}
        )
        console.print(json.dumps(payload, sort_keys=True), soft_wrap=True, markup=False)
        return

    total_members = 0
    total_lint = 0
    for row in rows:
        total_members += row["n"]
        total_lint += row["lint_total"]
        lint_text = ", ".join(f"{k}={v}" for k, v in row["lint"].items()) or "clean"
        console.print(
            f"family {row['physical_base']}  members={row['n']}  "
            f"drift={row['drift']:.2f}  anchor={row['anchor'] or '—'}  "
            f"lint={row['lint_total']}"
        )
        console.print(f"    lint: {lint_text}")
    console.print(
        f"scope total: families={len(rows)}  members={total_members}  lint={total_lint}"
    )

    if break_reading:
        flagged = [row for row in break_rows if row["flagged"]]
        spent = sum(row["cost_usd"] for row in break_rows)
        console.print(
            f"break reading: families={len(break_rows)}  flagged={len(flagged)}  "
            f"calls={sum(row['calls'] for row in break_rows)}  "
            f"cost=${spent:.4f}"
        )
        for row in flagged:
            marks = ", ".join(
                f"{dimension}={row['probabilities'][dimension]:.3f}"
                f">={row['bars'][dimension]:.3f}"
                for dimension in row["flagged_on"]
            )
            console.print(f"  flagged {row['parent']}  members={row['n']}  {marks}")
        if not flagged:
            console.print("  no family clears a bar")


@sn.command("review")
@click.option("--ids", default=None, help="Scope to names linked to specific IDS")
@click.option(
    "--physics-domain",
    "domain",
    type=_PHYSICS_DOMAIN_CHOICE,
    default=None,
    help="Scope to physics domain.",
)
@click.option(
    "--stage",
    "stage_filter",
    default="drafted",
    help="Filter by name_stage (default: drafted)",
)
@click.option(
    "--unreviewed",
    is_flag=True,
    help="Only names with no reviewer_score_name or stale review",
)
@click.option(
    "--force",
    is_flag=True,
    help="Force re-review of already-scored names",
)
@click.option(
    "--models",
    "models_override",
    default=None,
    help=(
        "Ad-hoc override for the reviewer list as comma-separated model "
        "ids. Overrides [sn.review.names].models or [sn.review.docs].models "
        "depending on --target."
    ),
)
@click.option(
    "--batch-size",
    type=int,
    default=15,
    help="Max names per batch (hard cap: 25)",
)
@click.option(
    "--neighborhood",
    type=int,
    default=10,
    help="Similar names for context",
)
@click.option(
    "-c",
    "--cost-limit",
    type=float,
    default=5.0,
    help="Max LLM spend in USD",
)
@click.option(
    "--dry-run", is_flag=True, help="Run Layer 1 audits, show batch plan, no LLM calls"
)
@click.option(
    "--report-only",
    "report_only",
    is_flag=True,
    help=(
        "Run all three review layers and emit the normal report without "
        "writing anything to the graph."
    ),
)
@click.option("--skip-audit", is_flag=True, help="Skip Layer 1 audits (debug only)")
@click.option("--concurrency", type=int, default=8, help="Parallel review batches")
@click.option("-v", "--verbose", is_flag=True, help="Enable verbose logging")
@click.option(
    "--target",
    type=click.Choice(["names", "docs"], case_sensitive=False),
    default="names",
    show_default=True,
    help=(
        "Which review rubric to apply. 'names' → 4-dim name rubric "
        "(grammar/semantic/convention/completeness, /80). 'docs' → 4-dim "
        "docs rubric (description_quality/documentation_quality/"
        "completeness/physics_accuracy, /80). Both are per-identity. Use "
        "`sn harmonize` to report family-level findings. A lower-fidelity "
        "target will not overwrite a higher-fidelity prior review unless "
        "--force."
    ),
)
@click.option(
    "--reviewer-profile",
    "reviewer_profile",
    type=click.Choice(
        ["default", "quality-cost-balanced", "opus-only"], case_sensitive=False
    ),
    default="default",
    show_default=True,
    envvar="ITER_CODEX_SN_REVIEW_PROFILE",
    help=(
        "Reviewer model chain profile. "
        "'default' and 'quality-cost-balanced' use configured RD-quorum chains; "
        "'opus-only' uses the configured single reviewer without quorum. "
        "Overridden by --models if both are specified. "
        "Also read from ITER_CODEX_SN_REVIEW_PROFILE env var."
    ),
)
def sn_review(
    ids: str | None,
    domain: str | None,
    stage_filter: str,
    unreviewed: bool,
    force: bool,
    models_override: str | None,
    batch_size: int,
    neighborhood: int,
    cost_limit: float,
    dry_run: bool,
    report_only: bool,
    skip_audit: bool,
    concurrency: int,
    verbose: bool,
    target: str,
    reviewer_profile: str,
) -> None:
    """Review standard names with 3-layer pipeline.

    \b
    Layer 1: Deterministic audits (embedding, lint, links, duplicates)
    Layer 2: Batched LLM quality scoring with neighborhood context
    Layer 3: Cross-batch consolidation and summary report

    \b
    Examples:
      iter-codex sn review --unreviewed --cost-limit 5.0
      iter-codex sn review --ids equilibrium --dry-run
      iter-codex sn review --ids equilibrium --report-only
      iter-codex sn review --force --physics-domain magnetics
      iter-codex sn review --target names --unreviewed
      iter-codex sn review --target docs --physics-domain equilibrium
      iter-codex sn review --reviewer-profile quality-cost-balanced --unreviewed -c 2.0
    """
    import asyncio

    from iter_codex.cli.discover.common import setup_logging
    from iter_codex.standard_names.budget import BudgetManager
    from iter_codex.standard_names.review.state import StandardNameReviewState

    setup_logging("sn", "sn-review", use_rich=False, verbose=verbose)

    if dry_run and report_only:
        raise click.UsageError("--dry-run and --report-only are mutually exclusive")
    if report_only and skip_audit:
        raise click.UsageError(
            "--report-only runs all three layers and cannot be combined with --skip-audit"
        )

    # Resolve --target.
    target_normalized = target.lower()
    # Downstream state uses a derived name_only boolean.
    name_only = target_normalized == "names"

    # Enforce batch-size cap
    batch_size = min(batch_size, 25)

    # Load reviewer list (N>=1). Priority: --models > --reviewer-profile > config.
    from iter_codex.settings import (
        get_sn_review_disagreement_threshold,
        get_sn_review_docs_models,
        get_sn_review_names_models,
        get_sn_review_profile_models,
        get_sn_review_profile_threshold,
    )

    reviewer_profile = reviewer_profile.lower()
    if models_override:
        # Ad-hoc --models takes precedence over profile.
        review_models = [m.strip() for m in models_override.split(",") if m.strip()]
        disagreement_threshold = get_sn_review_disagreement_threshold()
    elif reviewer_profile != "default":
        # Explicit non-default profile selected.
        review_models = get_sn_review_profile_models(reviewer_profile)
        disagreement_threshold = get_sn_review_profile_threshold(reviewer_profile)
    elif target_normalized == "names":
        review_models = get_sn_review_names_models()
        disagreement_threshold = get_sn_review_disagreement_threshold()
    else:
        review_models = get_sn_review_docs_models()
        disagreement_threshold = get_sn_review_disagreement_threshold()

    # Build state
    state = StandardNameReviewState(
        facility="dd",
        cost_limit=cost_limit,
        ids_filter=ids,
        domain_filter=domain,
        stage_filter=stage_filter,
        unreviewed_only=unreviewed,
        force_review=force,
        skip_audit=skip_audit,
        review_model=(review_models[0] if review_models else None),
        batch_size=batch_size,
        neighborhood_k=neighborhood,
        concurrency=concurrency,
        dry_run=dry_run,
        name_only=name_only,
        target=target_normalized,
        budget_manager=BudgetManager(cost_limit),
        review_models=review_models,
        disagreement_threshold=disagreement_threshold,
    )

    suppressed_graph_writes: list[str] = []

    async def _run() -> None:
        # Layer 1: Audits (on full catalog, unless --skip-audit or --dry-run)
        if not skip_audit or dry_run:
            if not dry_run:
                console.print(
                    "[bold]Layer 1:[/bold] Running deterministic audits on full catalog…"
                )
            from iter_codex.graph.client import GraphClient
            from iter_codex.standard_names.source_reads import (
                normalize_source_ids,
                source_paths_projection,
            )

            def _load_catalog() -> list[dict]:
                with GraphClient() as gc:
                    rows = gc.query(
                        f"""
                        MATCH (sn:StandardName)
                        OPTIONAL MATCH (sn)-[:HAS_UNIT]->(u:Unit)
                        RETURN sn.id AS id, sn.description AS description,
                               sn.documentation AS documentation,
                               sn.kind AS kind,
                               coalesce(u.id, sn.unit) AS unit,
                               sn.tags AS tags, sn.links AS links,
                               {source_paths_projection()} AS source_paths,
                               sn.physical_base AS physical_base,
                               sn.subject AS subject,
                               sn.component AS component,
                               sn.coordinate AS coordinate,
                               sn.position AS position,
                               sn.process AS process,
                               sn.cocos_transformation_type AS cocos_transformation_type,
                               sn.physics_domain AS physics_domain,
                               sn.name_stage AS name_stage,
                               sn.reviewer_score_name AS reviewer_score,
                               sn.review_input_hash AS review_input_hash,
                               sn.embedding AS embedding,
                               sn.review_tier AS review_tier,
                               sn.link_status AS link_status,
                               sn.source_types AS source_types,
                               sn.geometric_base AS geometric_base
                        """
                    )
                    loaded = []
                    for row in rows or []:
                        entry = dict(row)
                        entry["source_paths"] = normalize_source_ids(
                            entry.get("source_paths")
                        )
                        loaded.append(entry)
                    return loaded

            all_names = await asyncio.to_thread(_load_catalog)

            if not all_names:
                console.print("[yellow]No standard names found in graph[/yellow]")
                return

            state.all_names = all_names
            console.print(f"  Loaded {len(all_names)} standard names")

            if not dry_run:
                from iter_codex.standard_names.review.audits import run_all_audits

                state.audit_report = await asyncio.to_thread(run_all_audits, all_names)

                # Print audit summary
                ar = state.audit_report
                console.print(
                    f"  Embeddings: {ar.embedding.missing_count} missing, "
                    f"{ar.embedding.stale_count} stale, "
                    f"{ar.embedding.refreshed_count} refreshed"
                )
                console.print(f"  Lint findings: {len(ar.lint_findings)}")
                console.print(f"  Link issues: {len(ar.link_findings)}")
                console.print(f"  Duplicate components: {len(ar.duplicate_components)}")

                from iter_codex.standard_names.duplicate_detection import (
                    classify_components,
                )

                ar.duplicate_components = await classify_components(
                    ar.duplicate_components, all_names
                )
                console.print(
                    f"  Confirmed duplicate components: {len(ar.duplicate_components)}"
                )

        if dry_run:
            # In dry-run mode, show batch plan but don't run LLM
            console.print("\n[bold]Dry run:[/bold] Showing batch plan (no LLM calls)")

            from iter_codex.graph.client import GraphClient
            from iter_codex.standard_names.review.enrichment import (
                group_into_review_batches,
                reconstruct_clusters_batch,
            )

            # Apply filters to get target names
            targets = list(state.all_names) if state.all_names else []
            if stage_filter:
                targets = [n for n in targets if n.get("name_stage") == stage_filter]
            if ids:
                targets = [
                    n
                    for n in targets
                    if any(
                        p.startswith(ids + "/") for p in (n.get("source_paths") or [])
                    )
                ]
            if domain:
                targets = [n for n in targets if n.get("physics_domain") == domain]
            if unreviewed:
                from iter_codex.standard_names.review.audits import (
                    compute_review_input_hash,
                )

                targets = [
                    n
                    for n in targets
                    if n.get("reviewer_score_name") is None
                    or n.get("review_input_hash") != compute_review_input_hash(n)
                ]

            console.print(f"  Targets for review: {len(targets)} names")

            if targets:
                try:

                    def _get_clusters() -> dict:
                        with GraphClient() as gc:
                            return reconstruct_clusters_batch(targets, gc)

                    clusters = await asyncio.to_thread(_get_clusters)
                    batches = group_into_review_batches(
                        targets,
                        clusters,
                        max_batch_size=batch_size,
                    )
                    console.print(f"  Would create {len(batches)} review batches:")
                    for i, b in enumerate(batches[:10]):
                        n_names = len(b.get("names", []))
                        tokens = b.get("estimated_tokens", 0)
                        console.print(
                            f"    Batch {i + 1}: {n_names} names, ~{tokens} tokens"
                            f" — {b.get('group_key', 'unknown')}"
                        )
                    if len(batches) > 10:
                        console.print(f"    … and {len(batches) - 10} more batches")
                except Exception as exc:
                    console.print(
                        f"  [yellow]Could not compute batch plan: {exc}[/yellow]"
                    )
            return

        # Layer 2: Batched LLM Review
        console.print("\n[bold]Layer 2:[/bold] Running batched LLM review…")

        from iter_codex.standard_names.review.pipeline import run_sn_review_engine

        stop_event = asyncio.Event()
        await run_sn_review_engine(state, stop_event=stop_event)

        # Layer 3: Consolidation
        console.print("\n[bold]Layer 3:[/bold] Running cross-batch consolidation…")
        from iter_codex.standard_names.review.consolidation import run_consolidation

        summary = run_consolidation(state)

        console.print(
            "\n[bold]Report mode:[/bold] "
            + (
                f"report-only ({len(suppressed_graph_writes)} graph mutations suppressed)"
                if report_only
                else "persist review results"
            )
        )

        # Print summary report
        console.print("\n[bold]═══ Review Summary ═══[/bold]")
        scored_info = f"  Scored: {summary.total_scored} / {summary.total_catalog_size}"
        scored_info += f" names ({summary.coverage_pct:.1f}%)"
        if summary.total_unscored > 0:
            scored_info += f"  [yellow]({summary.total_unscored} unscored)[/yellow]"
        console.print(scored_info)
        console.print(f"  LLM cost: ${summary.total_cost:.4f}")

        if summary.tier_distribution:
            tier_str = ", ".join(
                f"{t}: {c}" for t, c in sorted(summary.tier_distribution.items())
            )
            console.print(f"  Tier distribution: {tier_str}")

        if summary.duplicate_candidates:
            console.print(
                f"  Duplicate candidates: {len(summary.duplicate_candidates)}"
            )
            for dc in summary.duplicate_candidates[:3]:
                console.print(f"    {dc.names} (sim={dc.max_similarity:.3f})")

        if summary.drift_warnings:
            console.print(f"  Convention drift warnings: {len(summary.drift_warnings)}")
            for dw in summary.drift_warnings[:3]:
                console.print(
                    f"    [{dw.physics_domain}] {dw.drift_type}: {dw.detail[:80]}"
                )

        if summary.outliers:
            console.print(f"  Score outliers: {len(summary.outliers)}")
            for ol in summary.outliers[:5]:
                console.print(
                    f"    {ol.name_id}: {ol.score:.2f}"
                    f" (z={ol.z_score:.1f}, {ol.recommendation})"
                )

        if summary.lowest_scorers:
            console.print("  Lowest scorers:")
            for ls in summary.lowest_scorers[:5]:
                console.print(
                    f"    {ls.get('id', '?')}: {ls.get('reviewer_score_name', 0):.2f}"
                    f" ({ls.get('review_tier', '?')})"
                )

        # Budget summary
        if state.budget_manager:
            bs = state.budget_manager.summary
            console.print(
                f"  Budget: ${bs['total_spent']:.4f} used of"
                f" ${bs['total_budget']:.2f} ({bs['batch_count']} batches)"
            )

    if report_only:
        with _suppress_review_graph_writes() as suppressed_graph_writes:
            asyncio.run(_run())
    else:
        asyncio.run(_run())


# ---------------------------------------------------------------------------
# sn edit
# ---------------------------------------------------------------------------

#: user-facing --scope value -> internal EditScope enum value.
_EDIT_SCOPE_CHOICES = ("self", "family", "subtree")


def _render_edit_plan(plan: Any, *, followup_hint: bool = True) -> None:
    """Render an :class:`~iter_codex.standard_names.edit.EditPlan` to the console.

    Mirrors :func:`_execute_rename_cascade`'s reporting style: a mode banner,
    the action log, and (for family/subtree scope) the cascade table.

    ``followup_hint`` controls the trailing "claimed by the next review
    rotation" note: shown for a stage-only (or dry-run) edit that a later
    rotation will pick up, suppressed when the caller reviews the edit inline
    (the inline outcome supersedes it).
    """
    from rich.panel import Panel
    from rich.table import Table

    if plan.blocked:
        console.print(
            Panel(
                f"[red bold]BLOCKED[/red bold]\n{plan.blocked}",
                title=f"sn edit {plan.target}",
                border_style="red",
            )
        )
        if plan.actions:
            console.print("\n[bold]Actions considered:[/bold]")
            for a in plan.actions:
                console.print(f"  - {a}")
        return

    mode_banner = (
        "[bold yellow]DRY RUN[/bold yellow]"
        if not plan.applied
        else "[bold green]APPLIED[/bold green]"
    )
    console.print(
        f"\n{mode_banner} sn edit: [cyan]{plan.target}[/cyan]  "
        f"mode={plan.mode} axis={plan.axis} scope={plan.scope} entry={plan.entry}"
    )

    if plan.actions:
        console.print("\n[bold]Actions:[/bold]")
        for a in plan.actions:
            console.print(f"  - {a}")

    if plan.cascade_deferred:
        # Deferred, never done here: the descendants keep their current ids
        # until the successor reaches accepted. Say so beside the table so the
        # rows cannot be read as renames that already happened.
        console.print(
            "\n[bold]Cascade (deferred descendant renames — not yet applied):[/bold]"
        )
        table = Table(show_header=True)
        table.add_column("Current")
        table.add_column("Becomes on acceptance")
        for r in plan.cascade_deferred[:50]:
            table.add_row(r["from"], r["to"])
        console.print(table)
        if len(plan.cascade_deferred) > 50:
            console.print(f"  ... and {len(plan.cascade_deferred) - 50} more")
        awaited = plan.successor or "the renamed root"
        console.print(
            f"  [yellow]awaiting[/yellow] {awaited} reaching "
            "[bold]accepted[/bold]; these ids are unchanged until then, and "
            "stay unchanged if it is withheld or exhausted"
        )

    if plan.successor:
        console.print(f"\n  successor: [green]{plan.successor}[/green]")

    if plan.applied and followup_hint:
        console.print(
            "\n[dim]Candidate drafted — it will be claimed by the next review "
            "rotation ([bold]iter-codex sn run[/bold] or [bold]sn review[/bold]). "
            "Track it with [bold]iter-codex sn status[/bold] "
            "(edit_status: open → applied | exhausted | rejected).[/dim]"
        )


def _render_inline_review_outcome(outcome: Any) -> None:
    """Render an :class:`~iter_codex.standard_names.edit.InlineReviewOutcome`.

    One line per touched successor — accepted (with score) or not (stage +
    score, the signal that the gate held) — plus the inline review's LLM cost.
    """
    from rich.table import Table

    if not outcome.ran:
        return

    table = Table(show_header=True, title="Inline review")
    table.add_column("StandardName")
    table.add_column("Outcome")
    table.add_column("Stage")
    table.add_column("Score")
    for r in outcome.results:
        score = (
            r.reviewer_score_name
            if r.reviewer_score_name is not None
            else (r.reviewer_score_docs)
        )
        score_str = f"{float(score):.2f}" if score is not None else "-"
        stage = (
            r.docs_stage
            if (r.name_stage == "accepted" and r.docs_stage)
            else (r.name_stage)
        )
        if r.accepted:
            verdict = "[green]accepted[/green]"
        elif (r.name_stage == "exhausted") or (r.docs_stage == "exhausted"):
            verdict = "[red]exhausted[/red]"
        else:
            verdict = "[yellow]below threshold[/yellow]"
        table.add_row(r.id, verdict, str(stage), score_str)
    console.print()
    console.print(table)
    console.print(f"[dim]Inline review cost: ${outcome.cost:.4f}[/dim]")

    if not outcome.all_accepted:
        console.print(
            "\n[yellow]Not every successor landed[/yellow] — the review scored "
            "it below threshold or exhausted its refine budget. This is a "
            "result, not an error: inspect the score/reason above, then re-steer "
            "with another [bold]sn edit[/bold] or accept the outcome. "
            "Track with [bold]iter-codex sn status[/bold]."
        )


@sn.command("edit")
@click.argument("standard_name")
@click.option(
    "--hint",
    default=None,
    help=(
        "Steering direction injected into generate/refine prompts "
        "(hint mode) — the pipeline still composes the candidate."
    ),
)
@click.option(
    "--rename",
    "rename_value",
    default=None,
    help=(
        "Full replacement name (rename mode) — skips generation, enters "
        "review_name directly."
    ),
)
@click.option(
    "--docs",
    "docs_value",
    default=None,
    help=(
        "Full replacement documentation (docs mode) — skips generation, "
        "enters review_docs directly."
    ),
)
@click.option(
    "--kind",
    "kind_value",
    type=click.Choice(["scalar", "vector", "tensor", "complex", "metadata"]),
    default=None,
    help=(
        "Repair the unchanged identity's structural kind. The value must match "
        "derive_kind(identity); defaults to a zero-write preview."
    ),
)
@click.option(
    "--reason",
    default=None,
    help=(
        "Mandatory justification shown to the reviewer as intent context. "
        "Ground it in physics/DD-path facts, not preference."
    ),
)
@click.option(
    "--axis",
    type=click.Choice(["name", "docs", "both"]),
    default=None,
    help=(
        "Which slot(s) a hint steers (hint mode only — rename/docs modes "
        "imply their own axis)."
    ),
)
@click.option(
    "--scope",
    "scope_value",
    type=click.Choice(_EDIT_SCOPE_CHOICES),
    default=None,
    help=(
        "Blast radius: self (this name only), family (this name's shared "
        "segment — promotes to the parent and cascades the full subtree), "
        "subtree (this name as parent + every descendant). "
        "Default: editing a parent -> subtree, editing a leaf -> self."
    ),
)
@click.option(
    "--override-edits",
    "override_edits",
    is_flag=True,
    default=False,
    help=(
        "Rename mode, family/subtree scope only: allow the descendant "
        "cascade to rename descendants with origin='catalog_edit'. Without "
        "this flag such descendants surface as conflicts and block the edit."
    ),
)
@click.option(
    "--include-accepted",
    "include_accepted",
    is_flag=True,
    default=False,
    help=(
        "Rename mode, family/subtree scope only: allow the descendant "
        "cascade to rename descendants whose name_stage is 'accepted' "
        "(committed catalog entries). Without this flag they block the edit."
    ),
)
@click.option(
    "--stage-only",
    "--no-review",
    "stage_only",
    is_flag=True,
    default=False,
    help=(
        "Stage the proposal but do NOT review it inline — leave it drafted "
        "for a later batch review (`sn run --only review --edits`). Default is "
        "inline review: `sn edit` stages AND lands the edit in one command. "
        "Use --stage-only for budget-efficient bulk/scripted migrations (stage "
        "many, review once)."
    ),
)
@click.option(
    "-c",
    "--cost-limit",
    "cost_limit",
    type=float,
    default=1.0,
    show_default=True,
    help="Max LLM spend (USD) for the inline review. Ignored with --stage-only.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview the plan (and cascade, if any) without writing to the graph.",
)
@click.option(
    "--apply",
    "apply_changes",
    is_flag=True,
    help="Apply a validated --kind preview. Only valid with --kind.",
)
def sn_edit(
    standard_name: str,
    hint: str | None,
    rename_value: str | None,
    docs_value: str | None,
    kind_value: str | None,
    reason: str | None,
    axis: str | None,
    scope_value: str | None,
    override_edits: bool,
    include_accepted: bool,
    stage_only: bool,
    cost_limit: float,
    dry_run: bool,
    apply_changes: bool,
) -> None:
    """Attach a steered edit proposal to STANDARD_NAME and review it inline.

    Rides the normal generate -> review -> score pipeline instead of
    hand-editing graph text. Exactly one of --hint / --rename / --docs
    selects the mode; --reason is mandatory.

    By default the edit is staged AND reviewed in one command: after staging,
    the review pipeline runs scoped to just this edit and lands the successor
    accepted (or reports the review outcome — below-threshold / exhausted — as
    a signal). Pass --stage-only to stage without reviewing (batch review
    later with `sn run --only review --edits`).

    \b
    Examples:
      iter-codex sn edit area_of_plasma_boundary \\
          --rename poloidal_cross_section_of_plasma_boundary \\
          --reason "DD 'area' is the poloidal cross-section, not the swept \\
      toroidal surface." --dry-run
      iter-codex sn edit electron_temperature --hint "clarify subject scope" \\
          --reason "ambiguous vs ion_temperature in review" --axis docs
      iter-codex sn edit old_name --rename new_name --reason "..." --stage-only
    """
    from iter_codex.cli.discover.common import setup_logging

    setup_logging("sn", "sn-edit", use_rich=True)

    provided = [
        name
        for name, val in (
            ("hint", hint),
            ("rename", rename_value),
            ("docs", docs_value),
            ("kind", kind_value),
        )
        if val
    ]
    if len(provided) != 1:
        raise click.UsageError(
            "sn edit requires exactly one of --hint, --rename, or --docs "
            f"(got: {provided or 'none'})"
        )
    if not reason or not reason.strip():
        raise click.UsageError("sn edit requires --reason")

    if apply_changes and kind_value is None:
        raise click.UsageError("--apply is only valid with --kind")
    if apply_changes and dry_run:
        raise click.UsageError("--apply and --dry-run are mutually exclusive")

    if kind_value is not None:
        if any((axis, scope_value, stage_only)):
            raise click.UsageError(
                "--kind is an exact in-place repair; --axis, --scope, and "
                "--stage-only do not apply"
            )
        from iter_codex.standard_names.edit import reclassify_kind

        result = reclassify_kind(
            standard_name,
            kind_value,
            reason=reason,
            override_edits=override_edits,
            apply=apply_changes,
        )
        if not result.get("ok"):
            raise click.UsageError(result.get("reason", "kind repair refused"))
        if result.get("noop"):
            click.echo(
                f"{result['name']} already has kind={result['to_kind']} — no change"
            )
            return
        verb = "reclassified" if apply_changes else "would reclassify"
        click.echo(
            f"{verb} {result['name']}: {result['from_kind']} → "
            f"{result['to_kind']} (unit={result['unit']}, hard_findings=0)"
        )
        if result.get("change_id"):
            click.echo(f"change: {result['change_id']}")
        return

    scope = None
    if scope_value is not None:
        scope = {
            "self": EditScope.only_self.value,
            "family": EditScope.family.value,
            "subtree": EditScope.subtree.value,
        }[scope_value]

    # Function-local import: the edit layer pulls the graph package and its
    # schema runtime, which cost seconds to import and are not needed until an
    # edit is actually applied.
    from iter_codex.standard_names.edit import apply_edit, run_inline_review

    try:
        plan = apply_edit(
            target=standard_name,
            hint=hint,
            rename=rename_value,
            docs=docs_value,
            reason=reason,
            axis=axis,
            scope=scope,
            origin="human",
            override_edits=override_edits,
            include_accepted=include_accepted,
            dry_run=dry_run,
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e

    # In stage-only (or a dry-run / not-applied) invocation the edit rides a
    # later review rotation, so keep the follow-up hint. When we review inline
    # below, suppress it — the outcome supersedes it.
    _render_edit_plan(plan, followup_hint=stage_only or not plan.applied)

    if plan.blocked:
        raise SystemExit(2)

    if dry_run or stage_only or not plan.applied:
        return

    # Inline review (default): land this edit in one command. The same gates as
    # pooled review runs apply — a failed review is surfaced, never
    # force-accepted. Scoped to the edit's run_id so only this edit's
    # successor(s) are claimed, never the backlog.
    _require_embed_ready("sn edit")

    from iter_codex.graph.client import GraphClient as _GraphClient

    def _pending_fn() -> dict[str, int]:
        try:
            with _GraphClient() as gc:
                progress = _compute_pool_progress(
                    gc,
                    domains=None,
                    rotation_cap=3,
                    min_score=DEFAULT_MIN_SCORE,
                    scope_run_id=plan.run_id,
                )
            return {k: v["pending"] for k, v in progress.items()}
        except Exception:  # noqa: BLE001 — best-effort watchdog signal
            return {}

    console.print(
        f"\n[bold]Reviewing inline[/bold] (scope run_id={plan.run_id}, "
        f"budget=${cost_limit:.2f}) …"
    )
    outcome = run_inline_review(plan, cost_limit=cost_limit, pending_fn=_pending_fn)
    _render_inline_review_outcome(outcome)

    # A review that did not land every successor is a valid, valuable result —
    # signal it with a distinct exit code so scripts can react, without
    # papering over the gate.
    if outcome.ran and not outcome.all_accepted:
        raise SystemExit(3)


@sn.command("detach")
@click.argument("dd_path")
@click.argument("standard_name")
@click.option(
    "--reason",
    required=True,
    help=(
        "Why this DD path does not realize this name. Recorded in the change "
        "ledger — a detach is a physics judgement and must carry its argument."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report what would happen without writing to the graph.",
)
def sn_detach(dd_path: str, standard_name: str, reason: str, dry_run: bool) -> None:
    """Detach one DD path from a standard name it does not realize.

    For a SEMANTIC mis-share the consistency guard cannot judge: two names that
    are each valid and denote different quantities, both attached to one DD path,
    so the exported catalog lists that path under both. The guard rules on
    dimensionality, locus and vector families — not on which of two sound names a
    path means.

    Refuses to orphan a name: if this is its only attachment, its whole source set
    rejects it and it is a NAME defect for `sn edit --rename` instead.

    \b
    Example:
      iter-codex sn detach spectrometer_visible/channel/grating_spectrometer/radiance_spectral \\
        spectral_bremsstrahlung_radiance --reason "line emission, not continuum"
    """
    from iter_codex.standard_names.attachment_audit import detach_one_attachment

    result = detach_one_attachment(
        dd_path, standard_name, reason=reason, dry_run=dry_run
    )
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "detach refused"))

    verb = "would detach" if dry_run else "detached"
    click.echo(f"{verb} {dd_path} from {standard_name}")
    click.echo(
        "  source "
        + (
            "rewound to 'extracted' for re-composition — it has no other live name"
            if result["source_rewound"]
            else "keeps another live name; only the stale edge goes"
        )
    )


@sn.command("attach")
@click.argument("dd_path")
@click.argument("standard_name")
@click.option(
    "--reason",
    required=True,
    help=(
        "Why this DD path realizes this name. Recorded in the change ledger — "
        "an attach is a physics judgement and must carry its argument."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report what would happen without writing to the graph.",
)
def sn_attach(dd_path: str, standard_name: str, reason: str, dry_run: bool) -> None:
    """Attach one unbound DD path to the standard name it realizes.

    The symmetric counterpart of `sn detach`. The consistency guard rules on
    dimensionality, locus and vector families; it cannot decide WHICH of several
    sound names a path means. When that judgement identifies the name an unbound
    source belongs on, this binds it there — writing the same edges and scalars
    the compose pipeline writes, so the realization is indistinguishable from a
    composed one and `sn detach` undoes it exactly.

    Refuses, writing nothing, if the source already realizes a live name
    (re-pointing is a detach then an attach), if the mechanical guard rejects
    the pairing, if the target does not exist or its stage may not hold a
    binding, or if the DD path is not in the graph.

    \b
    Example:
      iter-codex sn attach core_profiles/global_quantities/beta_tor toroidal_beta \\
        --reason "the toroidal beta of the plasma, already named"
    """
    from iter_codex.standard_names.attachment_audit import attach_one_source

    result = attach_one_source(dd_path, standard_name, reason=reason, dry_run=dry_run)
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "attach refused"))

    verb = "would attach" if dry_run else "attached"
    click.echo(f"{verb} {dd_path} to {standard_name}")
    click.echo(
        f"  source {result['source_node_id']} → 'attached'; "
        f"target at name_stage {result['name_stage']!r}"
        + (
            " (the DD-side projection already existed)"
            if result.get("already_projected")
            else ""
        )
    )


@sn.command("remove-lineage")
@click.argument("successor")
@click.argument("predecessor")
@click.option(
    "--reason",
    required=True,
    help=(
        "Why this directed REFINED_FROM relationship is wrong. Recorded in the "
        "change ledger because removing lineage is a judgement."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the directed lineage removal without writing to the graph.",
)
def sn_remove_lineage(
    successor: str, predecessor: str, reason: str, dry_run: bool
) -> None:
    """Remove one incorrect successor-to-predecessor lineage relationship.

    REFINED_FROM points from the newer identity to the identity it superseded.
    Arguments therefore name SUCCESSOR first and PREDECESSOR second. The exact
    direction is checked; reversing the arguments is a refusal rather than an
    idempotent success.

    A superseded predecessor must retain another successor after the removal.
    A live predecessor does not need a successor and may lose its last incoming
    lineage edge.

    \b
    Example:
      iter-codex sn remove-lineage beta normalized_toroidal_plasma_beta \\
        --reason "beta is live and did not supersede the normalized identity"
    """
    from iter_codex.standard_names.edit import remove_refined_from_relationship

    try:
        result = remove_refined_from_relationship(
            successor,
            predecessor,
            reason=reason,
            dry_run=dry_run,
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "lineage removal refused"))

    verb = "would remove" if dry_run else "removed"
    click.echo(f"{verb} {result['direction']}")
    click.echo(
        "  predecessor "
        f"name_stage={result['predecessor_stage']!r}; "
        f"remaining lineage inbound={result['remaining_inbound']}, "
        f"outbound={result['remaining_outbound']}"
    )
    if result.get("change_id"):
        click.echo(f"change: {result['change_id']}")


@sn.command("remove-source-backing")
@click.argument("source")
@click.argument("dd_path")
@click.option(
    "--reason",
    required=True,
    help=(
        "Why this directed FROM_DD_PATH relationship is wrong. Recorded in the "
        "change ledger because removing source provenance is a judgement."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the directed source-backing removal without writing to the graph.",
)
def sn_remove_source_backing(
    source: str, dd_path: str, reason: str, dry_run: bool
) -> None:
    """Remove one incorrect source-to-DD-path backing relationship.

    FROM_DD_PATH points from a StandardNameSource to the IMASNode it represents.
    Arguments therefore name SOURCE first and DD_PATH second. The exact
    direction is checked, and the source must retain at least one other backing.

    \b
    Example:
      iter-codex sn remove-source-backing \\
        dd:equilibrium/time_slice/global_quantities/beta_normal \\
        equilibrium/time_slice/global_quantities/beta_tor_norm \\
        --reason "the source already retains its own beta_normal path"
    """
    from iter_codex.standard_names.edit import remove_source_dd_path_backing

    try:
        result = remove_source_dd_path_backing(
            source,
            dd_path,
            reason=reason,
            dry_run=dry_run,
        )
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "source-backing removal refused"))

    verb = "would remove" if dry_run else "removed"
    click.echo(f"{verb} {result['direction']}")
    click.echo(
        f"  source backings before={result['backing_count']}, "
        f"remaining={result['remaining_backings']}"
    )
    if result.get("change_id"):
        click.echo(f"change: {result['change_id']}")


@sn.command("supersede")
@click.argument("old_name")
@click.option(
    "--into",
    "into_name",
    required=True,
    help=(
        "Existing standard name to fold OLD_NAME into: either an accepted "
        "name, or a tombstoned name that is a free identity (no successor, "
        "no sources, no parent or child) and can be re-pointed. OLD_NAME is "
        "tombstoned (name_stage='superseded') and a REFINED_FROM lineage is "
        "threaded to --into so the export emits a deprecated stub pointing at it."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report what would happen without writing to the graph.",
)
def sn_supersede(old_name: str, into_name: str, dry_run: bool) -> None:
    """Fold OLD_NAME into an already-existing accepted name.

    For the two repairs that --rename cannot express (the target id already
    exists) and that the source-keyed supersede cannot reach: folding a name
    into an existing canonical name, or re-pointing a name onto a restored
    tombstoned id. The target (--into) must be a free identity: either
    name_stage='accepted', or a tombstoned name that carries no successor and
    no lineage forward (no sources, parent, or child left reading it).

    \b
    Example:
      iter-codex sn supersede power_density_at_wall --into energy_flux_at_wall
    """
    from iter_codex.standard_names.edit import supersede_into

    result = supersede_into(old_name, into_name, dry_run=dry_run)

    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "supersede refused"))

    verb = "would supersede" if dry_run else "superseded"
    note = (
        " (already superseded — re-stamped)" if result.get("already_superseded") else ""
    )
    click.echo(f"{verb} {result['old_id']} into {result['into_id']}{note}")
    old_prior_stage = result["old_prior_stage"]
    click.echo(
        f"  old prior stage: {old_prior_stage} "
        f"→ superseded (superseded_from_stage={old_prior_stage})"
    )
    carried = result.get("sources_carried") or 0
    strand = result.get("sources_would_strand") or 0
    click.echo(
        f"  sources {'to carry' if dry_run else 'carried'} onto "
        f"{result['into_id']}: {carried}"
        + (f" ({strand} would have no live name otherwise)" if strand else "")
    )
    if not dry_run and result.get("attachments_rejected"):
        click.echo(
            f"  consistency guard rejected {result['attachments_rejected']} "
            f"carried attachment(s), detached {result.get('attachments_detached', 0)}"
        )


@sn.command("reverse-fold")
@click.argument("old_name")
@click.option(
    "--into",
    "into_name",
    required=True,
    help=(
        "Name OLD_NAME was folded into by `sn supersede`. The reversal reads the "
        "snapshot that fold recorded and restores OLD_NAME's stage, validation "
        "status, description, documentation and Data Dictionary sources from it."
    ),
)
@click.option(
    "--reason",
    "reason",
    required=True,
    help="Why the fold is being reversed. Recorded on the reversal change row.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print every change the reversal would make, without writing.",
)
def sn_reverse_fold(old_name: str, into_name: str, reason: str, dry_run: bool) -> None:
    """Reverse a fold: restore OLD_NAME, which `sn supersede` retired.

    \b
    Every restored value is read from the change the fold itself recorded, not
    recomposed. The command refuses when the pair was never folded, when that
    change carries no snapshot of OLD_NAME's prior text, when either name has
    changed since the fold in a way the reversal would overwrite, and — on a
    write — when another standard-name writer is active.

    \b
    The documentation lifecycle (the documentation stage, the edit status and
    the documentation attempt counters) is not treated as a change: a release
    of unproduced attempts moves those fields without touching recorded text,
    so the reversal keeps whatever they hold now and prints each one it kept.
    A source or path the survivor has given up to another live name is kept on
    that name and printed the same way.

    \b
    Example:
      iter-codex sn reverse-fold power_density_at_wall --into energy_flux_at_wall \\
          --reason "the two quantities are distinct, so the fold was wrong"
    """
    from iter_codex.standard_names.edit import reverse_fold

    result = reverse_fold(old_name, into_name, reason=reason, dry_run=dry_run)

    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "fold reversal refused"))

    plan = result["mutation_plan"]
    verb = "would restore" if dry_run else "restored"
    click.echo(
        f"{verb} {result['old_id']} at name_stage="
        f"{result['predecessor_stage']} (fold change {result['fold_change_id']})"
    )
    retired = plan["retired_name"]
    if retired["set"]:
        click.echo(f"  retired name: set {', '.join(sorted(retired['set']))}")
    click.echo(f"  retired name: remove {', '.join(retired['remove'])}")
    survivor = plan["surviving_name"]
    if survivor["set"]:
        click.echo(f"  surviving name: set {', '.join(sorted(survivor['set']))}")
    for item in plan["sources_to_retired"]:
        click.echo(
            f"  source {item['source']}: drop "
            f"{', '.join(item['remove_bindings_to']) or 'no binding'}, "
            f"bind {item['bind_to']}"
        )
    for item in plan["backings_to_retired"]:
        click.echo(
            f"  backing {item['backing']}: drop projections to "
            f"{', '.join(item['remove_projections_to']) or 'nothing'}, "
            f"bind {item['bind_to']}"
        )
    edge = plan["lineage_removed"]
    click.echo(f"  close lineage {edge['start']} -[:{edge['type']}]-> {edge['end']}")
    kept = result.get("documentation_lifecycle_kept") or []
    for item in kept:
        click.echo(
            f"  keep {item['name']} {item['field']} at {item['kept']!r} "
            f"(fold left {item['fold_left']!r}, pre-fold was {item['pre_fold']!r})"
        )
    for item in result.get("sources_kept") or []:
        click.echo(
            f"  keep source {item['source']} on {item['held_by']} "
            f"(the fold left it on {item['fold_left']})"
        )
    for item in result.get("backings_kept") or []:
        click.echo(
            f"  keep path {item['backing']} on {item['held_by']} "
            f"(the fold left it on {item['fold_left']})"
        )
    click.echo(
        f"  record change {plan['change_row']['operation']} "
        f"{plan['change_row']['from']} -> {plan['change_row']['to']}"
    )
    if plan["active_writers"]:
        click.echo(
            "  active writers (a write would refuse): "
            + "; ".join(plan["active_writers"])
        )
    digests = result["text_digest_before_fold"]
    click.echo(
        f"  pre-fold text digest: retired {digests['retired'][:12]}, "
        f"surviving {digests['surviving'][:12]}"
    )
    if not dry_run:
        click.echo(f"  reversal change: {result['change_id']}")


@sn.command("recover-terminal-attachments")
@click.option(
    "--manifest",
    "manifest_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Exact homogeneous terminal-binding recovery manifest.",
)
@click.option(
    "--reason",
    required=True,
    help="Operator reason recorded on every retry and name-change event.",
)
@click.option(
    "--apply",
    is_flag=True,
    help="Apply the atomic recovery; the default is a zero-write dry run.",
)
@click.option(
    "--manifest-sha256",
    "expected_manifest_hash",
    help="Expected SHA-256 of the exact manifest bytes; required with --apply.",
)
def sn_recover_terminal_attachments(
    manifest_path: str,
    reason: str,
    apply: bool,
    expected_manifest_hash: str | None,
) -> None:
    """Plan or recover one exact terminal-binding cohort with full CAS fencing."""
    import json

    from iter_codex.standard_names.attachment_audit import (
        recover_terminal_attachments,
    )

    if apply and not expected_manifest_hash:
        raise click.UsageError("--apply requires --manifest-sha256")
    receipt = recover_terminal_attachments(
        manifest_path,
        reason=reason,
        apply=apply,
        expected_manifest_hash=expected_manifest_hash,
    )
    click.echo(json.dumps(receipt, sort_keys=True, separators=(",", ":")))


@sn.command("source-hint")
@click.argument("exact_dd_path")
@click.option(
    "--hint",
    required=True,
    help="Composition steering for this exact DD source.",
)
@click.option(
    "--reason",
    required=True,
    help="Why this exact-source steering is warranted.",
)
@click.option(
    "--replace",
    is_flag=True,
    help="Replace an existing open hint while the source remains eligible.",
)
@click.option("--dry-run", is_flag=True, help="Report the exact decision only.")
def sn_source_hint(
    exact_dd_path: str,
    hint: str,
    reason: str,
    replace: bool,
    dry_run: bool,
) -> None:
    """Steer composition of one exact DD source without overriding DD authority."""
    from iter_codex.standard_names.graph_store.graph_source_bindings import (
        set_source_compose_hint,
    )

    try:
        result = set_source_compose_hint(
            exact_dd_path,
            hint=hint,
            reason=reason,
            replace=replace,
            dry_run=dry_run,
        )
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc

    if not result.get("eligible"):
        raise click.ClickException(
            f"source hint refused for {result['source_id']}: {result['decision']}"
        )
    click.echo(
        f"{result['decision']}: {result['source_id']}"
        + (" (dry-run)" if dry_run else "")
    )


@sn.command("retry")
@click.option(
    "--failed",
    "retry_failed",
    is_flag=True,
    help=(
        "Release failed and extracted-at-cap sources for another composition "
        "attempt. A durable retry event is written before counters are reset."
    ),
)
@click.option(
    "--skipped",
    "retry_skipped",
    is_flag=True,
    help=(
        "Release exact skipped sources for another composition attempt. "
        "Sources with a claim or live name binding are refused."
    ),
)
@click.option(
    "--reason",
    required=True,
    help="Why another composition attempt is warranted (stored in the audit event).",
)
@click.option("--dry-run", is_flag=True, help="Show eligible sources without writing.")
@click.argument("paths", nargs=-1, required=True)
def sn_retry(
    retry_failed: bool,
    retry_skipped: bool,
    reason: str,
    dry_run: bool,
    paths: tuple[str, ...],
) -> None:
    """Return explicitly selected blocked sources to the composition queue.

    \b
    Examples:
      iter-codex sn retry --failed equilibrium/path --reason "grammar now supports it"
      iter-codex sn retry --failed dd:path/a dd:path/b --reason "retry after repair"
      iter-codex sn retry --skipped dd:path/a --reason "source is now nameable"
    """
    if retry_failed == retry_skipped:
        raise click.UsageError("select exactly one retry mode: --failed or --skipped")

    from iter_codex.standard_names.graph_store.graph_source_bindings import (
        retry_failed_sources,
        retry_skipped_sources,
    )

    retry_sources = retry_failed_sources if retry_failed else retry_skipped_sources
    result = retry_sources(list(paths), reason=reason, dry_run=dry_run)
    verb = "eligible" if dry_run else "retried"
    click.echo(
        f"{verb}: {result['retried'] if not dry_run else result['eligible']} "
        f"of {result['requested']} requested source(s)"
    )
    if result["source_ids"]:
        for source_id in result["source_ids"]:
            click.echo(f"  {source_id}")
    if result["refused"]:
        refusal = (
            "missing or not failed/attempt-capped"
            if retry_failed
            else "missing, not skipped, claimed, or already name-bound"
        )
        click.echo(
            f"refused: {result['refused']} source path(s) were {refusal}",
            err=True,
        )


@sn.command("vocab-adjudicate")
@click.argument(
    "input_file",
    required=False,
    type=click.Path(exists=True, dir_okay=False, path_type=str),
)
@click.option(
    "--actor",
    required=True,
    help="Operator or review authority recorded with the editorial action.",
)
@click.option(
    "--apply",
    "apply_changes",
    is_flag=True,
    help="Write the validated batch. Without this flag the command is read-only.",
)
@click.option(
    "--reset-signature",
    help="Deactivate active decisions made against exactly this grammar signature.",
)
@click.option(
    "--reason",
    help="Why a grammar-signature reset requires fresh editorial review.",
)
@click.option(
    "--resolve-missing-from-grammar",
    is_flag=True,
    help=(
        "Accept missing historical gap nodes only when the installed grammar "
        "mechanically proves the reviewed decision is already resolved."
    ),
)
@click.option(
    "--receipt",
    type=click.Path(dir_okay=False, path_type=str),
    help="Explicit path for the complete machine-readable decision receipt.",
)
def sn_vocab_adjudicate(
    input_file: str | None,
    actor: str,
    apply_changes: bool,
    reset_signature: str | None,
    reason: str | None,
    resolve_missing_from_grammar: bool,
    receipt: str | None,
) -> None:
    """Validate and apply reviewed vocabulary-gap actions atomically.

    INPUT_FILE is an explicit JSON batch. Dry-run is the default; pass
    ``--apply`` only after the deterministic summary has been reviewed.
    """
    from pathlib import Path

    from iter_codex.standard_names.vocab_adjudication import (
        apply_vocab_gap_adjudications,
        load_vocab_gap_adjudications,
        reset_vocab_gap_adjudications,
    )

    if reset_signature:
        if input_file is not None:
            raise click.UsageError(
                "INPUT_FILE and --reset-signature are mutually exclusive"
            )
        if resolve_missing_from_grammar or receipt is not None:
            raise click.UsageError(
                "--reset-signature cannot be combined with missing-history "
                "resolution or --receipt"
            )
        if not reason or not reason.strip():
            raise click.UsageError("--reason is required with --reset-signature")
        try:
            result = reset_vocab_gap_adjudications(
                reset_signature,
                actor=actor,
                reason=reason,
                dry_run=not apply_changes,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        mode = "dry-run" if result["dry_run"] else "applied"
        click.echo(
            f"{mode}: eligible={result['eligible']} reset={result['reset']} "
            f"signature={result['grammar_signature']}"
        )
        return

    if input_file is None:
        raise click.UsageError(
            "INPUT_FILE is required unless --reset-signature is used"
        )
    if reason is not None:
        raise click.UsageError("--reason is only valid with --reset-signature")
    if resolve_missing_from_grammar and receipt is None:
        raise click.UsageError(
            "--receipt is required with --resolve-missing-from-grammar"
        )

    try:
        batch = load_vocab_gap_adjudications(Path(input_file))
        apply_options: dict[str, object] = {
            "actor": actor,
            "dry_run": not apply_changes,
        }
        if resolve_missing_from_grammar:
            apply_options["resolve_missing_from_grammar"] = True
        if receipt is not None:
            apply_options["receipt_path"] = Path(receipt)
        result = apply_vocab_gap_adjudications(batch, **apply_options)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    counts = result["counts"]
    mode = "dry-run" if result["dry_run"] else "applied"
    click.echo(
        f"{mode}: rows={result['rows']} changed={result['changed']} "
        f"unchanged={result['unchanged']}"
    )
    click.echo(
        f"dispositions: add={counts['add']} fold={counts['fold']} "
        f"reject={counts['reject']}"
    )
    click.echo(
        f"grammar: {result['grammar_version']} signature={result['grammar_signature']}"
    )
    if resolve_missing_from_grammar:
        resolutions = result["resolution_counts"]
        click.echo(
            f"resolution: applied={resolutions['applied']} "
            f"satisfied_by_grammar={resolutions['satisfied_by_grammar']} "
            f"resolved_reject={resolutions['resolved_reject']}"
        )
    if receipt is not None:
        click.echo(f"receipt: {receipt}")


def _load_dd_gap_release_facts(path: str) -> dict[str, object]:
    """Load exact raw DD declarations from one explicit JSON artifact."""
    import json
    from pathlib import Path

    from iter_codex.standard_names.dd_gaps import load_raw_unit_release_facts

    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read DD release facts from {path!r}: {exc}") from exc

    if not isinstance(payload, list | dict):
        raise ValueError("DD release facts must be a JSON object or list of rows")
    facts: dict[str, object] = load_raw_unit_release_facts(payload)

    for exact_path in facts:
        if not exact_path or "*" in exact_path or "?" in exact_path:
            raise ValueError("DD release facts require exact non-pattern paths")
    return facts


def _echo_dd_gap_fact(fact: dict[str, object]) -> None:
    """Render one lifecycle fact with exact affected identities."""
    for key in (
        "id",
        "path",
        "kind",
        "status",
        "affected_path_count",
        "example_count",
        "first_seen_at",
        "last_seen_at",
        "observed_dd_version",
        "observed_value",
        "expected_value",
        "evidence_rule",
        "reference_path",
        "reference_value",
        "triaged_at",
        "triage_actor",
        "triage_reason",
        "status_changed_at",
        "status_changed_by",
        "status_change_reason",
        "upstream_url",
        "registry_backend",
        "resolved_dd_version",
        "validation_evidence",
        "evidence_token",
    ):
        value = fact.get(key)
        if value is not None:
            click.echo(f"{key}: {value}")
    for key in ("source_paths", "affected_name_ids"):
        values = fact.get(key) or []
        click.echo(f"{key}:")
        for value in values:
            click.echo(f"  - {value}")

    observations = fact.get("observations") or []
    click.echo(f"observations ({len(observations)}):")
    for observation in observations:
        click.echo(f"  - id: {observation['id']}")
        for key in (
            "source_path",
            "reporter",
            "reason",
            "observed_dd_version",
            "observed_value",
            "expected_value",
            "evidence_rule",
            "reference_path",
            "reference_value",
            "first_observed_at",
            "last_observed_at",
        ):
            value = observation.get(key)
            if value is not None:
                click.echo(f"    {key}: {value}")

    state_changes = fact.get("state_changes") or []
    click.echo(f"state_changes ({len(state_changes)}):")
    for change in state_changes:
        click.echo(f"  - id: {change['id']}")
        for key in (
            "from_status",
            "to_status",
            "actor",
            "reason",
            "changed_at",
            "upstream_url",
            "resolved_dd_version",
            "validation_evidence",
        ):
            value = change.get(key)
            if value is not None:
                click.echo(f"    {key}: {value}")


@sn.group("ddres")
def sn_ddres() -> None:
    """Inspect exact graph-backed DD resolution authority."""


@sn_ddres.command("list")
def sn_ddres_list() -> None:
    """List every active graph resolution."""
    from iter_codex.standard_names import dd_resolutions

    manifest = dd_resolutions.load_dd_resolution_manifest()
    click.echo("ID\tPATH\tDD_VERSION\tFIELD\tPUBLISHED\tEFFECTIVE")
    for record in dd_resolutions.effective_active_dd_resolutions(manifest):
        click.echo(
            f"{record.id}\t{record.path}\t{record.dd_version}\t"
            f"{record.field.value}\t{record.observed.value}\t"
            f"{record.effective.value}"
        )


@sn_ddres.command("show")
@click.argument("resolution_id")
def sn_ddres_show(resolution_id: str) -> None:
    """Show one exact graph resolution and its durable provenance."""
    from iter_codex.standard_names import dd_resolutions

    manifest = dd_resolutions.load_dd_resolution_manifest()
    record = next(
        (item for item in manifest.resolutions if item.id == resolution_id),
        None,
    )
    if record is None:
        raise click.ClickException(f"DD resolution {resolution_id!r} was not found")
    click.echo(f"id: {record.id}")
    click.echo(f"path: {record.path}")
    click.echo(f"dd_version: {record.dd_version}")
    click.echo(f"field: {record.field.value}")
    click.echo(f"published: {record.observed.value}")
    click.echo(f"effective: {record.effective.value}")
    click.echo(f"evidence: {record.gap_id}")
    click.echo(f"upstream_reference: {record.upstream_reference}")
    click.echo(f"recorded_by: {record.recorded_by}")
    click.echo(f"recorded_at: {record.recorded_at.isoformat()}")
    click.echo(f"reason: {record.reason}")


@sn.command("ddgap")
@click.argument("path", required=False)
@click.option(
    "--kind",
    type=_DD_GAP_KIND_CHOICE,
    help="Which DD declaration mechanism the evidence contradicts or lists.",
)
@click.option("--status", type=_DD_GAP_STATUS_CHOICE, help="Exact list status filter.")
@click.option("--name", "name_ids", multiple=True, help="Exact affected name filter.")
@click.option(
    "--list", "list_gaps", is_flag=True, help="List matching lifecycle facts."
)
@click.option("--show", "show_id", help="Show one exact dd_gap:{path}:{kind} id.")
@click.option("--triage", "triage_id", help="Transition one exact DD-gap id.")
@click.option(
    "--expected-status",
    type=_DD_GAP_STATUS_CHOICE,
    help="Current lifecycle status required by the transition compare-and-set.",
)
@click.option(
    "--expected-evidence-token",
    help="Exact evidence token printed by --show and required by transition CAS.",
)
@click.option(
    "--to-status", type=_DD_GAP_STATUS_CHOICE, help="Human-authorized target status."
)
@click.option("--actor", help="Human authority recorded on a lifecycle transition.")
@click.option("--reason", help="Evidence-backed flag or transition justification.")
@click.option("--upstream-url", help="Absolute HTTPS DD issue or change URL.")
@click.option("--registry-backend", help="Governed enforcement registry provenance.")
@click.option("--resolved-dd-version", help="Exact published correcting DD version.")
@click.option("--validation-evidence", help="Evidence proving an upstream resolution.")
@click.option("--reconcile", "reconcile_version", help="Exact published DD version.")
@click.option(
    "--release-facts",
    type=click.Path(exists=True, dir_okay=False, path_type=str),
    help="JSON object or row list of raw exact-path declarations from that release.",
)
@click.option(
    "--allow-noncurrent",
    is_flag=True,
    help="Permit reconciliation against a published version not marked current.",
)
@click.option(
    "--sync-registry",
    is_flag=True,
    help=(
        "Mirror the curated DD-unit exception registry and its upstream filing "
        "into provenance nodes. This does not change enforcement."
    ),
)
@click.option(
    "--apply",
    "apply_changes",
    is_flag=True,
    help="Apply a transition, registry sync, or proven release reconciliation.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Validate and report intended evidence or registry writes without mutation.",
)
def sn_ddgap(
    path: str | None,
    kind: str | None,
    status: str | None,
    name_ids: tuple[str, ...],
    list_gaps: bool,
    show_id: str | None,
    triage_id: str | None,
    expected_status: str | None,
    expected_evidence_token: str | None,
    to_status: str | None,
    actor: str | None,
    reason: str | None,
    upstream_url: str | None,
    registry_backend: str | None,
    resolved_dd_version: str | None,
    validation_evidence: str | None,
    reconcile_version: str | None,
    release_facts: str | None,
    allow_noncurrent: bool,
    sync_registry: bool,
    apply_changes: bool,
    dry_run: bool,
) -> None:
    """Report, inspect, and disposition Data Dictionary defect evidence.

    Flags and reads never suppress mismatches or change composition behavior.
    Human transitions are expected-state compare-and-set operations. Release
    reconciliation consumes raw exact-path declarations and resolves only a
    predicate that the governed lifecycle recognizes.

    \b
    Examples:
      iter-codex sn ddgap equilibrium/path --kind unit_defect --reason "..."
      iter-codex sn ddgap --list --status flagged
      iter-codex sn ddgap --show dd_gap:equilibrium/path:unit_defect
    """
    from iter_codex.standard_names.dd_gaps import (
        DDGapRegistrySyncConflict,
        DDGapTransitionConflict,
        get_dd_gap,
        list_dd_gaps,
        reconcile_dd_gaps,
        sync_dd_unit_exception_gaps,
        transition_dd_gap,
        write_dd_gaps,
    )

    modes = [list_gaps, show_id is not None, triage_id is not None]
    modes.extend([reconcile_version is not None, sync_registry])
    if sum(modes) > 1:
        raise click.UsageError(
            "select exactly one DD-gap operation: --list, --show, --triage, "
            "--reconcile, or --sync-registry"
        )

    if list_gaps:
        if (
            any(
                value
                for value in (
                    reason,
                    expected_status,
                    expected_evidence_token,
                    to_status,
                    actor,
                    upstream_url,
                    registry_backend,
                    resolved_dd_version,
                    validation_evidence,
                    release_facts,
                )
            )
            or apply_changes
            or dry_run
            or allow_noncurrent
        ):
            raise click.UsageError(
                "--list accepts only PATH, --kind, --status, and --name"
            )
        try:
            rows = list_dd_gaps(
                statuses=[status] if status else None,
                kinds=[kind] if kind else None,
                path_ids=[path] if path else None,
                name_ids=name_ids or None,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if not rows:
            click.echo("No DD gaps matched.")
            return
        click.echo("ID\tSTATUS\tKIND\tPATHS\tPATH\tEVIDENCE_TOKEN")
        for row in rows:
            click.echo(
                f"{row['id']}\t{row['status']}\t{row['kind']}\t"
                f"{row['affected_path_count']}\t{row.get('path') or ''}\t"
                f"{row['evidence_token']}"
            )
        return

    if show_id is not None:
        if (
            any(
                value
                for value in (
                    path,
                    kind,
                    status,
                    name_ids,
                    reason,
                    expected_status,
                    expected_evidence_token,
                    to_status,
                    actor,
                    upstream_url,
                    registry_backend,
                    resolved_dd_version,
                    validation_evidence,
                    release_facts,
                )
            )
            or apply_changes
            or dry_run
            or allow_noncurrent
        ):
            raise click.UsageError("--show accepts only one exact DD-gap id")
        try:
            fact = get_dd_gap(show_id)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        if fact is None:
            raise click.ClickException(f"DD gap {show_id!r} was not found")
        _echo_dd_gap_fact(fact)
        return

    if triage_id is not None:
        if any(value for value in (path, kind, status, name_ids, release_facts)):
            raise click.UsageError(
                "--triage cannot be combined with path/name filters or release facts"
            )
        if reconcile_version or allow_noncurrent or dry_run:
            raise click.UsageError(
                "--triage is an explicit mutation; use --apply after reviewing --show"
            )
        if not apply_changes:
            raise click.UsageError("--triage requires --apply")
        if (
            not expected_status
            or not expected_evidence_token
            or not to_status
            or not actor
            or not reason
        ):
            raise click.UsageError(
                "--triage requires --expected-status, --expected-evidence-token, "
                "--to-status, --actor, and --reason"
            )
        try:
            result = transition_dd_gap(
                triage_id,
                expected_status=expected_status,
                new_status=to_status,
                actor=actor,
                reason=reason,
                expected_evidence_token=expected_evidence_token,
                upstream_url=upstream_url,
                resolved_dd_version=resolved_dd_version,
                registry_backend=registry_backend,
                validation_evidence=validation_evidence,
            )
        except DDGapTransitionConflict as exc:
            raise click.ClickException(f"stale DD-gap state: {exc}") from exc
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(
            f"transitioned {result['id']}: {result['from_status']} -> {result['status']}"
        )
        return

    if reconcile_version is not None:
        if any(
            value
            for value in (
                path,
                kind,
                status,
                name_ids,
                reason,
                expected_status,
                expected_evidence_token,
                to_status,
                actor,
                upstream_url,
                registry_backend,
                resolved_dd_version,
                validation_evidence,
            )
        ):
            raise click.UsageError(
                "--reconcile cannot be combined with evidence or transition options"
            )
        if not release_facts:
            raise click.UsageError("--reconcile requires --release-facts")
        if apply_changes and dry_run:
            raise click.UsageError("--apply and --dry-run are mutually exclusive")
        try:
            facts = _load_dd_gap_release_facts(release_facts)
            result = reconcile_dd_gaps(
                reconcile_version,
                facts,
                require_current=not allow_noncurrent,
                dry_run=not apply_changes,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        mode = "dry-run" if result["dry_run"] else "applied"
        click.echo(
            f"{mode}: DD={result['dd_version']} evaluated={result['evaluated']} "
            f"resolved={result['resolved']} would_resolve="
            f"{len(result['would_resolve'])} manual_required="
            f"{len(result['manual_required'])} conflicts={len(result['conflicts'])}"
        )
        for gap_id in result["would_resolve"]:
            click.echo(f"would resolve: {gap_id}")
        for item in result["manual_required"]:
            click.echo(f"manual: {item['id']}: {item['reason']}")
        for gap_id in result["conflicts"]:
            click.echo(f"conflict: {gap_id}")
        stale_registry_entries = result["stale_registry_entries"]
        if stale_registry_entries:
            click.echo("stale registry entries requiring governed YAML cleanup:")
            for gap_id in stale_registry_entries:
                click.echo(f"  - {gap_id}")
        else:
            click.echo("stale registry entries: none")
        return

    if sync_registry:
        if any(value for value in (path, kind, status, name_ids, reason)):
            raise click.UsageError(
                "--sync-registry cannot be combined with evidence or list filters"
            )
        if (
            any(
                value
                for value in (
                    expected_status,
                    expected_evidence_token,
                    to_status,
                    actor,
                    upstream_url,
                    registry_backend,
                    resolved_dd_version,
                    validation_evidence,
                    release_facts,
                )
            )
            or allow_noncurrent
        ):
            raise click.UsageError("--sync-registry received unrelated control options")
        if apply_changes and dry_run:
            raise click.UsageError("--apply and --dry-run are mutually exclusive")
        try:
            result = sync_dd_unit_exception_gaps(dry_run=not apply_changes)
        except (ValueError, DDGapRegistrySyncConflict) as exc:
            raise click.ClickException(str(exc)) from exc
        verb = "synced" if apply_changes else "would sync"
        click.echo(
            f"{verb} {result['registry_entries']} registry entries into "
            f"{result['reported']} DD-gap facts; "
            f"{result['relationships']} path evidence link(s)"
        )
        click.echo(
            f"identity actions: create={len(result.get('create', []))} "
            f"update={len(result.get('update', []))} "
            f"reclassify={len(result.get('reclassify', []))} "
            f"manual={len(result.get('manual_required', []))}"
        )
        for item in result.get("reclassify", []):
            click.echo(f"reclassify: {item['old_id']} -> {item['new_id']}")
        for item in result.get("manual_required", []):
            click.echo(f"manual: {item['id']}: {item['reason']}")
        return

    if (
        any(
            value
            for value in (
                status,
                name_ids,
                expected_status,
                expected_evidence_token,
                to_status,
                actor,
                upstream_url,
                registry_backend,
                resolved_dd_version,
                validation_evidence,
                release_facts,
            )
        )
        or apply_changes
        or allow_noncurrent
    ):
        raise click.UsageError(
            "management options require an explicit DD-gap operation"
        )
    if not path or not kind or not reason or not reason.strip():
        raise click.UsageError(
            "PATH, --kind, and a non-empty --reason are required unless a "
            "read, transition, reconcile, or registry operation is selected"
        )
    try:
        result = write_dd_gaps(
            [{"path": path, "kind": kind, "reason": reason, "reporter": "human"}],
            dry_run=dry_run,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    verb = "would flag" if dry_run else "flagged"
    click.echo(f"{verb} {result['reported']} DD-gap fact: {result['ids'][0]}")


@sn.command("release-refine-claim")
@click.argument("standard_name")
@click.option(
    "--claim-token",
    required=True,
    help="Exact claim token currently held by this one StandardName.",
)
@click.option(
    "--expected-stage",
    type=click.Choice(["refining"]),
    required=True,
    help="Required current name stage; only 'refining' is releasable.",
)
@click.option(
    "--scope-run-id",
    help=(
        "Expected durable run_id. Optional for discovery dry runs and required "
        "with --apply."
    ),
)
@click.option(
    "--apply",
    is_flag=True,
    help=(
        "Persist the exact release. The default is a zero-write dry run that "
        "executes and rolls back the same compare-and-set operation."
    ),
)
@click.option(
    "--manifest-sha256",
    help=(
        "SHA-256 emitted by the matching dry run; required with --apply and "
        "refused if any projected authority drifted."
    ),
)
def sn_release_refine_claim(
    standard_name: str,
    claim_token: str,
    expected_stage: str,
    scope_run_id: str | None,
    apply: bool,
    manifest_sha256: str | None,
) -> None:
    """Release one stranded refine claim without changing lifecycle authority.

    The exact target, refining stage, exact claim token and timestamp, run
    scope, content, sources, projections, lineage, Reviews, and all unrelated
    claims are manifest-bound. The only applied change is ``refining`` to
    ``reviewed`` plus clearing that matching name claim. Any missing row,
    duplicate, token/stage/scope mismatch, manifest drift, or collateral change
    is refused; this command never accepts, resets, or creates a successor.
    """
    import json

    from iter_codex.standard_names.graph_store.graph_claim_release import (
        RefineClaimReleaseConflict,
        release_stranded_refine_claim,
    )

    if apply and not scope_run_id:
        raise click.UsageError("--apply requires --scope-run-id")
    if apply and not manifest_sha256:
        raise click.UsageError("--apply requires --manifest-sha256")
    try:
        receipt = release_stranded_refine_claim(
            standard_name,
            claim_token=claim_token,
            expected_stage=expected_stage,
            scope_run_id=scope_run_id,
            apply=apply,
            manifest_sha256=manifest_sha256,
        )
    except (RefineClaimReleaseConflict, ValueError) as exc:
        refusal = {
            "schema": "iter-codex.refine-claim-release-receipt",
            "outcome": "refused",
            "dry_run": not apply,
            "eligible": False,
            "would_release": 0,
            "changed": 0,
            "target_id": standard_name,
            "reason": str(exc),
        }
        click.echo(json.dumps(refusal, sort_keys=True, separators=(",", ":")))
        raise SystemExit(3) from exc
    click.echo(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    if not receipt.get("eligible"):
        raise SystemExit(3)


@sn.command("release-unproduced-attempts")
@click.option(
    "--apply",
    is_flag=True,
    help=(
        "Persist the returns. The default is a zero-write dry run that reads "
        "the same plan and prints the record it would write."
    ),
)
@click.option(
    "--manifest-sha256",
    help=(
        "SHA-256 emitted by the matching dry run; required with --apply and "
        "refused if any admitted name drifted since."
    ),
)
@click.option(
    "--record",
    "record_path",
    type=click.Path(dir_okay=False),
    help="Write the JSON record to this path as well as stdout.",
)
@click.option(
    "--undo",
    "undo_path",
    type=click.Path(exists=True, dir_okay=False),
    help=(
        "Delete the return events a previous record names and put back every "
        "property the apply changed: the docs stage, the reviewer comments "
        "and the edit status, each from the value the record captured before "
        "the reset. updated_at is not restored, because the record does not "
        "hold it. A record written before those values were captured restores "
        "the stage alone. Requires --apply."
    ),
)
def sn_release_unproduced_attempts(
    apply: bool,
    manifest_sha256: str | None,
    record_path: str | None,
    undo_path: str | None,
) -> None:
    """Return admissions an attempt was charged while it produced nothing.

    An admission is written when a name is claimed, so a provider refusal, a
    transport failure, or an exhausted spending ceiling closed the name
    without ever returning a candidate. This writes a returning event beside
    each admission of the documentation generation pools that produced
    nothing, and resets the stage the exhaustion parked, clearing the reviewer
    comments and the exhausted edit status that belonged to the lockout;
    --undo restores all three from the record's captured values, but not
    updated_at. Stored names, descriptions and documentation are untouched.
    Refused while another standard-name writer holds a claim, and refused when
    that check cannot be read: an unknown answer is not a quiet one.
    Manifest-bound on apply.
    """
    import json

    from iter_codex.graph import GraphClient
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
        undo_restore,
    )

    if undo_path and not apply:
        raise click.UsageError("--undo requires --apply")
    if undo_path and manifest_sha256:
        raise click.UsageError("--undo takes a record, not a manifest sha")
    if apply and not manifest_sha256 and not undo_path:
        raise click.UsageError("--apply requires --manifest-sha256")

    graph = GraphClient()
    if undo_path:
        with open(undo_path, encoding="utf-8") as handle:
            record = json.load(handle)
        receipt = undo_restore(graph, record)
        click.echo(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
        return

    plan = plan_restore(graph)
    try:
        record = apply_restore(
            graph,
            plan,
            dry_run=not apply,
            manifest_sha256=manifest_sha256,
        )
    except ValueError as exc:
        refusal = {
            "schema": "iter-codex.unproduced-admission-restore",
            "outcome": "refused",
            "dry_run": not apply,
            "applied": False,
            "reason": str(exc),
        }
        click.echo(json.dumps(refusal, sort_keys=True, separators=(",", ":")))
        raise SystemExit(3) from exc
    record["outcome"] = "applied" if record["applied"] else "planned"
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    if record_path:
        with open(record_path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    click.echo(text)


@sn.command("rescore")
@click.argument("standard_name")
@click.option(
    "--stage-only",
    is_flag=True,
    default=False,
    help=(
        "Transition to drafted but do NOT review inline — leave it for a later "
        "`sn run`. Use when the embedding server is down (inline review needs "
        "it). Default is inline review: rescore returns a fresh score."
    ),
)
@click.option(
    "-c",
    "--cost-limit",
    "cost_limit",
    type=float,
    default=1.0,
    show_default=True,
    help="Max LLM spend (USD) for the inline review. Ignored with --stage-only.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the intended transition without writing to the graph.",
)
def sn_rescore(
    standard_name: str, stage_only: bool, cost_limit: float, dry_run: bool
) -> None:
    """Re-score a stranded non-accepted name with a fresh review quorum.

    Recovery path for a name stuck at a terminal-but-unpublished name-axis
    stage: an 'exhausted' name (refine cap, or a borderline name wrongly
    exhausted) or a 'reviewed' name whose score never cleared. Reverts it to
    'drafted' and, by default, runs the review pipeline scoped to just this
    name — so you get a fresh score/outcome back, not a queue state. Any
    attached hint rides the review; a superseded predecessor keeps its lineage
    and the export gap closes once the name re-accepts.

    \b
    Example:
      iter-codex sn rescore second_local_tangential_coordinate_of_bragg_crystal
      iter-codex sn rescore <name> --stage-only   # embed server down: defer review
    """
    from iter_codex.cli.discover.common import setup_logging

    setup_logging("sn", "sn-rescore", use_rich=True)

    from iter_codex.standard_names.edit import rescore_name

    if not (dry_run or stage_only):
        _require_embed_ready("sn rescore")

    if not (dry_run or stage_only):
        console.print(
            f"\n[bold]Re-scoring inline[/bold] ({standard_name}, "
            f"budget=${cost_limit:.2f}) …"
        )

    result = rescore_name(
        standard_name,
        cost_limit=cost_limit,
        stage_only=stage_only,
        dry_run=dry_run,
    )
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "rescore refused"))

    verb = "would rescore" if dry_run else "rescored"
    click.echo(
        f"{verb} {result['sn_id']} ({result['prior_stage']} → drafted, "
        f"run_id={result['run_id']})"
    )

    if result.get("reviewed") and result.get("outcome") is not None:
        _render_inline_review_outcome(result["outcome"])
        if not result["outcome"].all_accepted:
            raise SystemExit(3)
    elif stage_only:
        click.echo(
            "  staged only — re-review with `iter-codex sn run --only review --edits`"
        )


@sn.command("restage-accepted")
@click.argument("standard_names", nargs=-1, required=True)
@click.option(
    "--include-accepted",
    is_flag=True,
    help=(
        "Required data-safety acknowledgement: the selected accepted names "
        "leave export eligibility until the ordinary name quorum accepts them again."
    ),
)
@click.option(
    "--apply",
    is_flag=True,
    help=(
        "Apply the atomic accepted-to-drafted transition. The default is a "
        "zero-write dry run."
    ),
)
@click.option(
    "--run-id",
    help=(
        "Exact review scope stamp. By default a deterministic value is derived "
        "from the sorted identities, making replay idempotent."
    ),
)
def sn_restage_accepted(
    standard_names: tuple[str, ...],
    include_accepted: bool,
    apply: bool,
    run_id: str | None,
) -> None:
    """Restage an exact accepted-unscored cohort for ordinary name review.

    Every identity must be accepted, valid, name-unscored, and claim-free. The
    cohort is refused atomically if any row fails those predicates. Applying
    changes only the lifecycle stage and review scope: identity, review fields,
    DD source bindings, units, COCOS, lineage, and every other relationship are
    preserved and verified before commit. No score is written and no name is
    directly accepted.

    Applying this operator removes the selected names from export eligibility
    until ``REVIEW_NAME`` adjudicates the unchanged identities and they earn
    acceptance again. ``--include-accepted`` is therefore mandatory, including
    for the default dry-run preview.

    \b
    Example:
      iter-codex sn restage-accepted name_a name_b --include-accepted
      iter-codex sn restage-accepted name_a name_b --include-accepted --apply
    """
    import json

    from iter_codex.standard_names.edit import restage_accepted_names_for_review

    receipt = restage_accepted_names_for_review(
        standard_names,
        include_accepted=include_accepted,
        dry_run=not apply,
        run_id=run_id,
    )
    click.echo(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    if receipt.get("outcome") == "refused":
        raise SystemExit(3)


@sn.command("realign-segments")
@click.argument("standard_name")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the drift between stored segments and the parse without writing.",
)
def sn_realign_segments(standard_name: str, dry_run: bool) -> None:
    """Realign STANDARD_NAME's grammar segment columns with its own id.

    The segment columns (``physical_base``, ``subject``, ``position``, …) are
    a deterministic projection of the canonical id through the ISN parser. A
    name written by an out-of-grammar path can store segments that disagree
    with its id, so it no longer recomposes to itself. The rotation-wide
    maintenance sweep repairs the whole graph; this repairs one name on
    demand, at any lifecycle stage — a superseded or exhausted identity is
    realigned rather than refused, and each write records a
    ``StandardNameChange`` so the repair stays reviewable.

    \b
    Example:
      iter-codex sn realign-segments neutron_rate_due_to_beam_beam_fusion --dry-run
    """
    from iter_codex.standard_names.graph_store.graph_audits import (
        realign_grammar_segments_for_name,
    )

    result = realign_grammar_segments_for_name(standard_name, dry_run=dry_run)
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "segment realignment refused"))

    stage = result.get("stage") or "unstaged"
    if result.get("noop"):
        base = result.get("physical_base") or "null"
        click.echo(
            f"{result['name']} ({stage}): segments already match the parse "
            f"(physical_base={base})"
        )
        return
    verb = "would realign" if dry_run else "realigned"
    click.echo(f"{verb} {result['name']} ({stage}):")
    for column, values in sorted(result["drift"].items()):
        stored = values["stored"] if values["stored"] is not None else "null"
        parsed = values["parsed"] if values["parsed"] is not None else "null"
        click.echo(f"  {column}: {stored} \u2192 {parsed}")


@sn.command("reclassify")
@click.argument("standard_name")
@click.option(
    "--domain",
    required=True,
    help="Target physics domain (validated against the PhysicsDomain enum).",
)
@click.option(
    "--reason",
    required=True,
    help="Mandatory justification, grounded in the semantic-subject principle.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Report the before/after domains without writing to the graph.",
)
def sn_reclassify(standard_name: str, domain: str, reason: str, dry_run: bool) -> None:
    """Reassign STANDARD_NAME's physics domain with recorded provenance.

    The domain is not a compose/review axis, so ``sn edit`` cannot express a
    domain move; this command SETs ``physics_domain``/``source_domains`` and
    records a ``StandardNameChange`` event so the move stays traceable.

    \b
    Example:
      iter-codex sn reclassify gyrocenter_frequency --domain transport \\
          --reason "guiding-center orbit dynamics; data_management is a tooling bucket"
    """
    from iter_codex.standard_names.graph_store.graph_foundation import (
        reclassify_standard_name_domain,
    )

    result = reclassify_standard_name_domain(
        standard_name, domain, reason=reason, dry_run=dry_run
    )
    if not result.get("ok"):
        raise click.UsageError(result.get("reason", "reclassify refused"))

    if result.get("noop"):
        click.echo(f"{result['name']} already in {result['to_domain']} — no change")
        return
    verb = "would reclassify" if dry_run else "reclassified"
    click.echo(
        f"{verb} {result['name']} ({result['stage']}): "
        f"{result['from_domain'] or 'null'} → {result['to_domain']}"
    )


# ---------------------------------------------------------------------------
# sn restore — the archive reconstruction adapter's committed entry point
# ---------------------------------------------------------------------------


def _archive_reconstruction_graph_client() -> Any:
    """Open the graph one archive reconstruction transaction runs against."""
    from iter_codex.graph.client import GraphClient

    return GraphClient()


def compose_archive_reconstruction_authority(
    record: dict[str, Any],
    *,
    origin: str | None = None,
    identity: str | None = None,
    counterpart_renames: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Sign one archive extraction into an authority the adapter accepts.

    ``record`` is one identity's extraction: its ``properties`` and one entry per
    incident relationship carrying ``relationship_type``, ``direction`` and
    ``counterpart_id``, plus the counterpart's ``counterpart_labels`` and
    ``counterpart_properties``. Every incident role is counted into the
    extraction's ``archive_roles`` census, including a role the reconstruction
    registry has no route for — an archived ``EVIDENCED_BY`` is held inbound from
    ``PromotionCandidate``, cannot be carried by an edge, and reaches the receipt
    as a counted and unreinstatable role instead of as a silent loss.

    A registry route whose counterpart label is one the adapter may create must
    carry that counterpart's archived properties, because the restore rebuilds
    the node; every other label's counterpart is required to pre-exist live and
    nothing here invents it.

    The archived ``origin`` is discarded. ``origin`` must state the current
    provenance explicitly, because the archive may predate a provenance repair
    and is not authoritative for that field.

    ``counterpart_renames`` rekeys an archived ``StandardName`` counterpart that
    the graph now holds under a different name, and every key must name a
    counterpart the extraction actually carries: a restore whose parent was
    renamed composes only when that rekey is stated, and a stated rekey that
    matches nothing is refused rather than silently ignored.
    """
    renames = dict(counterpart_renames or {})
    from iter_codex.standard_names.signed_manifest import (
        _ARCHIVE_EDGE_COUNTERPARTS,
        _ARCHIVE_RECONSTRUCTABLE_COUNTERPART_LABELS,
        _ARCHIVE_RECONSTRUCTION_SCHEMA,
        SIGNED_AUTHORITY_CANONICALIZATION,
        signed_payload_sha256,
    )

    properties = record.get("properties")
    edges = record.get("edges")
    if not isinstance(properties, dict) or not isinstance(edges, list):
        raise click.UsageError(
            "an archive extraction carries one identity's properties and its "
            "incident edges"
        )
    archived_id = properties.get("id")
    if not isinstance(archived_id, str) or not archived_id:
        raise click.UsageError("archive extraction properties carry no identity")
    if origin is None:
        raise click.UsageError(
            "archive reconstruction origin must be stated at compose time"
        )
    allowed_origins = tuple(item.value for item in StandardNameOrigin)
    if origin not in allowed_origins:
        raise click.UsageError(
            f"unknown origin {origin!r}; expected one of {', '.join(allowed_origins)}"
        )
    rename_targets: dict[str, str] = {}
    for archived_counterpart, restored_counterpart in renames.items():
        prior = rename_targets.get(restored_counterpart)
        if prior is not None and prior != archived_counterpart:
            raise click.UsageError(
                "counterpart rekeys collide on restored StandardName "
                f"{restored_counterpart}: {prior}, {archived_counterpart}"
            )
        rename_targets[restored_counterpart] = archived_counterpart
    node_id = identity or archived_id
    node_properties = {
        key: value for key, value in properties.items() if key != "origin"
    }
    node_properties["id"] = node_id
    node_properties["origin"] = origin

    routed: list[dict[str, Any]] = []
    declared: dict[tuple[str, str | int], dict[str, Any]] = {}
    census: dict[str, int] = {}
    matched_renames: set[str] = set()
    for edge in edges:
        if not isinstance(edge, dict):
            raise click.UsageError("an archive extraction edge must be an object")
        relationship_type = str(edge.get("relationship_type") or "")
        direction = str(edge.get("direction") or "")
        if not relationship_type or not direction:
            raise click.UsageError(
                "an archive extraction edge names its relationship type and direction"
            )
        census[relationship_type] = census.get(relationship_type, 0) + 1
        registered_directions = _ARCHIVE_EDGE_COUNTERPARTS.get(relationship_type)
        if registered_directions is None:
            continue
        label = registered_directions.get(direction)
        if label is None:
            expected = ", ".join(sorted(registered_directions))
            raise click.UsageError(
                f"archive {relationship_type}/{direction} has no reconstruction "
                f"route; registered direction: {expected}"
            )
        labels = edge.get("counterpart_labels")
        if isinstance(labels, list) and labels and label not in labels:
            held = "|".join(str(item) for item in labels)
            raise click.UsageError(
                f"archive {relationship_type}/{direction} holds a {held} counterpart "
                f"where the reconstruction registry routes {label}"
            )
        counterpart_id = edge.get("counterpart_id")
        if isinstance(counterpart_id, bool) or not isinstance(
            counterpart_id, str | int
        ):
            raise click.UsageError(
                f"archive {relationship_type}/{direction} carries no counterpart id"
            )
        archived_counterpart = str(counterpart_id)
        if label == "StandardName" and archived_counterpart in renames:
            counterpart_id = renames[archived_counterpart]
            matched_renames.add(archived_counterpart)
        routed.append(
            {
                "owner_id": node_id,
                "relationship_type": relationship_type,
                "direction": direction,
                "counterpart_id": counterpart_id,
                "properties": dict(edge.get("properties") or {}),
            }
        )
        if label not in _ARCHIVE_RECONSTRUCTABLE_COUNTERPART_LABELS:
            continue
        counterpart_properties = edge.get("counterpart_properties")
        if not isinstance(counterpart_properties, dict) or not counterpart_properties:
            raise click.UsageError(
                f"archive extraction carries no properties for the {label} "
                f"counterpart {counterpart_id} of {relationship_type}, and the "
                "restore creates that node"
            )
        counterpart_properties = dict(counterpart_properties)
        counterpart_properties["id"] = counterpart_id
        declared[(label, counterpart_id)] = {
            "label": label,
            "id": counterpart_id,
            "properties": counterpart_properties,
        }
    unmatched_renames = set(renames) - matched_renames
    if unmatched_renames:
        raise click.UsageError(
            "a counterpart rekey names no archived StandardName counterpart: "
            f"{', '.join(sorted(unmatched_renames))}"
        )
    if not routed:
        raise click.UsageError(
            "archive extraction carries no relationship the reconstruction "
            "registry routes"
        )
    authority: dict[str, Any] = {
        "schema": _ARCHIVE_RECONSTRUCTION_SCHEMA,
        "operation_id": "reconstruct-archived-standard-name",
        "identities": [node_id],
        "nodes": [{"id": node_id, "properties": node_properties}],
        "counterparts": [
            declared[key]
            for key in sorted(declared, key=lambda item: (item[0], str(item[1])))
        ],
        "edges": routed,
        "archive_roles": {node_id: dict(sorted(census.items()))},
    }
    authority["signature"] = {
        "canonicalization": SIGNED_AUTHORITY_CANONICALIZATION,
        "sha256": signed_payload_sha256(authority),
    }
    return authority


@sn.group("restore")
def sn_restore() -> None:
    """Restore archived identities through the signed reconstruction adapter."""


@sn_restore.command("compose")
@click.argument("extraction", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--output",
    required=True,
    type=click.Path(dir_okay=False),
    help="Path the signed authority artifact is written to.",
)
@click.option(
    "--origin",
    required=True,
    type=click.Choice([item.value for item in StandardNameOrigin], case_sensitive=True),
    help="Current provenance stated by the restore signer; never read from the archive.",
)
@click.option(
    "--identity",
    default=None,
    help="Reconstruct the identity under a name other than the archived one.",
)
@click.option(
    "--rename-counterpart",
    "counterpart_renames",
    multiple=True,
    metavar="ARCHIVED=RESTORED",
    help="Rekey an archived StandardName counterpart the graph renamed.",
)
def sn_restore_compose(
    extraction: str,
    output: str,
    origin: str,
    identity: str | None,
    counterpart_renames: tuple[str, ...],
) -> None:
    """Sign one archive extraction into an authority the adapter accepts.

    The extraction holds one identity's archived node and its incident
    relationships as the store dump has them. The artifact this writes is the
    exact input ``sn restore apply`` consumes, so composing the signed
    reconstruction input no longer depends on an out-of-tree driver.

    \b
    Example:
      iter-codex sn restore compose archive-extraction.json \\
          --origin pipeline \\
          --identity spectral_etendue_of_spectrometer_channel \\
          --output /tmp/reconstruction-authority.json
    """
    import json
    from pathlib import Path

    raw = Path(extraction).read_bytes()
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise click.UsageError("archive extraction is not JSON") from exc
    if isinstance(payload, list):
        if len(payload) != 1:
            raise click.UsageError(
                "an archive authority restores one identity; this file holds "
                f"{len(payload)}"
            )
        payload = payload[0]
    if not isinstance(payload, dict):
        raise click.UsageError("archive extraction must be a JSON object")

    renames: dict[str, str] = {}
    for item in counterpart_renames:
        archived, separator, restored = item.partition("=")
        if not separator or not archived.strip() or not restored.strip():
            raise click.UsageError("--rename-counterpart takes ARCHIVED=RESTORED")
        renames[archived.strip()] = restored.strip()

    authority = compose_archive_reconstruction_authority(
        payload,
        origin=origin,
        identity=identity,
        counterpart_renames=renames,
    )
    Path(output).write_text(json.dumps(authority, sort_keys=True))
    roles = authority["archive_roles"][authority["identities"][0]]
    click.echo(f"composed {authority['identities'][0]}")
    click.echo(f"edges {len(authority['edges'])}")
    click.echo(f"counterparts {len(authority['counterparts'])}")
    click.echo(f"archived roles {len(roles)}: {', '.join(sorted(roles))}")
    click.echo(f"signature {authority['signature']['sha256']}")


@sn_restore.command("apply")
@click.argument("authority", type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--reason",
    required=True,
    help="Mandatory justification recorded in the receipt.",
)
@click.option(
    "--apply",
    "apply_changes",
    is_flag=True,
    help="Commit the reconstruction; without it the action previews and rolls back.",
)
@click.option(
    "--manifest-sha256",
    default=None,
    help="Digest a prior preview returned; authorizes exactly that closure.",
)
def sn_restore_apply(
    authority: str,
    reason: str,
    apply_changes: bool,
    manifest_sha256: str | None,
) -> None:
    """Preview or apply one signed archive reconstruction.

    A preview reads the live closure inside the transaction and rolls back, and
    the digest it returns is the only thing ``--apply`` authorizes: the closure
    is read again rather than trusted, so a graph that moved between the two
    invocations refuses instead of composing something else.

    \b
    Example:
      iter-codex sn restore apply /tmp/reconstruction-authority.json \\
          --reason "restore the archived identity" \\
          --apply --manifest-sha256 <digest-from-the-preview>
    """
    import hashlib
    import json
    from pathlib import Path

    from iter_codex.standard_names.signed_manifest import (
        _ARCHIVE_RECONSTRUCTION_ADAPTER,
        _ARCHIVE_RECONSTRUCTION_GUARDS,
        _ARCHIVE_RECONSTRUCTION_MUTATION,
        SignedManifestAuthorityError,
        apply_signed_manifest,
        signed_payload_sha256,
    )

    if not reason.strip():
        raise click.UsageError("--reason must not be blank")
    if apply_changes and manifest_sha256 is None:
        raise click.UsageError("--apply requires --manifest-sha256 from a preview")
    if manifest_sha256 is not None and not apply_changes:
        raise click.UsageError("--manifest-sha256 authorizes an apply; pass --apply")

    path = Path(authority)
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise click.UsageError("signed authority is not JSON") from exc
    if not isinstance(data, dict):
        raise click.UsageError("signed authority must be a JSON object")

    try:
        receipt = apply_signed_manifest(
            path,
            authority_adapter=_ARCHIVE_RECONSTRUCTION_ADAPTER,
            authority_file_sha256=hashlib.sha256(raw).hexdigest(),
            authority_payload_sha256=signed_payload_sha256(data),
            mutation_kind=_ARCHIVE_RECONSTRUCTION_MUTATION,
            guard_set=_ARCHIVE_RECONSTRUCTION_GUARDS,
            reason=reason,
            apply=apply_changes,
            manifest_sha256=manifest_sha256,
            client_factory=_archive_reconstruction_graph_client,
        )
    except SignedManifestAuthorityError as exc:
        raise click.UsageError(f"the signed authority was not accepted: {exc}") from exc
    outcome = str(receipt.get("outcome") or "")
    tally = receipt.get("counts") or {}
    click.echo(
        f"{outcome}: nodes {tally.get('authority_rows', 0)} "
        f"admitted {tally.get('admitted', 0)} refused {tally.get('refused', 0)}"
    )
    for refusal in receipt.get("refusals") or []:
        click.echo(f"  refused {refusal['row_id']}: {refusal['reason']}")
    parity = receipt.get("identity_role_parity") or {}
    for identity, identity_roles in sorted(parity.items()):
        for role, role_counts in sorted(identity_roles.items()):
            expected = role_counts["expected"]
            expected_display = "unestablished" if expected is None else str(expected)
            click.echo(
                f"  parity {identity} {role}: "
                f"expected {expected_display} "
                f"source {role_counts['expected_source']} "
                f"observed {role_counts['observed']}"
            )
    click.echo(f"manifest_sha256 {receipt.get('manifest_sha256')}")
    if outcome == "would_apply":
        click.echo(
            "re-run with --apply --manifest-sha256 "
            f"{receipt.get('manifest_sha256')} to commit"
        )
    if outcome == "refused":
        raise click.UsageError(
            "the archive reconstruction withheld an identity it could not "
            "reinstate exactly"
        )
