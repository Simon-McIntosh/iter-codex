"""Unified MCP search tool implementations.

Each function performs:
1. Embed the query text
2. Fan out vector searches across relevant indexes
3. Enrich results via graph traversal
4. Format into a text report

Functions are prefixed with ``_`` — they are registered as MCP tools
in ``server.py`` via ``@self.mcp.tool()``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

from neo4j.exceptions import ClientError, DatabaseError, ServiceUnavailable

from iter_codex.embeddings.encoder import EmbeddingBackendError, Encoder
from iter_codex.graph.client import GraphClient
from iter_codex.graph.domain_queries import signal_vector_search_block
from iter_codex.graph.models import (
    SignalQuantity,
    SignalRole,
    SignalVocabularyRole,
)
from iter_codex.graph.query_builder import render_chunk_source
from iter_codex.graph.signal_descriptions import (
    description_is_name,
    searchable_description_predicate,
)
from iter_codex.graph.vector_search import build_vector_search
from iter_codex.llm.search_formatters import (
    format_code_report,
    format_docs_report,
    format_fetch_report,
    format_signals_report,
)
from iter_codex.search.fusion import rrf_fuse

logger = logging.getLogger(__name__)

NEO4J_NOT_RUNNING_MSG = (
    "Neo4j is not running. Check service with: systemctl --user status iter-codex-neo4j"
)

_EMBEDDING_UNAVAILABLE_MSG = (
    "Embedding service unavailable. Use python() with graph_search() "
    "for property-based queries."
)

# A dynamic handbook page fronts a whole catalogue (thousands of signals), so
# its stub chunk gathers a capped sample plus the true count rather than the
# full DOCUMENTS collection, which would swamp a search report.
_CHUNK_DOCUMENTS_CAP = 10

# Sample size per data class when listing a dynamic page's fronted catalogue.
_FRONTED_SIGNAL_CAP = 15

# Cap on the signal family a documentation search names beside its prose.
_DOC_SIGNAL_CAP = 16

# ---------------------------------------------------------------------------
# Rerank
# ---------------------------------------------------------------------------

# The rerank scores a pool larger than the k a search tool returns, so an answer
# embedding ranks below k can still be lifted into the report. 60 is the pool a
# sweep over 18 JT-60SA questions chose. Deeper pools rank the labelled answers
# better -- labelled-only nDCG@10 is 0.478 at 60, 0.576 at 100 and 0.629 at 150 --
# but 60 is the deepest that keeps the per-query p95 wall inside the 5 s budget
# below: 4.4 s with 16 judgements in flight and 3.9 s with 32, against 6.7 s and
# 8.4 s at 100 and 150. Raising the concurrency does not buy depth, because the
# decisions endpoint slows each call as concurrency rises, so the wall stays set
# by throughput and 48 in flight adds stalls instead. Depth is what reaches the
# answers the census placed at ranks 159 to 181, and no pool the budget can score
# reaches those.
RERANK_POOL = 60

# Reciprocal rank fusion discards score magnitude, so each signal stream is
# over-fetched before the fusion and the fused order is cut to the requested k.
# 100 vector and 50 full-text candidates are the prototype's pool sizes.
SIGNAL_VECTOR_POOL = 100
SIGNAL_TEXT_POOL = 50

# Wall-time budget for one query's rerank, sized from the prototype's ~2 s for
# 30 candidates. A slow rerank returns the embedding order rather than delaying
# the search.
_RERANK_BUDGET_SECONDS = 5.0

# Decisions in flight at once within one rerank batch. 32 is the fastest of the
# values measured (16, 32, 48): the endpoint slows each call as concurrency rises,
# so the wall stays set by throughput, and 48 in flight adds stalls rather than
# speed.
_RERANK_CONCURRENCY = 32

# The seat the code-relevance judgements already use; the rerank adds no seat.
_RERANK_SERVICE = "facility-discovery"

# The six physical roles a signal's stored ``signal_role`` may take, in the
# schema's own order. A ``role=`` search accepts one of these and refuses
# anything else, naming the set, rather than returning an empty report that
# reads as "no such signal".
SIGNAL_ROLES = tuple(role.value for role in SignalRole)

_SIGNAL_ROLE_REFUSAL = (
    "Unknown role {role!r}. A signal role is one of: " + ", ".join(SIGNAL_ROLES) + "."
)

# The closed vocabularies assigned by rule from a signal's own sources. A
# quantity or vocabulary-role search accepts one member and refuses anything
# else, so an unknown member cannot read as an empty result.
VOCABULARY_QUANTITIES = tuple(member.value for member in SignalQuantity)
VOCABULARY_ROLES = tuple(member.value for member in SignalVocabularyRole)

_VOCABULARY_QUANTITY_REFUSAL = (
    "Unknown quantity {value!r}. A signal quantity is one of: "
    + ", ".join(VOCABULARY_QUANTITIES)
    + "."
)
_VOCABULARY_ROLE_REFUSAL = (
    "Unknown vocabulary_role {value!r}. A signal vocabulary role is one of: "
    + ", ".join(VOCABULARY_ROLES)
    + "."
)
# The effective role is one member of either axis, since precedence selects a
# member of the source-assigned axis where the source decided it and of the
# judged axis otherwise.
EFFECTIVE_ROLES = tuple(dict.fromkeys(SIGNAL_ROLES + VOCABULARY_ROLES))
_EFFECTIVE_ROLE_REFUSAL = (
    "Unknown effective_role {value!r}. An effective role is one of: "
    "a source-decided vocabulary role ("
    + ", ".join(VOCABULARY_ROLES)
    + ") or a judged signal role ("
    + ", ".join(SIGNAL_ROLES)
    + ")."
)

_RERANK_QUESTION = {
    "relevance_grade": {
        "type": "score",
        "instructions": (
            "How relevant is this candidate to answering the query? Judge only "
            "whether the candidate carries the answer, not whether it is "
            "well written."
        ),
        "criteria": [
            "unrelated to the query",
            "mentions the topic but does not help answer the query",
            "gives useful background that partly addresses the query",
            "answers a substantial part of the query",
            "directly answers the query",
        ],
    }
}

# The role-aware relevance question the signal rerank is judged on. A signal
# search asks for a quantity, and a candidate that carries the quantity's
# commanded, reference or setpoint value is not the measurement the query is
# after, so the five levels run from a different quantity, through related
# hardware and a commanded value, to a measurement of exactly the quantity. The
# harness that measures the rerank reads this from the product, so the switch is
# decided on the question that ships.
_ROLE_RERANK_QUESTION = {
    "relevance_grade": {
        "type": "score",
        "instructions": (
            "How relevant is this candidate to answering the query? Judge whether the "
            "candidate MEASURES the quantity asked for. A commanded, reference or "
            "setpoint value of the quantity answers the query far less than a measured "
            "value of it, and a different quantity answers it not at all."
        ),
        "criteria": [
            "a different quantity, unrelated to the one asked for",
            "related hardware: a status flag, configuration value or neighbouring measurement",
            "a commanded, reference or setpoint value of the quantity",
            "a measurement of a related quantity, or of the quantity asked for at an adjacent point",
            "a measurement of exactly the quantity asked for",
        ],
    }
}


def _neo4j_error_message(e: Exception) -> str:
    """Format Neo4j errors with helpful instructions."""
    if isinstance(e, ServiceUnavailable):
        return NEO4J_NOT_RUNNING_MSG
    msg = str(e)
    if "Connection refused" in msg or "ServiceUnavailable" in msg:
        return NEO4J_NOT_RUNNING_MSG
    return msg


def _embed(encoder: Encoder, text: str) -> list[float]:
    """Embed a single text string, returning the vector."""
    result = encoder.embed_texts([text])[0]
    return result.tolist() if hasattr(result, "tolist") else list(result)


def _rerank_locator(candidate: dict[str, Any]) -> dict[str, str]:
    """Name a candidate for the rerank state: its path and, when known, title."""
    path = (
        candidate.get("source_file")
        or candidate.get("path")
        or candidate.get("page_id")
        or candidate.get("id")
        or "unknown"
    )
    title = (
        candidate.get("function_name")
        or candidate.get("page_title")
        or candidate.get("title")
    )
    locator = {"path": path}
    if title:
        locator["title"] = title
    return locator


def _rerank_state(query: str, candidate: dict[str, Any]) -> dict[str, Any]:
    """Build the judgement state for one candidate against the query."""
    return {
        "query": query,
        "candidate": {
            "locator": _rerank_locator(candidate),
            "text": (candidate.get("text") or "")[:1500],
        },
    }


# A signal description is cut before it reaches the judgement so one verbose
# catalogue row cannot crowd the batch. 1200 characters keeps the whole of a
# typical description and its free-text notes while bounding the state.
_SIGNAL_RERANK_DESCRIPTION_CHARS = 1200


def _signal_rerank_state(query: str, candidate: dict[str, Any]) -> dict[str, Any]:
    """Build the judgement state for one facility signal against the query.

    A signal is judged on what a physicist reads off its catalogue row: its
    name, its description, its unit and its data class, plus the accessor that
    says how the value is read. The role-aware question turns on the data
    class, so a commanded or reference value is told apart from a measurement
    of the same quantity. When the signal carries a stored role, the state
    includes it so the judgement sees the measured role beside the raw fields.
    """
    description = candidate.get("description") or ""
    if description_is_name(
        description, candidate.get("name") or "", candidate.get("accessor") or ""
    ):
        description = ""
    candidate_state = {
        "name": candidate.get("name") or "",
        "description": description[:_SIGNAL_RERANK_DESCRIPTION_CHARS],
        "unit": candidate.get("unit") or "",
        "data_class": candidate.get("data_class") or "",
        "accessor": candidate.get("accessor") or "",
    }
    role = candidate.get("signal_role")
    if role:
        candidate_state["role"] = role
    return {"query": query, "candidate": candidate_state}


def _run_batch(coro: Any) -> Any:
    """Run a decide_batch coroutine from the synchronous search tools.

    When the caller is already inside a running event loop (an async MCP
    handler), the batch runs in a worker thread with its own loop rather than
    nesting event loops.
    """
    import asyncio as _asyncio  # local import keeps module import time low
    import concurrent.futures as _cf

    try:
        _asyncio.get_running_loop()
    except RuntimeError:
        from iter_codex.cli.shutdown import safe_asyncio_run

        return safe_asyncio_run(coro)

    with _cf.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: _asyncio.run(coro)).result()


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    budget_seconds: float = _RERANK_BUDGET_SECONDS,
    concurrency: int = _RERANK_CONCURRENCY,
    service: str = _RERANK_SERVICE,
    model: str | None = None,
    state_for: Callable[[str, dict[str, Any]], dict[str, Any]] = _rerank_state,
    question: dict[str, Any] = _RERANK_QUESTION,
) -> tuple[list[dict[str, Any]], str | None]:
    """Reorder candidates by a Jev relevance Score; return ``(ordered, note)``.

    ``candidates`` arrive in retrieval order. The ordering itself is
    ``judgment.rerank_pool``; this caller owns only the judgement state each
    candidate is judged on and the discovery-relevance seat, so the rerank adds
    no seat. ``state_for`` builds that state and ``question`` names the levels
    and instructions it is graded against, so a caller can judge a different
    kind of candidate — a facility signal, judged on its name, description,
    unit, data class and accessor against the role-aware question — without a
    second rerank owner. The defaults are the generic document state and the
    generic relevance question, which the docs, code and DD-path searches
    share. Scored candidates are ranked by descending Score; a candidate whose
    call failed or was still unscored when the wall-time budget elapsed keeps
    its retrieval position, and a wholly failed batch returns the retrieval
    order unchanged.

    ``note`` describes the fallback and is ``None`` when every candidate was
    scored. The ordering never raises: ranking is not a gate, so a failed or
    slow rerank returns the retrieval order and says so rather than failing the
    search.
    """
    if not candidates:
        return list(candidates), None

    if model is None:
        from iter_codex.settings import get_model

        model = get_model("discovery-relevance")

    from iter_codex.discovery.base.judgment import rerank_pool

    try:
        ordered, note, cost = _run_batch(
            rerank_pool(
                query,
                candidates,
                state_for=state_for,
                levels=question["relevance_grade"]["criteria"],
                instructions=question["relevance_grade"]["instructions"],
                model=model,
                service=service,
                concurrency=concurrency,
                budget_seconds=budget_seconds,
            )
        )
    except Exception as exc:  # noqa: BLE001 - ranking is not a gate
        logger.warning("rerank failed for %r: %s", query, exc)
        return (
            list(candidates),
            f"rerank unavailable ({exc}); embedding order returned",
        )

    logger.debug("rerank cost for %r: $%.6f", query, cost)
    return ordered, note


# ---------------------------------------------------------------------------
# search_signals
# ---------------------------------------------------------------------------


def _rank_signals(
    gc: GraphClient,
    embedding: list[float],
    query: str,
    facility: str,
    k: int,
    diagnostic: str | None = None,
    physics_domain: str | None = None,
    role: str | None = None,
    *,
    quantity: str | None = None,
    vocabulary_role: str | None = None,
    effective_role: str | None = None,
    matches: dict[str, list[str]] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Rank facility signals by reciprocal rank fusion; return (ordered ids, scores).

    The vector stream over signal descriptions and the full-text keyword stream
    are fused by rank. Each stream is over-fetched before the fusion and the
    fused order is cut at ``k``. The fused mass is the returned score.

    ``diagnostic``, ``physics_domain``, ``role``, ``quantity``,
    ``vocabulary_role`` and ``effective_role`` narrow both streams before the
    fusion cut, so a filtered search still draws up to ``k`` signals.
    ``effective_role`` applies the precedence rule: a decided ``vocabulary_role``
    is authoritative over the judged ``signal_role``.
    """
    vocabulary = {
        "quantity": quantity,
        "vocabulary_role": vocabulary_role,
        "effective_role": effective_role,
    }
    vocabulary = {
        name: value for name, value in vocabulary.items() if value is not None
    }
    signal_ids, _ = _vector_search_signals(
        gc,
        embedding,
        facility,
        SIGNAL_VECTOR_POOL,
        diagnostic,
        physics_domain,
        role,
        **vocabulary,
    )

    text_signals = _text_search_signals(
        gc, query, facility, SIGNAL_TEXT_POOL, role, **vocabulary
    )

    if matches is not None:
        for sid in signal_ids:
            matches[sid] = ["description_semantic"]
        for row in text_signals:
            fields = matches.setdefault(row["id"], [])
            fields.extend(
                field for field in row.get("match_fields", []) if field not in fields
            )

    fused = rrf_fuse([signal_ids, text_signals])
    ranked = [sid for sid, _ in fused][:k]
    scores = dict(fused)
    return ranked, scores


def _search_signals(
    query: str | None,
    facility: str,
    *,
    diagnostic: str | None = None,
    physics_domain: str | None = None,
    role: str | None = None,
    quantity: str | None = None,
    vocabulary_role: str | None = None,
    effective_role: str | None = None,
    check_status: str | None = None,
    error_type: str | None = None,
    include_check_details: bool = False,
    k: int = 10,
    rerank: bool = False,
    gc: GraphClient | None = None,
    encoder: Encoder | None = None,
    plant_system: str | None = None,
    function: str | None = None,
    component_category: str | None = None,
    field: str | None = None,
    offset: int = 0,
) -> str:
    """Search facility signals with graph enrichment.

    Performs vector search on signal descriptions, enriches with
    DataAccess, Diagnostic, SignalNode, and IMASNode traversals,
    then formats the result.

    ``role`` keeps only signals whose stored ``signal_role`` is that role, one
    of :data:`SIGNAL_ROLES`; the predicate narrows both the vector and keyword
    streams before the fusion cut, so a role-filtered search still returns up
    to ``k`` signals. A role outside the six is refused, naming the set.

    ``quantity`` and ``vocabulary_role`` keep only signals carrying that member
    of the closed vocabulary assigned from the signal's own sources, one of
    :data:`VOCABULARY_QUANTITIES` and :data:`VOCABULARY_ROLES`. They narrow both
    streams the same way and refuse an unknown member rather than returning an
    empty report that reads as "no such signal".

    ``effective_role`` keeps one role by precedence: where a source decided
    ``vocabulary_role`` that member is used, otherwise the judged ``signal_role``
    stands in, and the report never presents the judged role as a source's.

    ``rerank`` reorders the fused pool through the shared Jev relevance rerank
    on the role-aware signal question, spending on the discovery-relevance
    seat. A direct caller leaves it off, and the server passes the server's own
    switch, which follows the server mode: on for a full or facility server,
    off for a read-only or DD-only server.

    Optional check outcome filtering:
        check_status: "passed", "failed", or "unchecked"
        error_type: filter by error classification (e.g. "not_available_for_shot")
        include_check_details: include CHECKED_WITH relationship data in results

    With query=None, plant codes select a deterministic catalogue page without
    embeddings or reranking. The page includes its total and next tool call.
    """
    plant_filters = {
        "plant_system": plant_system,
        "function": function,
        "component_category": component_category,
        "field": field,
        "vocabulary_role": vocabulary_role,
    }
    if query is None or any(
        value is not None
        for value in (plant_system, function, component_category, field)
    ):
        from iter_codex.tools.plant_search import list_plant_signals

        if query is not None:
            raise ValueError("omit query when listing by plant codes")
        if vocabulary_role is not None and vocabulary_role not in VOCABULARY_ROLES:
            return _VOCABULARY_ROLE_REFUSAL.format(value=vocabulary_role)
        if any(
            (
                diagnostic,
                physics_domain,
                role,
                quantity,
                check_status,
                error_type,
                include_check_details,
            )
        ):
            raise ValueError(
                "plant listings accept plant-code and vocabulary-role filters only"
            )
        if gc is not None:
            return list_plant_signals(
                gc, facility, **plant_filters, limit=k, offset=offset
            )
        with GraphClient() as graph:
            return list_plant_signals(
                graph, facility, **plant_filters, limit=k, offset=offset
            )
    if offset:
        raise ValueError("offset is available for plant-code listings only")

    if role is not None and role not in SIGNAL_ROLES:
        return _SIGNAL_ROLE_REFUSAL.format(role=role)
    if quantity is not None and quantity not in VOCABULARY_QUANTITIES:
        return _VOCABULARY_QUANTITY_REFUSAL.format(value=quantity)
    if vocabulary_role is not None and vocabulary_role not in VOCABULARY_ROLES:
        return _VOCABULARY_ROLE_REFUSAL.format(value=vocabulary_role)
    if effective_role is not None and effective_role not in EFFECTIVE_ROLES:
        return _EFFECTIVE_ROLE_REFUSAL.format(value=effective_role)

    try:
        if gc is None:
            gc = GraphClient()
        if encoder is None:
            from iter_codex.embeddings.config import EncoderConfig

            encoder = Encoder(EncoderConfig())

        embedding = _embed(encoder, query)
    except EmbeddingBackendError as e:
        return f"{_EMBEDDING_UNAVAILABLE_MSG}\n\nDetail: {e}"
    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        return f"Error initializing search: {e}"

    try:
        # The rerank scores a pool larger than k so a signal the fused order
        # places below k can still be lifted into the report.
        pool = max(k, RERANK_POOL) if rerank else k

        # Step 1: Rank signals by the tool's own hybrid rule
        matches: dict[str, list[str]] = {}
        signal_ids, scores = _rank_signals(
            gc,
            embedding,
            query,
            facility,
            pool,
            diagnostic,
            physics_domain,
            role,
            quantity=quantity,
            vocabulary_role=vocabulary_role,
            effective_role=effective_role,
            matches=matches,
        )
        fused_ranks = {sid: rank for rank, sid in enumerate(signal_ids, 1)}

        # Step 1c: Filter by check outcome if requested
        rerank_note: str | None = None
        if check_status or error_type:
            signal_ids = _filter_by_check_outcome(
                gc, signal_ids, check_status, error_type
            )

        if not signal_ids:
            # Fall back to data node search only
            data_node_results = _vector_search_data_nodes(gc, embedding, facility, k)
            return format_signals_report([], data_node_results, {})

        # Step 2: Enrich with graph traversals
        enriched = _enrich_signals(gc, signal_ids)
        for signal in enriched:
            signal["match_fields"] = matches.get(signal["id"], [])
        enriched.sort(
            key=lambda sig: fused_ranks.get(sig.get("id"), len(signal_ids) + 1)
        )

        # Step 2b: Add check details if requested
        if include_check_details:
            check_details = _get_check_details(gc, signal_ids)
            for sig in enriched:
                sid = sig.get("id", "")
                if sid in check_details:
                    sig["check_details"] = check_details[sid]

        # Step 3: Data node search (secondary index)
        data_node_results = _vector_search_data_nodes(gc, embedding, facility, k)

        # Step 4: Rerank the fused pool on the role-aware signal question and
        # keep the top k. The switch follows the server mode, so this runs on a
        # full or facility server; a rerank that fails or overruns leaves the
        # fused order.
        if rerank and enriched:
            enriched, rerank_note = rerank_candidates(
                query,
                enriched,
                state_for=_signal_rerank_state,
                question=_ROLE_RERANK_QUESTION,
            )
            enriched = enriched[:k]

        # Step 5: Format
        report = format_signals_report(
            enriched, data_node_results, scores, ranks=fused_ranks
        )
        if rerank_note:
            report = f"{report}\n\n_{rerank_note}_"
        return report

    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        logger.exception("search_signals failed")
        return f"Search error: {_neo4j_error_message(e)}"


def _filter_by_check_outcome(
    gc: GraphClient,
    signal_ids: list[str],
    check_status: str | None,
    error_type: str | None,
) -> list[str]:
    """Filter signal IDs by check outcome via CHECKED_WITH relationship."""
    if not signal_ids:
        return []

    if check_status == "unchecked":
        # Return signals WITHOUT a CHECKED_WITH relationship
        cypher = """
            UNWIND $signal_ids AS sid
            MATCH (s:FacilitySignal {id: sid})
            WHERE NOT EXISTS { (s)-[:CHECKED_WITH]->() }
            RETURN s.id AS id
        """
        results = gc.query(cypher, signal_ids=signal_ids)
        return [r["id"] for r in results]

    where_parts = []
    params: dict[str, Any] = {"signal_ids": signal_ids}

    if check_status == "passed":
        where_parts.append("c.success = true")
    elif check_status == "failed":
        where_parts.append("c.success = false")

    if error_type:
        where_parts.append("c.error_type = $error_type")
        params["error_type"] = error_type

    where_clause = " AND ".join(where_parts) if where_parts else "true"

    cypher = f"""
        UNWIND $signal_ids AS sid
        MATCH (s:FacilitySignal {{id: sid}})-[c:CHECKED_WITH]->()
        WHERE {where_clause}
        RETURN DISTINCT s.id AS id
    """
    results = gc.query(cypher, **params)
    return [r["id"] for r in results]


def _get_check_details(
    gc: GraphClient,
    signal_ids: list[str],
) -> dict[str, dict[str, Any]]:
    """Get CHECKED_WITH relationship details for signals."""
    if not signal_ids:
        return {}

    cypher = """
        UNWIND $signal_ids AS sid
        MATCH (s:FacilitySignal {id: sid})-[c:CHECKED_WITH]->(da:DataAccess)
        RETURN s.id AS id,
               c.success AS success,
               c.error AS error,
               c.error_type AS error_type,
               c.shot AS shot,
               c.shape AS shape,
               c.checked_at AS checked_at,
               da.id AS data_access_id
    """
    results = gc.query(cypher, signal_ids=signal_ids)
    details: dict[str, dict[str, Any]] = {}
    for r in results:
        details[r["id"]] = {
            "success": r["success"],
            "error": r.get("error"),
            "error_type": r.get("error_type"),
            "shot": r.get("shot"),
            "shape": r.get("shape"),
            "checked_at": str(r["checked_at"]) if r.get("checked_at") else None,
            "data_access_id": r.get("data_access_id"),
        }
    return details


# ---------------------------------------------------------------------------
# signal_analytics
# ---------------------------------------------------------------------------

# Allowed grouping dimensions for signal analytics
_ALLOWED_GROUP_BY = {
    "status",
    "physics_domain",
    "data_source_name",
    "discovery_source",
    "diagnostic",
    "check_status",
    "error_type",
}


def _signal_analytics(
    facility: str,
    group_by: list[str] | None = None,
    filters: dict[str, str] | None = None,
    gc: GraphClient | None = None,
) -> str:
    """Aggregate signal counts by specified dimensions.

    Replaces the need for direct Cypher for common analytics queries.

    Args:
        facility: Facility identifier (e.g. "jet", "tcv")
        group_by: Dimensions to group by. Allowed values:
            status, physics_domain, data_source_name, discovery_source,
            diagnostic, check_status, error_type
        filters: Optional key-value filters (e.g. {"status": "checked"})

    Returns:
        Formatted analytics report with counts per group.
    """
    if gc is None:
        gc = GraphClient()

    if not group_by:
        group_by = ["status"]

    # Validate group_by dimensions
    invalid = set(group_by) - _ALLOWED_GROUP_BY
    if invalid:
        return f"Invalid group_by dimensions: {invalid}. Allowed: {sorted(_ALLOWED_GROUP_BY)}"

    needs_check_join = "check_status" in group_by or "error_type" in group_by
    filter_needs_check = filters and (
        "check_status" in filters or "error_type" in filters
    )
    needs_check = needs_check_join or filter_needs_check

    try:
        if needs_check:
            return _analytics_with_checks(gc, facility, group_by, filters)
        return _analytics_simple(gc, facility, group_by, filters)
    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        logger.exception("signal_analytics failed")
        return f"Analytics error: {_neo4j_error_message(e)}"


def _analytics_simple(
    gc: GraphClient,
    facility: str,
    group_by: list[str],
    filters: dict[str, str] | None,
) -> str:
    """Signal analytics without check relationship joins."""
    where_parts = ["s.facility_id = $facility"]
    params: dict[str, Any] = {"facility": facility}

    if filters:
        for fkey, fval in filters.items():
            if fkey in _ALLOWED_GROUP_BY and fkey not in ("check_status", "error_type"):
                param_name = f"f_{fkey}"
                where_parts.append(f"s.{fkey} = ${param_name}")
                params[param_name] = fval

    where_clause = " AND ".join(where_parts)
    return_cols = ", ".join(f"s.{dim} AS {dim}" for dim in group_by)

    cypher = f"""
        MATCH (s:FacilitySignal)
        WHERE {where_clause}
        RETURN {return_cols}, count(s) AS count
        ORDER BY count DESC
    """
    results = gc.query(cypher, **params)
    return _format_analytics(group_by, results, facility)


def _analytics_with_checks(
    gc: GraphClient,
    facility: str,
    group_by: list[str],
    filters: dict[str, str] | None,
) -> str:
    """Signal analytics with CHECKED_WITH relationship joins."""
    where_parts = ["s.facility_id = $facility"]
    params: dict[str, Any] = {"facility": facility}

    if filters:
        for fkey, fval in filters.items():
            if fkey in ("check_status", "error_type"):
                continue  # Handled via relationship
            if fkey in _ALLOWED_GROUP_BY:
                param_name = f"f_{fkey}"
                where_parts.append(f"s.{fkey} = ${param_name}")
                params[param_name] = fval

    where_clause = " AND ".join(where_parts)

    # Build return columns, mapping check_status and error_type to relationship
    return_parts = []
    for dim in group_by:
        if dim == "check_status":
            return_parts.append(
                "CASE WHEN c IS NULL THEN 'unchecked' "
                "WHEN c.success = true THEN 'passed' "
                "ELSE 'failed' END AS check_status"
            )
        elif dim == "error_type":
            return_parts.append("c.error_type AS error_type")
        else:
            return_parts.append(f"s.{dim} AS {dim}")

    return_cols = ", ".join(return_parts)

    # Apply check-specific filters
    check_where = []
    if filters and "check_status" in filters:
        cs = filters["check_status"]
        if cs == "passed":
            check_where.append("c.success = true")
        elif cs == "failed":
            check_where.append("c.success = false")
        elif cs == "unchecked":
            check_where.append("c IS NULL")
    if filters and "error_type" in filters:
        params["f_error_type"] = filters["error_type"]
        check_where.append("c.error_type = $f_error_type")

    check_filter = (" AND " + " AND ".join(check_where)) if check_where else ""

    cypher = f"""
        MATCH (s:FacilitySignal)
        WHERE {where_clause}
        OPTIONAL MATCH (s)-[c:CHECKED_WITH]->()
        WITH s, c
        WHERE true{check_filter}
        RETURN {return_cols}, count(DISTINCT s) AS count
        ORDER BY count DESC
    """
    results = gc.query(cypher, **params)
    return _format_analytics(group_by, results, facility)


def _format_analytics(
    group_by: list[str],
    results: list[dict[str, Any]],
    facility: str,
) -> str:
    """Format analytics results into a readable table."""
    if not results:
        return f"No signals found for facility '{facility}'."

    total = sum(r["count"] for r in results)
    parts = [f"## Signal Analytics for {facility}\n"]
    parts.append(f"Total: {total:,} signals\n")

    # Header
    headers = group_by + ["count", "%"]
    parts.append("| " + " | ".join(headers) + " |")
    parts.append("| " + " | ".join("---" for _ in headers) + " |")

    for r in results:
        row = []
        for dim in group_by:
            row.append(str(r.get(dim, "—")))
        count = r["count"]
        pct = f"{count / total * 100:.1f}" if total > 0 else "0.0"
        row.extend([str(count), pct])
        parts.append("| " + " | ".join(row) + " |")

    return "\n".join(parts)


def _vector_search_signals(
    gc: GraphClient,
    embedding: list[float],
    facility: str,
    k: int,
    diagnostic: str | None,
    physics_domain: str | None,
    role: str | None = None,
    quantity: str | None = None,
    vocabulary_role: str | None = None,
    effective_role: str | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Vector search on facility_signal_desc_embedding index.

    The facility predicate is pushed inside SEARCH as an in-index pre-filter by
    :func:`signal_vector_search_block`, which owns the query; ``diagnostic``,
    ``physics_domain``, ``role``, ``quantity``, ``vocabulary_role`` and
    ``effective_role`` stay as post-filters, so the ANN limit is widened to
    ``max(k*2, 50)`` when any is present and the cut is the requested ``k``
    otherwise.
    """
    params: dict[str, Any] = {
        "k": k,
        "embedding": embedding,
        "facility": facility,
        "limit": k,
    }

    if diagnostic is not None:
        params["diagnostic"] = diagnostic
    if physics_domain is not None:
        params["physics_domain"] = physics_domain
    if role is not None:
        params["role"] = role
    if quantity is not None:
        params["quantity"] = quantity
    if vocabulary_role is not None:
        params["vocabulary_role"] = vocabulary_role
    if effective_role is not None:
        params["effective_role"] = effective_role

    # diagnostic/physics_domain/role/quantity/vocabulary_role/effective_role
    # discard rows after the ANN cut, so the cut is widened to keep the requested
    # k reachable; with no such post-filter the facility pre-filter alone bounds it.
    if any(
        value is not None
        for value in (
            diagnostic,
            physics_domain,
            role,
            quantity,
            vocabulary_role,
            effective_role,
        )
    ):
        params["k"] = max(k * 2, 50)

    cypher = (
        signal_vector_search_block(
            diagnostic=diagnostic is not None,
            physics_domain=physics_domain is not None,
            role=role is not None,
            quantity=quantity is not None,
            vocabulary_role=vocabulary_role is not None,
            effective_role=effective_role is not None,
            node_alias="s",
        )
        + "\n"
        "RETURN s.id AS id, score "
        "ORDER BY score DESC LIMIT $limit"
    )
    results = gc.query(cypher, **params)
    # Deduplicate: vector search can return the same signal from multiple
    # embedding entries. Keep highest score per signal ID.
    scores: dict[str, float] = {}
    for r in results:
        sid = r["id"]
        score = round(r["score"], 3)
        if sid not in scores or score > scores[sid]:
            scores[sid] = score
    ids = sorted(scores, key=lambda sid: scores[sid], reverse=True)
    return ids, scores


def _text_search_signals(
    gc: GraphClient,
    query: str,
    facility: str,
    k: int,
    role: str | None = None,
    quantity: str | None = None,
    vocabulary_role: str | None = None,
    effective_role: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve keyword matches with the fields that actually supplied them.

    Field-scoped fulltext queries exclude descriptions that repeat an identity
    before scoring and limiting; those values remain stored and discoverable
    through the name field. The fallback applies the same eligibility rule.
    Facility, role, quantity and vocabulary role narrow matches before the cut
    in either branch.
    """
    role_clause = "          AND s.signal_role = $role\n" if role is not None else ""
    role_param: dict[str, str] = {"role": role} if role is not None else {}
    if quantity is not None:
        role_clause += "          AND s.vocabulary_quantity = $quantity\n"
        role_param["quantity"] = quantity
    if vocabulary_role is not None:
        role_clause += "          AND s.vocabulary_role = $vocabulary_role\n"
        role_param["vocabulary_role"] = vocabulary_role
    if effective_role is not None:
        role_clause += (
            "          AND CASE WHEN s.vocabulary_role_state = 'decided' "
            "THEN s.vocabulary_role ELSE s.signal_role END = $effective_role\n"
        )
        role_param["effective_role"] = effective_role
    eligible = searchable_description_predicate(text="s[field]")
    field_guard = f"(NOT (field IN ['description', 'source_description', 'generated_description']) OR {eligible})"
    escaped = re.sub(r'([+\-!(){}\[\]^"~*?:\\/])', r"\\\1", query)
    fields = [
        "name",
        "description",
        "node_path",
        "keywords",
        "aliases",
        "unit",
        "source_description",
        "generated_description",
    ]

    # Try fulltext index first (BM25 scoring)
    try:
        cypher = f"""
            UNWIND $fields AS field
            CALL db.index.fulltext.queryNodes('facility_signal_text', field + ':(' + $search_query + ')')
            YIELD node AS s, score
            WHERE s.facility_id = $facility
{role_clause}              AND {field_guard}
            WITH s, field, score ORDER BY field
            RETURN s.id AS id, max(score) AS score,
                   collect(DISTINCT field) AS match_fields
            ORDER BY score DESC, id
            LIMIT $limit
        """
        results = gc.query(
            cypher,
            fields=fields,
            search_query=escaped,
            facility=facility,
            limit=k * 2,
            **role_param,
        )
        if results:
            return results
    except (ClientError, DatabaseError):
        # The fulltext index may be absent or unavailable; fall through to the
        # CONTAINS scan. Any other exception is a programming error and must
        # surface rather than be absorbed here.
        pass

    # Fallback: CONTAINS with fixed score
    query_lower = query.lower()
    fallback_fields = ["name", "description", "node_path", "source_description"]
    conditions = " OR ".join(
        f"(toLower(s.{field}) CONTAINS $query_lower"
        + (
            f" AND {searchable_description_predicate(text=f's.{field}')}"
            if field in {"description", "source_description"}
            else ""
        )
        + ")"
        for field in fallback_fields
    )
    cypher = f"""
        MATCH (s:FacilitySignal)
        WHERE s.facility_id = $facility
{role_clause}          AND ({conditions})
        UNWIND $fields AS field
        WITH s, field
        WHERE toLower(s[field]) CONTAINS $query_lower
          AND {field_guard}
        WITH s, field ORDER BY field
        RETURN s.id AS id, 0.6 AS score, collect(DISTINCT field) AS match_fields
        ORDER BY id
        LIMIT $limit
    """
    return gc.query(
        cypher,
        facility=facility,
        fields=fallback_fields,
        query_lower=query_lower,
        limit=k * 2,
        **role_param,
    )


def _signal_briefs(
    gc: GraphClient,
    signal_ids: list[str],
) -> list[dict[str, Any]]:
    """Load a compact name/description view for matched signal IDs.

    Used where a documentation search wants to name the signals a query
    reaches without pulling their full enrichment (access templates,
    diagnostics) into the report.
    """
    if not signal_ids:
        return []
    cypher = """
        UNWIND $signal_ids AS sid
        MATCH (s:FacilitySignal {id: sid})
        RETURN s.id AS id, s.name AS name, s.description AS description,
               s.data_class AS data_class, s.unit AS unit
    """
    rows = gc.query(cypher, signal_ids=signal_ids)
    order = {sid: i for i, sid in enumerate(signal_ids)}
    return sorted(rows, key=lambda r: order.get(r.get("id"), len(order)))


def _enrich_signals(
    gc: GraphClient,
    signal_ids: list[str],
) -> list[dict[str, Any]]:
    """Enrich signal IDs with full context via graph traversal.

    Collects multiple DataAccess methods into arrays to avoid cartesian
    product duplication when a signal has 2+ access methods.

    Also returns signal properties ``node_path``, ``accessor``, and
    ``data_source_name`` for template placeholder interpolation.
    """
    cypher = """
        UNWIND $signal_ids AS sid
        MATCH (s:FacilitySignal {id: sid})
        OPTIONAL MATCH (s)-[:BELONGS_TO_DIAGNOSTIC]->(diag:Diagnostic)
        OPTIONAL MATCH (s)-[:HAS_DATA_SOURCE_NODE]->(tn:SignalNode)
        OPTIONAL MATCH (s)-[:DATA_ACCESS]->(da:DataAccess)
        OPTIONAL MATCH (tn)-[:MEMBER_OF]->(sg:SignalSource)-[:MAPS_TO_IMAS]->(ip:IMASNode)
        OPTIONAL MATCH (ip)-[:HAS_UNIT]->(u:Unit)
        OPTIONAL MATCH (s)-[:HAS_UNIT]->(su:Unit)
        OPTIONAL MATCH (s)-[:MEMBER_OF]->(fsgrp:SignalSource)
        OPTIONAL MATCH (wc:WikiChunk)-[:DOCUMENTS]->(s)
        OPTIONAL MATCH (wp:WikiPage)-[:HAS_CHUNK]->(wc)
        WHERE wp.fronts_database IS NOT NULL
        WITH s, tn, su, fsgrp,
             collect(DISTINCT diag.name) AS diagnostic_names,
             head(collect(DISTINCT diag.category)) AS diagnostic_category,
             collect(DISTINCT {
               access_template: da.data_template,
               access_type: da.access_type,
               method_type: da.method_type,
               imports_template: da.imports_template,
               connection_template: da.connection_template,
               imas_path: ip.id,
               imas_docs: ip.documentation,
               imas_unit: u.symbol
             }) AS access_methods,
             collect(DISTINCT wc.section) AS wiki_mentions,
             collect(DISTINCT {title: wp.title, id: wp.id}) AS documented_pages
        RETURN s.id AS id, s.name AS name, s.description AS description,
               s.generated_description AS generated_description,
               s.physics_domain AS physics_domain, s.unit AS unit,
               s.description_source AS description_source,
               s.description_source_updated_at AS description_source_updated_at,
               s.data_class AS data_class,
               s.keywords AS keywords, s.aliases AS aliases,
               s.sign_convention AS sign_convention, s.cocos AS cocos,
               s.analysis_code AS analysis_code,
               s.tdi_function AS tdi_function, s.tdi_quantity AS tdi_quantity,
               s.enrichment_source AS enrichment_source,
               s.checked AS checked, s.example_shot AS example_shot,
               s.node_path AS node_path, s.accessor AS accessor,
               s.data_source_name AS data_source_name,
               s.data_source_path AS data_source_path,
               s.signal_role AS signal_role,
               su.symbol AS unit_symbol,
               head(diagnostic_names) AS diagnostic_name,
               diagnostic_category,
               tn.path AS tree_path, tn.data_source_name AS tree_data_source_name,
               fsgrp.id AS signal_source_id,
               fsgrp.group_key AS signal_source_key,
               fsgrp.description AS signal_source_description,
               fsgrp.member_count AS signal_source_member_count,
               wiki_mentions,
               documented_pages,
               access_methods
    """
    return gc.query(cypher, signal_ids=signal_ids)


def _vector_search_data_nodes(
    gc: GraphClient,
    embedding: list[float],
    facility: str,
    k: int,
) -> list[dict[str, Any]]:
    """Vector search on signal_node_desc_embedding index.

    Uses property-based facility filter with over-fetching.
    """
    internal_k = max(k * 2, 50)
    cypher = (
        build_vector_search(
            "signal_node_desc_embedding",
            "SignalNode",
            where_clauses=["n.facility_id = $facility"],
            k="$k",
        )
        + "\n"
        "RETURN n.id AS id, n.path AS path, n.data_source_name AS data_source_name, "
        "n.description AS description, n.unit AS unit, score "
        "ORDER BY score DESC LIMIT $limit"
    )
    results = gc.query(
        cypher, k=internal_k, embedding=embedding, facility=facility, limit=k
    )
    # Deduplicate by id, keeping the highest-scoring entry
    seen: set[str] = set()
    deduplicated = []
    for r in results:
        if r["id"] not in seen:
            seen.add(r["id"])
            deduplicated.append(r)
    return deduplicated


# ---------------------------------------------------------------------------
# search_docs
# ---------------------------------------------------------------------------


def _search_docs(
    query: str,
    facility: str,
    *,
    k: int = 10,
    site: str | None = None,
    physics_domain: str | None = None,
    min_score: float | None = None,
    score_dimension: str | None = None,
    gc: GraphClient | None = None,
    encoder: Encoder | None = None,
) -> str:
    """Search documentation (wiki, documents, images) with enrichment.

    Performs vector search across wiki chunks, documents, and images,
    enriches with cross-links to signals, tree nodes, and IMAS paths.

    Args:
        query: Natural language search text.
        facility: Facility identifier.
        k: Number of results.
        site: Optional wiki site filter.
        physics_domain: Filter wiki pages by physics domain.
        min_score: Minimum score threshold for score_dimension.
        score_dimension: Score dimension to filter on (default: score_composite).
            Valid content dimensions: score_data_documentation,
            score_physics_content, score_code_documentation, score_data_access,
            score_calibration, score_imas_relevance, score_composite.
    """
    try:
        if gc is None:
            gc = GraphClient()
        if encoder is None:
            from iter_codex.embeddings.config import EncoderConfig

            encoder = Encoder(EncoderConfig())

        embedding = _embed(encoder, query)
    except EmbeddingBackendError as e:
        return f"{_EMBEDDING_UNAVAILABLE_MSG}\n\nDetail: {e}"
    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        return f"Error initializing search: {e}"

    try:
        # The rerank scores a pool larger than k so an answer embedding ranks
        # below k can still be lifted into the report.
        pool = max(k, RERANK_POOL)

        # Step 1: Vector search on wiki chunks
        chunk_ids, scores = _vector_search_wiki_chunks(
            gc,
            embedding,
            facility,
            pool,
            site=site,
            physics_domain=physics_domain,
            min_score=min_score,
            score_dimension=score_dimension,
        )

        # Step 1b: Fuse the chunk vector and text streams by rank.
        text_chunks = _text_search_wiki_chunks(gc, query, facility, pool)
        fused = rrf_fuse([chunk_ids, text_chunks])
        chunk_ids = [cid for cid, _ in fused][:pool]
        scores = dict(fused)

        # Step 2: Vector search on documents/images
        document_results, document_scores = _vector_search_documents(
            gc, embedding, facility, k
        )
        scores.update(document_scores)

        # Step 2b: signals whose name or description matches the query, so a
        # documentation search that names a signal family surfaces it beside
        # the prose that documents it (e.g. "flux loop" → the flux-loop signals).
        signal_hits = _text_search_signals(gc, query, facility, k)
        signal_rows = _signal_briefs(
            gc, [r["id"] for r in signal_hits][:_DOC_SIGNAL_CAP]
        )

        if not chunk_ids and not document_results and not signal_rows:
            return (
                f"No documentation found for '{query}' at {facility}. "
                "Try search_signals() or search_code() instead."
            )

        # Step 3: Enrich chunks with cross-links
        enriched_chunks = []
        if chunk_ids:
            enriched_chunks = _enrich_wiki_chunks(gc, chunk_ids)

            # Title-match boost: if query terms appear in page title, boost score
            query_terms = set(query.lower().split())
            for chunk in enriched_chunks:
                cid = chunk.get("id", "")
                page_title = (
                    chunk.get("page_title") or chunk.get("page_id") or ""
                ).lower()
                title_terms = set(page_title.replace("_", " ").split())
                overlap = len(query_terms & title_terms)
                if overlap > 0 and cid in scores:
                    scores[cid] = min(1.0, scores[cid] + 0.1 * overlap)

        # Step 4: rerank the pool and keep the top k for the report
        note: str | None = None
        if enriched_chunks:
            enriched_chunks, note = rerank_candidates(query, enriched_chunks)
            enriched_chunks = enriched_chunks[:k]

        report = format_docs_report(
            enriched_chunks, document_results, scores, signals=signal_rows
        )
        if note:
            report = f"{report}\n\n_{note}_"
        return report

    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        logger.exception("search_docs failed")
        return f"Search error: {_neo4j_error_message(e)}"


def _vector_search_wiki_chunks(
    gc: GraphClient,
    embedding: list[float],
    facility: str,
    k: int,
    site: str | None = None,
    physics_domain: str | None = None,
    min_score: float | None = None,
    score_dimension: str | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Vector search on wiki_chunk_embedding index.

    Facility filtering is pushed inside SEARCH as an in-index pre-filter:
    ``wiki_chunk_embedding`` registers ``facility_id`` as an additional
    vector index property, so the ANN cut is taken over the facility's own
    chunks rather than a global candidate set. Site, physics-domain and
    score filters stay as a post-filter over the joined WikiPage, so the ANN
    limit is widened to ``max(k*2, 50)`` when any is present; with no
    post-filter the cut is the requested ``k``.
    """
    # Build dynamic WHERE clauses for WikiPage join
    page_filters: list[str] = []
    params: dict[str, Any] = {
        "k": k,
        "embedding": embedding,
        "facility": facility,
        "limit": k,
    }
    if site:
        page_filters.append("p.wiki_site CONTAINS $site")
        params["site"] = site
    if physics_domain:
        page_filters.append("p.physics_domain = $physics_domain")
        params["physics_domain"] = physics_domain
    if min_score is not None:
        dim = score_dimension or "score_composite"
        # Sanitize dimension name to prevent injection
        dim = "".join(c for c in dim if c.isalnum() or c == "_")
        page_filters.append(f"p.{dim} >= $min_score")
        params["min_score"] = min_score

    # The WikiPage post-filters discard rows after the ANN cut, so the cut is
    # widened to keep the requested k reachable; with no such post-filter the
    # facility pre-filter alone bounds the cut and the over-fetch is retired.
    if page_filters:
        params["k"] = max(k * 2, 50)

    search_block = build_vector_search(
        "wiki_chunk_embedding",
        "WikiChunk",
        prefilter_clauses=["c.facility_id = $facility"],
        k="$k",
        node_alias="c",
    )
    if page_filters:
        page_where = " AND ".join(page_filters)
        cypher = (
            f"{search_block}\n"
            "MATCH (p:WikiPage)-[:HAS_CHUNK]->(c) "
            f"WHERE {page_where} "
            "RETURN c.id AS id, score "
            "ORDER BY score DESC LIMIT $limit"
        )
    else:
        cypher = (
            f"{search_block}\nRETURN c.id AS id, score ORDER BY score DESC LIMIT $limit"
        )

    results = gc.query(cypher, **params)
    ids = [r["id"] for r in results]
    scores = {r["id"]: round(r["score"], 3) for r in results}
    return ids, scores


def _enrich_wiki_chunks(
    gc: GraphClient,
    chunk_ids: list[str],
) -> list[dict[str, Any]]:
    """Enrich wiki chunk IDs with page context and cross-links.

    Uses relationship-based traversals for cross-references, with
    property-based fallback for metadata that hasn't been linked yet.
    """
    cypher = """
        UNWIND $chunk_ids AS cid
        MATCH (c:WikiChunk {id: cid})
        OPTIONAL MATCH (p:WikiPage)-[:HAS_CHUNK]->(c)
        OPTIONAL MATCH (c)-[:DOCUMENTS]->(sig:FacilitySignal)
        OPTIONAL MATCH (c)-[:DOCUMENTS]->(tn:SignalNode)
        OPTIONAL MATCH (c)-[:MENTIONS_IMAS]->(ip:IMASNode)
        WITH c, p,
             collect(DISTINCT sig.id) AS all_signals,
             collect(DISTINCT tn.path) AS rel_data_nodes,
             collect(DISTINCT ip.id) AS rel_imas
        RETURN c.id AS id, c.text AS text, c.section AS section,
               p.id AS page_id, p.title AS page_title, p.url AS page_url,
               size(all_signals) AS signal_count,
               CASE WHEN size(all_signals) > 0
                    THEN all_signals[..$documents_cap]
                    ELSE coalesce(c.ppf_paths_mentioned, []) END AS linked_signals,
               CASE WHEN size(rel_data_nodes) > 0 THEN rel_data_nodes
                    ELSE coalesce(c.mdsplus_paths_mentioned, []) END AS linked_data_nodes,
               CASE WHEN size(rel_imas) > 0 THEN rel_imas
                    ELSE coalesce(c.imas_paths_mentioned, []) END AS imas_refs,
               c.tool_mentions AS tool_mentions
    """
    return gc.query(cypher, chunk_ids=chunk_ids, documents_cap=_CHUNK_DOCUMENTS_CAP)


def _text_search_wiki_chunks(
    gc: GraphClient,
    query: str,
    facility: str,
    k: int,
) -> list[dict[str, Any]]:
    """Text-based search on wiki chunks by content.

    Uses fulltext index for BM25 scoring when available, falls back to
    CONTAINS with hardcoded scores otherwise.
    """
    # Try fulltext index first (BM25 scoring)
    try:
        cypher = """
            CALL db.index.fulltext.queryNodes('wiki_chunk_text', $search_query)
            YIELD node AS c, score
            WHERE c.facility_id = $facility
            RETURN c.id AS id, score
            LIMIT $limit
        """
        results = gc.query(cypher, search_query=query, facility=facility, limit=k * 2)
        if results:
            return results
    except (ClientError, DatabaseError):
        # The fulltext index may be absent or unavailable; fall through to the
        # CONTAINS scan. Any other exception is a programming error and must
        # surface rather than be absorbed here.
        pass

    # Fallback: CONTAINS with fixed score
    query_lower = query.lower()
    cypher = """
        MATCH (c:WikiChunk)
        WHERE c.facility_id = $facility
          AND toLower(c.text) CONTAINS $query_lower
        RETURN c.id AS id, 0.5 AS score
        LIMIT $limit
    """
    return gc.query(cypher, facility=facility, query_lower=query_lower, limit=k * 2)


def _vector_search_documents(
    gc: GraphClient,
    embedding: list[float],
    facility: str,
    k: int,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Vector search on document_desc_embedding and image_desc_embedding.

    Uses property-based facility filter with over-fetching.
    """
    results: list[dict[str, Any]] = []
    scores: dict[str, float] = {}
    internal_k = max(k * 2, 50)

    # Search documents
    try:
        document_cypher = (
            build_vector_search(
                "document_desc_embedding",
                "Document",
                where_clauses=["a.facility_id = $facility"],
                k="$k",
                node_alias="a",
            )
            + "\n"
            "OPTIONAL MATCH (p:WikiPage)-[:HAS_DOCUMENT]->(a) "
            "RETURN a.id AS id, a.title AS title, a.description AS description, "
            "a.url AS url, p.title AS page_title, score "
            "ORDER BY score DESC LIMIT $limit"
        )
        arts = gc.query(
            document_cypher,
            k=internal_k,
            embedding=embedding,
            facility=facility,
            limit=k,
        )
        for a in arts:
            scores[a["id"]] = round(a["score"], 3)
            results.append(a)
    except Exception:
        logger.debug("wiki_document_desc_embedding index not available", exc_info=True)

    # Search images
    try:
        image_cypher = (
            build_vector_search(
                "image_desc_embedding",
                "Image",
                where_clauses=["img.facility_id = $facility"],
                k="$k",
                node_alias="img",
            )
            + "\n"
            "OPTIONAL MATCH (p:WikiPage)-[:HAS_IMAGE]->(img) "
            "RETURN img.id AS id, img.title AS title, img.description AS description, "
            "p.title AS page_title, score "
            "ORDER BY score DESC LIMIT $limit"
        )
        imgs = gc.query(
            image_cypher,
            k=internal_k,
            embedding=embedding,
            facility=facility,
            limit=k,
        )
        for img in imgs:
            scores[img["id"]] = round(img["score"], 3)
            results.append(img)
    except Exception:
        logger.debug("image_desc_embedding index not available", exc_info=True)

    return results, scores


# ---------------------------------------------------------------------------
# fetch — retrieve full content for any graph resource by ID or URL
# ---------------------------------------------------------------------------


def _fetch(
    resource: str,
    *,
    gc: GraphClient | None = None,
    limit: int = 20,
    offset: int = 0,
) -> str:
    """Fetch full content for a graph resource identified by ID or URL.

    Use after search_* tools identify resources of interest. Resolves the
    resource to its node type and returns all available content.

    Supported node types (resolved in order):
    - FacilitySignal: candidate component, control hierarchy and paged siblings
    - WikiPage: all chunks in reading order
    - Document: all parsed document chunks
    - CodeFile: all code chunks with function names
    - Image: description, OCR text, and source URL

    The resource parameter can be:
    - A graph node ID (e.g., "jet:Fishbone_proposal_2018.ppt")
    - A URL (e.g., "https://wiki.jetdata.eu/tf/...")
    - A partial title/filename for fuzzy matching
    """
    try:
        if gc is None:
            gc = GraphClient()
    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        return f"Error connecting to graph: {e}"

    try:
        from iter_codex.tools.plant_search import fetch_signal_context

        signal = fetch_signal_context(gc, resource, limit=limit, offset=offset)
        if signal is not None:
            return signal

        # Try each node type in order until we find a match
        for resolver in [
            _fetch_wiki_page,
            _fetch_wiki_document,
            _fetch_code_file,
            _fetch_image,
            _fetch_imas_path,
        ]:
            result = resolver(gc, resource)
            if result is not None:
                return result

        return (
            f"No resource found matching '{resource}'. "
            "Use search_docs(), search_code(), or search_signals() to discover resources first."
        )

    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        logger.exception("fetch failed")
        return f"Error: {_neo4j_error_message(e)}"


def _fetch_wiki_page(gc: GraphClient, resource: str) -> str | None:
    """Resolve and fetch a WikiPage by ID, URL, or title substring."""
    chunks = gc.query(
        "MATCH (p:WikiPage)-[:HAS_CHUNK]->(c:WikiChunk) "
        "WHERE p.id = $resource OR p.url = $resource "
        "   OR toLower(p.title) CONTAINS toLower($resource) "
        "RETURN 'wiki_page' AS source_type, "
        "p.title AS title, p.url AS url, p.id AS source_id, "
        "p.fronts_database AS fronts_database, "
        "c.section AS section, c.text AS text, "
        "c.chunk_index AS chunk_index, "
        "c.mdsplus_paths_mentioned AS mdsplus_paths, "
        "c.imas_paths_mentioned AS imas_paths "
        "ORDER BY p.title, c.chunk_index",
        resource=resource,
    )
    if not chunks:
        return None
    report = format_fetch_report(chunks)
    databases = chunks[0].get("fronts_database")
    if databases:
        fronted = _format_fronted_signals(gc, chunks[0].get("source_id"), databases)
        if fronted:
            report = f"{report}\n\n{fronted}"
    return report


def _format_fronted_signals(
    gc: GraphClient,
    page_id: str | None,
    databases: list[str],
) -> str | None:
    """Render the catalogue a dynamic handbook page fronts.

    A page marked ``fronts_database`` renders its table from a catalogue at
    request time, so its extracted text is only headers. Its stub chunk carries
    ``DOCUMENTS`` edges to every signal of that catalogue; this gathers them
    grouped by data class with a bounded sample, keeping the fetch report small.
    """
    if not page_id:
        return None
    rows = gc.query(
        """
        MATCH (p:WikiPage)-[:HAS_CHUNK]->(c:WikiChunk)-[:DOCUMENTS]->(s:FacilitySignal)
        WHERE p.id IN $page_ids
        WITH DISTINCT s, coalesce(s.data_class, 'unclassified') AS dc
        WITH dc, collect(s) AS sigs
        WITH dc, sigs, size(sigs) AS total
        RETURN dc AS category, total,
               [x IN sigs[..$cap] | {
                 name: x.name, unit: x.unit, pid: x.pid,
                 access: head([(x)-[:DATA_ACCESS]->(da:DataAccess) | da.data_template])
               }] AS samples
        ORDER BY total DESC
        """,
        page_ids=[page_id],
        cap=_FRONTED_SIGNAL_CAP,
    )
    if not rows:
        return None
    lines = [f"### Fronted signal catalogue ({', '.join(databases)})"]
    for row in rows:
        category = row.get("category") or "unclassified"
        total = row.get("total") or 0
        lines.append(f"- **{category}** — {total} signals")
        for sample in row.get("samples") or []:
            detail = _sample_detail(sample)
            lines.append(f"    - {sample.get('name')}{detail}")
        access = next(
            (s.get("access") for s in row.get("samples") or [] if s.get("access")),
            None,
        )
        if access:
            lines.append(f"    read call: {access.splitlines()[0]}")
    return "\n".join(lines)


def _sample_detail(sample: dict[str, Any]) -> str:
    """Compact unit/pid suffix for a fronted-signal sample."""
    bits = [b for b in (sample.get("unit"), sample.get("pid")) if b]
    return f" ({', '.join(bits)})" if bits else ""


def _fetch_wiki_document(gc: GraphClient, resource: str) -> str | None:
    """Resolve and fetch a Document by ID, URL, or filename."""
    chunks = gc.query(
        "MATCH (a:Document)-[:HAS_CHUNK]->(c:WikiChunk) "
        "WHERE a.id = $resource OR a.url = $resource "
        "   OR toLower(a.filename) CONTAINS toLower($resource) "
        "RETURN 'document' AS source_type, "
        "a.filename AS title, a.url AS url, a.id AS source_id, "
        "c.section AS section, c.text AS text, "
        "c.chunk_index AS chunk_index, "
        "c.mdsplus_paths_mentioned AS mdsplus_paths, "
        "c.imas_paths_mentioned AS imas_paths "
        "ORDER BY a.filename, c.chunk_index",
        resource=resource,
    )
    if chunks:
        return format_fetch_report(chunks)

    # No chunks — try metadata-only for unparsed documents (PowerPoint, etc.)
    meta = gc.query(
        "MATCH (a:Document) "
        "WHERE a.id = $resource OR a.url = $resource "
        "   OR toLower(a.filename) CONTAINS toLower($resource) "
        "RETURN a.id AS id, a.filename AS title, a.url AS url, "
        "a.filename AS filename, a.document_type AS file_type, "
        "a.description AS description "
        "LIMIT 1",
        resource=resource,
    )
    if not meta:
        return None

    doc = meta[0]
    parts = [f"## Document: {doc.get('title') or doc.get('filename') or 'Untitled'}"]
    if doc.get("url"):
        parts.append(f"URL: {doc['url']}")
    if doc.get("file_type"):
        parts.append(f"Type: {doc['file_type']}")
    if doc.get("description"):
        parts.append(f"\n{doc['description']}")
    parts.append("\n*Content not parsed — binary or unsupported format.*")
    return "\n".join(parts)


def _fetch_code_file(gc: GraphClient, resource: str) -> str | None:
    """Resolve and fetch a code file by ID or path.

    Tries multiple traversal strategies:
    1. CodeExample matched by source_file → HAS_CHUNK → CodeChunk
    2. CodeFile → HAS_EXAMPLE → CodeExample → HAS_CHUNK → CodeChunk
    3. FacilityPath → HAS_EXAMPLE → CodeExample → HAS_CHUNK → CodeChunk
    """
    # Strategy 1: Match CodeExample by source_file path
    chunks = gc.query(
        "MATCH (ce:CodeExample) "
        "WHERE ce.source_file = $resource OR ce.id = $resource "
        "MATCH (ce)-[:HAS_CHUNK]->(cc:CodeChunk) "
        "RETURN 'code' AS source_type, "
        "ce.source_file AS title, ce.id AS source_id, "
        "ce.source_file AS url, "
        "cc.function_name AS section, cc.text AS text, "
        "cc.start_line AS chunk_index, "
        "null AS mdsplus_paths, null AS imas_paths "
        "ORDER BY cc.start_line",
        resource=resource,
    )
    if chunks:
        return format_fetch_report(chunks)

    # Strategy 2: Match via CodeFile → HAS_EXAMPLE → CodeExample
    chunks = gc.query(
        "MATCH (cf:CodeFile)-[:HAS_EXAMPLE]->(ce:CodeExample) "
        "WHERE cf.id = $resource OR cf.path = $resource "
        "MATCH (ce)-[:HAS_CHUNK]->(cc:CodeChunk) "
        "RETURN 'code' AS source_type, "
        "cf.path AS title, cf.id AS source_id, "
        "cf.path AS url, "
        "cc.function_name AS section, cc.text AS text, "
        "cc.start_line AS chunk_index, "
        "null AS mdsplus_paths, null AS imas_paths "
        "ORDER BY cc.start_line",
        resource=resource,
    )
    if chunks:
        return format_fetch_report(chunks)

    # Strategy 3: Match via FacilityPath → HAS_EXAMPLE → CodeExample
    chunks = gc.query(
        "MATCH (fp:FacilityPath)-[:HAS_EXAMPLE]->(ce:CodeExample) "
        "WHERE fp.id = $resource OR fp.path = $resource "
        "MATCH (ce)-[:HAS_CHUNK]->(cc:CodeChunk) "
        "RETURN 'code' AS source_type, "
        "fp.path AS title, fp.id AS source_id, "
        "fp.path AS url, "
        "cc.function_name AS section, cc.text AS text, "
        "cc.start_line AS chunk_index, "
        "null AS mdsplus_paths, null AS imas_paths "
        "ORDER BY cc.start_line",
        resource=resource,
    )
    if not chunks:
        return None
    return format_fetch_report(chunks)


def _fetch_image(gc: GraphClient, resource: str) -> str | None:
    """Resolve and fetch an Image by ID, URL, or description substring."""
    results = gc.query(
        "MATCH (img:Image) "
        "WHERE img.id = $resource OR img.url = $resource "
        "OPTIONAL MATCH (p)-[:HAS_IMAGE]->(img) "
        "WHERE p:WikiPage OR p:Document "
        "RETURN 'image' AS source_type, "
        "coalesce(img.description, img.alt_text, img.filename, 'Untitled') AS title, "
        "img.url AS url, img.id AS source_id, "
        "img.description AS description, "
        "img.ocr_text AS ocr_text, "
        "img.mermaid_diagram AS mermaid, "
        "img.keywords AS keywords, "
        "img.width AS width, img.height AS height, "
        "collect(DISTINCT p.title) AS parent_pages",
        resource=resource,
    )
    if not results:
        return None

    img = results[0]
    parts: list[str] = []
    title = img.get("title") or "Untitled"
    url = img.get("url") or ""
    parts.append(f"## Image: {title}")
    if url:
        parts.append(f"Source: {url}")
    w, h = img.get("width"), img.get("height")
    if w and h:
        parts.append(f"Dimensions: {w}×{h}")
    parents = img.get("parent_pages") or []
    if parents:
        parts.append(f"Found in: {', '.join(parents)}")
    keywords = img.get("keywords") or []
    if keywords:
        kw = keywords if isinstance(keywords, list) else [keywords]
        parts.append(f"Keywords: {', '.join(kw)}")
    desc = img.get("description") or ""
    if desc:
        parts.append(f"\n### Description\n{desc}")
    ocr = img.get("ocr_text") or ""
    if ocr:
        parts.append(f"\n### OCR Text\n{ocr}")
    mermaid = img.get("mermaid") or ""
    if mermaid:
        parts.append(f"\n### Diagram\n```mermaid\n{mermaid}\n```")
    if not desc and not ocr:
        parts.append(f"\nNo extracted content available. Fetch from source: {url}")
    return "\n".join(parts)


def _fetch_imas_path(gc: GraphClient, resource: str) -> str | None:
    """Resolve and fetch an IMASNode by ID or partial path."""
    results = gc.query(
        """
        MATCH (p:IMASNode)
        WHERE p.id = $resource
           OR toLower(p.id) CONTAINS toLower($resource)
        OPTIONAL MATCH (p)-[:HAS_UNIT]->(u:Unit)
        OPTIONAL MATCH (p)-[:IN_CLUSTER]->(cl:IMASSemanticCluster)
        OPTIONAL MATCH (p)-[:HAS_COORDINATE]->(coord:IMASCoordinateSpec)
        OPTIONAL MATCH (p)-[:INTRODUCED_IN]->(intro:DDVersion)
        OPTIONAL MATCH (p)-[:DEPRECATED_IN]->(dep:DDVersion)
        RETURN p.id AS id, p.name AS name, p.ids AS ids,
               p.documentation AS documentation, p.data_type AS data_type,
               p.ndim AS ndim, p.node_type AS node_type,
               p.physics_domain AS physics_domain,
               p.cocos_transformation_type AS cocos_label,
               p.lifecycle_status AS lifecycle_status,
               p.lifecycle_version AS lifecycle_version,
               p.path_doc AS structure_reference,
               u.symbol AS unit, u.name AS unit_name,
               collect(DISTINCT cl.label) AS clusters,
               collect(DISTINCT {
                   id: coord.id,
                   type: CASE WHEN coord.is_bounded THEN 'bounded' ELSE 'unbounded' END
               }) AS coordinates,
               intro.id AS introduced_in,
               dep.id AS deprecated_in
        ORDER BY size(p.id) ASC
        LIMIT 1
        """,
        resource=resource,
    )
    if not results:
        return None

    p = results[0]
    parts: list[str] = []
    parts.append(f"## IMAS Path: `{p['id']}`")
    parts.append(f"**IDS**: {p.get('ids') or 'N/A'}")
    parts.append(f"**Name**: {p.get('name') or 'N/A'}")
    if p.get("data_type"):
        dtype = p["data_type"]
        ndim = p.get("ndim")
        parts.append(f"**Data type**: {dtype}" + (f" (ndim={ndim})" if ndim else ""))
    if p.get("unit"):
        unit_str = p["unit"]
        if p.get("unit_name"):
            unit_str += f" ({p['unit_name']})"
        parts.append(f"**Unit**: {unit_str}")
    if p.get("physics_domain"):
        parts.append(f"**Physics domain**: {p['physics_domain']}")
    if p.get("node_type"):
        parts.append(f"**Node type**: {p['node_type']}")

    doc = p.get("documentation") or ""
    if doc:
        parts.append(f"\n### Documentation\n{doc}")
    if p.get("structure_reference"):
        parts.append(f"\n**Structure reference**: {p['structure_reference']}")

    if p.get("cocos_label"):
        parts.append(f"**COCOS transformation**: {p['cocos_label']}")
    if p.get("lifecycle_status"):
        lc = p["lifecycle_status"]
        if p.get("lifecycle_version"):
            lc += f" (version {p['lifecycle_version']})"
        parts.append(f"**Lifecycle**: {lc}")
    if p.get("introduced_in"):
        parts.append(f"**Introduced in**: DD {p['introduced_in']}")
    if p.get("deprecated_in"):
        parts.append(f"**Deprecated in**: DD {p['deprecated_in']}")

    clusters = [c for c in (p.get("clusters") or []) if c]
    if clusters:
        parts.append("\n### Semantic Clusters\n" + ", ".join(clusters))

    coords = [c for c in (p.get("coordinates") or []) if c and c.get("id")]
    if coords:
        coord_strs = [f"- `{c['id']}` ({c.get('type', 'N/A')})" for c in coords]
        parts.append("\n### Coordinates\n" + "\n".join(coord_strs))

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# search_code
# ---------------------------------------------------------------------------


def _search_code(
    query: str,
    *,
    facility: str | None = None,
    k: int = 10,
    physics_domain: str | None = None,
    min_score: float | None = None,
    score_dimension: str | None = None,
    gc: GraphClient | None = None,
    encoder: Encoder | None = None,
) -> str:
    """Search ingested code with data reference enrichment.

    Performs hybrid search (vector + text) on code chunks, enriches
    with data references (MDSplus, TDI, IMAS) and directory context.

    Args:
        query: Natural language search text.
        facility: Optional facility filter.
        k: Number of results.
        physics_domain: Filter code by FacilityPath physics domain.
        min_score: Minimum score threshold for score_dimension.
        score_dimension: Score dimension to filter on (default: score_composite).
            Valid code dimensions: score_composite (Jev content relevance),
            score_data_access, score_signal_processing,
            score_machine_description, score_imas_mapping.
    """
    try:
        if gc is None:
            gc = GraphClient()
        if encoder is None:
            from iter_codex.embeddings.config import EncoderConfig

            encoder = Encoder(EncoderConfig())

        embedding = _embed(encoder, query)
    except EmbeddingBackendError as e:
        return f"{_EMBEDDING_UNAVAILABLE_MSG}\n\nDetail: {e}"
    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        return f"Error initializing search: {e}"

    try:
        # The rerank scores a pool larger than k so an answer embedding ranks
        # below k can still be lifted into the report.
        pool = max(k, RERANK_POOL)

        # Step 1: Vector search on code chunks
        chunk_ids, scores = _vector_search_code_chunks(
            gc,
            embedding,
            facility,
            pool,
            physics_domain=physics_domain,
            min_score=min_score,
            score_dimension=score_dimension,
        )

        # Step 1b: Text search for keyword matches, including reference hits
        text_chunks = _text_search_code_chunks(gc, query, facility, pool)
        text_chunks.extend(_reference_search_code_chunks(gc, query, facility, pool))

        # Step 1c: CodeExample-level vector search (find relevant examples by description)
        example_chunks = _vector_search_code_examples(gc, embedding, facility, pool)

        # Fuse the chunk vector, chunk text and code-example vector streams by
        # rank, then cut to the pool.
        fused = rrf_fuse([chunk_ids, text_chunks, example_chunks])
        chunk_ids = [cid for cid, _ in fused][:pool]
        scores = dict(fused)

        if not chunk_ids:
            facility_msg = f" at {facility}" if facility else ""
            return (
                f"No code examples found for '{query}'{facility_msg}. "
                "Try search_docs() or search_signals() instead."
            )

        # Step 2: Enrich with data references and directory context
        enriched = _enrich_code_chunks(gc, chunk_ids)

        # Step 3: rerank the pool and keep the top k for the report
        note: str | None = None
        if enriched:
            enriched, note = rerank_candidates(query, enriched)
            enriched = enriched[:k]

        report = format_code_report(enriched, scores)
        if note:
            report = f"{report}\n\n_{note}_"
        return report

    except ServiceUnavailable:
        return NEO4J_NOT_RUNNING_MSG
    except Exception as e:
        logger.exception("search_code failed")
        return f"Search error: {_neo4j_error_message(e)}"


def _vector_search_code_chunks(
    gc: GraphClient,
    embedding: list[float],
    facility: str | None,
    k: int,
    physics_domain: str | None = None,
    min_score: float | None = None,
    score_dimension: str | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Vector search on code_chunk_embedding index.

    Facility filtering is pushed inside SEARCH as an in-index pre-filter:
    ``code_chunk_embedding`` registers ``facility_id`` as an additional vector
    index property, so the ANN cut is taken over the facility's own chunks
    rather than over a global candidate set that a small facility's chunks
    would not survive. Optionally filters by FacilityPath physics domain and
    score dimensions, which stay as a post-filter over the returned chunks.
    """
    # Facility pre-filtering inside SEARCH removes the need to oversample to
    # let a small facility's chunks survive a global ANN cut.
    internal_k = max(k * 2, 50)
    params: dict[str, Any] = {"k": internal_k, "embedding": embedding, "limit": k}

    prefilter: list[str] = []
    if facility is not None:
        prefilter.append("cc.facility_id = $facility")
        params["facility"] = facility

    # Build optional path-level filter join for physics_domain/score
    path_join = ""
    if physics_domain or min_score is not None:
        path_parts: list[str] = []
        if physics_domain:
            path_parts.append("fp.physics_domain = $physics_domain")
            params["physics_domain"] = physics_domain
        if min_score is not None:
            dim = score_dimension or "score_composite"
            dim = "".join(c for c in dim if c.isalnum() or c == "_")
            path_parts.append(f"fp.{dim} >= $min_score")
            params["min_score"] = min_score
        path_where = " AND ".join(path_parts)
        path_join = (
            "WITH cc, score "
            "MATCH (cf:CodeFile {path: cc.source_file})-[:IN_DIRECTORY]->(fp:FacilityPath) "
            f"WHERE {path_where} "
        )

    search_block = build_vector_search(
        "code_chunk_embedding",
        "CodeChunk",
        prefilter_clauses=prefilter or None,
        k="$k",
        node_alias="cc",
    )
    cypher = (
        f"{search_block}\n"
        f"{path_join}"
        "RETURN cc.id AS id, score "
        "ORDER BY score DESC LIMIT $limit"
    )

    results = gc.query(cypher, **params)
    ids = [r["id"] for r in results]
    scores = {r["id"]: round(r["score"], 3) for r in results}
    return ids, scores


def _vector_search_code_examples(
    gc: GraphClient,
    embedding: list[float],
    facility: str | None,
    k: int,
) -> list[dict[str, Any]]:
    """Vector search on CodeExample descriptions, returning their chunk IDs.

    Searches the code_example_desc_embedding index and traverses to child
    CodeChunks, returning chunk IDs with scores inherited from the parent.
    The facility predicate renders inside SEARCH: ``code_example_desc_embedding``
    registers ``facility_id`` as an additional vector index property, so the
    ANN cut is taken over the facility's own examples. Returns empty on a
    missing or unavailable index; any other error surfaces.
    """
    try:
        params: dict[str, Any] = {"k": max(k, 20), "embedding": embedding}
        prefilter: list[str] = []
        if facility is not None:
            prefilter.append("ce.facility_id = $facility")
            params["facility"] = facility

        search_block = build_vector_search(
            "code_example_desc_embedding",
            "CodeExample",
            prefilter_clauses=prefilter or None,
            k="$k",
            node_alias="ce",
        )
        cypher = (
            f"{search_block}\n"
            "MATCH (ce)-[:HAS_CHUNK]->(cc:CodeChunk)\n"
            "RETURN cc.id AS id, score\n"
            "ORDER BY score DESC\n"
            "LIMIT $limit\n"
        )
        params["limit"] = k * 2
        return gc.query(cypher, **params)
    except (ClientError, DatabaseError):
        # The vector index may be absent or unavailable; return no examples
        # rather than failing the whole search. Any other exception is a
        # programming error and must surface rather than be absorbed here.
        return []


def _enrich_code_chunks(
    gc: GraphClient,
    chunk_ids: list[str],
) -> list[dict[str, Any]]:
    """Enrich code chunks with data references and directory context.

    Uses traversals that work with both current and migrated graph states:
    ``CodeExample -[:HAS_CHUNK]-> CodeChunk`` (the owning edge the chunk writer
    materialises, rendered by ``render_chunk_source``)
    ``CodeChunk -[:CONTAINS_REF]-> DataReference -[:RESOLVES_TO_NODE]-> SignalNode``
    ``DataReference -[:RESOLVES_TO_IMAS_PATH]-> IMASNode``
    ``CodeFile -[:IN_DIRECTORY]-> FacilityPath``
    """
    cypher = f"""
        UNWIND $chunk_ids AS cid
        MATCH (cc:CodeChunk {{id: cid}})
        {render_chunk_source("cc", "source_file")}
        OPTIONAL MATCH (cf:CodeFile {{path: cc.source_file}})
            WHERE cf.facility_id = cc.facility_id
        OPTIONAL MATCH (cc)-[:CONTAINS_REF]->(dr:DataReference)
        OPTIONAL MATCH (dr)-[:RESOLVES_TO_NODE]->(tn)
        OPTIONAL MATCH (dr)-[:RESOLVES_TO_IMAS_PATH]->(ip:IMASNode)
        OPTIONAL MATCH (dr)-[:RESOLVES_TO_FACILITY_SIGNAL]->(fs:FacilitySignal)
        OPTIONAL MATCH (cf)-[:IN_DIRECTORY]->(fp:FacilityPath)
        RETURN cc.id AS id, cc.text AS text,
               cc.function_name AS function_name,
               cc.language AS language,
               source_file,
               cf.id AS source_file_id,
               coalesce(ce.facility_id, cc.facility_id) AS facility_id,
               collect(DISTINCT {{type: dr.ref_type,
                       raw: CASE WHEN fs IS NULL THEN dr.raw_string
                            ELSE dr.raw_string + ' → signal: ' + fs.id END,
                       tree: tn.path, imas_path: ip.id}}) AS data_refs,
               fp.path AS directory, fp.description AS dir_description
    """
    return gc.query(cypher, chunk_ids=chunk_ids)


def _reference_search_code_chunks(
    gc: GraphClient, query: str, facility: str | None, k: int
) -> list[dict[str, Any]]:
    """Find code by literal EDAS category and signal name on linked references."""
    if not query.strip():
        return []
    return gc.query(
        """
        MATCH (cc:CodeChunk)-[:CONTAINS_REF]->(dr:DataReference)
        WHERE dr.ref_type STARTS WITH 'edas_'
          AND ($facility IS NULL OR cc.facility_id = $facility)
          AND all(part IN split(toLower(dr.raw_string), '/')
                  WHERE $query_lower CONTAINS part)
        RETURN DISTINCT cc.id AS id, 0.9 AS score
        LIMIT $limit
        """,
        facility=facility,
        query_lower=query.lower(),
        limit=k * 2,
    )


def _text_search_code_chunks(
    gc: GraphClient,
    query: str,
    facility: str | None,
    k: int,
) -> list[dict[str, Any]]:
    """Text-based search on code chunks by content and function name.

    Uses fulltext index for BM25 scoring when available, falls back to
    CONTAINS with hardcoded scores otherwise.
    """
    # Try fulltext index first (BM25 scoring)
    try:
        if facility is not None:
            cypher = """
                CALL db.index.fulltext.queryNodes('code_chunk_text', $search_query)
                YIELD node AS cc, score
                WHERE cc.facility_id = $facility
                RETURN cc.id AS id, score
                LIMIT $limit
            """
            results = gc.query(
                cypher, search_query=query, facility=facility, limit=k * 2
            )
        else:
            cypher = """
                CALL db.index.fulltext.queryNodes('code_chunk_text', $search_query)
                YIELD node AS cc, score
                RETURN cc.id AS id, score
                LIMIT $limit
            """
            results = gc.query(cypher, search_query=query, limit=k * 2)
        if results:
            return results
    except (ClientError, DatabaseError):
        # The fulltext index may be absent or unavailable; fall through to the
        # CONTAINS scan. Any other exception is a programming error and must
        # surface rather than be absorbed here.
        pass

    # Fallback: CONTAINS with fixed score
    query_lower = query.lower()
    params: dict[str, Any] = {"query_lower": query_lower, "limit": k * 2}

    if facility is not None:
        cypher = """
            MATCH (cc:CodeChunk)
            WHERE cc.facility_id = $facility
              AND (
                toLower(cc.text) CONTAINS $query_lower
                OR toLower(cc.function_name) CONTAINS $query_lower
              )
            RETURN cc.id AS id, 0.5 AS score
            LIMIT $limit
        """
        params["facility"] = facility
    else:
        cypher = """
            MATCH (cc:CodeChunk)
            WHERE toLower(cc.text) CONTAINS $query_lower
               OR toLower(cc.function_name) CONTAINS $query_lower
            RETURN cc.id AS id, 0.5 AS score
            LIMIT $limit
        """

    return gc.query(cypher, **params)
