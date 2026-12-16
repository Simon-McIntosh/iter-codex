"""Documentation worker tasks and their explicit entrypoint collaborators."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from iter_codex.standard_names.budget import BudgetManager


async def process_refine_docs_batch(
    _worker_dependency,
    /,
    batch: list[dict[str, Any]],
    mgr: BudgetManager,
    stop_event: asyncio.Event,
    *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> int:
    """Process a batch of reviewed StandardNames for docs refinement.

    For each item in the batch:

    1. Read ``docs_chain_length``, decide model (escalation on final attempt).
    2. Render prompt with current docs, reviewer feedback, and chain history.
    3. Call LLM to produce refined docs (``RefinedDocs`` response model).
    4. Persist via ``persist_refined_docs`` — snapshots old docs into
       ``DocsRevision``, updates SN in-place, advances chain.
    5. On failure: release claims via ``release_refine_docs_failed_claims``.

    Returns count of items successfully processed.
    """
    _documentation_with_registry_form = _worker_dependency(
        "_documentation_with_registry_form"
    )
    _is_refine_docs_failure = _worker_dependency("_is_refine_docs_failure")
    bind_attempt_exposure = _worker_dependency("bind_attempt_exposure")
    charge_billable_exception = _worker_dependency("charge_billable_exception")
    model_provider_exposure = _worker_dependency("model_provider_exposure")
    normalize_description_text = _worker_dependency("normalize_description_text")
    import asyncio as _asyncio

    from iter_codex.discovery.base.llm import acall_llm_structured
    from iter_codex.llm.prompt_loader import render_prompt
    from iter_codex.settings import get_model, get_reasoning_effort
    from iter_codex.standard_names.budget import LLMCostEvent
    from iter_codex.standard_names.context import conventions_context_for
    from iter_codex.standard_names.defaults import (
        DEFAULT_ESCALATION_MODEL,
        DEFAULT_REFINE_ROTATIONS,
    )
    from iter_codex.standard_names.graph_store.graph_claim_release import (
        _mark_docs_exhausted,
    )
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        persist_refined_docs,
        release_refine_docs_failed_claims,
    )
    from iter_codex.standard_names.graph_store.graph_foundation import get_services
    from iter_codex.standard_names.models import RefinedDocs

    rotation_cap = DEFAULT_REFINE_ROTATIONS
    processed = 0

    for item in batch:
        if stop_event.is_set():
            break

        sn_id = item["id"]
        claim_token = item.get("claim_token") or ""
        docs_chain_length = item.get("docs_chain_length", 0) or 0
        docs_chain_history = item.get("docs_chain_history", [])

        # ── Escalation decision ───────────────────────────────────
        escalate = docs_chain_length >= rotation_cap - 1
        if escalate:
            model = DEFAULT_ESCALATION_MODEL
        else:
            # Dedicated refine seat — see the refine_name comment for why
            # refine owns its own model choice rather than sharing compose's.
            model = get_model("sn-refine")

        # ── Build prompt context ──────────────────────────────────
        prompt_context: dict[str, Any] = {
            "sn_name": sn_id,
            "description": item.get("description", ""),
            "documentation": item.get("documentation", ""),
            "kind": item.get("kind", "scalar"),
            "unit": item.get("unit", ""),
            "physics_domain": item.get("physics_domain", ""),
            "docs_chain_length": docs_chain_length,
            "docs_chain_history": docs_chain_history,
            "reviewer_score_docs": item.get("reviewer_score_docs"),
            "reviewer_comments_per_dim_docs": item.get(
                "reviewer_comments_per_dim_docs"
            ),
            "dd_paths": [],
            # Expert edit steering (iter-codex sn edit) — the refine_docs_user
            # template reads these as top-level context vars, not item.*,
            # because this prompt_context is a hand-built whitelist rather
            # than an `item` merge.
            "docs_hint": item.get("docs_hint"),
            "edit_reason": item.get("edit_reason"),
            "edit_origin": item.get("edit_origin"),
        }
        from iter_codex.standard_names.review.cascade import failed_check_instructions

        failed_checks = failed_check_instructions(item, "docs")
        if failed_checks:
            prompt_context["failed_checks"] = failed_checks
        prompt_context["conventions"] = conventions_context_for(sn_id)

        # The renderer installs each settled shared part verbatim and the
        # persistence gate refuses text that paraphrases or contradicts it, so
        # a refinement must be shown the exact sentences it has to write
        # around. Without them every rotation re-guesses the wording and can
        # only be refused, which spends the whole rotation budget and reaches
        # the escalation seat.
        from iter_codex.standard_names.docs_gates import fixed_shared_parts

        prompt_context["shared_parts"] = fixed_shared_parts(
            sn_id, prompt_context["conventions"]
        )

        # Best-effort DD path enrichment
        from iter_codex.standard_names.dd_resolutions import DDResolutionError

        try:
            from iter_codex.graph.client import GraphClient

            with GraphClient() as gc:
                dd_rows = gc.query(
                    """
                    MATCH (n)-[:HAS_STANDARD_NAME]->(sn:StandardName {id: $sn_id})
                    WHERE n:IMASNode
                    RETURN n.id AS path, n.ids AS ids,
                           n.unit AS unit,
                           n.documentation AS documentation,
                           n.description AS description
                    LIMIT 5
                    """,
                    sn_id=sn_id,
                )
                from iter_codex.settings import get_dd_version
                from iter_codex.standard_names.dd_resolutions import resolve_dd_rows

                raw_rows = [dict(row) for row in dd_rows]
                batch = resolve_dd_rows(raw_rows, dd_version=get_dd_version())
                if batch.refusals:
                    logger.warning(
                        "Refine context omitted %d changed DD fields: %s",
                        len(batch.refusals),
                        ", ".join(
                            f"{refusal.path}:{refusal.field.value}"
                            for refusal in batch.refusals
                        ),
                    )
                prompt_context["dd_paths"] = [
                    {
                        **raw_rows[resolved.row_index],
                        **resolved.context.as_pipeline_item(),
                    }
                    for resolved in batch.resolved
                ]
        except DDResolutionError:
            raise
        except Exception:
            logger.debug("refine_docs: DD path enrichment failed for %s", sn_id)

        # Parent-aware refine: inject children (origin='derived' only) so the
        # rewrite GENERALISES over them rather than re-hugging one child — the
        # parent-aware reviewer dock that routes single-child parents here is
        # for over-specialisation, which only children-grounding can fix.
        try:
            from iter_codex.graph.client import GraphClient as _GCRefKids
            from iter_codex.standard_names.defaults import (
                DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER as _PH_REF,
            )

            with _GCRefKids() as gc:
                krows = gc.query(
                    """
                    MATCH (p:StandardName {id: $sn_id}) WHERE p.origin = 'derived'
                    MATCH (c:StandardName)-[:HAS_PARENT]->(p)
                    WHERE NOT coalesce(c.name_stage, '') IN ['superseded', 'exhausted', 'contested']
                    WITH c ORDER BY c.id
                    RETURN c.id AS name,
                           CASE WHEN c.description = $ph THEN null
                                ELSE c.description END AS description,
                           c.unit AS unit, c.physics_domain AS physics_domain
                    LIMIT 12
                    """,
                    sn_id=sn_id,
                    ph=_PH_REF,
                )
                kids = [dict(r) for r in krows]
                if kids:
                    prompt_context["derived_children"] = kids
        except Exception:
            logger.debug("refine_docs: derived children fetch failed for %s", sn_id)

        # Sibling-family context so the rewrite converges on the family's
        # parallel documentation template rather than drifting further.
        try:
            from iter_codex.standard_names.context import fetch_sibling_family

            family = fetch_sibling_family(sn_id)
            if family and family.get("siblings"):
                prompt_context["sibling_family"] = family
        except Exception:
            logger.debug("refine_docs: sibling family fetch failed for %s", sn_id)

        # Locus-defining cross-link context, matching generated documentation.
        try:
            from iter_codex.standard_names.context import locus_context_for

            prompt_context["locus_context"] = locus_context_for(sn_id)
        except Exception:
            logger.debug("refine_docs: locus context fetch failed for %s", sn_id)

        try:
            user_prompt = render_prompt("sn/refine_docs_user", prompt_context)
        except Exception:
            logger.exception("refine_docs: prompt render failed for %s", sn_id)
            user_prompt = (
                f"Refine the documentation for standard name: {sn_id}\n"
                f"Current description: {item.get('description', '')}\n"
                f"Current documentation: {item.get('documentation', '')}\n"
                f"Reviewer feedback: {item.get('reviewer_comments_docs', '')}"
            )

        try:
            from iter_codex.standard_names.prose_policy import (
                house_style_version,
                refine_documentation_system_prompt,
            )

            system_prompt = refine_documentation_system_prompt(prompt_context)
            rules_version = house_style_version()
        except Exception:
            logger.debug("refine_docs: system prompt render failed for %s", sn_id)
            system_prompt = None
            rules_version = ""

        from iter_codex.standard_names.context_receipt import record_stage_receipt

        record_stage_receipt(
            "documentation",
            sn_id,
            prompt_context,
            prompt_text=f"{system_prompt or ''}\n\n{user_prompt}",
            rules_version=rules_version,
        )

        _messages = (
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            if system_prompt
            else [{"role": "user", "content": user_prompt}]
        )
        maximum_exposure = model_provider_exposure(
            model,
            _messages,
            response_model=RefinedDocs,
            provider_attempts=1,
        )
        from iter_codex.standard_names.budget import reserve_async

        lease = await reserve_async(mgr, maximum_exposure, phase="refine_docs")
        if lease is None:
            # The run's own spending ceiling refused the reservation: no
            # provider was called, so the name is not charged an attempt.
            from iter_codex.standard_names.pool_limits import (
                SPENDING_CEILING,
                return_unproduced_admission,
            )

            try:
                return_unproduced_admission(
                    sn_id=sn_id, pool="refine_docs", ending=SPENDING_CEILING
                )
            except Exception:
                logger.debug(
                    "refine_docs: could not return the unfunded admission for %s",
                    sn_id,
                    exc_info=True,
                )
            continue

        # ── LLM call ──────────────────────────────────────────────
        try:
            llm_out = await acall_llm_structured(
                model=model,
                messages=_messages,
                response_model=RefinedDocs,
                service="standard-names",
                reasoning_effort=get_reasoning_effort("sn-refine"),
                before_attempt=bind_attempt_exposure(
                    lease, model, _messages, response_model=RefinedDocs
                ),
            )

            result_obj, cost, _tokens = llm_out

            # Charge cost to lease
            if lease:
                _event = LLMCostEvent(
                    model=model,
                    tokens_in=getattr(llm_out, "input_tokens", 0) or 0,
                    tokens_out=getattr(llm_out, "output_tokens", 0) or 0,
                    tokens_cached_read=(getattr(llm_out, "cache_read_tokens", 0) or 0),
                    tokens_cached_write=(
                        getattr(llm_out, "cache_creation_tokens", 0) or 0
                    ),
                    sn_ids=(sn_id,),
                    phase="refine_docs",
                    service="standard-names",
                )
                lease.charge_event(cost, _event)

            # ── Persist ───────────────────────────────────────────
            # A refinement is written under the same settled shared wording as
            # a first draft: the description states the population, and text
            # that departs from a shared part is refused before it is stored.
            from iter_codex.standard_names.docs_gates import (
                description_with_population,
                refuse_altered_shared_parts as _refuse_altered_shared_parts,
            )

            refined_documentation = _documentation_with_registry_form(
                sn_id, result_obj.documentation, prompt_context["conventions"]
            )
            refined_description = description_with_population(
                sn_id, result_obj.description
            )
            _refuse_altered_shared_parts(
                sn_id,
                refined_documentation,
                prompt_context["conventions"],
                description=refined_description,
            )
            await _asyncio.to_thread(
                persist_refined_docs,
                sn_id=sn_id,
                claim_token=claim_token,
                description=normalize_description_text(refined_description),
                documentation=refined_documentation,
                model=model,
                current_description=item.get("description") or "",
                current_documentation=item.get("documentation") or "",
                current_model=item.get("docs_model"),
                current_generated_at=(
                    str(item["docs_generated_at"])
                    if item.get("docs_generated_at")
                    else None
                ),
                reviewer_score_to_snapshot=item.get("reviewer_score_docs"),
                reviewer_comments_to_snapshot=item.get("reviewer_comments_docs"),
                reviewer_comments_per_dim_to_snapshot=item.get(
                    "reviewer_comments_per_dim_docs"
                ),
                run_id=mgr.run_id,
            )
            processed += 1

            desc_preview = result_obj.description[:80]
            logger.info(
                "\033[35mrefine_docs\033[0m: %s — %s (chain=%d, model=%s)",
                sn_id,
                desc_preview,
                docs_chain_length + 1,
                model,
            )

            if on_event is not None:
                on_event(
                    {
                        "pool": "refine_docs",
                        "name": sn_id,
                        "description": result_obj.description,
                        "revision": docs_chain_length + 1,
                        "model": model,
                        "cost": cost,
                    }
                )

        except Exception as exc:
            charge_billable_exception(
                lease,
                exc,
                model=model,
                sn_ids=(sn_id,),
                phase="refine_docs",
            )
            from iter_codex.standard_names.pool_limits import (
                return_unproduced_attempt,
            )

            return_unproduced_attempt(sn_id=sn_id, pool="refine_docs", exc=exc)
            # A deterministic ``RefinedDocs`` validation failure (docs that
            # consistently violate the schema length bounds) is a NORMAL
            # failed-refine outcome, not a crash — the model keeps producing
            # the same invalid docs for this item.  Mark it exhausted instead
            # of reverting to 'reviewed', which would re-claim and re-charge it
            # on a paid model every cycle (an infinite paid loop).  Log such
            # failures at WARNING; only unexpected errors get ERROR + traceback.
            # A refusal of the settled shared wording is deterministic for a
            # given item: the same item is asked the same question on every
            # pass, so a model that contradicts the stored population
            # contradicts it again. Releasing the claim would return the name
            # to review and re-charge it on every pass, so it takes the same
            # terminal state a deterministic ``RefinedDocs`` failure takes.
            # A refusal raised by the writer above is imported here rather
            # than beside it: a failure raised before that import runs must not
            # read an unbound name and lose the release path.
            from iter_codex.standard_names.docs_gates import SharedPartAltered

            is_terminal = _is_refine_docs_failure(exc) or isinstance(
                exc, SharedPartAltered
            )
            if is_terminal:
                logger.warning(
                    "refine_docs failed (deterministic, marking exhausted) for %s: %s",
                    sn_id,
                    str(exc)[:200],
                )
            else:
                logger.exception("refine_docs failed for %s", sn_id)
            try:
                if is_terminal:
                    await _asyncio.to_thread(
                        _mark_docs_exhausted,
                        sn_id=sn_id,
                        token=claim_token,
                        error_msg=str(exc)[:500],
                        eligible_stage="refining",
                        tag="docs_refine_exhaust",
                        services=get_services(),
                    )
                else:
                    await _asyncio.to_thread(
                        release_refine_docs_failed_claims,
                        sn_ids=[sn_id],
                        claim_token=claim_token,
                    )
            except Exception:
                logger.debug(
                    "release/exhaust refine_docs also failed for %s",
                    sn_id,
                )
            if on_event is not None:
                on_event(
                    {
                        "pool": "refine_docs",
                        "name": sn_id,
                        "outcome": "refine_failed",
                        "model": model,
                        "cost": 0.0,
                    }
                )
        finally:
            # Always return the unused portion of the lease to the pool.
            # Without this the unspent remainder leaks every iteration and
            # the pool exhausts at ~25 % of cost_limit.
            if lease is not None:
                try:
                    lease.release_unused()
                except Exception:
                    pass

    return processed


async def process_embed_batch(
    _worker_dependency,
    /,
    items: list[dict[str, Any]],
    mgr: Any,
    stop_event: asyncio.Event,
    *,
    on_event: Callable | None = None,
) -> int:
    """Batch-embed StandardName nodes.

    No LLM cost — uses embedding server only.  Does not charge budget.
    """
    from iter_codex.embeddings.description import embed_descriptions_batch
    from iter_codex.standard_names.graph_store.graph_refinement import (
        _compute_embed_hash,
        persist_embed_batch,
    )

    if stop_event.is_set():
        return 0

    # Build embed texts
    for item in items:
        desc = item.get("description")
        sn_id = item["id"]
        item["_embed_text"] = f"{sn_id} — {desc}" if desc else sn_id
        item["embed_text_hash"] = _compute_embed_hash(sn_id, desc)

    # Batch embed (no LLM cost — uses embedding server)
    await asyncio.to_thread(embed_descriptions_batch, items, text_field="_embed_text")

    # Filter to those that got embeddings
    to_persist = [
        {
            "id": it["id"],
            "embedding": it["embedding"],
            "embed_text_hash": it["embed_text_hash"],
        }
        for it in items
        if it.get("embedding") is not None
    ]

    if to_persist:
        written = await asyncio.to_thread(persist_embed_batch, to_persist)
    else:
        written = 0

    # Emit events for display
    if on_event:
        for it in to_persist:
            on_event(
                {
                    "pool": "embed_name",
                    "name": it["id"],
                }
            )

    return written
