"""Independent compose passes and source-local whole-rule selection."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from iter_codex.discovery.base.llm import LLMResult

if TYPE_CHECKING:
    from iter_codex.standard_names.budget import BudgetLease


class ComposeSelectionResult(LLMResult):
    """A structured response with source-keyed selection audit records."""

    selections: dict[str, dict]

    def __init__(self, selections, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selections = selections


def composition_selection_record(output, source_id):
    """Serialize audit metadata without changing the model's candidate schema."""
    if isinstance(output, ComposeSelectionResult):
        return json.dumps(output.selections.get(source_id, {}))
    return json.dumps(
        {
            "passes_made": 1,
            "candidates_produced": 1,
            "candidate_count": 1,
            "candidate_order": 0,
            "probability": None,
            "mode": "single",
        }
    )


async def compose_candidate_selection(
    call,
    items,
    *,
    lease: BudgetLease | None = None,
    batch_id: str | None = None,
    phase: str = "generate_name",
    **kwargs,
):
    """Compose independent passes and read each source's candidates in order."""
    from iter_codex.settings import (
        get_model,
        get_sn_compose_candidate_count,
        get_sn_compose_selection,
    )
    from iter_codex.standard_names import name_reading

    mode = get_sn_compose_selection()
    count = get_sn_compose_candidate_count() if mode == "reader" else 1
    name_reading.refuse_behind_adopted(name_reading.rules_version())
    if mode == "single":
        return await call(**kwargs)
    outputs = []
    reader_cost = 0.0
    try:
        for _ in range(count):
            outputs.append(await call(**kwargs))
        pools = {}
        for output in outputs:
            for candidate in output.parsed.candidates:
                pools.setdefault(candidate.source_id, []).append(candidate)
        sources = {item.get("path") or item.get("id"): item for item in items}
        chosen = []
        selections = {}
        for source_id, candidates in pools.items():
            probabilities = []
            source = sources.get(source_id, {})
            for candidate in candidates:
                try:
                    candidate_name = candidate.compose_name()
                except ValueError:
                    probabilities.append(None)
                    continue
                probability, cost = await asyncio.to_thread(
                    name_reading.ask_adopted,
                    {
                        "sn_id": candidate_name,
                        "unit": source.get("unit"),
                        "description": candidate.description,
                        "source_descriptions": [source.get("description") or ""],
                    },
                )
                reader_cost += cost
                if probability is None:
                    raise ValueError("Compose candidate reader returned no probability")
                probabilities.append(probability)
            readable = [
                i
                for i, probability in enumerate(probabilities)
                if probability is not None
            ]
            if readable:
                index = min(readable, key=lambda i: probabilities[i])
            else:
                # With no readable proposal, preserve the first pass's
                # disposition and let the existing grammar gate judge it.
                first_candidates = outputs[0].parsed.candidates
                first_candidate = next(
                    (c for c in first_candidates if c.source_id == source_id), None
                )
                if first_candidate is None:
                    continue
                index = next(
                    i for i, c in enumerate(candidates) if c is first_candidate
                )
            candidate = candidates[index]
            threshold = name_reading.adopted_threshold()
            # The reader's verdict decides the source, exactly as it does at
            # name review: the lowest probability is the closest candidate, but
            # if it is still at or above the bar the reader refuses every one of
            # them, and selecting the least bad would persist a name the same
            # reader rejects one stage later.
            refused = probabilities[index] is not None and (
                probabilities[index] >= threshold
            )
            selections[source_id] = {
                "passes_made": len(outputs),
                "candidates_produced": len(candidates),
                "candidate_count": len(candidates),
                "available_candidates": len(candidates),
                "probability": probabilities[index],
                "candidate_order": index,
                "candidate_probabilities": probabilities,
                "outcome": (
                    "refused_at_reader_bar"
                    if refused
                    else "selected"
                    if readable
                    else "single_fallback"
                ),
                "reader_seat": name_reading.ADOPTED_SEAT,
                "reader_model": get_model(name_reading.ADOPTED_SEAT),
                "threshold": threshold,
                "rules_version": name_reading.rules_version(),
                "mode": mode,
            }
            if refused:
                continue
            chosen.append(candidate)
        # A produced candidate owns its source's disposition. Sources with no
        # candidate retain the first pass's gap, skip or attachment outcome.
        first = outputs[0].parsed
        update = {"candidates": chosen}
        selected_sources = {candidate.source_id for candidate in chosen}
        for field in ("vocab_gaps", "attachments"):
            if hasattr(first, field):
                update[field] = [
                    entry
                    for entry in getattr(first, field)
                    if entry.source_id not in selected_sources
                ]
        if hasattr(first, "skipped"):
            update["skipped"] = [
                sid for sid in first.skipped if sid not in selected_sources
            ]
        result = first.model_copy(update=update)
        return ComposeSelectionResult(
            selections,
            result,
            sum(o.cost for o in outputs) + reader_cost,
            sum(o.tokens for o in outputs),
            **{
                key: sum(getattr(o, key, 0) for o in outputs)
                for key in (
                    "input_tokens",
                    "output_tokens",
                    "cache_read_tokens",
                    "cache_creation_tokens",
                )
            },
        )
    except BaseException:
        # Completed provider calls remain billable when selection is interrupted.
        # The caller separately settles telemetry from the call that raised.
        if lease is not None:
            from iter_codex.standard_names.budget import LLMCostEvent

            for output in outputs:
                lease.charge_event(
                    output.cost,
                    LLMCostEvent(
                        model=kwargs["model"],
                        tokens_in=output.input_tokens,
                        tokens_out=output.output_tokens,
                        tokens_cached_read=output.cache_read_tokens,
                        tokens_cached_write=output.cache_creation_tokens,
                        batch_id=batch_id,
                        phase=phase,
                    ),
                )
            if reader_cost:
                lease.charge_event(
                    reader_cost,
                    LLMCostEvent(
                        model=get_model(name_reading.ADOPTED_SEAT),
                        tokens_in=0,
                        tokens_out=0,
                        batch_id=batch_id,
                        phase=phase,
                    ),
                )
        raise
