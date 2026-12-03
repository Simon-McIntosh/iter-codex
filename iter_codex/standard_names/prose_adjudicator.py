"""Light-LLM adjudication of banned-prose grep flags.

The deterministic patterns in :mod:`prose_policy` are a cheap, deliberately
over-inclusive pre-filter: they flag any documentation containing a
compute-verb, typical-value, or padding phrase.  For the ``estimator_recipe``
class especially the grep cannot separate a genuine measurement/estimation
recipe (banned) from a legitimate mathematical definition, a
provenance/derivation among catalogued quantities, or a taxonomy
cross-reference (all allowed) — that is a semantic judgment, not a lexical one.
Successive regex narrowings either miss new surface forms or punch holes in the
genuine-recipe coverage, and good definitional docs *legitimately* use compute
verbs, so the class can never converge to zero by grep alone.

This module asks a light LLM to make that call on the handful of grep-flagged
docs per campaign batch.  The grep remains the cheap candidate selector; the
adjudicator decides whether a flagged refined doc *genuinely* reintroduced
banned prose, so the convergence gate halts on real regressions rather than on
correct definitional writing.  The adjudicator fails safe: on any error it
keeps the grep verdict (treats the flag as genuine), so a transient outage
surfaces as a visible halt, never a silent pass.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

#: Budget phase tag for gate adjudication spend.
_BUDGET_PHASE = "prose_adjudication"

# The adjudicator seat is configured in ``[tool.iter-codex.sn-prose-adjudicator]``
# (read via ``settings.get_model``).  It wants a light, well-calibrated
# discriminator that does NOT over-reject legitimate definitional prose, kept
# independent of the docs review quorum so it does not double-count a reviewer.


class ProseVerdict(BaseModel):
    """Adjudication of one grep-flagged doc."""

    genuine_banned: bool = Field(
        description=(
            "True only if the documentation genuinely contains banned prose "
            "(typical magnitudes, a measurement/estimation recipe, or narrative "
            "padding). False if the flagged phrases are legitimate definitional "
            "content: a mathematical definition or governing equation, a "
            "derivation/provenance among catalogued quantities, or a "
            "cross-reference to sibling/child standard names."
        )
    )
    reason: str = Field(description="One sentence justifying the verdict.")


_SYSTEM = """\
You adjudicate the documentation of IMAS plasma-physics *standard names* against \
a strict-normative policy.  Normative documentation states WHAT a quantity is — \
its definition, governing equation, scope/distinction from siblings, and sign \
convention.  It must NOT read like a measurement manual or a magnitude table.

You are given one standard name's documentation that a lexical pre-filter \
flagged for a possible policy violation.  Decide whether the flagged prose is a \
GENUINE violation or a FALSE POSITIVE on legitimate definitional writing.

GENUINE banned prose (genuine_banned = true):
- Typical magnitudes / ranges: "typically 1–10 keV", "on the order of 10^19", \
"ranges from X to Y".
- Estimator / measurement recipe — HOW the value is produced in practice from \
instruments, diagnostics, codes, fits, or reconstruction procedures: \
"in practice it is obtained from Thomson scattering", "computed from equilibrium \
reconstruction by fitting magnetic measurements", "estimated by applying \
surface-neutralization probabilities in plasma-facing-component modelling".
- Procedural padding: "it should be noted that", "note that", illustrative \
"for example, <formula/aside>" that adds no definitional content.

LEGITIMATE definitional writing (genuine_banned = false) — even when it uses a \
compute verb like "is obtained by", "is computed as", "is derived from":
- A mathematical DEFINITION or governing equation, including an integral/moment \
the quantity is defined by: "the current is obtained by integrating the current \
density over the cross-section: I = ∫ j dA".
- A definitional RELATION to another catalogued quantity: "the dimensional \
counterpart is obtained by omitting the 1/(n_ref T_ref) factor"; "the associated \
[ion particle flux at the wall](name:ion_particle_flux_at_wall) is obtained by \
omitting the kinetic-energy factor from the integrand".
- PROVENANCE / derivation stated against a catalogued quantity linked as \
[label](name:id): "derived from the local [hydrogen density](name:hydrogen_density)".
- TAXONOMY: "for example, [thermal power of breeder blanket]\
(name:thermal_power_of_breeder_blanket) denotes a thermal-load specialisation".

Key test for a compute verb: is it narrating an EXTERNAL measurement/estimation \
PROCEDURE (genuine), or stating a MATHEMATICAL identity/definition/relation among \
defined quantities (legitimate)?  When a defining equation or a [..](name:..) \
cross-reference carries the clause, it is definitional, not a recipe.

Judge the whole documentation, not only the flagged sentence.  Report \
genuine_banned=true if ANY genuine banned prose is present.\
"""


def _user_prompt(name: str, findings: dict[str, int], text: str) -> str:
    classes = ", ".join(k for k, v in findings.items() if v > 0) or "(unknown)"
    return (
        f"Standard name: {name}\n"
        f"Pre-filter flagged class(es): {classes}\n\n"
        f"Documentation (description + documentation):\n{text.strip()}\n\n"
        "Does this documentation genuinely contain banned prose?"
    )


class StyleVerdict(BaseModel):
    """One description's reading against the house-style rules."""

    verdict: str = Field(
        description=(
            "conforms or breaks. 'conforms' when the text follows every "
            "house-style rule; 'breaks' when it breaks one."
        )
    )
    rule: str = Field(
        default="",
        description="The house-style rule id the break names (HS-1..HS-4).",
    )
    quote: str = Field(
        default="", description="Words copied exactly from the text showing the break."
    )
    reason: str = Field(default="", description="One sentence justifying the verdict.")
    confidence: float = Field(
        default=0.5,
        description="Probability, 0 to 1, that the verdict is correct for this text.",
    )


STYLE_RULE_IDS = ("HS-1", "HS-2", "HS-3", "HS-4")

#: Exception names a transient endpoint failure raises, matched by name so the
#: reader needs neither client to import.
_TRANSIENT_ERRORS = frozenset(
    {
        "APITimeoutError",
        "APIConnectionError",
        "ConnectError",
        "ReadTimeout",
        "Timeout",
        "TimeoutError",
        "RateLimitError",
        "InternalServerError",
        "ServiceUnavailableError",
    }
)


def _transient(exc: BaseException) -> bool:
    return type(exc).__name__ in _TRANSIENT_ERRORS


def style_messages(
    name: str,
    description: str,
    documentation: str = "",
    *,
    rules_text: str | None = None,
) -> list[dict[str, str]]:
    """The two messages that put one description to the house-style question.

    The rules are rendered from the same versioned file the documentation
    stage loads, so a ruling cannot reach one consumer and miss the other.
    """
    from iter_codex.standard_names.prose_policy import house_style_system_prompt

    system = house_style_system_prompt() if rules_text is None else rules_text
    user = f"Standard name: {name}\n\nDescription:\n{(description or '').strip()}"
    documentation = (documentation or "").strip()
    if documentation:
        user += f"\n\nDocumentation:\n{documentation}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def validate_style_answer(answer: StyleVerdict, text: str) -> tuple[bool, str]:
    """Whether a model answer is grounded, and why not when it is not.

    A breaking verdict is taken only when it names one of the file's rules and
    quotes words copied from the text. Anything else is recorded and read as
    conforming at chance confidence, so a flag cannot rest on a paraphrase.
    """
    verdict = str(answer.verdict or "").strip().lower()
    if verdict in {"conform", "conforms"}:
        return True, ""
    if verdict not in {"break", "breaks"}:
        return False, f"unknown verdict {answer.verdict!r}"
    if str(answer.rule or "").strip() not in STYLE_RULE_IDS:
        return False, f"break names no house-style rule: {answer.rule!r}"
    quote = str(answer.quote or "").strip()
    if not quote:
        return False, "break quotes no words"
    if quote not in text:
        return False, f"quote is not copied from the text: {quote!r}"
    return True, ""


def style_probability(answer: StyleVerdict, *, grounded: bool) -> float:
    """The probability that the text breaks the house style.

    ``confidence`` is the probability the verdict is correct, so a conforming
    verdict contributes its complement. An ungrounded answer is chance.
    """
    if not grounded:
        return 0.5
    confidence = float(answer.confidence)
    if not 0.0 <= confidence <= 1.0:
        confidence = 0.5
    verdict = str(answer.verdict or "").strip().lower()
    if verdict in {"break", "breaks"}:
        return confidence
    return 1.0 - confidence


async def _read_style_one(
    model: str,
    name: str,
    description: str,
    documentation: str,
    *,
    reasoning_effort: str | None,
    service: str,
) -> dict[str, Any]:
    """Read one description; a refusal is a recorded refusal, never a guess."""
    from iter_codex.discovery.base.llm import (
        acall_llm_structured,
        ensure_model_prefix,
    )

    route = ensure_model_prefix(model)
    messages = style_messages(name, description, documentation)
    text = f"{description}\n\n{documentation}".strip()
    record: dict[str, Any] = {
        "name": name,
        "model": route,
        "cost_usd": 0.0,
        "refused": False,
        "grounded": True,
        "reason": "",
    }
    answer: StyleVerdict | None = None
    for attempt in range(3):
        try:
            out = await acall_llm_structured(
                model=route,
                messages=messages,
                response_model=StyleVerdict,
                service=service,
                reasoning_effort=reasoning_effort,
                max_retries=2,
            )
            answer, cost, _tokens = out
            record["cost_usd"] = float(cost or 0.0)
            break
        except Exception as exc:  # noqa: BLE001 — a refusal is evidence
            if attempt + 1 < 3 and _transient(exc):
                await asyncio.sleep(5.0 * (attempt + 1))
                continue
            record["refused"] = True
            record["reason"] = f"{type(exc).__name__}: {exc}"
            record["verdict"] = ""
            record["rule"] = ""
            record["quote"] = ""
            record["confidence"] = None
            record["probability"] = None
            return record
    assert answer is not None
    grounded, why = validate_style_answer(answer, text)
    record.update(
        {
            "verdict": str(answer.verdict or "").strip().lower(),
            "rule": str(answer.rule or "").strip(),
            "quote": str(answer.quote or "").strip(),
            "answer_reason": str(answer.reason or "").strip(),
            "confidence": float(answer.confidence),
            "grounded": grounded,
            "probability": style_probability(answer, grounded=grounded),
        }
    )
    if not grounded:
        record["reason"] = why
    return record


async def read_styles(
    items: Sequence[tuple[str, str, str]],
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    service: str = "standard-names",
    concurrency: int = 32,
    on_result: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Read many descriptions and return one record per item.

    *items* is ``(name, description, documentation)``. At most *concurrency*
    requests are in flight, and *on_result* is called as each record lands so
    a long census can be written incrementally and resumed.
    """
    from iter_codex.settings import get_model, get_reasoning_effort

    if model is None:
        model = get_model("sn-prose-adjudicator")
    if reasoning_effort is None:
        reasoning_effort = get_reasoning_effort("sn-prose-adjudicator", "low")
    limit = asyncio.Semaphore(max(1, concurrency))
    results: list[dict[str, Any]] = [{} for _ in items]

    async def _one(index: int, name: str, description: str, documentation: str):
        async with limit:
            record = await _read_style_one(
                model,
                name,
                description,
                documentation,
                reasoning_effort=reasoning_effort,
                service=service,
            )
        results[index] = record
        if on_result is not None:
            on_result(record)

    await asyncio.gather(
        *(
            _one(index, name, description, documentation)
            for index, (name, description, documentation) in enumerate(items)
        )
    )
    return results


def make_style_reader(
    model: str | None = None,
    *,
    reasoning_effort: str | None = None,
    service: str = "standard-names",
    concurrency: int = 32,
) -> Callable[[Sequence[tuple[str, str, str]]], list[dict[str, Any]]]:
    """Build a sync reader over ``(name, description, documentation)`` items."""

    def _read(items: Sequence[tuple[str, str, str]]) -> list[dict[str, Any]]:
        return asyncio.run(
            read_styles(
                items,
                model=model,
                reasoning_effort=reasoning_effort,
                service=service,
                concurrency=concurrency,
            )
            if items
            else _empty()
        )

    async def _empty() -> list[dict[str, Any]]:
        return []

    return _read


async def _adjudicate_one(
    model: str,
    name: str,
    text: str,
    findings: dict[str, int],
    *,
    reasoning_effort: str | None,
    service: str,
    budget_manager: Any | None = None,
) -> bool:
    """Return True if the doc genuinely reintroduced banned prose.

    Fails safe: any error keeps the grep verdict (genuine).  This gate runs
    inside a paid run, so when a budget is supplied each call reserves its
    priced exposure before dispatch and charges what it actually spent, making
    gate spend bounded and visible alongside the pipeline's own.
    """
    from iter_codex.discovery.base.llm import (
        acall_llm_structured,
        ensure_model_prefix,
    )
    from iter_codex.standard_names.budget import (
        LLMCostEvent,
        bind_attempt_exposure,
        charge_billable_exception,
        model_provider_exposure,
    )

    route = ensure_model_prefix(model)
    messages = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": _user_prompt(name, findings, text)},
    ]
    lease = None
    if budget_manager is not None:
        try:
            lease = budget_manager.reserve(
                model_provider_exposure(
                    route,
                    messages,
                    response_model=ProseVerdict,
                    provider_attempts=1,
                ),
                phase=_BUDGET_PHASE,
            )
        except Exception as exc:  # noqa: BLE001 — fail safe to a visible halt
            logger.warning(
                "prose adjudicator could not price %s (%s); keeping grep verdict",
                name,
                exc,
            )
            return True
        if lease is None:
            logger.warning(
                "prose adjudicator has no fundable budget for %s; "
                "keeping grep verdict (genuine)",
                name,
            )
            return True
    try:
        try:
            llm_out = await acall_llm_structured(
                model=route,
                messages=messages,
                response_model=ProseVerdict,
                service=service,
                reasoning_effort=reasoning_effort,
                max_retries=2,
                before_attempt=bind_attempt_exposure(
                    lease, route, messages, response_model=ProseVerdict
                ),
            )
        except Exception as exc:
            charge_billable_exception(
                lease,
                exc,
                model=route,
                sn_ids=(name,),
                phase=_BUDGET_PHASE,
                service=service,
            )
            raise
        verdict, _cost, _ = llm_out
        if lease is not None:
            lease.charge_event(
                float(_cost),
                LLMCostEvent(
                    model=route,
                    tokens_in=int(getattr(llm_out, "input_tokens", 0) or 0),
                    tokens_out=int(getattr(llm_out, "output_tokens", 0) or 0),
                    tokens_cached_read=int(
                        getattr(llm_out, "cache_read_tokens", 0) or 0
                    ),
                    tokens_cached_write=int(
                        getattr(llm_out, "cache_creation_tokens", 0) or 0
                    ),
                    sn_ids=(name,),
                    phase=_BUDGET_PHASE,
                    service=service,
                ),
            )
    except Exception as exc:  # noqa: BLE001 — fail safe to a visible halt
        logger.warning(
            "prose adjudicator failed on %s (%s); keeping grep verdict (genuine)",
            name,
            exc,
        )
        return True
    finally:
        if lease is not None:
            lease.release_unused()
    if not verdict.genuine_banned:
        logger.info(
            "prose adjudicator cleared %s as legitimate: %s", name, verdict.reason
        )
    return bool(verdict.genuine_banned)


def make_prose_adjudicator(
    model: str | None = None,
    *,
    reasoning_effort: str | None = None,
    service: str = "standard-names",
    cost_ceiling: float | None = None,
    run_id: str | None = None,
) -> Callable[[Sequence[tuple[str, str, dict[str, int]]]], list[bool]]:
    """Build a sync gate-adjudicator callable.

    The returned callable takes the grep-flagged ``(id, text, findings)`` tuples
    for a batch and returns a genuine-banned bool per item, adjudicating them
    concurrently with a light LLM.  Called from the synchronous campaign loop
    after a drain has completed, so it owns its event loop.

    ``model``/``reasoning_effort`` default to the ``sn-prose-adjudicator``
    pyproject seat when not supplied.

    ``cost_ceiling`` bounds what this gate may spend across one batch; each
    adjudication reserves before dispatch and charges what it spent, and with
    ``run_id`` the charges persist as ``LLMCost`` rows so gate spend is
    auditable rather than invisible.  Without a ceiling the gate runs
    unmetered, which is only appropriate outside a paid run.
    """
    from iter_codex.settings import get_model, get_reasoning_effort

    if model is None:
        model = get_model("sn-prose-adjudicator")
    if reasoning_effort is None:
        reasoning_effort = get_reasoning_effort("sn-prose-adjudicator", "low")

    def _adjudicate(
        flagged: Sequence[tuple[str, str, dict[str, int]]],
    ) -> list[bool]:
        if not flagged:
            return []

        async def _run() -> list[bool]:
            from iter_codex.standard_names.budget import BudgetManager

            manager = None
            if cost_ceiling is not None and cost_ceiling > 0:
                manager = BudgetManager(cost_ceiling, run_id=run_id)
                await manager.start()
            try:
                return await asyncio.gather(
                    *(
                        _adjudicate_one(
                            model,
                            sid,
                            text,
                            findings,
                            reasoning_effort=reasoning_effort,
                            service=service,
                            budget_manager=manager,
                        )
                        for sid, text, findings in flagged
                    )
                )
            finally:
                if manager is not None:
                    await manager.drain_pending()

        return asyncio.run(_run())

    return _adjudicate
