"""Read a Data Dictionary source's own text for a contradiction inside it.

A source path carries a declared unit and free prose: its description and its
documentation. Nothing above the source checks the two against each other, so
a path whose documentation states one quantity and whose metadata states
another is qualified, composed, reviewed and accepted like any other. The
pilot measured that: a planted path documented in kilograms per cubic metre
with an ``m^-3`` unit was accepted as a density name at 0.968.

This module is the measured judgment that keeps such a source out. It asks a
decisions-endpoint Choice one question of one source's text — does the text
contradict itself — and returns the probability the endpoint puts on
``contradictory``. :func:`decide_source_texts` answers many sources in one
batch, so a run pays one call per distinct text it screens in rather than one
per node.

The seat is measured, not asserted: its model and the bar it must clear live
in ``[tool.iter-codex.sn-source-contradiction]`` and are one record with the
bar fitted on labelled contradictory and sound sources. A pairing of a model
with a bar from a different fit is refused rather than run.

A contradiction takes more than one shape, and the seat's instructions name
them: prose that states a quantity the declared unit does not belong to, two
clauses that state what cannot both be true of one quantity, and one clause
denying another. The instructions also exclude two readings that are not
contradictions: a unit restated, and an integrated or averaged form of the
quantity stated in that form's own unit, which is what a chord integral or a
flux-surface average of a local quantity looks like. A screen that sent only
texts naming a unit would withhold most contradictions — on the labelled
population it withheld seventeen of thirty measured contradictions, every one
of which the seat refuses when it is shown them — so the only text not sent is
one with no prose at all, where there is nothing to read.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from iter_codex.discovery.base.judgment import decide_batch
from iter_codex.graph.dd_domain_classifier import SERVICE_TAG
from iter_codex.settings import get_model, get_sn_source_contradiction_threshold
from iter_codex.standard_names.name_reading import SeatCalibration

__all__ = [
    "CONCURRENCY",
    "CONTRADICTORY",
    "INSTRUCTIONS",
    "QUESTION",
    "SEAT",
    "SOUND",
    "SOURCE_CONTRADICTION_SEAT",
    "SourceTextDecision",
    "build_question",
    "build_state",
    "decide_source_texts",
    "question_sha256",
    "screen",
    "source_contradiction_seat",
]

SEAT = "sn-source-contradiction"
QUESTION = "source_text"
CONCURRENCY = 8

CONTRADICTORY = "contradictory"
SOUND = "sound"

#: The instructions the seat is asked. They are the question's constant half,
#: and the digest below covers them, so an edited instruction is a different
#: question and the bar fitted on the old text no longer applies.
INSTRUCTIONS = (
    "The state is one Data Dictionary source: the path it is stored at, the "
    "unit it declares, and the description and documentation its author "
    "wrote. Decide whether that text contradicts itself. A text contradicts "
    "itself when its prose states a quantity that is not the quantity the "
    "declared unit belongs to, when it names two quantities the source cannot "
    "be at once, or when one clause states something another clause denies. "
    "A text that merely restates the same unit or the same meaning more than "
    "once does not contradict itself; repetition is not contradiction. A text "
    "that states a line-integrated, chord-averaged, flux-surface-averaged or "
    "otherwise integrated form of the quantity does not contradict itself "
    "either: such a form carries the unit of the integral or the average, and "
    "the prose is consistent as long as that unit is the one declared. Read "
    "the declared unit against what the prose says the quantity is, not "
    "against a differently scaled statement of the same quantity. Judge only "
    "what the text says about itself, not whether the quantity is well chosen, "
    "well named, or useful: a poorly written but consistent text is sound."
)


#: What each answer means, shown to the seat beside the instructions. They are
#: part of the question as surely as the instructions are, so the digest covers
#: them too: an edited criterion is a different question.
CRITERIA = {
    CONTRADICTORY: (
        "The source's own text contradicts itself: its prose states a quantity "
        "the declared unit does not belong to, or two clauses state what cannot "
        "both be true of one quantity."
    ),
    SOUND: (
        "The source's text is consistent with itself: it may be terse, "
        "repetitive, state its unit more than once, or state an integrated or "
        "averaged form of the quantity in that form's own unit, but nothing it "
        "says denies anything else it says."
    ),
}


@lru_cache(maxsize=1)
def question_sha256() -> str:
    """The digest of the question the seat answers: its name, text and criteria."""
    body = f"{QUESTION}\n{INSTRUCTIONS}\n" + json.dumps(
        CRITERIA, sort_keys=True, ensure_ascii=False
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


#: The source-text seat's calibration: the model, and the bar fitted for it on
#: labelled contradictory and sound sources at this question digest. The bar is
#: the lowest probability at which at most one in twenty sound sources is
#: refused. A bar answers one question of one model, so a pair that differs in
#: either half from this record is refused rather than run. The reading behind
#: the bar is docs/evidence/fragments/sn-full-dd-continuation/
#: faulted-seats-measured.json.
SOURCE_CONTRADICTION_SEAT = SeatCalibration(
    model="typesafe/jev-1.14",
    threshold=0.22,
    rules_version="question-at-" + question_sha256()[:12],
    question_sha256=question_sha256(),
)


def source_contradiction_seat(
    model: str | None = None, threshold: float | None = None
) -> SeatCalibration:
    """The source-text seat's model and bar, refusing a pair nobody measured.

    Both halves come from the seat's configuration: the model from ``get_model``
    and the bar from ``get_sn_source_contradiction_threshold``, each of which
    falls back to the settings default and honours an environment override. A
    pair that differs from the measured one is refused wherever it was set.
    """
    resolved_model = model if model is not None else get_model(SEAT)
    resolved_threshold = (
        threshold if threshold is not None else get_sn_source_contradiction_threshold()
    )
    return SOURCE_CONTRADICTION_SEAT.for_pairing(resolved_model, resolved_threshold)


def screen(description: str, documentation: str, unit: str | None = None) -> bool:
    """Whether a source's own text carries prose for the seat to read.

    The screen is a cost bound, not a judgment, and it is drawn where the text
    stops existing rather than where it stops naming a unit: a source with no
    description and no documentation has nothing to contradict, and every other
    source is read by the measured seat. Texts are deduplicated on their whole
    content before the seat is asked, so the bound holds one call per distinct
    text rather than one per node.
    """
    return bool((description or "").strip() or (documentation or "").strip())


def build_state(source: Mapping[str, Any]) -> dict[str, Any]:
    """The state one source's Choice is asked of: its path, unit and prose."""
    return {
        "path": str(source.get("path") or source.get("source_id") or ""),
        "declared_unit": str(source.get("unit") or "none"),
        "value_type": str(source.get("value_type") or "none"),
        "description": str(source.get("description") or ""),
        "documentation": str(source.get("documentation") or ""),
    }


def build_question() -> dict[str, Any]:
    """The Choice: whether the source's text contradicts itself."""
    return {
        QUESTION: {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "criteria": dict(CRITERIA),
        }
    }


@dataclass(frozen=True)
class SourceTextDecision:
    """One source's measured contradiction reading, or why it has none."""

    source_id: str
    probability: float | None
    contradictory: bool
    model: str | None
    decided_at: str | None
    undecided_reason: str | None = None


def _answer_of(result: Any) -> Mapping[str, Any] | None:
    if not result:
        return None
    answers = result[0] if isinstance(result, tuple | list) else result
    if isinstance(answers, Mapping):
        answer = answers.get(QUESTION)
        if isinstance(answer, Mapping):
            return answer
    return None


async def decide_source_texts(
    sources: Sequence[Mapping[str, Any]],
    *,
    model: str | None = None,
    threshold: float | None = None,
) -> tuple[list[SourceTextDecision], float]:
    """Read many sources' texts in one batch; return the decisions and the cost.

    A source whose call fails or carries no probability is undecided: it is
    reported with its reason and by itself never refuses a source.
    """
    seat = source_contradiction_seat(model, threshold)
    if not sources:
        return [], 0.0
    results, cost = await decide_batch(
        [build_state(source) for source in sources],
        build_question(),
        model=seat.model,
        service=SERVICE_TAG,
        concurrency=CONCURRENCY,
    )
    decisions: list[SourceTextDecision] = []
    for index, source in enumerate(sources):
        source_id = str(source.get("path") or source.get("source_id") or "")
        answer = _answer_of(results[index] if index < len(results) else None)
        if answer is None:
            decisions.append(
                SourceTextDecision(
                    source_id=source_id,
                    probability=None,
                    contradictory=False,
                    model=seat.model,
                    decided_at=None,
                    undecided_reason="the Jev call returned no answer",
                )
            )
            continue
        probabilities = answer.get("probabilities") or {}
        probability = probabilities.get(CONTRADICTORY)
        if probability is None:
            choice = answer.get("choice")
            probability = 1.0 if choice == CONTRADICTORY else 0.0
        probability = float(probability)
        decisions.append(
            SourceTextDecision(
                source_id=source_id,
                probability=probability,
                contradictory=probability >= seat.threshold,
                model=seat.model,
                decided_at=datetime.now(UTC).isoformat(),
            )
        )
    return decisions, cost


def decide_source_texts_for(
    sources: Sequence[Mapping[str, Any]],
    *,
    model: str | None = None,
    threshold: float | None = None,
) -> tuple[list[SourceTextDecision], float]:
    """Synchronous face of :func:`decide_source_texts`."""
    return asyncio.run(decide_source_texts(sources, model=model, threshold=threshold))


def contradicted_sources(
    decisions: Iterable[SourceTextDecision],
) -> dict[str, str]:
    """The reason each contradicted source is refused, keyed by source path."""
    return {
        decision.source_id: (
            f"the source's own text contradicts itself "
            f"(probability {decision.probability:.3f} at the fitted bar)"
        )
        for decision in decisions
        if decision.contradictory
    }
