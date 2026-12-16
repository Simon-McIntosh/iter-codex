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

A text is screened in only when it states a unit, which is the contradiction
class this seat owns: prose that names a unit, or two of them, and disagrees
with the declared unit or with itself. A text that names no unit is not this
seat's to judge and is not sent.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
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
    "names_a_unit",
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
    "itself when its prose states a unit that is not the unit the source "
    "declares, when it names two quantities the source cannot be at once, or "
    "when one clause states something another clause denies. A text that "
    "merely restates the same unit or the same meaning more than once does "
    "not contradict itself; repetition is not contradiction. Judge only what "
    "the text says about itself, not whether the quantity is well chosen, "
    "well named, or useful: a poorly written but consistent text is sound."
)


@lru_cache(maxsize=1)
def question_sha256() -> str:
    """The digest of the question the seat answers: its name and its text."""
    body = f"{QUESTION}\n{INSTRUCTIONS}"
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
    threshold=0.21,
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


#: The unit words a documentation string uses when it states a unit in prose.
#: The screen admits a text that states a unit at all, which is the class of
#: text this seat judges; a text that names none is not sent.
_UNIT_WORDS: tuple[str, ...] = (
    "ampere",
    "angstrom",
    "bar",
    "becquerel",
    "candela",
    "coulomb",
    "cubic metre",
    "cubic meter",
    "degree",
    "electron volt",
    "farad",
    "gram",
    "gray",
    "henry",
    "hertz",
    "joule",
    "kelvin",
    "kilogram",
    "katal",
    "litre",
    "liter",
    "lumen",
    "lux",
    "metre",
    "meter",
    "mole",
    "newton",
    "ohm",
    "pascal",
    "percent",
    "radian",
    "second",
    "siemens",
    "square metre",
    "square meter",
    "steradian",
    "tesla",
    "volt",
    "watt",
    "weber",
)

#: A compact unit expression as it appears written out, e.g. ``m^-3``,
#: ``kg.m^-3``, ``Wb``, ``eV``, ``keV``, ``m/s``, ``A.m^-2``. A bare word is
#: not a unit token, so ordinary prose does not pass the screen; a token needs
#: an exponent, a division, or an unambiguous unit symbol.
_UNIT_TOKEN = re.compile(
    r"[A-Za-z]{1,4}\^-?\d+"  # m^-3, s^-1
    r"|[A-Za-z]{1,4}/[A-Za-z]{1,4}"  # m/s, Wb/m
    r"|[A-Za-z]{1,4}\.[A-Za-z]{1,4}"  # A.m, kg.m
    r"|\b(?:[kMGmunpµ]?eV|[kMGmunpµ]?Hz|[kMGmunpµ]?Wb|Pa|rad|sr|mol|cd)\b"
)


#: A unit word as prose writes it: a whole word, optionally carrying an SI
#: prefix and a plural. It is matched on word boundaries, because a bare
#: substring test reads "lux" inside "flux" and "bar" inside "barrier" — and
#: every text that says "flux" then takes a model call.
_UNIT_WORD = re.compile(
    r"\b(?:"
    r"(?:yocto|zepto|atto|femto|pico|nano|micro|milli|centi|deci|deca|hecto"
    r"|kilo|mega|giga|tera|peta|exa)?"
    r"(?:" + "|".join(re.escape(word) for word in _UNIT_WORDS) + r")"
    r"(?:s|es)?"
    r")\b",
    re.IGNORECASE,
)


def names_a_unit(text: str) -> bool:
    """Whether a source's prose states a unit at all.

    The screen is a cost bound, not a judgment: it decides which texts are
    sent to the measured seat, and it admits every text that states a unit so
    the seat, not the screen, decides what is contradictory.
    """
    if _UNIT_WORD.search(text):
        return True
    return bool(_UNIT_TOKEN.search(text))


def screen(description: str, documentation: str, unit: str | None = None) -> bool:
    """Whether a source's own text is one this seat judges.

    A source is judged when its prose states a unit, or when it names the unit
    it declares, which is the shortest form of the same statement.
    """
    text = f"{description or ''} {documentation or ''}"
    if names_a_unit(text):
        return True
    declared = (unit or "").strip()
    if not declared or declared == "1":
        return False
    return bool(re.search(rf"(?<![\w^]){re.escape(declared)}(?![\w^])", text))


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
            "criteria": {
                CONTRADICTORY: (
                    "The source's own text contradicts itself: its prose states "
                    "a unit other than the declared one, or two clauses state "
                    "what cannot both be true of one quantity."
                ),
                SOUND: (
                    "The source's text is consistent with itself: it may be "
                    "terse, repetitive, or state its unit more than once, but "
                    "nothing it says denies anything else it says."
                ),
            },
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
