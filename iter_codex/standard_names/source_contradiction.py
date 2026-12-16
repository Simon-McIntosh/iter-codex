"""Judge a Data Dictionary source using its authored documentation and metadata.

Generated descriptions are enrichment, so they cannot contradict the source.
The seat compares the final stored quantity with its declared unit and with
other explicit definitions in the documentation. Intermediate integrals,
normalisations and documented sign conventions are interpreted before that
comparison. Empty reads are counted by the pool processor.

Model, threshold, question digest and gate mode are measured together. An
unmeasured pairing is refused. In enforcing mode a contradictory source is
skipped before composition; report-only mode records the same probability and
typed reason in the run census while retaining the source.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from iter_codex.discovery.base.judgment import decide_batch
from iter_codex.graph.dd_domain_classifier import SERVICE_TAG
from iter_codex.settings import get_model, get_sn_source_contradiction_threshold
from iter_codex.standard_names.name_reading import (
    SeatCalibration,
    SeatCalibrationMismatch,
)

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
SOURCE_TEXT_FIELDS = ("declared_unit", "value_type", "documentation")

#: The instructions the seat is asked. They are the question's constant half,
#: and the digest below covers them, so an edited instruction is a different
#: question and the bar fitted on the old text no longer applies.
INSTRUCTIONS = "Read one Data Dictionary source using only its documentation, declared unit and value type. There is no authored description field; its absence is not an error. Decide whether this same stored value is explicitly assigned DIFFERENT, incompatible physical quantities: either its declared unit contradicts a quantity the documentation assigns to it, or two clauses in its documentation assign mutually incompatible quantities or definitions to that value. Judge the final stored quantity, not an intermediate input or operation. A unit repeated in prose is not a contradiction. A line integral, a chord or flux-surface average, a normalised value, or a local value reconstructed from integrals is sound when its final unit matches that final quantity. Do not confuse an integral with a length-normalised integral: division by chord length restores local density units. Different intermediate units are not a conflict. Documented signs and orientation conventions do not make a quantity contradict itself. A physical trend, a reference zero, an approximate interpretation, missing prose, and an absent description do not introduce a second incompatible quantity. Use only explicit claims; do not infer a defect from an unusual modelling choice. Read extrema and aggregation definitions literally: a value explicitly defined both as the maximum and as a lower bound is contradictory; a value explicitly defined both as a peak and as the average is contradictory. A density recovered by inverting line integrals remains a density, and an average of chord averages remains an average. An elapsed time measured from pulse start is a valid time convention."


#: What each answer means, shown to the seat beside the instructions. They are
#: part of the question as surely as the instructions are, so the digest covers
#: them too: an edited criterion is a different question.
CRITERIA = {
    "contradictory": "The DD-authored documentation explicitly assigns incompatible quantities to this same stored value, or assigns it a physical quantity incompatible with its declared unit.",
    "sound": "The DD-authored documentation and declared unit describe the same quantity, including compatible integrals, averages, normalisations, sign conventions, or unit restatements; no explicit incompatible claim is present.",
}


@lru_cache(maxsize=1)
def question_sha256() -> str:
    """The digest of the question the seat answers: its name, text and criteria."""
    body = (
        f"{QUESTION}\n{INSTRUCTIONS}\n"
        + json.dumps(CRITERIA, sort_keys=True, ensure_ascii=False)
        + "\n"
        + json.dumps(list(SOURCE_TEXT_FIELDS))
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


#: The source-text seat's calibration: the model, and the bar fitted for it on
#: labelled contradictory and sound sources at this question digest. The bar is
#: the lowest probability at which at most one in twenty sound sources is
#: refused. A bar answers one question of one model, so a pair that differs in
#: either half from this record is refused rather than run. The reading behind
#: the bar is docs/evidence/fragments/sn-full-dd-continuation/
#: gate-and-leftovers-repaired.json.
SOURCE_CONTRADICTION_SEAT = SeatCalibration(
    model="typesafe/jev-1.14",
    threshold=0.14,
    rules_version="question-at-c31b8f1b2673",
    question_sha256="c31b8f1b267320641302071b9b2c3a97d42224522475c10ac509d7f8b566248b",
)

SOURCE_CONTRADICTION_MODE = "enforce"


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
    from iter_codex.settings import _get_section

    configured_digest = _get_section(SEAT).get(
        "question-sha256", SOURCE_CONTRADICTION_SEAT.question_sha256
    )
    if (
        question_sha256() != SOURCE_CONTRADICTION_SEAT.question_sha256
        or configured_digest != SOURCE_CONTRADICTION_SEAT.question_sha256
    ):
        raise SeatCalibrationMismatch(
            "the source-text question has no matching calibration"
        )
    return SOURCE_CONTRADICTION_SEAT.for_pairing(resolved_model, resolved_threshold)


def source_contradiction_mode() -> str:
    """Use only the gate mode supported by the independent validation reading."""
    from iter_codex.settings import _get_section

    mode = _get_section(SEAT).get("mode", SOURCE_CONTRADICTION_MODE)
    if mode != SOURCE_CONTRADICTION_MODE:
        raise SeatCalibrationMismatch(
            "the source-text gate mode has no matching validation"
        )
    return mode


def screen(description: str, documentation: str, unit: str | None = None) -> bool:
    """Whether a source's own text carries prose for the seat to read.

    The screen is a cost bound, not a judgment, and it is drawn where the text
    stops existing rather than where it stops naming a unit: a source with no
    documentation has nothing to contradict, and every other
    source is read by the measured seat. Texts are deduplicated on their whole
    content before the seat is asked, so the bound holds one call per distinct
    text rather than one per node.
    """
    return bool((documentation or "").strip())


def build_state(source: Mapping[str, Any]) -> dict[str, Any]:
    """The state one source's Choice is asked of: its path, unit and prose."""
    return {
        "declared_unit": str(source.get("unit") or "none"),
        "value_type": str(source.get("value_type") or "none"),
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
        try:
            probability = float(probability)
        except (TypeError, ValueError):
            probability = float("nan")
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            decisions.append(
                SourceTextDecision(
                    source_id=source_id,
                    probability=None,
                    contradictory=False,
                    model=seat.model,
                    decided_at=None,
                    undecided_reason="the source-text answer has no readable probability",
                )
            )
            continue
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
