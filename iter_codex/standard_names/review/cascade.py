"""Calibrated Jev review routes with a default-off deciding mode.

Cutoffs match the panel's calibration acceptance rate before the docs veto.
The decision score is piecewise linear through (0, 0), (cutoff, min_score)
and (1, 1); it is an operating-score mapping, not an acceptance probability.
A contradiction routes a document to refine, caps its decision score at the
float immediately below the consumer threshold, and raises a documentation
review hold naming the failed check. The same mapping handles explicit consumer min_score values.
Thresholds and name-score weights are fitted on frozen calibration judgments.
Every Jev judgment is stored as a noncanonical review with no scalar score;
the explicit deciding switch makes it the decision, and an item Jev could not
judge falls to the one chat reviewer rather than to a quorum.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from iter_codex.standard_names.defaults import DEFAULT_MIN_SCORE
from iter_codex.standard_names.name_reading import (
    SeatCalibration,
    SeatCalibrationMismatch,
)

logger = logging.getLogger(__name__)
_THRESHOLDS = Path(__file__).with_name("cascade_thresholds.json")

# The hold kinds this module's checks raise. A deciding pass reconciles exactly
# these on the name it judged, so a failure it no longer reports stops holding
# the document without this module asserting anything about another check's
# holds.
ROUTE_HOLD_KINDS = frozenset({"cascade_contradiction"})

# The axis those kinds sit on. The checks that raise them run on this axis
# alone: a pass deciding a different axis carries no verdict about them, so it
# neither raises nor clears one. Without that, a name-axis pass — whose route
# carries no holds and therefore nothing to re-raise — reads as a pass that
# found none and clears an open documentation contradiction.
ROUTE_HOLD_AXIS = "docs"

# The check id a reader refusal is recorded under. The whole-rule reader
# answers one question over the whole rules text rather than the taxonomy's
# per-rule questions, so its refusal is its own named failure: the route
# carries it, the persisted mirror hands it to the refiner as the reason for
# the round, and no taxonomy entry is claimed to have failed on its behalf.
READER_REFUSAL_CHECK = "whole_rule_break"

#: The prefix a per-rule attributed rule's check id carries. A rule the
#: per-rule reader attributes to a refused name is recorded as ``rule:NR-5``,
#: so the id cannot collide with a taxonomy check id and refine renders the
#: rule's own identity, text and probability.
RULE_CHECK_PREFIX = "rule:"


def _rule_reason(
    item: Mapping[str, Any], check_id: str, detail: Mapping[str, Any]
) -> str:
    """One line of evidence for an attributed rule, drawn from the name and its
    record, with the probability the rule was attributed at."""
    rule_id = check_id[len(RULE_CHECK_PREFIX) :]
    probability = detail.get("probability")
    cutoff = detail.get("cutoff")
    version = detail.get("rules_version")
    name = str(item.get("id", ""))
    record = str(
        item.get("description")
        or item.get("definition")
        or item.get("documentation")
        or ""
    ).strip()
    sentence = re.split(r"(?<=[.;])\s", record, maxsplit=1)[0][:160]
    line = f"name `{name}` with its record `{sentence}`"
    if isinstance(probability, int | float):
        line += f" gives rule {rule_id} a break probability {float(probability):.4f}"
    else:
        line += f" is attributed rule {rule_id}"
    if isinstance(cutoff, int | float):
        line += f" at or above {float(cutoff):.4f}"
    if version:
        line += f" (rules {version})"
    return line


@dataclass(frozen=True)
class CascadeRoute:
    route: str
    probability: float | None
    failed_checks: tuple[str, ...] = ()
    scores: Mapping[str, float] = field(default_factory=dict)
    check_details: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    raw_scores: Mapping[str, float] = field(default_factory=dict)

    selected_score: float | None = None
    decision_score: float | None = None
    holds: tuple[Mapping[str, str], ...] = ()

    @property
    def total(self) -> float | None:
        return (
            sum(self.scores.values()) / (20 * len(self.scores)) if self.scores else None
        )


@lru_cache(maxsize=2)
def _rubric_check_dimensions(axis: str) -> dict[str, str]:
    from iter_codex.standard_names.review.checks import load_review_checks

    return {
        check.id: check.dimension
        for check in load_review_checks()[0]
        if check.axis == axis
    }


def rubric_features(
    axis: str, judgment: Mapping[str, Any]
) -> dict[str, dict[str, float]]:
    """Keep category quality and check compliance in the dimension they dock."""
    from iter_codex.standard_names.review.checks import (
        DOCS_DIMENSIONS,
        NAME_DIMENSIONS,
    )
    from iter_codex.standard_names.review.jev_review import (
        _DIMENSION_LEVELS,
        _DOCS_DIMENSION_CRITERIA,
    )

    dimensions = NAME_DIMENSIONS if axis == "name" else DOCS_DIMENSIONS
    levels = _DIMENSION_LEVELS if axis == "name" else _DOCS_DIMENSION_CRITERIA
    features = {dimension: {} for dimension in sorted(dimensions)}
    for dimension in features:
        answer = judgment.get("categories", {}).get(dimension)
        if answer is not None and dimension in levels:
            categories = list(levels[dimension])
            probabilities = answer.get("probabilities", {})
            features[dimension]["category"] = sum(
                float(probabilities.get(level, 0.0)) * (1 - i / (len(categories) - 1))
                for i, level in enumerate(categories)
            )
    for check_id, dimension in _rubric_check_dimensions(axis).items():
        record = judgment.get("checks", {}).get(check_id)
        if record and record.get("answered"):
            probability = _failure_probability(record)
            if probability is not None:
                features[dimension][check_id] = 1 - probability
    return features


def rubric_scores(
    axis: str, judgment: Mapping[str, Any], fit: Mapping[str, Any]
) -> dict[str, float]:
    """Evaluate the fitted monotone dimension models on the 0-to-20 scale."""
    features = rubric_features(axis, judgment)
    scores = {}
    for dimension, model in fit["dimensions"].items():
        values = features[dimension]
        if any(key not in values for key in model["weights"]):
            raise ValueError(f"incomplete rubric answers for {dimension}")
        linear = (
            model["intercept"]
            + fit["offset"]
            + sum(
                coefficient * values[key]
                for key, coefficient in model["weights"].items()
            )
        )
        scores[dimension] = 20 / (1 + math.exp(-max(-50.0, min(50.0, linear))))
    return scores


@lru_cache(maxsize=1)
def _calibration() -> dict[str, Any]:
    return json.loads(_THRESHOLDS.read_text())


@lru_cache(maxsize=1)
def _carried_cutoffs() -> dict[str, Any]:
    """The artifact's carried cutoffs, read apart from the fitted thresholds.

    A caller that plants a synthetic calibration replaces the fitted block; the
    carried cutoffs are not part of that block, so they are read from the
    committed artifact either way.
    """
    cutoffs = json.loads(_THRESHOLDS.read_text()).get("cutoffs", {})
    if not isinstance(cutoffs, dict):
        raise ValueError("the review calibration artifact carries no cutoffs block")
    return cutoffs


def policy_value(key: str) -> float:
    """A cutoff the artifact carries but no labelled set fitted.

    The check-failure and contradiction-veto cutoffs decide a route without a
    measured bar behind them. They live in the artifact beside the fitted
    thresholds so one file states every value a route compares against, and a
    key the artifact does not carry is refused rather than defaulted, so a new
    cutoff cannot reach a decision without being recorded with its provenance.
    """
    entry = _carried_cutoffs().get(key)
    if not isinstance(entry, Mapping) or "value" not in entry:
        raise ValueError(f"the review calibration artifact carries no cutoff {key!r}")
    return float(entry["value"])


DECIDING_AXES = ("name", "docs")
"""The review axes the deciding switch may name."""


def deciding_enabled(axis: str) -> bool:
    """Whether Jev decides *axis*; absent means shadow mode for both axes.

    ``[sn-review].cascade-deciding`` accepts ``true`` (both axes), ``false``
    (neither) or a list of axes drawn from ``name`` and ``docs`` (Jev decides
    those, the chat reviewer keeps the rest). Any other value is refused, so a
    typo cannot silently leave an axis deciding or falling back.
    """
    from iter_codex.settings import _get_section

    value = _get_section("sn-review").get("cascade-deciding", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)) and all(
        isinstance(axis_name, str) for axis_name in value
    ):
        unknown = [name for name in value if name not in (DECIDING_AXES)]
        if unknown:
            raise ValueError(
                "[sn-review].cascade-deciding names unknown review "
                f"axes {unknown}; accepted values are true, false or a list "
                f"drawn from {list(DECIDING_AXES)}"
            )
        return axis in value
    raise ValueError(
        "[sn-review].cascade-deciding must be a boolean or a list of axes "
        f"drawn from {list(DECIDING_AXES)}"
    )


def _failure_probability(record: Mapping[str, Any]) -> float | None:
    """The check's failure probability, or ``None`` when the record carries none.

    A missing or null probability is not a zero: the check was not scored, so it
    names no failure and no threshold is compared against it.
    """
    value = record.get("failure_probability")
    return None if value is None else float(value)


def _route(
    axis: str,
    judgment: Mapping[str, Any],
    probability: float | None,
    *,
    min_score: float = DEFAULT_MIN_SCORE,
    thresholds: Mapping[str, Any] | None = None,
) -> CascadeRoute:
    thresholds = _calibration()[axis] if thresholds is None else thresholds
    if not 0 < min_score <= 1:
        raise ValueError("min_score must be in (0, 1]")
    scores = rubric_scores(axis, judgment, thresholds["rubric"])
    raw_scores = dict(scores)
    failed = []
    details = {}
    check_fail_cutoff = policy_value("check_fail_probability")

    for check_id, record in judgment.get("checks", {}).items():
        probability_failed = _failure_probability(record)
        if (
            record.get("answered")
            and probability_failed is not None
            and probability_failed >= check_fail_cutoff
        ):
            details[check_id] = {
                "probability": probability_failed,
                "cutoff": check_fail_cutoff,
                "evidence": record.get("audit_finding") or record.get("answer"),
                "criterion": "nonconforming check answer",
            }
    if axis == "docs" and judgment.get("contradiction_veto"):
        failed = tuple(sorted({*failed, "claim_contradicts_source"}))
        record = judgment.get("checks", {}).get("claim_contradicts_source", {})
        details["claim_contradicts_source"] = {
            "probability": max(
                (
                    float(answer.get("probabilities", {}).get("contradicts", 0.0))
                    for answer in judgment.get("raw_claim_answers", [])
                    if answer is not None
                ),
                default=_failure_probability(record),
            ),
            "cutoff": policy_value("contradiction_veto_probability"),
            "criterion": "choice=contradicts or probability>=cutoff",
            "evidence": judgment.get("contradiction_reason") or record.get("answer"),
        }
    total = sum(scores.values()) / (20 * len(scores))
    selected = probability if thresholds["score_kind"] == "logistic" else total
    if selected is None:
        raise ValueError("a decided review requires the selected Jev score")
    mapped = map_decision_score(selected, thresholds["accept_threshold"], min_score)
    holds: tuple[Mapping[str, str], ...] = ()
    if "claim_contradicts_source" in failed:
        # A vetoed document never reads as acceptable: the mapped score is the
        # value a score-reading consumer compares against its own threshold, so
        # cap it at the float immediately below the consumer threshold. The
        # hold still records which checks failed; the cap only makes the score
        # agree with the refine route the veto already decided.
        mapped = min(mapped, math.nextafter(min_score, 0.0))
        detail = details.get("claim_contradicts_source", {})
        holds = (
            {
                "kind": "cascade_contradiction",
                "finding": str(
                    detail.get("evidence") or "claim contradicts its DD source"
                ),
                "evidence": "Jev contradiction veto on claim_contradicts_source",
                "raised_by": "jev-cascade",
            },
        )
    route = "refine" if (failed or mapped < min_score) else "accept"
    return CascadeRoute(
        route,
        probability,
        tuple(failed),
        scores,
        details,
        raw_scores,
        selected_score=selected,
        decision_score=mapped,
        holds=holds,
    )


def map_decision_score(
    score: float, cutoff: float, min_score: float = DEFAULT_MIN_SCORE
) -> float:
    """Map [0, cutoff, 1] to [0, min_score, 1], retaining the strict boundary.

    At an endpoint cutoff only its nonempty branch is used. Roundoff just below
    the cutoff is clamped to the preceding float so consumers cannot accept it.
    """
    if not (0 <= score <= 1 and 0 <= cutoff <= 1 and 0 < min_score <= 1):
        raise ValueError("score and cutoff must be in [0, 1]; min_score in (0, 1]")
    if score < cutoff:
        return min(min_score * score / cutoff, math.nextafter(min_score, 0.0))
    if score == cutoff:
        return min_score
    return min_score + (1 - min_score) * (score - cutoff) / (1 - cutoff)


def score_name_review(judgment: Mapping[str, Any]) -> float | None:
    """Apply the calibration-fit logistic to Jev question probabilities."""
    from iter_codex.standard_names.review.jev_review import _DIMENSION_LEVELS

    fit = _calibration()["name"]
    values: dict[str, float] = {}
    for key in fit["score_weights"]:
        kind, identifier = key.split(":", 1)
        if kind == "dimension":
            answer = judgment.get("categories", {}).get(identifier)
            accepted = _DIMENSION_LEVELS[identifier][0]
            if answer is None:
                return None
            values[key] = float(answer.get("probabilities", {}).get(accepted, 0.0))
        else:
            record = judgment.get("checks", {}).get(identifier)
            answer = record.get("answer") if record else None
            if answer is None:
                return None
            if "noul" in answer:
                values[key] = 1.0 - float(answer["noul"])
            else:
                question = record.get("question") or {}
                first_option = next(iter(question.get("criteria", {})), None)
                if first_option is None:
                    return None
                values[key] = float(
                    answer.get("probabilities", {}).get(first_option, 0.0)
                )
    linear = fit["score_intercept"] + sum(
        coefficient * values[key] for key, coefficient in fit["score_weights"].items()
    )
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, linear))))


def route_name(
    judgment: Mapping[str, Any],
    *,
    probability: float | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
) -> CascadeRoute:
    seat = name_route_seat(min_score=min_score)
    thresholds = {**_calibration()["name"], "accept_threshold": seat.threshold}
    return _route(
        "name",
        judgment,
        probability if probability is not None else score_name_review(judgment),
        min_score=min_score,
        thresholds=thresholds,
    )


#: The configuration section holding the docs route's model and bar.
DOCS_ROUTE_SECTION = "sn-cascade-docs"

#: The docs route's measured operating point. The route decides on the rubric
#: total, and the bar is the value at which its accept predicate (no check
#: failed and the mapped score clears the consumer minimum) maximises balanced
#: accuracy on the labelled calibration split: 216 coordinator-labelled
#: documents, 120 accepted at 0.556, 0.75 balanced accuracy. Read once on 184
#: held-out documents it settled 102 at 0.692 (recall 0.784, specificity 0.600,
#: precision 0.569), against 0.583 at the 95th percentile of shuffled-label
#: refits. The cutoff this replaced, 0.388, accepts 98.9 percent of the same
#: held-out documents at chance discrimination: it was fitted to a population
#: whose panel accepted 208 of 210. Sixty planted contradictions all route
#: refine with the contradiction check failed.
#:
#: The question identity is the digest of the review-check taxonomy the
#: documentation questions come from, so a bar survives only while those
#: questions do. The model, the bar and the digest are one measurement:
#: :func:`docs_route_seat` refuses any other pairing, and the section's model
#: must be the model the deciding pass actually calls.
DOCS_ROUTE_SEAT = SeatCalibration(
    model="typesafe/jev-1.14",
    threshold=0.7718623962205128,
    rules_version="checks-at-1c334b8688ed",
    question_sha256="1c334b8688ed31e4980564021f89a09a9d9366308849ceca8c0e2bf5112567e2",
)


@lru_cache(maxsize=1)
def checks_question_sha256() -> str:
    """Digest of the check taxonomy the cascade's questions are read from."""
    from iter_codex.standard_names.review.checks import CHECKS_PATH

    return hashlib.sha256(CHECKS_PATH.read_bytes()).hexdigest()


def docs_route_seat(
    model: str | None = None, threshold: float | None = None
) -> SeatCalibration:
    """The docs route's measured model and bar, refusing an unmeasured pair.

    The pair comes from the ``sn-cascade-docs`` section (or its environment
    override), so a configured change reaches this refusal instead of bypassing
    it. The judging model is checked too: the bar was fitted on the answers of
    the model the deciding pass calls, and configuring that pass differently
    leaves the bar measured against a reader that no longer answers.
    """
    from iter_codex.settings import get_model, get_sn_cascade_docs_threshold

    seat = DOCS_ROUTE_SEAT.for_pairing(
        model if model is not None else get_model(DOCS_ROUTE_SECTION),
        threshold if threshold is not None else get_sn_cascade_docs_threshold(),
    )
    judging = get_model("sn-judge")
    if seat.model != judging:
        raise SeatCalibrationMismatch(
            f"the docs route bar was fitted on {seat.model} and the deciding "
            f"pass calls {judging}; refit before deciding documentation"
        )
    live = checks_question_sha256()
    if live != seat.question_sha256:
        raise SeatCalibrationMismatch(
            "the review-check taxonomy changed since the docs route bar was "
            f"fitted (question {live[:12]} is not {seat.question_sha256[:12]}); "
            "refit before deciding documentation"
        )
    return seat


def route_docs(
    judgment: Mapping[str, Any],
    *,
    probability: float | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
) -> CascadeRoute:
    seat = docs_route_seat()
    thresholds = {**_calibration()["docs"], "accept_threshold": seat.threshold}
    return _route(
        "docs", judgment, probability, min_score=min_score, thresholds=thresholds
    )


#: The configuration section holding the name route's model and bar.
NAME_ROUTE_SECTION = "sn-cascade-name"

#: The name route's measured operating point. The route decides on the
#: calibrated name score (``score_kind`` logistic), and the bar is the value at
#: which its accept predicate (no check failed, score at or above the bar)
#: maximises balanced accuracy on the labelled calibration split: 372
#: coordinator-labelled names, 132 accepted at 0.355, 0.665 balanced accuracy.
#: Read once on 346 held-out names it settled 139 at 0.659 (recall 0.598,
#: specificity 0.720, precision 0.568), against 0.557 at the 95th percentile of
#: shuffled-label refits. The cutoff this replaced, 0.3245, settles 100 of the
#: same held-out names at 0.615: it buys specificity with recall. Sixty-three
#: planted names, each a real record judged under a name whose quantity term
#: contradicts its description, are refused 0 of 63, while the same records
#: under their own names are accepted 44 of 63.
#:
#: The question identity is the check taxonomy digest together with the naming
#: rules version the route reads at, so a bar survives only while both hold.
#: The model, the bar and the identity are one measurement:
#: :func:`name_route_seat` refuses any other pairing, and the section's model
#: must be the model the deciding pass actually calls.
NAME_ROUTE_SEAT = SeatCalibration(
    model="typesafe/jev-1.14",
    threshold=0.2298049561943956,
    rules_version="checks-at-1c334b8688ed-rules-3.16",
    question_sha256="1c334b8688ed31e4980564021f89a09a9d9366308849ceca8c0e2bf5112567e2",
)


def name_question_identity() -> str:
    """The name route's question: the check taxonomy at the live rules version."""
    from iter_codex.standard_names.name_reading import rules_version

    return "checks-at-" + checks_question_sha256()[:12] + "-rules-" + rules_version()


def name_route_seat(
    model: str | None = None,
    threshold: float | None = None,
    *,
    min_score: float | None = None,
) -> SeatCalibration:
    """The name route's measured model and bar, refusing an unmeasured pair.

    The pair comes from the ``sn-cascade-name`` section (or its environment
    override), so a configured change reaches this refusal instead of bypassing
    it. The judging model is checked too: the bar was fitted on the answers of
    the model the deciding pass calls, and configuring that pass differently
    leaves the bar measured against a reader that no longer answers. A naming
    rules version other than the one the bar was fitted at refuses the same
    way, because the question the route asks changed.
    """
    from iter_codex.settings import get_model, get_sn_cascade_name_threshold

    seat = NAME_ROUTE_SEAT.for_pairing(
        model if model is not None else get_model(NAME_ROUTE_SECTION),
        threshold if threshold is not None else get_sn_cascade_name_threshold(),
        min_score,
    )
    judging = get_model("sn-judge")
    if seat.model != judging:
        raise SeatCalibrationMismatch(
            "the name route bar was fitted on the answers of "
            f"{seat.model}, and the deciding pass calls {judging}; refit before "
            "deciding names"
        )
    live = name_question_identity()
    if live != seat.rules_version:
        raise SeatCalibrationMismatch(
            "the name route's question changed since the bar was fitted "
            f"({live} is not {seat.rules_version}); refit before deciding names"
        )
    return seat


def _judgment_payload(
    answers: Mapping[str, Any], route: CascadeRoute
) -> dict[str, dict]:
    payload: dict[str, dict] = {}
    for key, answer in answers.items():
        if not isinstance(answer, Mapping):
            continue
        entry = {
            "answer": answer.get("choice", answer.get("noul")),
            "probs": answer.get("probabilities", {"true": answer.get("noul")}),
            "confidence": answer.get("confidence"),
        }
        for extra in ("seat", "rules_version", "threshold"):
            if answer.get(extra) is not None:
                entry[extra] = answer[extra]
        payload[key] = entry
    payload["cascade:route"] = {
        "answer": route.route,
        "probs": {"acceptance": route.probability},
        "confidence": None,
    }
    return payload


def sync_route_holds(
    name_id: str, route: CascadeRoute, axis: str, *, graph: Any | None = None
) -> list[str]:
    """Reconcile the documentation holds a deciding route carries on its name.

    A veto reaches the graph as its own review hold as well as through the
    capped decision score, so the refusal is visible as a distinct dimension a
    triager can act on and can dismiss.

    The reconciliation runs in both directions on every deciding pass. A check the route
    still fails raises its hold; a check it no longer fails clears the hold
    previously raised for it. Without the second direction a resolved
    contradiction would keep the document held for the life of the name — the
    hold would outlive the finding that produced it.

    ``axis`` is the axis this pass decided. Only a pass on the axis these checks
    run on has a verdict about their holds, so any other axis returns without
    touching them: its route carries none of these holds, and an empty set of
    raised holds is what a pass that found nothing looks like.
    """
    if axis != ROUTE_HOLD_AXIS:
        return []

    from iter_codex.standard_names.review.holds import sync_holds

    return sync_holds(
        name_id, ROUTE_HOLD_AXIS, ROUTE_HOLD_KINDS, route.holds, graph=graph
    )


async def _store_route(
    item: Mapping[str, Any],
    axis: str,
    model: str,
    route: CascadeRoute,
    answers: Mapping[str, Any],
    cost: float,
    *,
    reason: str | None = None,
    deciding: bool = False,
) -> None:
    from iter_codex.standard_names.graph_store.graph_catalog import write_reviews
    from iter_codex.standard_names.review.pipeline import _build_review_record

    record = _build_review_record(
        dict(item),
        model=model,
        is_canonical=False,
        reviewed_at=datetime.now(UTC).isoformat(),
        judgment=_judgment_payload(answers, route),
        judgment_model=model,
        comments=json.dumps(
            {
                "route": route.route,
                "failed_checks": route.failed_checks,
                "rubric_total": route.total,
                "selected_score": route.selected_score,
                "decision_score": route.decision_score,
                "dimension_scores": dict(route.scores),
                "raw_dimension_scores": dict(route.raw_scores),
                "failed_check_details": _failed_check_instructions(route, item, axis),
                **({"failure_reason": reason} if reason is not None else {}),
            }
        ),
        cost_usd=cost,
    )
    record.update(
        review_axis=axis,
        review_group_id=record["id"],
        cycle_index=-1,
        resolution_role="shadow",
        resolution_method="cascade_route",
    )
    if deciding:
        # A deciding pass owns the score consumed by refinement and export.
        # Preserve its question answers alongside that scalar authority.
        record.update(
            is_canonical=True,
            score=route.decision_score,
            scores_json=json.dumps(dict(route.scores)),
            cycle_index=0,
            resolution_role="primary",
            resolution_method="jev_cascade_" + route.route,
        )
    written = await asyncio.to_thread(write_reviews, [record])
    if deciding and written == 0:
        raise RuntimeError("Deciding review did not persist its winning record")


async def _store_unjudged(
    item: Mapping[str, Any], axis: str, model: str, reason: str
) -> None:
    try:
        await _store_route(
            item, axis, model, CascadeRoute("unjudged", None), {}, 0.0, reason=reason
        )
    except Exception:
        logger.exception(
            "Jev unjudged record could not be stored for %s", item.get("id")
        )


def _chat_seat(models: Sequence[str]) -> list[str]:
    """The chat reviewer runs a single seat: the head of the configured chain."""
    return list(models)[:1]


async def _chat_then_unjudged(
    item: Mapping[str, Any],
    axis: str,
    models: Sequence[str],
    chat_reviewer: Callable[..., Awaitable[dict[str, Any] | None]],
    model: str,
    reason: str,
) -> dict[str, Any] | None:
    """Run the one chat reviewer, then record the unjudged row beside what it wrote.

    An item Jev could not judge takes no route, so it falls to the cascade's
    single chat reviewer rather than to a quorum. A shadow row describes a
    candidate the chat reviewer has reviewed, so it is written only after that
    reviewer's own row is persisted; a reviewer that produced no review reports
    that with ``None`` and takes no row.
    """
    result = await chat_reviewer(models=_chat_seat(models))
    if result is None:
        return None
    await _store_unjudged(item, axis, model, reason)
    return result


def _failed_check_instructions(
    route: CascadeRoute, item: Mapping[str, Any], axis: str
) -> list[dict[str, Any]]:
    from iter_codex.standard_names.review.checks import load_review_checks

    taxonomy = {
        check.id: check for check in load_review_checks()[0] if check.axis == axis
    }
    instructions = []
    for check_id in sorted(set(route.failed_checks) | set(route.check_details)):
        check = taxonomy.get(check_id)
        if check is None and check_id.startswith(RULE_CHECK_PREFIX):
            detail = route.check_details.get(check_id, {})
            instructions.append(
                {
                    "id": check_id,
                    "criterion": str(detail.get("criterion") or ""),
                    "evidence": _rule_reason(item, check_id, detail),
                    "probability": detail.get("probability"),
                    "veto": True,
                    "cutoff": detail.get("cutoff"),
                    "judgment_evidence": detail.get("evidence"),
                    "veto_criterion": str(detail.get("criterion") or ""),
                    "segment": str(item.get("id", "")) if axis == "name" else "",
                    "sentence": str(item.get("documentation", ""))[:200]
                    if axis == "docs"
                    else "",
                    "rules_version": detail.get("rules_version"),
                }
            )
            continue
        if check is None:
            if check_id == READER_REFUSAL_CHECK:
                detail = route.check_details.get(check_id, {})
                instructions.append(
                    {
                        "id": check_id,
                        "criterion": str(detail.get("criterion") or ""),
                        "evidence": str(
                            detail.get("evidence")
                            or "The whole-rule reader returned no evidence text"
                        ),
                        "probability": detail.get("probability"),
                        "veto": True,
                        "cutoff": detail.get("cutoff"),
                        "judgment_evidence": detail.get("evidence"),
                        "veto_criterion": detail.get("criterion"),
                        "segment": str(item.get("id", "")) if axis == "name" else "",
                        "sentence": str(item.get("documentation", ""))[:200]
                        if axis == "docs"
                        else "",
                    }
                )
            continue
        evidence = "; ".join(
            f"{field}={item[field]!r}"
            for field in check.evidence_fields
            if field in item and item[field] is not None
        )
        instructions.append(
            {
                "id": check_id,
                "criterion": check.question.text
                if check.question
                else check.audit_finding_class,
                "evidence": evidence
                or "No matching field was present in the review item",
                "probability": route.check_details.get(check_id, {}).get("probability"),
                "veto": check_id in route.failed_checks,
                "cutoff": route.check_details.get(check_id, {}).get("cutoff"),
                "judgment_evidence": route.check_details.get(check_id, {}).get(
                    "evidence"
                ),
                "veto_criterion": route.check_details.get(check_id, {}).get(
                    "criterion"
                ),
                "segment": str(item.get("id", "")) if axis == "name" else "",
                "sentence": str(item.get("documentation", ""))[:200]
                if axis == "docs"
                else "",
            }
        )
    return instructions


def failed_check_instructions(
    item: Mapping[str, Any], axis: str
) -> list[dict[str, Any]]:
    """Read a deciding route's named failures from the persisted review mirror."""
    raw = item.get(f"reviewer_comments_per_dim_{axis}")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if not isinstance(raw, Mapping):
        return []
    checks = raw.get("failed_checks")
    return checks if isinstance(checks, list) else []


def _direct_result(
    route: CascadeRoute,
    model: str,
    cost: float,
    item: Mapping[str, Any],
    axis: str,
) -> dict[str, Any]:
    if route.total is None or route.decision_score is None:
        raise ValueError("a decided review requires dimension scores")
    return {
        "records": [],
        "winning_score": route.decision_score,
        "winning_scores": dict(route.scores),
        "winning_comments": "Calibrated Jev route: " + route.route,
        "winning_comments_per_dim": {
            "failed_checks": _failed_check_instructions(route, item, axis),
            "raw_dimension_scores": dict(route.raw_scores),
            "acceptance_probability": route.probability,
            "selected_score": route.selected_score,
        },
        "canonical_model": model,
        "total_cost": cost,
        "total_tokens_in": 0,
        "total_tokens_out": 0,
        "resolution_method": "jev_cascade_" + route.route,
        "dd_gaps": [],
    }


def name_semantic_reader() -> str:
    """Which judge supplies the semantic name judgment.

    ``whole-rule`` asks the measured reader one whole-rule question per name
    and puts its break probability into the calibrated name score in place of
    the judgment's own semantic category; ``incumbent`` keeps that category.
    The setting is a single value, so the change is reverted in one place
    without touching code.
    """
    from iter_codex.settings import get_sn_name_semantic_reader

    return get_sn_name_semantic_reader()


def _reader_row(item: Mapping[str, Any]) -> dict[str, Any]:
    """The name-review item as the whole-rule reader reads one name.

    The reader's question was measured on a row carrying the name, its unit,
    definition, documentation and data-dictionary source descriptions. A
    name-review item carries those facts under ``id`` and ``dd_source_docs``,
    so they are mapped here rather than the name being read with no sources.
    """
    row = dict(item)
    row["sn_id"] = str(item.get("id") or item.get("sn_id") or "")
    if not row.get("source_descriptions"):
        row["source_descriptions"] = [
            str(doc.get("description") or "")
            for doc in item.get("dd_source_docs") or []
            if isinstance(doc, Mapping) and str(doc.get("description") or "").strip()
        ]
    return row


def apply_semantic_break_probability(
    judgment: Mapping[str, Any], break_probability: float
) -> dict[str, Any]:
    """The judgment with the measured reader's semantic answer in place.

    Every other answer is kept as the judgment gave it, so the grammar, unit
    and source checks score exactly as before; only the semantic category is
    replaced, carrying the reader's break probability as its rejecting mass.
    """
    if not 0.0 <= break_probability <= 1.0:
        raise ValueError("a break probability must be in [0, 1]")
    updated = dict(judgment)
    categories = dict(updated.get("categories") or {})
    answer = dict(categories.get("semantic") or {})
    answer["probabilities"] = {
        "unambiguous": 1.0 - break_probability,
        "ambiguous": break_probability,
    }
    categories["semantic"] = answer
    updated["categories"] = categories
    return updated


def reader_refuses(break_probability: float, threshold: float) -> bool:
    """Whether the reader's break probability reaches the threshold it was fixed on.

    The probability is P(breaks a rule), so a verdict is a break at or above the
    threshold, matching how the reader's own record reads its probabilities.
    """
    if not 0.0 <= break_probability <= 1.0:
        raise ValueError("a break probability must be in [0, 1]")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("a reader threshold must be in [0, 1]")
    return break_probability >= threshold


def reader_decision_score(
    break_probability: float, *, threshold: float, min_score: float
) -> float:
    """Map a break probability onto the score scale acceptance is read on.

    The map is monotone and leaves a gap at the reader's threshold: a name the
    reader does not flag scores above ``min_score``, and a name it flags scores
    strictly below it. The threshold itself is a break, because the reader's
    own verdict is a break at or above it, so the map caps a flagged name at the
    float before ``min_score`` rather than landing on the minimum. Landing on it
    would let acceptance take a name the reader refused, since acceptance reads
    ``mapped >= min_score``. The ordering survives, so a persisted score still
    ranks names by how confident the reader is, while acceptance is the
    reader's own verdict.
    """
    if not 0.0 <= break_probability <= 1.0:
        raise ValueError("a break probability must be in [0, 1]")
    if not 0.0 < threshold < 1.0:
        raise ValueError("a reader threshold must be in (0, 1)")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("a minimum score must be in [0, 1]")
    if break_probability >= threshold:
        flagged = min_score - (min_score - 0.5) * (
            (break_probability - threshold) / (1.0 - threshold)
        )
        return min(flagged, math.nextafter(min_score, 0.0))
    return min_score + (1.0 - min_score) * (1.0 - break_probability / threshold)


def whole_rule_semantic(
    item: Mapping[str, Any],
) -> tuple[float, float, dict[str, Any]]:
    """Ask the configured whole-rule reader one name, at the adopted rules version.

    Returns the break probability, the call's cost and the stamp the review
    row carries: the seat, the rules version the verdict was read at and the
    threshold it was compared against. A reading at a rules version older than
    the adopted one is refused before a call is spent, because its probability
    is not comparable at that threshold.
    """
    from iter_codex.standard_names import name_reading

    version = name_reading.rules_version()
    name_reading.refuse_behind_adopted(version)
    seat = name_reading.whole_rule_seat()
    threshold = seat.threshold
    probability, cost = name_reading.ask_adopted(_reader_row(item))
    if probability is None:
        raise ValueError("the whole-rule reader returned no probability")
    stamp = {
        "seat": name_reading.ADOPTED_SEAT,
        "rules_version": version,
        "threshold": threshold,
        "min_score": seat.min_score,
    }
    return probability, float(cost or 0.0), stamp


def route_name_with_reader(
    judgment: Mapping[str, Any],
    break_probability: float,
    threshold: float,
    *,
    failing_rules: Sequence[Mapping[str, Any]] = (),
) -> CascadeRoute:
    """Route a name with the measured reader answering the semantic question.

    The reader's break probability replaces the judgment's semantic category,
    and a verdict at or above the reader's threshold refuses acceptance. Every
    other answer keeps its verdict, and the calibrated score still decides
    every name the reader does not flag.

    ``failing_rules`` are the per-rule reader's attributed rules for this name,
    each carrying its id, text and probability. They are added beside the
    whole-rule refusal so refine receives the rules to repair rather than a
    bare veto. The whole-rule refusal remains either way, because it is the
    verdict that decided the route.
    """
    updated = apply_semantic_break_probability(judgment, break_probability)
    score = score_name_review(updated)
    if score is None:
        raise ValueError("the name score is incomplete without its semantic answer")
    route = route_name(updated, probability=score)
    if reader_refuses(break_probability, threshold):
        rule_checks = {
            str(rule["id"]): {
                "probability": rule.get("probability"),
                "cutoff": rule.get("cutoff"),
                "criterion": str(rule.get("criterion") or ""),
                "evidence": str(rule.get("evidence") or ""),
                "rules_version": rule.get("rules_version"),
            }
            for rule in failing_rules
            if rule.get("id")
        }
        route = replace(
            route,
            route="refine",
            failed_checks=tuple(
                sorted({*route.failed_checks, READER_REFUSAL_CHECK, *rule_checks})
            ),
            check_details={
                **route.check_details,
                READER_REFUSAL_CHECK: {
                    "probability": break_probability,
                    "cutoff": threshold,
                    "criterion": (
                        "Does the name break a naming rule as the whole-rule "
                        "reader reads the rules?"
                    ),
                    "evidence": (
                        f"break probability {break_probability:.4f} at the "
                        f"reader's fixed threshold {threshold:.4f}"
                    ),
                },
                **rule_checks,
            },
        )
    return route


async def _name_judgment(
    item: Mapping[str, Any], model: str
) -> tuple[CascadeRoute, dict, float]:
    """Judge one name's semantic quality and route it.

    The grammar, unit and source checks are always read from the Jev judgment,
    so their verdicts are the ones the calibrated score was fitted on. When the
    semantic reader is ``whole-rule``, the measured reader answers the semantic
    question: its break probability replaces the judgment's semantic category,
    and a name the reader calls a break at the reader's own threshold is never
    accepted. The calibrated score still decides every other name, so the
    change can only withhold acceptance, never grant it.
    """
    from iter_codex.settings import get_sn_name_refine_failing_rules
    from iter_codex.standard_names.review.jev_review import review_names

    result = await review_names([item], model=model)
    if not result.items or not result.items[0].get("answered"):
        raise ValueError("no usable judgment for name review")
    judgment = result.items[0]
    answers = {
        **{f"dimension:{key}": value for key, value in judgment["categories"].items()},
        **{
            f"check:{key}": record.get("answer")
            for key, record in judgment["checks"].items()
        },
    }
    if name_semantic_reader() == "incumbent":
        return route_name(judgment), answers, result.cost
    probability, reader_cost, stamp = await asyncio.to_thread(whole_rule_semantic, item)
    answers["cascade:reader"] = {
        "noul": probability,
        "probabilities": {"break": probability, "conforms": 1.0 - probability},
        "confidence": None,
        **stamp,
    }
    route = route_name_with_reader(judgment, probability, stamp["threshold"])
    if reader_refuses(probability, stamp["threshold"]) and (
        get_sn_name_refine_failing_rules() == "named"
    ):
        from iter_codex.standard_names.name_rule_attribution import (
            read_rule_probabilities,
            refusal_documents,
        )

        attribution = await asyncio.to_thread(
            read_rule_probabilities,
            item,
            omit_examples=(str(item.get("id") or item.get("name") or ""),),
        )
        route = route_name_with_reader(
            judgment,
            probability,
            stamp["threshold"],
            failing_rules=tuple(refusal_documents(attribution)),
        )
        reader_cost += attribution.cost_usd
    return route, answers, result.cost + reader_cost


async def _docs_judgment(
    item: Mapping[str, Any], model: str
) -> tuple[CascadeRoute, dict, float]:
    from iter_codex.standard_names.review import jev_review

    checks = [check for check in jev_review._default_checks() if check.axis == "docs"]
    state = jev_review.build_docs_state(item, checks=checks)
    questions = jev_review.docs_question_table(
        checks, state["documentation_claims"], state.get("binding_ids")
    )
    results, batch_cost = await jev_review.decide_batch(
        [state], questions, model=model, service=jev_review.SERVICE
    )
    if not results or results[0] is None:
        raise ValueError("no usable judgment for documentation review")
    answers, _ = results[0]
    related = item.get("sibling_names") or []
    audit = jev_review.build_docs_audit_report(
        item, catalog_names=[item], known_ids={str(item["id"]), *map(str, related)}
    )
    judgment = jev_review.aggregate_docs_review(
        state, checks, answers, audit_report=audit
    )
    judgment["categories"] = {
        dimension: answers.get("dimension:" + dimension)
        for dimension in jev_review._DOCS_DIMENSION_CRITERIA
    }
    score = jev_review.score_docs_review(state, checks, answers, audit_report=audit)
    return route_docs(judgment, probability=score), answers, batch_cost


async def _audit_skipped(
    item: Mapping[str, Any],
    axis: str,
    jev_route: str,
    reason: str,
) -> None:
    from iter_codex.standard_names.review import panel_audit

    try:
        await panel_audit.store_panel_audit(
            item,
            axis,
            panel_result=None,
            jev_route=jev_route,
            skipped_reason=reason,
            min_score=DEFAULT_MIN_SCORE,
        )
    except Exception:
        logger.exception(
            "panel audit skip row could not be stored for %s", item.get("id")
        )


async def _run_panel_audit(
    axis: str,
    item: Mapping[str, Any],
    models: Sequence[str],
    chat_reviewer: Callable[..., Awaitable[dict[str, Any] | None]],
    route: CascadeRoute,
    *,
    mgr: Any,
) -> None:
    """Run the paid panel on a sampled deciding item, beside Jev's route.

    The decision has already been stored and returned by the caller, so every
    failure here is recorded as a skipped audit rather than raised: an audit
    that cannot run must never withhold or change a decided item. The panel runs
    through the quorum's non-persisting path, so its own review rows are never
    written and the item's aggregate is untouched; the audit adds one
    non-deciding row carrying the verdict for comparison.
    """
    from iter_codex.standard_names.review import panel_audit

    if not panel_audit.audit_selected(
        axis,
        str(item.get("id", "")),
        str(getattr(mgr, "run_id", "")),
        panel_audit.panel_audit_rate(),
    ):
        return
    reason: str | None = None
    try:
        lease = mgr.reserve(0.001, phase="review_audit_" + axis)
    except Exception as exc:
        lease, reason = None, f"{type(exc).__name__}: {exc}"
    else:
        if lease is None:
            reason = "review audit lease refused"
        else:
            try:
                lease.release_unused()
            except Exception:
                logger.exception(
                    "panel audit lease release failed for %s", item.get("id")
                )
    if reason is not None:
        await _audit_skipped(item, axis, route.route, reason)
        return
    try:
        panel_result = await panel_audit.quorum_without_persisting(chat_reviewer)(
            models=models
        )
    except Exception as exc:
        logger.exception("panel audit run failed for %s", item.get("id"))
        await _audit_skipped(item, axis, route.route, f"{type(exc).__name__}: {exc}")
        return
    if panel_result is None:
        await _audit_skipped(item, axis, route.route, "panel produced no verdict")
        return
    try:
        await panel_audit.store_panel_audit(
            item,
            axis,
            panel_result=panel_result,
            jev_route=route.route,
            min_score=DEFAULT_MIN_SCORE,
        )
    except Exception:
        logger.exception("panel audit row could not be stored for %s", item.get("id"))


async def adjudicate_review(
    axis: str,
    item: Mapping[str, Any],
    models: Sequence[str],
    chat_reviewer: Callable[..., Awaitable[dict[str, Any] | None]],
    *,
    mgr: Any,
) -> dict[str, Any] | None:
    """Record a Jev route and decide from it; the chat reviewer is the fallback.

    ``chat_reviewer`` is the cascade's one chat reviewer, done as a single seat:
    it is called only when Jev could not judge the item (an absent decisions key,
    a refused lease or a failed judgment), and it persists its own review row
    before returning. A chat reviewer that produced no review returns ``None``
    and takes no route row: there is no reviewed candidate to route.
    """
    from iter_codex.discovery.base.judgment import (
        decisions_key_absent_reason,
        decisions_key_present,
    )
    from iter_codex.settings import get_model
    from iter_codex.standard_names.budget import LLMCostEvent

    model = "sn-judge:unavailable"
    if not decisions_key_present():
        return await _chat_then_unjudged(
            item,
            axis,
            models,
            chat_reviewer,
            model,
            decisions_key_absent_reason() or "decisions key not set",
        )
    try:
        model = get_model("sn-judge")
        lease = mgr.reserve(0.001, phase="review_" + axis)
    except Exception as exc:
        logger.exception("Jev cascade reservation unavailable for %s", item.get("id"))
        reason = f"{type(exc).__name__}: {exc}"
    else:
        if lease is None:
            reason = "review lease refused"
        else:
            reason = None
    if reason is not None:
        return await _chat_then_unjudged(
            item, axis, models, chat_reviewer, model, reason
        )
    try:
        if axis == "name":
            route, answers, spent = await _name_judgment(item, model)
        elif axis == "docs":
            route, answers, spent = await _docs_judgment(item, model)
        else:
            raise ValueError(f"unknown review axis {axis!r}")
        lease.charge_event(
            spent,
            LLMCostEvent(
                model=model,
                tokens_in=0,
                tokens_out=0,
                sn_ids=(str(item["id"]),),
                phase="review_" + axis,
            ),
        )
    except Exception as exc:
        logger.exception("Jev cascade judgment unavailable for %s", item.get("id"))
        return await _chat_then_unjudged(
            item, axis, models, chat_reviewer, model, f"{type(exc).__name__}: {exc}"
        )
    finally:
        try:
            lease.release_unused()
        except Exception:
            logger.exception("Jev cascade lease release failed for %s", item.get("id"))
    if deciding_enabled(axis):
        try:
            await _store_route(item, axis, model, route, answers, spent, deciding=True)
        except Exception:
            logger.exception(
                "Jev cascade route could not be stored for %s", item.get("id")
            )
            return None
        try:
            # Run for every deciding pass, not only a vetoing one: a pass that
            # reports no contradiction is what clears the hold an earlier pass
            # raised. The pass's own axis decides whether it may: only the axis
            # these checks run on has a verdict about their holds.
            await asyncio.to_thread(
                sync_route_holds, str(item.get("id", "")), route, axis
            )
        except Exception:
            logger.exception(
                "Jev cascade holds could not be reconciled for %s", item.get("id")
            )
        try:
            await _run_panel_audit(axis, item, models, chat_reviewer, route, mgr=mgr)
        except Exception:
            logger.exception("panel audit failed for %s", item.get("id"))
        return _direct_result(route, model, spent, item, axis)
    # Jev judged the item, so no unjudged row applies: the axis is in shadow
    # mode, and the chat reviewer produces the row the route is recorded beside.
    result = await chat_reviewer(models=_chat_seat(models))
    if result is None:
        return None
    try:
        await _store_route(item, axis, model, route, answers, spent)
    except Exception:
        logger.exception("Jev cascade route could not be stored for %s", item.get("id"))
    return result
