"""One measurement harness that scores every standard-names decision reader.

A measurement is five things: a population of items, a question form, a label
set with recorded provenance, one or more arms holding a per-item score, and a
negative control. The harness scores every arm out of sample over seed
rotations and reports, per arm:

* the detection-curve area with a percentile bootstrap interval;
* recall and specificity for each rotation, with the threshold fitted on one
  seed and each rate carrying a Wilson interval;
* paired differences between arms, with intervals;
* spend and refusals.

Interval mathematics is not owned here. Wilson intervals come from
:func:`iter_codex.standard_names.benchmark.wilson_interval` and bootstrap
intervals and the rank AUC from
:func:`iter_codex.discovery.base.evaluation.bootstrap_interval` and
:func:`~iter_codex.discovery.base.evaluation.roc_auc`. A caller that needs a
new figure should extend one of those owners rather than derive the statistic
in the calling script.

A refusal is a missing score, carried as ``None`` in an arm's probabilities.
Refusals are never flagged, and the detection-curve area keeps the availability
the arm actually attained: the curve over answered items is rescaled by the
answered share of each class and extended horizontally to a false-alarm rate of
one, which is the treatment the saved bake-off applies.

A measurement refuses to start on three defects, because each one makes the
figure meaningless rather than merely noisy:

* a label set whose provenance names an arm under test — the arm's verdicts are
  then partially the labels;
* a question whose text quotes a scored item — the answer is in the prompt;
* a negative control that is not refused — a control that passes measures
  nothing. The control is a planted label set produced by one of the arms, so
  the provenance rule is the check it must trip.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_BOOTSTRAP_SEED = 20261207
DEFAULT_REPLICATES = 2000
DEFAULT_LEVEL = 0.95


class LabelProvenanceNamesArm(ValueError):
    """A label set's provenance names an arm under test."""


class QuestionQuotesScoredName(ValueError):
    """A question asked of an arm quotes a scored item's name."""


class QuestionQuotesScoredText(ValueError):
    """A question asked of an arm quotes a scored item's descriptive text."""


class NegativeControlNotRefused(ValueError):
    """A negative control was accepted, so the measurement is uncontrolled."""


@dataclass(frozen=True)
class Population:
    """The items a measurement scores, each carrying the seed it was drawn at."""

    names: tuple[str, ...]
    seeds: tuple[int, ...]
    texts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.names:
            raise ValueError("a population needs at least one item")
        if len(self.names) != len(self.seeds):
            raise ValueError("every population item needs exactly one seed")
        if self.texts and len(self.texts) != len(self.names):
            raise ValueError("scored text must align with every population item")
        if len(set(self.names)) != len(self.names):
            raise ValueError("population item names must be unique")
        for seed in self.seeds:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError("a population seed must be an integer")

    @property
    def distinct_seeds(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.seeds)))


@dataclass(frozen=True)
class QuestionForm:
    """The question an arm is asked, and whether an arm is actually asked it.

    ``asked`` is false only for a replay of saved scores, where no arm sees the
    text. Isolation is enforced on the text only when it is asked; a replay
    records any quoted item name as an observation instead of refusing.
    """

    kind: str
    text: str
    asked: bool = True

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("a question needs a kind")
        if not self.text.strip():
            raise ValueError("a question needs its text")


@dataclass(frozen=True)
class LabelSet:
    """Human or otherwise independent verdicts, with where they came from."""

    labels: tuple[int, ...]
    provenance: str

    def __post_init__(self) -> None:
        if not self.provenance.strip():
            raise ValueError("a label set needs its provenance")
        for label in self.labels:
            if label not in (0, 1):
                raise ValueError("a label must be zero or one")

    @property
    def positives(self) -> int:
        return sum(self.labels)


@dataclass(frozen=True)
class ArmScores:
    """One arm's per-item probabilities, with a refusal carried as ``None``."""

    name: str
    probabilities: tuple[float | None, ...]
    spend_usd: float = 0.0
    served_models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("an arm needs a name")
        if isinstance(self.spend_usd, bool) or not isinstance(
            self.spend_usd, int | float
        ):
            raise TypeError("spend must be a number")
        if not math.isfinite(self.spend_usd) or self.spend_usd < 0:
            raise ValueError("spend must be finite and non-negative")
        for probability in self.probabilities:
            if probability is None:
                continue
            if not isinstance(probability, int | float) or isinstance(
                probability, bool
            ):
                raise TypeError("a probability must be a number or None")
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("a probability must lie in [0, 1]")

    @property
    def refusals(self) -> int:
        return sum(probability is None for probability in self.probabilities)


def _scores(arm: ArmScores) -> np.ndarray:
    return np.array(
        [
            -1.0 if probability is None else float(probability)
            for probability in arm.probabilities
        ],
        dtype=float,
    )


def _area(labels: np.ndarray, scores: np.ndarray) -> float:
    """Detection-curve area with refusals treated as never flagged.

    The rank AUC over answered items is that of the repository's AUC owner.
    It is rescaled by the answered share of each class and extended
    horizontally to a false-alarm rate of one, so an arm that refuses loses
    the detection only the refused items could have supplied.
    """
    from iter_codex.discovery.base.evaluation import roc_auc

    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        return 0.0
    available = scores >= 0.0
    answered_positives = int((labels[available] == 1).sum())
    answered_negatives = int((labels[available] == 0).sum())
    if answered_positives == 0 or answered_negatives == 0:
        return 0.0
    rank_area = roc_auc(labels[available], scores[available])
    positive_share = answered_positives / positives
    negative_share = answered_negatives / negatives
    return (
        negative_share * positive_share * rank_area
        + (1.0 - negative_share) * positive_share
    )


def _interval(count: int, total: int) -> dict[str, Any]:
    """A rate and its Wilson interval, from the repository's owner."""
    from iter_codex.standard_names.benchmark import wilson_interval

    lower, upper = wilson_interval(count, total)
    return {
        "count": int(count),
        "total": int(total),
        "rate": (count / total) if total else None,
        "wilson_95": [float(lower), float(upper)],
    }


def _select_threshold(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Maximise calibration recall at no more than ten percent false alarms.

    Ties go to fewer false alarms and then to the larger threshold, which is
    the rule the saved bake-off used. Refusals carry a negative sentinel and
    are never flagged.
    """
    candidates = [math.nextafter(1.0, math.inf)] + sorted(
        {float(score) for score in scores if score >= 0.0}, reverse=True
    )
    budget = math.floor(0.1 * int((labels == 0).sum()))
    choices: list[tuple[int, int, float]] = []
    for threshold in candidates:
        flags = scores >= threshold
        false_alarms = int(flags[labels == 0].sum())
        if false_alarms <= budget:
            choices.append((int(flags[labels == 1].sum()), -false_alarms, threshold))
    if not choices:
        return None
    return float(max(choices)[2])


def _rates(labels: np.ndarray, flags: np.ndarray) -> dict[str, Any]:
    """Recall and specificity, with the false-alarm rate kept for comparison."""
    positives = labels == 1
    true_positives = int(flags[positives].sum())
    positive_total = int(positives.sum())
    false_positives = int(flags[~positives].sum())
    negative_total = int((~positives).sum())
    return {
        "recall": _interval(true_positives, positive_total),
        "specificity": _interval(negative_total - false_positives, negative_total),
        "false_alarm": _interval(false_positives, negative_total),
    }


def _quoted_items(text: str, names: tuple[str, ...]) -> list[str]:
    """Item names that appear in ``text`` as standalone tokens."""
    quoted = []
    for name in names:
        pattern = rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])"
        if re.search(pattern, text):
            quoted.append(name)
    return quoted


def _arm_named_by(provenance: str, arms: tuple[ArmScores, ...]) -> str | None:
    """The first arm (or served model) a provenance string names, if any."""
    text = provenance.casefold()
    for arm in arms:
        for candidate in (arm.name, *arm.served_models):
            if candidate and candidate.casefold() in text:
                return candidate
    return None


def _score_arm(
    population: Population,
    labels: np.ndarray,
    arm: ArmScores,
    *,
    replicates: int,
    bootstrap_seed: int,
    level: float,
) -> dict[str, Any]:
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    scores = _scores(arm)
    area_draw = bootstrap_interval(
        labels,
        scores,
        statistic=_area,
        n_resamples=replicates,
        seed=bootstrap_seed,
        level=level,
    )
    seeds = np.array(population.seeds)
    rotations = []
    for seed in population.distinct_seeds:
        calibration = seeds == seed
        test_seeds = [other for other in population.distinct_seeds if other != seed]
        threshold = _select_threshold(labels[calibration], scores[calibration])
        flags = scores >= threshold if threshold is not None else None
        rotations.append(
            {
                "calibration_seed": seed,
                "test_seeds": test_seeds,
                "threshold": threshold,
                "calibration": _rates(labels[calibration], flags[calibration])
                if flags is not None
                else None,
                "held_out": _rates(labels[~calibration], flags[~calibration])
                if flags is not None and (~calibration).any()
                else None,
            }
        )
    pooled_threshold = _select_threshold(labels, scores)
    pooled_flags = scores >= pooled_threshold if pooled_threshold is not None else None
    return {
        "arm": arm.name,
        "scored": len(population.names),
        "refusals": {
            "count": arm.refusals,
            "names": [
                name
                for name, probability in zip(
                    population.names, arm.probabilities, strict=True
                )
                if probability is None
            ],
        },
        "area": {
            "value": area_draw["point"],
            "bootstrap_95": [area_draw["lower"], area_draw["upper"]],
            "replicates": area_draw["n_resamples"],
            "level": level,
            "seed": bootstrap_seed,
        },
        "rotations": rotations,
        "pooled": {
            "threshold": pooled_threshold,
            "rates": _rates(labels, pooled_flags) if pooled_flags is not None else None,
        },
        "spend_usd": float(arm.spend_usd),
    }


def _paired_differences(
    labels: np.ndarray,
    arms: tuple[ArmScores, ...],
    *,
    replicates: int,
    bootstrap_seed: int,
    level: float,
) -> list[dict[str, Any]]:
    """Every pair's area difference, the later arm minus the earlier one.

    The interval is the paired bootstrap the evaluation owner returns for two
    score vectors over the same units, so a difference smaller than its
    interval is a tie rather than a win.
    """
    from iter_codex.discovery.base.evaluation import bootstrap_interval

    differences = []
    for index, first in enumerate(arms):
        for second in arms[index + 1 :]:
            draw = bootstrap_interval(
                labels,
                _scores(second),
                scores_b=_scores(first),
                statistic=_area,
                n_resamples=replicates,
                seed=bootstrap_seed,
                level=level,
            )
            differences.append(
                {
                    "arms": [first.name, second.name],
                    "difference": draw["point"],
                    "interval": [draw["lower"], draw["upper"]],
                    "level": level,
                    "seed": bootstrap_seed,
                }
            )
    return differences


def validate_question(
    population: Population, question: QuestionForm
) -> tuple[list[str], list[str]]:
    """Refuse scored names or descriptive text before a caller sends a question."""
    quoted = _quoted_items(question.text, population.names)
    if quoted and question.asked:
        raise QuestionQuotesScoredName(
            "the question quotes scored items by name: " + ", ".join(quoted)
        )
    normalized_question = " ".join(question.text.casefold().split())
    quoted_texts = [
        name
        for name, text in zip(population.names, population.texts, strict=False)
        if text.strip() and " ".join(text.casefold().split()) in normalized_question
    ]
    if quoted_texts and question.asked:
        raise QuestionQuotesScoredText(
            "the question quotes scored descriptions: " + ", ".join(quoted_texts)
        )

    return quoted, quoted_texts


def measure(
    *,
    population: Population,
    question: QuestionForm,
    labels: LabelSet,
    arms: tuple[ArmScores, ...],
    negative_control: LabelSet,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    replicates: int = DEFAULT_REPLICATES,
    pair_replicates: int | None = None,
    level: float = DEFAULT_LEVEL,
) -> dict[str, Any]:
    """Score every arm and return the measurement record.

    The record carries the bootstrap seed it used, so replaying it is exact.
    ``pair_replicates`` may be lower than ``replicates`` on a replayed record
    whose interesting figure is the per-arm area.
    """
    if not arms:
        raise ValueError("a measurement needs at least one arm")
    names = tuple(arm.name for arm in arms)
    if len(set(names)) != len(names):
        raise ValueError("arm names must be unique")
    if len(labels.labels) != len(population.names):
        raise ValueError("the label set must label every population item")
    for arm in arms:
        if len(arm.probabilities) != len(population.names):
            raise ValueError(f"arm {arm.name!r} must score every population item")

    named = _arm_named_by(labels.provenance, arms)
    if named is not None:
        raise LabelProvenanceNamesArm(
            f"label provenance names arm {named!r} under test: {labels.provenance!r}"
        )
    control_named = _arm_named_by(negative_control.provenance, arms)
    if control_named is None:
        raise NegativeControlNotRefused(
            "the negative control's provenance names no arm under test, so the "
            "control was not refused"
        )
    quoted, quoted_texts = validate_question(population, question)

    label_array = np.array(labels.labels, dtype=int)
    score_reports = {
        arm.name: _score_arm(
            population,
            label_array,
            arm,
            replicates=replicates,
            bootstrap_seed=bootstrap_seed,
            level=level,
        )
        for arm in arms
    }
    return {
        "status": "complete",
        "population_size": len(population.names),
        "seeds": list(population.distinct_seeds),
        "question": {
            "kind": question.kind,
            "asked": question.asked,
            "quoted_scored_names": quoted,
            "quoted_scored_texts": quoted_texts,
        },
        "labels": {
            "provenance": labels.provenance,
            "positives": labels.positives,
            "negatives": len(labels.labels) - labels.positives,
        },
        "negative_control": {
            "refused": True,
            "reason": f"label provenance names arm {control_named!r} under test",
            "provenance": negative_control.provenance,
            "named_arm": control_named,
        },
        "bootstrap_seed": bootstrap_seed,
        "replicates": replicates,
        "pair_replicates": pair_replicates
        if pair_replicates is not None
        else replicates,
        "level": level,
        "arms": score_reports,
        "paired_differences": _paired_differences(
            label_array,
            arms,
            replicates=pair_replicates if pair_replicates is not None else replicates,
            bootstrap_seed=bootstrap_seed,
            level=level,
        ),
        "spend": {
            "total_usd": sum(arm.spend_usd for arm in arms),
            "per_arm": {arm.name: arm.spend_usd for arm in arms},
        },
        "refusals": {
            "total": sum(arm.refusals for arm in arms),
            "per_arm": {arm.name: arm.refusals for arm in arms},
        },
    }
