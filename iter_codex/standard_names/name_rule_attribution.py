"""Read one name against each naming rule, one bounded question per rule.

The measured whole-rule reader answers one question carrying the whole rules
text and returns a single break probability, so a refusal names no rule. Refine
therefore receives the rules text and a bare veto and has to guess which rule to
repair. This module asks the same decision reader one question per rule of the
live rules file, each carrying that rule's own text, forms and rulings, so a
refusal can carry the rules the reader finds broken with their probabilities.

The per-rule questions are not a better detector than the whole-rule question:
asking each rule alone loses cross-rule context and measures below the
whole-rule area. They exist to attribute a refusal the whole-rule reader has
already made, which is why the cascade runs them only on a name it refuses and
never uses them to decide acceptance.

Threshold semantics: a rule's answer is P(this name breaks this rule). A rule is
*attributed* when its probability is at or above the attribution threshold,
which is fixed on the labelled development names so the per-rule flags match the
whole-rule reader's operating point. A name below the threshold on every rule
carries no attributed rule, and that is reported rather than papered over with
an argmax no rule supports.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from iter_codex.standard_names.name_reading import (
    record_text,
    rules_config,
    rules_version,
)

#: The prefix each per-rule question carries. It fixes what a probability
#: means: this rule alone, judged at the rules version that carried it.
RULE_QUESTION_PREFIX = (
    "Does this standard name break the single naming rule stated below, at the "
    "rules version given, when read with its unit, definition, documentation "
    "and source descriptions? Return the probability of yes. Judge only this "
    "rule; ignore every other rule."
)

#: The probability at or above which a rule is attributed to a name. Fixed on
#: the labelled development names at the whole-rule reader's name-level flag
#: rate: on the 213 names labelled conforming, a rule is named for 7.5% of
#: them, the same rate at which the whole-rule reader flags that set, and at
#: that same threshold 59% of the names labelled breaking draw at least one
#: rule. The calibration curve and the chosen point are recorded beside the
#: measurement that fixed it. A rule below it is not named.
RULE_BREAK_THRESHOLD = 0.3


@dataclass(frozen=True)
class RuleBreak:
    """One rule the per-rule reader attributes to a refused name."""

    rule: str
    title: str
    text: str
    probability: float


@dataclass(frozen=True)
class RuleAttribution:
    """Every rule's break probability for one name, at one rules version."""

    rules_version: str
    probabilities: Mapping[str, float]
    cost_usd: float
    refusals: tuple[str, ...] = ()

    def failing(self, threshold: float | None = None) -> tuple[RuleBreak, ...]:
        cutoff = RULE_BREAK_THRESHOLD if threshold is None else threshold
        rules = rendered_rules()
        breaks = [
            RuleBreak(
                rule=rule_id,
                title=rules[rule_id]["title"],
                text=rules[rule_id]["text"],
                probability=probability,
            )
            for rule_id, probability in self.probabilities.items()
            if rule_id in rules and probability >= cutoff
        ]
        return tuple(sorted(breaks, key=lambda item: (-item.probability, item.rule)))


def rendered_rules(*, omit_examples: Sequence[str] = ()) -> dict[str, dict[str, str]]:
    """Each rule's title and its rendered body at the live rules version.

    The body carries the rule text, its conforming and breaking forms and every
    lead ruling attached to that rule, so a per-rule question asks the rule as
    the live version states it.
    """
    config = rules_config()
    omitted = set(omit_examples)
    rulings: dict[str, list[str]] = {}
    for entry in config.get("edge_case_rulings") or []:
        rule = str(entry.get("rule") or "")
        if rule:
            rulings.setdefault(rule, []).append(str(entry.get("ruling") or "").strip())
    rendered: dict[str, dict[str, str]] = {}
    for rule in config.get("composition_rules") or []:
        rule_id = str(rule.get("id") or "")
        if not rule_id:
            continue
        parts = [
            f"Rule {rule_id}: {rule.get('title') or rule_id}",
            str(rule.get("rule") or "").strip(),
        ]
        good = [
            str(item)
            for item in rule.get("examples_good") or ()
            if str(item) not in omitted
        ]
        bad = [
            str(item)
            for item in rule.get("examples_bad") or ()
            if str(item) not in omitted
        ]
        if good:
            parts.append("Conforming forms: " + ", ".join(good))
        if bad:
            parts.append("Breaking forms: " + ", ".join(bad))
        for ruling in rulings.get(rule_id, ()):
            parts.append("Ruling: " + ruling)
        rendered[rule_id] = {
            "title": str(rule.get("title") or rule_id),
            "text": "\n".join(parts),
        }
    return rendered


def rule_questions(*, omit_examples: Sequence[str] = ()) -> dict[str, dict[str, Any]]:
    """One decisions-endpoint question per rule of the live rules file.

    ``omit_examples`` names scored items; an example equal to one is dropped
    from every question's forms, so a reading never sees the name it scores
    inside the rule text. Rulings remain, because they are the rule's reading.
    """
    version = rules_version()
    questions: dict[str, dict[str, Any]] = {}
    for rule_id, body in rendered_rules(omit_examples=omit_examples).items():
        questions[rule_id] = {
            "type": "noul",
            "instructions": (
                RULE_QUESTION_PREFIX
                + "\n\nRules version: "
                + version
                + "\n\n"
                + body["text"]
            ),
        }
    return questions


RuleAsk = Callable[
    [Mapping[str, Any], Mapping[str, dict[str, Any]]],
    tuple[Mapping[str, float], float],
]


def _ask_decisions(
    row: Mapping[str, Any], questions: Mapping[str, dict[str, Any]]
) -> tuple[Mapping[str, float], float]:
    from iter_codex.discovery.base.llm import call_decisions
    from iter_codex.settings import get_model
    from iter_codex.standard_names.name_reading import ADOPTED_SEAT

    answers, cost = call_decisions(
        get_model(ADOPTED_SEAT),
        {"record": record_text(row)},
        questions,
        service="standard-names",
    )
    probabilities: dict[str, float] = {}
    for rule_id, answer in answers.items():
        value = answer.get("noul") if isinstance(answer, Mapping) else None
        if isinstance(value, int | float) and not isinstance(value, bool):
            probabilities[str(rule_id)] = float(value)
    return probabilities, float(cost or 0.0)


def read_rule_probabilities(
    row: Mapping[str, Any],
    *,
    ask: RuleAsk | None = None,
    omit_examples: Sequence[str] = (),
) -> RuleAttribution:
    """Ask the reader every rule's question once for one name's record."""
    questions = rule_questions(omit_examples=omit_examples)
    asked = ask or _ask_decisions
    probabilities, cost = asked(row, questions)
    answered = {
        rule_id: value
        for rule_id, value in probabilities.items()
        if rule_id in questions
    }
    return RuleAttribution(
        rules_version=rules_version(),
        probabilities=answered,
        cost_usd=cost,
        refusals=tuple(sorted(set(questions) - set(answered))),
    )


def refusal_documents(
    attribution: RuleAttribution, threshold: float | None = None
) -> list[dict[str, Any]]:
    """The failing rules as check instructions refine's prompt renders.

    Each carries the rule's identity, its title and text at the live rules
    version, and its probability, so refine repairs the rule the reader found
    broken rather than guessing from the bare veto.
    """
    cutoff = RULE_BREAK_THRESHOLD if threshold is None else threshold
    return [
        {
            "id": f"rule:{item.rule}",
            "rule": rule_slug(item.rule),
            "criterion": f"{item.title}. {item.text}",
            "evidence": (
                f"per-rule break probability {item.probability:.4f} at or above "
                f"{cutoff:.4f}; rules version {attribution.rules_version}"
            ),
            "probability": item.probability,
            "cutoff": cutoff,
            "veto": True,
            "rules_version": attribution.rules_version,
        }
        for item in attribution.failing(cutoff)
    ]


def rule_slug(rule_id: str) -> str:
    """A rule id folded into the form an instruction key carries."""
    return rule_id.lower().replace("-", "_")
