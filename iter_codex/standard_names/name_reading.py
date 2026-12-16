"""Read each live standard name against its definition with a model.

The seven naming rules are read two ways. The string reader in
:mod:`iter_codex.standard_names.audits` matches the rules it can see as
patterns, which is cheap and exact but blind to a name whose words contradict
its own definition: ``electron_decay_time_at_magnetic_axis_due_to_disruption``
is the decay time of the electron temperature, and nothing in the name says so.
This module adds the second reader. It keeps the string read as a pre-filter
and asks the seat's model to read one name whole — its name, unit,
definition, documentation and data-dictionary source descriptions — against the
same rules file the generation prompts render, and at the same version.

Each name gets exactly one verdict: it conforms, it breaks a named rule with the
words that show it, or it raises an edge case, which is listed and never decided
here. A model answer is accepted only when it is grounded: a breaking verdict
must name one of the seven rules and quote words copied from the name's own
document, so a flag cannot rest on the model's paraphrase. A rejected answer
falls back to the string read, and the rejection is recorded so the evidence
:states it rather than hiding it.

The rules text is rendered from ``sn_composition_rules.yaml`` and never
restated in this module, so a ruling that raises the file's version raises the
reader's version too.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field

from iter_codex.standard_names.audits import (
    NAMING_RULES,
    RESULT_BREAKS,
    RESULT_CONFORMS,
    RESULT_EDGE,
    NameRuleRead,
)
from iter_codex.standard_names.defaults import DEFAULT_MIN_SCORE

#: The pyproject seat this reader's model is chosen from. It holds its own seat
#: rather than borrowing the family-consistency one: the two read different
#: populations at different granularity and their models change independently.
MODEL_SEAT = "sn-name-reading"

#: One read per name. A name's verdict is a reading of its text, not a sample
#: of a varying flag rate, so a name is read once.
MODEL_READS = 1

#: The rules version the final holdout scored, and the oldest version a reading
#: may report. The adopted reader's threshold and detection figures are
#: measured at this version, so a reading at an older one answers a different
#: question; the stage refuses it rather than mixing versions in one record.
ADOPTED_RULES_VERSION = "3.12"

#: The reader measured and adopted, the seat its model is configured under, and
#: the threshold fixed on the development labels at rules 3.7. The stage's tests
#: assert the seat's configured model and this threshold against the committed
#: measurement of the live rules version, so neither can drift from what was
#: measured without a test failing.
ADOPTED_MODEL = "perplexity/pplx-decider-v1.2"
ADOPTED_THRESHOLD = 0.17218027452442722
#: The adopted whole-rule reader's own seat. It holds a decisions-endpoint
#: model, so it is kept apart from the chat reader's seat rather than sharing
#: one section across two request shapes.
ADOPTED_SEAT = "sn-name-reading-whole-rule"


class SeatCalibrationMismatch(ValueError):
    """A bar was paired with a model it was not fitted for."""


@dataclass(frozen=True)
class SeatCalibration:
    """A reader seat's model, and the bar fitted for that model.

    A bar answers one question of one model: it is the probability above which
    that model's answer counts as a break, measured on a labelled population
    at a stated rules version. Two models do not share a bar, and a bar does
    not survive a change to the question, so the calibration carries both and
    refuses a model it was not fitted for rather than running a pairing nobody
    measured.
    """

    model: str
    threshold: float
    rules_version: str
    question_sha256: str
    min_score: float | None = None

    def for_model(self, model: str) -> SeatCalibration:
        if not model:
            raise SeatCalibrationMismatch("no model was given to run the bar")
        if model != self.model:
            raise SeatCalibrationMismatch(
                f"the bar {self.threshold!r} was fitted for {self.model} at rules "
                f"{self.rules_version} and cannot be paired with {model}"
            )
        return self

    def for_pairing(
        self, model: str, threshold: float, min_score: float | None = None
    ) -> SeatCalibration:
        """The calibration for a configured model and bar, or a refusal.

        A model and a bar are one measurement: the bar was fitted on the model
        answering one question at one rules version. A pair that differs in
        either half from the measured one is refused, wherever the pair was
        configured — the seat's pyproject section, the settings fallback, or a
        model named by the environment override. Where the calibration also
        carries the minimum its scale was read at, a different minimum is
        refused the same way.
        """
        self.for_model(model)
        if abs(float(threshold) - self.threshold) > 1e-12:
            raise SeatCalibrationMismatch(
                f"no measurement pairs {model} with the bar {threshold!r}; the "
                f"measured bar is {self.threshold!r} at rules "
                f"{self.rules_version} on question {self.question_sha256}"
            )
        if (
            min_score is not None
            and self.min_score is not None
            and abs(float(min_score) - self.min_score) > 1e-12
        ):
            raise SeatCalibrationMismatch(
                f"no measurement reads acceptance at {min_score!r} with this "
                f"reader; the bar {self.threshold!r} was fitted with the "
                f"minimum {self.min_score!r}"
            )
        return self


#: The chat seat's calibration, fitted on the final holdout at the live rules
#: version: 0.55 catches 13 of the 17 floor defects with one false alarm of its
#: 13 conforming controls, and 63 of the 82 holdout defects at 11 false alarms of
#: 212. The question hash is the seat's own decomposition prompt, which is what
#: the bar was measured on. The live model and bar are configured in
#: [tool.iter-codex.sn-name-reading]; this record is the measurement they are
#: refused against when they disagree with it.
CHAT_SEAT = SeatCalibration(
    model="openrouter/anthropic/claude-haiku-5.5",
    threshold=0.55,
    rules_version="3.17",
    question_sha256="a62d03299a01443c4ffd2c90d1fc616cd52d1bc3bbd4d737a2094eba30906bb6",
)


def chat_seat(
    model: str | None = None, threshold: float | None = None
) -> SeatCalibration:
    """The chat seat's model and bar, refusing a pair nobody measured.

    Both halves come from the seat's configuration: the model from ``get_model``
    (environment override, then [tool.iter-codex.sn-name-reading], then the
    settings fallback) and the bar from the same section. The resolved pair is
    refused unless it is the one the bar was fitted on, so a configuration
    change reaches this check rather than bypassing it, at the one place every
    consumer reads the seat from.
    """
    from iter_codex.settings import get_model, get_sn_name_reading_chat_threshold

    if model is None:
        model = get_model(MODEL_SEAT)
    if threshold is None:
        threshold = get_sn_name_reading_chat_threshold()
    return CHAT_SEAT.for_pairing(model, threshold)


#: The whole-rule reader's calibration at the live rules version: one break
#: question over each name's whole record, fitted on the final holdout's 295
#: adjudicated names. Acceptance reads this reader's answer on the score scale
#: whose minimum is recorded here with it, so a model, a bar or a minimum that
#: differs from the measured trio is refused rather than run unmeasured.
WHOLE_RULE_SEAT = SeatCalibration(
    model=ADOPTED_MODEL,
    threshold=ADOPTED_THRESHOLD,
    rules_version="3.16",
    question_sha256="7859329265ff7a138a3c1f40cb12d3a50d01e90ab83edf4f64fe9fc6b1a89eca",
    min_score=DEFAULT_MIN_SCORE,
)


def whole_rule_seat(
    model: str | None = None,
    threshold: float | None = None,
    min_score: float | None = None,
) -> SeatCalibration:
    """The whole-rule seat's measured trio, refusing a pairing nobody measured.

    The model, the bar and the acceptance minimum are one measurement, and they
    are configured together under [tool.iter-codex.sn-name-reading-whole-rule].
    This is the place every consumer of the acceptance path reads the seat
    from, so a configuration section, a settings default or an environment
    override that moves any of the three is refused here rather than reaching
    the pipeline as an unmeasured pair.
    """
    from iter_codex.settings import (
        get_model,
        get_sn_name_reading_acceptance_min_score,
        get_sn_name_reading_threshold,
    )

    if model is None:
        model = get_model(ADOPTED_SEAT)
    if threshold is None:
        threshold = get_sn_name_reading_threshold()
    if min_score is None:
        min_score = get_sn_name_reading_acceptance_min_score()
    return WHOLE_RULE_SEAT.for_pairing(model, threshold, min_score)


#: The one whole-rule question the measurement rounds have asked verbatim
#: since the decision-model bake-off. The rules text follows it, rendered from
#: the rules file, so a ruling that raises the version changes the question
#: with it. A change to this wording invalidates the fixed threshold.
ADOPTED_QUESTION_PREFIX = (
    "Does this standard name break at least one of the naming rules below, "
    "when read together with its unit, definition, documentation and source "
    "descriptions? Return the probability of yes. Read the definition and "
    "unit as evidence about the quantity. A word that changes the number "
    "belongs in the name; specifications of where or how the same quantity is "
    "evaluated belong in the definition. A generic parent conforms when its "
    "definition describes the general quantity its children specialise. A "
    "case explicitly left open by the rules is not an established break."
)

#: The result a name carries when the reader returned no probability at all.
RESULT_REFUSED = "refused"


class RulesVersionBehindAdopted(ValueError):
    """A reading was requested at a rules version older than the adopted one."""


#: A read that spans thousands of names runs for an hour against a lane other
#: sessions share, so one request that times out must not end it: the pool
#: re-raises and the whole population stops. These are the exception names the
#: local and litellm clients raise for a transient endpoint failure, matched by
#: name so the module needs neither client to import.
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
_READ_ATTEMPTS = 3
_READ_RETRY_SECONDS = 10.0


def _transient(exc: BaseException) -> bool:
    """Whether a failed model call is the kind a second attempt can fix."""
    return type(exc).__name__ in _TRANSIENT_ERRORS


_RULE_IDS = frozenset(NAMING_RULES)

_VERDICT_ALIASES = {
    "conform": RESULT_CONFORMS,
    "conforms": RESULT_CONFORMS,
    "break": RESULT_BREAKS,
    "breaks": RESULT_BREAKS,
    "breaks_a_rule": RESULT_BREAKS,
    "breaking": RESULT_BREAKS,
    "edge": RESULT_EDGE,
    "edge_case": RESULT_EDGE,
}


class NameModelAnswer(BaseModel):
    """What the model returns for one name.

    The decomposition the prompt asks for is part of the answer rather than
    free text, so the model commits to the quantity it read, the quantity the
    definition measures, and the words it found missing — and the evidence can
    show them.

    ``words`` is the quote that shows the defect. A provider may answer with
    ``quote`` instead; :func:`_quoted_words` unifies the two.
    """

    model_config = ConfigDict(extra="allow")

    name_quantity: str = ""
    definition_quantity: str = ""
    missing_qualifiers: list[str] = Field(default_factory=list)
    specification_words: list[str] = Field(default_factory=list)
    mismatch: str = ""
    verdict: str = ""
    probability_of_break: float | None = None
    quote: str = ""
    rule: str = ""
    words: list[str] = Field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class NameModelRead:
    """One name's result from the two readers, and what the model said."""

    sn_id: str
    result: str
    rule: str | None
    words: tuple[str, ...]
    evidence: str
    rules_version: str
    string_result: str
    string_rules: tuple[str, ...]
    model_verdict: str | None = None
    model_rule: str | None = None
    model_rejected: tuple[str, ...] = ()
    model_calls: int = 0
    usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.sn_id,
            "result": self.result,
            "rule": self.rule,
            "words": list(self.words),
            "evidence": self.evidence,
            "rules_version": self.rules_version,
            "string_result": self.string_result,
            "string_rules": list(self.string_rules),
            "model_calls": self.model_calls,
            "model_verdict": self.model_verdict,
            "model_rule": self.model_rule,
            "model_rejected": list(self.model_rejected),
            "usd": self.usd,
        }


def _state_from_record(record: Mapping[str, Any]) -> NameModelRead:
    """Rebuild a read written to a checkpoint, so a resumed read skips it."""
    return NameModelRead(
        sn_id=str(record["name"]),
        result=str(record["result"]),
        rule=record.get("rule"),
        words=tuple(record.get("words") or ()),
        evidence=str(record.get("evidence") or ""),
        rules_version=str(record.get("rules_version") or ""),
        string_result=str(record.get("string_result") or ""),
        string_rules=tuple(record.get("string_rules") or ()),
        model_verdict=record.get("model_verdict"),
        model_rule=record.get("model_rule"),
        model_rejected=tuple(record.get("model_rejected") or ()),
        model_calls=int(record.get("model_calls") or 0),
        usd=float(record.get("usd") or 0.0),
    )


@dataclass
class ModelReadResult:
    """The whole population's model read at one rules version."""

    live_names: int
    rules_version: str
    states: tuple[NameModelRead, ...]
    model_calls: int
    usd: float
    open_edge_cases: tuple[str, ...]

    def counts_by_result(self) -> dict[str, int]:
        counts = {RESULT_CONFORMS: 0, RESULT_BREAKS: 0, RESULT_EDGE: 0}
        for state in self.states:
            counts[state.result] = counts.get(state.result, 0) + 1
        return counts

    def counts_by_rule(self) -> dict[str, dict[str, int]]:
        counts = {rule: {"breaking": 0, "edge_case": 0} for rule in NAMING_RULES}
        for state in self.states:
            if state.rule not in counts:
                continue
            if state.result == RESULT_BREAKS:
                counts[state.rule]["breaking"] += 1
            elif state.result == RESULT_EDGE:
                counts[state.rule]["edge_case"] += 1
        return counts

    @property
    def breaking(self) -> tuple[NameModelRead, ...]:
        return tuple(s for s in self.states if s.result == RESULT_BREAKS)

    @property
    def edge_cases(self) -> tuple[NameModelRead, ...]:
        return tuple(s for s in self.states if s.result == RESULT_EDGE)

    def state_for(self, sn_id: str) -> NameModelRead:
        for state in self.states:
            if state.sn_id == sn_id:
                return state
        return None


def rules_config() -> dict[str, Any]:
    """The naming-rules file, read through the shared prompt-config loader."""
    from iter_codex.llm.prompt_loader import load_prompt_config

    return load_prompt_config("sn_composition_rules")


def rules_version() -> str:
    """The version of the rules file this reader renders."""
    return str(rules_config().get("version") or "unknown")


def refuse_behind_adopted(version: str) -> None:
    """Refuse a read at a rules version older than the adopted one.

    The adopted reader's threshold was fixed on probabilities produced at
    :data:`ADOPTED_RULES_VERSION`. An older version asks a different question,
    so its probability is not comparable at that threshold and the reading
    would not be the one measured. Newer versions are read: a ruling that
    raises the version raises the question with it, and the record stamps the
    version each verdict was read at.
    """
    if Version(str(version)) < Version(ADOPTED_RULES_VERSION):
        raise RulesVersionBehindAdopted(
            f"rules version {version!r} is older than the adopted "
            f"{ADOPTED_RULES_VERSION}; a reading at it answers a different "
            "question than the threshold was fixed on"
        )


def adopted_threshold() -> float:
    """The adopted reader's threshold, from its configured seat."""
    from iter_codex.settings import get_sn_name_reading_threshold

    return get_sn_name_reading_threshold()


def whole_rule_question(rules_text: str | None = None) -> dict[str, Any]:
    """The adopted reader's one question, over the current rules text."""
    return {
        "breaks": {
            "type": "noul",
            "instructions": ADOPTED_QUESTION_PREFIX
            + "\n\n"
            + (rules_text or reading_rules_text()),
        }
    }


@lru_cache(maxsize=1)
def open_edge_case_names() -> tuple[str, ...]:
    """The cases the rules leave open, by the file's own example names."""
    names: list[str] = []
    for entry in rules_config().get("open_edge_cases") or []:
        example = str(entry.get("example") or "").strip()
        if example:
            names.append(example)
    return tuple(names)


def rule_block(
    rule: Mapping[str, Any],
    rulings: Sequence[str] = (),
    *,
    heading: str = "## {rule_id} {title}",
    good_label: str = "Good: ",
    bad_label: str = "Bad: ",
    ruling_label: str = "Ruling: ",
    quote_forms: bool = False,
    omit_examples: Sequence[str] = (),
) -> list[str]:
    """One rule's heading, text, conforming and breaking forms, and rulings.

    This is the only place the rules file's per-rule shape is read, so the
    whole-rules document and a single-rule question cannot drift apart in the
    fields they carry. A caller supplies its own heading and labels because
    the two are read in different registers, and ``omit_examples`` drops a
    scored name from the forms it would otherwise be shown inside.
    """
    rule_id = str(rule.get("id") or "")
    title = str(rule.get("title") or rule_id)
    parts = [
        heading.format(rule_id=rule_id, title=title),
        str(rule.get("rule") or "").strip(),
    ]
    omitted = set(omit_examples)

    def forms(key: str) -> list[str]:
        return [str(item) for item in rule.get(key) or () if str(item) not in omitted]

    def line(label: str, items: Sequence[str]) -> str:
        shown = [f"`{item}`" for item in items] if quote_forms else list(items)
        return label + ", ".join(shown)

    good = forms("examples_good")
    if good:
        parts.append(line(good_label, good))
    bad = forms("examples_bad")
    if bad:
        parts.append(line(bad_label, bad))
    parts.extend(ruling_label + ruling for ruling in rulings)
    return parts


@lru_cache(maxsize=1)
def reading_rules_text() -> str:
    """The rules, the lead's rulings and the open cases, rendered from the file.

    The same file the generation and review prompts render, so a ruling that
    changes a rule reaches this reader at the version that carries it.
    """
    config = rules_config()
    version = str(config.get("version") or "unknown")
    parts = [f"Rules version: {version}", ""]
    for rule in config.get("composition_rules") or []:
        rule_id = str(rule.get("id") or "")
        if rule_id not in _RULE_IDS:
            continue
        parts.extend(rule_block(rule, quote_forms=True))
        parts.append("")
    rulings = config.get("edge_case_rulings") or []
    if rulings:
        parts.append("## Lead rulings on edge cases")
        for entry in rulings:
            parts.append(
                "- {} {} ({}): {}".format(
                    entry.get("date"),
                    entry.get("rule"),
                    entry.get("example"),
                    str(entry.get("ruling") or "").strip(),
                )
            )
        parts.append("")
    open_cases = config.get("open_edge_cases") or []
    if open_cases:
        parts.append("## Cases the rules leave open (list as edge_case, never decide)")
        for entry in open_cases:
            parts.append(
                "- {} {}: {}".format(
                    entry.get("date"),
                    entry.get("example"),
                    str(entry.get("awaiting") or "").strip(),
                )
            )
    return "\n".join(parts)


MODEL_INSTRUCTIONS = """You read one IMAS standard name against seven naming rules. You are given the name, its unit, its definition, the definition's documentation, and the data-dictionary source descriptions.

__RULES__

Work in four steps, writing each step out.

Step 1. Name quantity: in one short sentence, the quantity the NAME states, as the name's own head noun phrase.
Step 2. Definition quantity: the quantity the DEFINITION measures, copied as its own head noun phrase from the definition, quoting the decisive words.
Step 3. Missing qualifiers: list every content word or phrase in the definition's quantity phrase that the name does NOT contain. For each, decide whether removing it changes the number (a different component, base quantity, normalisation, counting convention, derived rate or source or transfer, or element scope), or whether it is only a specification of where or how the same quantity is evaluated (a locus, a context, a reconstruction, a species pair, a sub-unit, an averaging, an integration). Put value-changing words in "missing_qualifiers" and specification words in "specification_words". Use [] for either when there are none.
Step 4. Then decide exactly one verdict, and in "probability_of_break" give the probability, between 0 and 1, that this name breaks at least one of the rules when read with its unit, definition, documentation and source descriptions. Answer the probability; the catalog applies a fixed bar to it and the bar is not yours to choose.

The distinction in Step 3 is the whole reading. A name may leave WHERE or HOW a quantity is evaluated to the definition, under NR-2. A name may not leave out a word that makes the definition's number a different number. Read the unit: it is a fact about the number. A dimensioned quantity whose unit is 1 (for example pressure with unit 1) is a normalized or weighted quantity and the name must say so.

What belongs to the definition under NR-2, so it is not a break:
- an averaging, an integration or where and how a quantity is evaluated: "flux-surface-averaged", "volume-averaged", "volume-integrated", "line-integrated", "concentration-weighted", "cumulative" over a path, a reconstruction context, a species pair, a sub-unit. The name states the quantity and the definition states how it is evaluated, so a name whose only difference from its definition is that context conforms.
- a generic parent name that leaves its children's specialisation open (NR-4): it names the general quantity its children specialise, and each child states its own specialisation.

Cues that a missing word changes the number, and so breaks NR-1:
- a projection or component: "line-of-sight projection", "toroidal component", "parallel component";
- a base physical quantity: "electron temperature" where the name says decay time of electrons, "toroidal angular momentum" where the name says momentum;
- a derived operation the name drops: the definition measures a "source term", "source rate" or "transfer density" and the name says momentum, rate or torque;
- a counting convention: "equivalent electrons", "counting each atom according to its nuclear charge", "apparent" versus "thermodynamic";
- a band or nominal qualifier: "central wavelength" where the name says wavelength;
- an element scope: "one conductor element" where the name says the coil;
- a charge class: a bare species where the definition's population is ions only, or neutrals only;
- a rate or flux named as a count or a bare quantity: the definition measures a rate or a flux and the name says a count, or the name says rate, flux or source without saying what it carries while the unit's numerator is a number of particles, an energy or a charge;
- a qualifier the definition measures and the name omits when it changes the number: "photon" versus energy radiance, "launched" versus deposited or absorbed power, a square-root or normalized flux coordinate versus the plain coordinate.

A term with a settled meaning is used only with that meaning (NR-5). These pairs are breaks when the definition measures the first and the name says the second:
- a curvature or radius of curvature where the name says the object's radius;
- a spreading or diffusion parameter where the name says a decay length;
- a displacement where the name says a unit vector;
- a mass or a fitting residual where the name says a weight;
- a sign where the name says a parity.

Two readings are not breaks, and each has a settled meaning in the catalog:
- The definition names the same quantity by an equivalent technical term. A flow is often stated as a throughput: the data dictionary gives a gas flow rate the pressure-volume throughput unit Pa.m^3.s^-1, so "gas flow" and "pressure-volume throughput" are the same number.
- The definition states a convention on the value the name already states. Where the name carries "effective", "net" or "signed", a definition's "signed" or "positive means ..." describes the number that word already names; it is not a word the name leaves out.
- The name states the statistic or the value the definition expands. A quantity named `fluctuating_...` whose definition is the standard deviation of the fluctuations states that statistic, a power the definition calls the power still carried at the end of a trajectory is the beam's residual power, and a relative count whose definition gives a count per particle states the count. Read the name's qualifier before deciding the definition adds a word.
- A component of a unit vector is a direction cosine. A name whose head is `unit_vector` and whose definition gives a signed direction cosine states one number, not two.
- In this catalog a hydrogen count that the definition fixes to protium is written `hydrogen_...`: the ratio rulings name a protium-ion count `hydrogen_ion_density`, and the definition states that hydrogen denotes protium. Do not require the isotope word where the definition fixes the isotope.
- A quantity that describes what an instrument component admits, such as an acceptance or an étendue, is owned by that component even where its definition names the channel the component sits in.

Verdicts:
- "conforms": the name states the quantity the definition measures and breaks none of the rules.
- "breaks_a_rule": the quantities differ, or the name breaks a rule. Name the rule NR-1, NR-3, NR-4, NR-5, NR-6 or NR-7. (NR-2 governs what belongs in a definition and is not a breaking rule here.)
- "edge_case": the rules genuinely leave the case open. Use this only when the rules file lists the case as open, never merely because you are unsure.

Owner and transfer (NR-3, NR-6) are rules about the catalog, not only about the definition:
- NR-3: if the locus is a thing that exists many times in a tokamak (a "measurement position", an "axis", a "boundary", a "target", a "channel", a "gauge", "filter", a diagnostic, a surface), the name must name its owner unless that locus is unique in the catalog, and it must name the right owner. A normal to a control surface is not a normal to a flux surface; a midplane coordinate without its flux surface reads as one point rather than a family.
- NR-6: in a transfer ("due to" collisions, drift, injection), the name must say which population receives the quantity as well as which supplies it. A population qualifier such as "co-passing" or "counter-passing" belongs to the donor: a name that attaches it to the receiving quantity reads as the recipient's property.

A generic parent name that states the general quantity its children specialise conforms under NR-1 and NR-4.

For "breaks_a_rule", quote the shortest words that show the problem. Every quote must be copied exactly from the name, unit, definition, documentation or source descriptions below; never paraphrase it. Put the quotes in "words" and the reasoning in "reason". For "conforms" and "edge_case", "words" may be empty and "rule" must be "".

Return one JSON object: {"name_quantity": "...", "definition_quantity": "...", "missing_qualifiers": ["..."], "specification_words": ["..."], "mismatch": "...", "verdict": "...", "probability_of_break": 0.0, "rule": "...", "words": ["..."], "reason": "..."}."""


def _instructions() -> str:
    return MODEL_INSTRUCTIONS.replace("__RULES__", reading_rules_text())


def _source_texts(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(text) for text in value if str(text).strip()]


def _text_of(row: Mapping[str, Any]) -> str:
    fields = [
        str(row.get("description") or row.get("definition") or ""),
        str(row.get("documentation") or ""),
        str(row.get("unit") or ""),
    ]
    fields.extend(_source_texts(row.get("source_descriptions")))
    return "\n".join(fields)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


# Facts about a record that its own wording hides. Each is a shape the rules
# treat as a break and that a definition can state in words the name and the
# unit contradict, so the model is told the fact and left to decide.
_ABSENT_QUANTITY_NOUNS = frozenset({"current", "temperature"})
_CARRIER_NOUNS = frozenset(
    {
        "particle",
        "particles",
        "electron",
        "electrons",
        "ion",
        "ions",
        "neutron",
        "neutrons",
        "photon",
        "photons",
        "energy",
        "power",
        "charge",
        "mass",
        "momentum",
        "current",
        "heat",
    }
)


def _name_spaced(row: Mapping[str, Any]) -> str:
    name = str(row.get("sn_id") or row.get("name") or "")
    return re.sub(r"[_\-]+", " ", name).strip().lower()


def _record_text(row: Mapping[str, Any]) -> str:
    return _normalise(_text_of(row))


def _absent_quantity_words(name: str, record: str) -> set[str]:
    """Quantity nouns in the record's first sentence that the name omits."""
    first = re.split(r"(?<=[.;])\s", record, maxsplit=1)[0]
    words = set(re.findall(r"[a-z0-9]+", first))
    return (words & _ABSENT_QUANTITY_NOUNS) - set(name.split())


def mechanical_hints(row: Mapping[str, Any]) -> list[str]:
    """Shape-level observations for the model, not verdicts.

    Each is a fact about the record that a reader can check and that the
    definition's own wording tends to hide. They are shown as hints, so a
    definition which borrows the name's word does not settle the reading.
    """
    name = _name_spaced(row)
    record = _record_text(row)
    unit = _normalise(row.get("unit"))
    hints: list[str] = []

    absent = sorted(_absent_quantity_words(name, record))
    if absent:
        hints.append(
            "The record's own quantity phrase names "
            + ", ".join(f"'{word}'" for word in absent)
            + ", which the name does not contain. Decide whether the omission "
            "changes the number or only where or how the same quantity is "
            "evaluated."
        )

    if "angle between" in record and "tilt" in name:
        hints.append(
            "The record measures the angle between two things, which is a "
            "relative angle; 'tilt' names the orientation of one object, "
            "which is a different angle."
        )

    if re.search(
        r"count(?:ing|s)? each .{0,80}(?:nuclear charge|charge|equivalent)", record
    ) or re.search(r"equivalent[- ]electron", record):
        hints.append(
            "The record counts equivalent electrons (each particle weighted by "
            "its nuclear charge) or equivalent particles, while the name does "
            "not say so."
        )

    tokens = name.split()
    head = tokens[-1] if tokens else ""

    if (
        "count" in tokens
        and unit
        and ("/s" in unit or "s^-1" in unit or "s**-1" in unit or "s-1" in unit)
    ):
        hints.append(
            f"The name says a count while the unit '{unit}' is a rate. Decide "
            "whether a count and a rate are the same number here."
        )

    carriers = sorted(
        (set(re.findall(r"[a-z]+", record)) & _CARRIER_NOUNS) - set(tokens)
    )
    bare_head = (
        head in {"rate", "source", "flux"}
        and not (_CARRIER_NOUNS & set(tokens))
        and "magnetic" not in tokens
    )
    if bare_head and carriers:
        hints.append(
            "The name's head is '"
            + head
            + "' and does not say what it carries, while the record names "
            + ", ".join(f"'{word}'" for word in carriers[:3])
            + ". Decide whether the name states the same quantity."
        )

    if "sign of" in record and "parity" in tokens and "sign" not in tokens:
        hints.append(
            "The record measures a sign while the name says a parity. Decide "
            "whether a parity is that sign."
        )

    if "control surface" in record and "flux surface" not in record:
        if "flux surface" in name:
            hints.append(
                "The record's locus is a control surface while the name says a "
                "flux surface. Decide whether the name names the right owner."
            )

    if ("co passing" in name or "counter passing" in name) and re.search(
        r"due to .{0,40}(collision|collisional|transfer)", record
    ):
        hints.append(
            "The name carries a population qualifier on a transfer that the "
            "record attributes to collisions. Decide whether the qualifier "
            "belongs to the donor population rather than to the quantity "
            "received."
        )

    name_power_image = {"launched", "deposited", "absorbed"} & set(tokens)
    record_power_image = {"launched", "deposited", "absorbed"} & set(
        re.findall(r"[a-z]+", record)
    )
    if (
        name_power_image
        and record_power_image
        and name_power_image.isdisjoint(record_power_image)
    ):
        hints.append(
            "The name and the record place power differently among launched, "
            "deposited and absorbed. Those are different numbers at different "
            "places; decide which the record measures."
        )

    if (
        "radiance" in name
        and "photon" in record
        and "photon" not in name
        and unit
        and "s^-1" in unit
    ):
        hints.append(
            "The record's radiance is a photon radiance while the name says a "
            "bare radiance. Photon and energy radiance differ by the photon "
            "energy; decide which the record measures."
        )

    return hints


def _quoted_words(answer: NameModelAnswer) -> list[str]:
    values = [str(word) for word in answer.words]
    if not any(_normalise(word) for word in values) and _normalise(answer.quote):
        values = [answer.quote]
    return [word.strip() for word in values if word.strip()]


def _verdict(value: str) -> str | None:
    key = re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())
    return _VERDICT_ALIASES.get(key)


def _grounded(words: Sequence[str], row: Mapping[str, Any]) -> bool:
    """Whether every quote appears in the record the reader was given."""
    name = str(row.get("sn_id") or row.get("name") or "")
    haystack = _normalise("\n".join([name, _text_of(row)]))
    return bool(words) and all(_normalise(word) in haystack for word in words)


def probability_of_break(answer: NameModelAnswer) -> float | None:
    """The answer's own probability that the name breaks a rule, or ``None``."""
    value = answer.probability_of_break
    if value is None:
        return None
    try:
        probability = float(value)
    except (TypeError, ValueError):
        return None
    if not 0.0 <= probability <= 1.0:
        return None
    return probability


def grounded_verdict(
    answer: NameModelAnswer, row: Mapping[str, Any]
) -> tuple[str | None, str | None, list[str], str]:
    """The answer's grounded verdict, rule and words, before the seat's bar.

    The reason is a stable token so the evidence can count rejections by cause.
    An NR-2 break is rejected: the rule says a specification conforms, so a
    model that breaks it for carrying a locus has the rule backwards, and the
    duplicate exception NR-2 makes belongs to the string read, which knows the
    catalog population the model is not given.
    """
    verdict = _verdict(answer.verdict)
    if verdict is None:
        return None, None, [], "unknown_verdict"
    rule = str(answer.rule or "").strip().upper()
    words = _quoted_words(answer)
    if verdict == RESULT_CONFORMS:
        return RESULT_CONFORMS, None, [], ""
    if verdict == RESULT_EDGE:
        return RESULT_EDGE, rule if rule in _RULE_IDS else None, words, ""
    if rule not in _RULE_IDS:
        return None, None, words, "unknown_rule"
    if rule == "NR-2":
        return None, None, words, "specification_is_not_a_break"
    if not words:
        return None, None, [], "no_words"
    if not _grounded(words, row):
        return None, None, words, "words_not_in_text"
    return RESULT_BREAKS, rule, words, ""


def validate_answer(
    answer: NameModelAnswer, row: Mapping[str, Any], bar: float | None = None
) -> tuple[str | None, str | None, list[str], str]:
    """The answer's grounded verdict with the seat's bar applied, or ``None``.

    A break is taken only when the answer grounds it and its own probability
    clears the bar fitted for the seat's model. The bar belongs to the model
    that answered, so a model swapped in without a refit is refused in
    :func:`chat_seat` before its answers can be read at another model's bar.
    An answer that carries no readable probability (absent, non-numeric, or
    outside 0..1) is refused rather than read on its grounded verdict alone:
    taking it as a break would bypass the bar the seat was measured at, so the
    answer abstains instead.

    ``bar`` is the calibration's own hook: the measurement scores a candidate
    bar without moving the seat's configured bar. Production passes none.
    """
    verdict, rule, words, reason = grounded_verdict(answer, row)
    if verdict != RESULT_BREAKS or reason:
        return verdict, rule, words, reason
    probability = probability_of_break(answer)
    if probability is None:
        return None, None, words, "probability_unreadable"
    threshold = chat_seat().threshold if bar is None else bar
    if probability < threshold:
        return None, None, words, "probability_below_bar"
    return verdict, rule, words, reason


def record_text(row: Mapping[str, Any]) -> str:
    name = str(row.get("sn_id") or row.get("name") or "")
    lines = [f"Name: {name}"]
    if row.get("unit"):
        lines.append(f"Unit: {row['unit']}")
    definition = str(row.get("description") or row.get("definition") or "")
    lines.append(f"Definition: {definition}")
    documentation = str(row.get("documentation") or "")
    if documentation and documentation != definition:
        lines.append(f"Documentation: {documentation}")
    sources = _source_texts(row.get("source_descriptions"))
    if sources:
        lines.append("Source descriptions:")
        lines.extend(f"[{index}] {text}" for index, text in enumerate(sources, 1))
    return "\n".join(lines)


# The recorded reading rounds import the private spelling, and the reports they
# submitted pin the bytes of the scripts that call it, so the name cannot move.
_row_text = record_text


def model_messages(
    row: Mapping[str, Any],
    string_read: NameRuleRead | None = None,
    rules_text: str | None = None,
) -> list[dict[str, str]]:
    """The two messages that put one name to the model.

    The string reader's findings are shown as hints the model is told to
    verify rather than trust: they are exact but blind to a name whose words
    contradict its own definition, which is the case this reader exists for.
    """
    system = MODEL_INSTRUCTIONS.replace("__RULES__", rules_text or reading_rules_text())
    hints: list[str] = []
    if string_read is not None:
        for finding in string_read.findings:
            hints.append(f"- {finding.rule} {finding.verdict}: {finding.evidence}")
    hints.extend(f"- shape: {hint}" for hint in mechanical_hints(row))
    user = record_text(row)
    user += "\n\nMechanical rule-match hints (verify, do not trust):\n"
    user += "\n".join(hints) if hints else "none"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def ask_model(messages: list[dict[str, str]]) -> tuple[NameModelAnswer, float]:
    """Put one name to the model seat this reader is registered under."""
    from iter_codex.discovery.base.llm import call_llm_structured

    answer, cost, _tokens = call_llm_structured(
        model=chat_seat().model,
        messages=messages,
        response_model=NameModelAnswer,
        temperature=0.0,
        timeout=600,
        service="standard-names",
    )
    return answer, float(cost or 0.0)


Ask = Callable[[list[dict[str, str]]], tuple[NameModelAnswer, float]]


def _string_rule(string_read: NameRuleRead) -> str:
    if string_read.result == RESULT_EDGE and string_read.edge_rules:
        return string_read.edge_rules[0]
    if string_read.result == RESULT_BREAKS and string_read.breaking_rules:
        return string_read.breaking_rules[0]
    return ""


def _string_words(string_read: NameRuleRead, rule: str) -> list[str]:
    for finding in string_read.findings:
        if finding.rule == rule and finding.verdict == RESULT_BREAKS:
            return list(finding.words)
    return []


def _string_evidence(string_read: NameRuleRead, rule: str = "") -> str:
    for finding in string_read.findings:
        if finding.verdict != string_read.result:
            continue
        if rule and finding.rule != rule:
            continue
        return str(finding.evidence or "")
    return ""


def read_name_with_model(
    row: Mapping[str, Any],
    string_read: NameRuleRead,
    *,
    ask: Ask | None = None,
    rules_text: str | None = None,
    rules_version_value: str | None = None,
    bar: float | None = None,
) -> NameModelRead:
    """Read one name with the model, falling back to the string read.

    The rules file's open cases get no verdict: they are listed as
    ``edge_case`` with the rule that is awaiting a ruling.

    The model is authoritative when its answer is grounded, because it reads
    the definition, which the string reader cannot see. A rejected answer (an
    unknown verdict or rule, no quote, a quote not in the record, or an NR-2
    break) falls back to the string read and records why, so the evidence says
    which names the fallback read.

    A string break stands even when the model conforms. The string reader's
    detectors are exact and quote the record, and they carry the lead's ruled
    verdicts; a model answer that grounds no break of its own cannot show the
    string finding is wrong. A model break the string reader does not see is
    taken instead, so the reading is the union of the two.
    """
    name = str(row.get("sn_id") or row.get("name") or "")
    version = rules_version_value or string_read.rules_version
    open_cases = set(open_edge_case_names())
    if name in open_cases:
        rule = next(
            (
                str(entry.get("rule") or "")
                for entry in rules_config().get("open_edge_cases") or []
                if str(entry.get("example") or "") == name
            ),
            "",
        )
        return NameModelRead(
            sn_id=name,
            result=RESULT_EDGE,
            rule=rule or None,
            words=(),
            evidence="listed as an open case in the rules file; no verdict",
            rules_version=version,
            string_result=string_read.result,
            string_rules=tuple(string_read.breaking_rules),
        )

    ask = ask or ask_model
    rejected: list[str] = []
    answer: NameModelAnswer | None = None
    usd = 0.0
    calls = 0
    verdict: str | None = None
    rule: str | None = None
    words: list[str] = []
    for _ in range(MODEL_READS):
        calls += 1
        candidate, cost = ask(model_messages(row, string_read, rules_text))
        usd += cost
        verdict, rule, words, reason = validate_answer(candidate, row, bar)
        if verdict is None:
            rejected.append(reason)
            continue
        answer = candidate
        break

    string_breaks = string_read.result == RESULT_BREAKS
    if answer is not None and verdict is not None:
        if verdict != RESULT_BREAKS and string_breaks:
            result = RESULT_BREAKS
            rule = _string_rule(string_read)
            evidence = (
                f"{_string_evidence(string_read, rule)} The model read {verdict}."
            ).strip()
            words = _string_words(string_read, rule)
        else:
            result = verdict
            evidence = str(answer.reason or answer.mismatch or "").strip()
        model_verdict = answer.verdict
        model_rule = answer.rule
    else:
        result = string_read.result
        rule = _string_rule(string_read) or None
        evidence = _string_evidence(string_read)
        words = (
            _string_words(string_read, rule) if result == RESULT_BREAKS and rule else []
        )
        model_verdict = None
        model_rule = None

    return NameModelRead(
        sn_id=name,
        result=result,
        rule=rule,
        words=tuple(words),
        evidence=evidence,
        rules_version=version,
        string_result=string_read.result,
        string_rules=tuple(string_read.breaking_rules),
        model_verdict=model_verdict,
        model_rule=model_rule,
        model_rejected=tuple(rejected),
        model_calls=calls,
        usd=usd,
    )


def build_model_read(
    rows: Sequence[Mapping[str, Any]],
    *,
    ask: Ask | None = None,
    rules_version_value: str | None = None,
    workers: int = 16,
    checkpoint: Path | None = None,
) -> ModelReadResult:
    """Read every row (one live name each) with the model at one rules version.

    ``checkpoint`` is a JSON-lines file appended to as each name completes and
    read back on a restart. A record written at another rules version is read
    again, because a ruling that raised the version asks a different question
    of that name.
    """
    from concurrent.futures import ThreadPoolExecutor

    from iter_codex.standard_names.audits import build_rules_read

    version = rules_version_value or rules_version()
    string_read = build_rules_read(list(rows), version)
    ordered = sorted(rows, key=lambda item: str(item.get("sn_id") or ""))

    done: dict[str, NameModelRead] = {}
    if checkpoint is not None and checkpoint.is_file():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            state = _state_from_record(json.loads(line))
            if state.rules_version == version:
                done[state.sn_id] = state
    lock = threading.Lock()

    def read(row):
        name = str(row.get("sn_id") or "")
        prior = string_read.state_for(name)
        if prior is None:
            return None
        if name in done:
            return done[name]
        state = None
        for attempt in range(_READ_ATTEMPTS):
            try:
                state = read_name_with_model(
                    row, prior, ask=ask, rules_version_value=version
                )
                break
            except Exception as exc:  # noqa: BLE001 - re-raised unless transient
                if attempt + 1 == _READ_ATTEMPTS or not _transient(exc):
                    raise
                time.sleep(_READ_RETRY_SECONDS * (2**attempt))
        if state is None:
            raise RuntimeError(f"no read for {name}")
        if checkpoint is not None:
            with lock, checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(state.to_dict()) + "\n")
        return state

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(read, ordered))
    else:
        results = [read(row) for row in ordered]

    states = [state for state in results if state is not None]
    return ModelReadResult(
        live_names=len(states),
        rules_version=version,
        states=tuple(states),
        model_calls=sum(state.model_calls for state in states),
        usd=sum(state.usd for state in states),
        open_edge_cases=open_edge_case_names(),
    )


# ---------------------------------------------------------------------------
# The adopted reader: the whole-rule question at the threshold the final
# holdout fixed, read over the whole catalogue.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdoptedNameRead:
    """One name's verdict from the adopted reader and the rules reader.

    ``probability`` is the adopted reader's answer to the whole-rule question,
    or ``None`` when it returned none and the reading is recorded as refused.
    A break's ``rule`` and ``words`` come from the rules reader's exact
    detectors where they see the rule; a break only the model reads carries no
    rule rather than a guessed one, so the by-rule counts say how much of the
    reading is unattributed.
    """

    sn_id: str
    result: str
    rule: str | None
    words: tuple[str, ...]
    evidence: str
    probability: float | None
    refusal: str
    rules_version: str
    domain: str
    string_result: str
    string_rules: tuple[str, ...]
    usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.sn_id,
            "result": self.result,
            "rule": self.rule,
            "words": list(self.words),
            "evidence": self.evidence,
            "probability": self.probability,
            "refusal": self.refusal,
            "rules_version": self.rules_version,
            "domain": self.domain,
            "string_result": self.string_result,
            "string_rules": list(self.string_rules),
            "usd": self.usd,
        }


def _state_from_adopted_record(record: Mapping[str, Any]) -> AdoptedNameRead:
    """Rebuild a read written to a checkpoint, so a resumed read skips it."""
    value = record.get("probability")
    return AdoptedNameRead(
        sn_id=str(record["name"]),
        result=str(record.get("result") or ""),
        rule=record.get("rule"),
        words=tuple(record.get("words") or ()),
        evidence=str(record.get("evidence") or ""),
        probability=None if value is None else float(value),
        refusal=str(record.get("refusal") or ""),
        rules_version=str(record.get("rules_version") or ""),
        domain=str(record.get("domain") or ""),
        string_result=str(record.get("string_result") or ""),
        string_rules=tuple(record.get("string_rules") or ()),
        usd=float(record.get("usd") or 0.0),
    )


@dataclass
class AdoptedCatalogRead:
    """Every live name read once with the adopted reader, at one rules version."""

    live_names: int
    rules_version: str
    model: str
    threshold: float
    states: tuple[AdoptedNameRead, ...]
    model_calls: int
    usd: float

    def counts_by_result(self) -> dict[str, int]:
        counts = {
            RESULT_CONFORMS: 0,
            RESULT_BREAKS: 0,
            RESULT_EDGE: 0,
            RESULT_REFUSED: 0,
        }
        for state in self.states:
            counts[state.result] = counts.get(state.result, 0) + 1
        return counts

    def counts_by_rule(self) -> dict[str, int]:
        counts = dict.fromkeys(NAMING_RULES, 0)
        counts["unattributed"] = 0
        for state in self.breaks:
            key = state.rule if state.rule in NAMING_RULES else "unattributed"
            counts[key] += 1
        return counts

    def counts_by_domain(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for state in self.states:
            key = state.domain or "unclassified"
            bucket = counts.setdefault(
                key,
                {"live": 0, "breaking": 0, "edge_case": 0, "refused": 0},
            )
            bucket["live"] += 1
            if state.result == RESULT_BREAKS:
                bucket["breaking"] += 1
            elif state.result == RESULT_EDGE:
                bucket["edge_case"] += 1
            elif state.result == RESULT_REFUSED:
                bucket["refused"] += 1
        return dict(
            sorted(counts.items(), key=lambda item: (-item[1]["live"], item[0]))
        )

    @property
    def breaks(self) -> tuple[AdoptedNameRead, ...]:
        return tuple(s for s in self.states if s.result == RESULT_BREAKS)

    @property
    def edge_cases(self) -> tuple[AdoptedNameRead, ...]:
        return tuple(s for s in self.states if s.result == RESULT_EDGE)

    @property
    def refusals(self) -> tuple[AdoptedNameRead, ...]:
        return tuple(s for s in self.states if s.result == RESULT_REFUSED)

    def to_record(self, *, ceiling_usd: float = 5.0) -> dict[str, Any]:
        """The reading as a committed record: counts, every break, and spend.

        The per-name states carry whole definitions, so they are written to
        the run directory rather than committed; this record carries what a
        reader checks, and each break's own evidence.
        """
        breaks = [
            {
                "name": state.sn_id,
                "domain": state.domain or "unclassified",
                "rule": state.rule or "unattributed",
                "probability": state.probability,
                "words": list(state.words),
                "evidence": state.evidence,
            }
            for state in self.breaks
        ]
        return {
            "design": {
                "reader": self.model,
                "seat": ADOPTED_SEAT,
                "rules_version": self.rules_version,
                "adopted_rules_version": ADOPTED_RULES_VERSION,
                "threshold": self.threshold,
                "question_sha256": _sha256_text(
                    str(whole_rule_question()["breaks"]["instructions"])
                ),
                "reads_per_name": MODEL_READS,
            },
            "live_names": self.live_names,
            "counts_by_result": self.counts_by_result(),
            "counts_by_rule": self.counts_by_rule(),
            "counts_by_domain": self.counts_by_domain(),
            "breaks": breaks,
            "refusals": [
                {"name": state.sn_id, "reason": state.refusal}
                for state in self.refusals
            ],
            "spend": {
                "usd": round(self.usd, 6),
                "ceiling_usd": ceiling_usd,
                "within_ceiling": self.usd <= ceiling_usd,
                "model_calls": self.model_calls,
            },
        }


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_adopted(
    row: Mapping[str, Any],
    probability: float | None,
    string_read: NameRuleRead,
    *,
    rules_version_value: str | None = None,
    threshold: float | None = None,
) -> AdoptedNameRead:
    """Read one name from its whole-rule probability and the rules reader.

    A probability at or above ``threshold`` is a break; below it the adopted
    reader read the name as conforming. The rules reader is exact and quotes
    the record, so its breaks stand even when the model reads conforming, and
    it attributes the rule and the words wherever it sees them.

    A name the rules file lists as an open case gets no verdict: it is
    ``edge_case``, listed for the lead, and no model call is spent on it.
    """
    name = str(row.get("sn_id") or row.get("name") or "")
    version = rules_version_value or string_read.rules_version
    refuse_behind_adopted(version)
    limit = adopted_threshold() if threshold is None else float(threshold)
    domain = str(row.get("physics_domain") or "")
    string_rules = tuple(string_read.breaking_rules)

    if name in set(open_edge_case_names()):
        rule = next(
            (
                str(entry.get("rule") or "")
                for entry in rules_config().get("open_edge_cases") or []
                if str(entry.get("example") or "") == name
            ),
            "",
        )
        return AdoptedNameRead(
            sn_id=name,
            result=RESULT_EDGE,
            rule=rule or None,
            words=(),
            evidence="listed as an open case in the rules file; no verdict",
            probability=probability,
            refusal="",
            rules_version=version,
            domain=domain,
            string_result=string_read.result,
            string_rules=string_rules,
        )

    if probability is None:
        return AdoptedNameRead(
            sn_id=name,
            result=RESULT_REFUSED,
            rule=None,
            words=(),
            evidence="the adopted reader returned no probability; no verdict",
            probability=None,
            refusal="no_probability",
            rules_version=version,
            domain=domain,
            string_result=string_read.result,
            string_rules=string_rules,
        )

    value = float(probability)
    reads_break = value >= limit
    string_breaks = string_read.result == RESULT_BREAKS
    rule = (_string_rule(string_read) or None) if string_breaks else None
    words: tuple[str, ...] = ()
    if reads_break or string_breaks:
        result = RESULT_BREAKS
        if rule is not None:
            words = tuple(_string_words(string_read, rule))
        else:
            words = ()
        if reads_break and words:
            evidence = (
                f"read as breaking at p={value:.3f}, at or above the adopted "
                f"threshold {limit:.3f}; the rules reader quotes: " + "; ".join(words)
            )
        elif reads_break:
            evidence = (
                f"read as breaking at p={value:.3f}, at or above the adopted "
                f"threshold {limit:.3f}; the rules reader names no rule"
            )
        else:
            evidence = (
                f"{_string_evidence(string_read, rule or '')} "
                f"The adopted reader read conforming at p={value:.3f} but the "
                "rules reader quotes the words."
            ).strip()
    elif string_read.result == RESULT_EDGE:
        return AdoptedNameRead(
            sn_id=name,
            result=RESULT_EDGE,
            rule=(string_read.edge_rules[0] if string_read.edge_rules else None),
            words=(),
            evidence="the rules reader lists the case as open; no verdict",
            probability=value,
            refusal="",
            rules_version=version,
            domain=domain,
            string_result=string_read.result,
            string_rules=string_rules,
        )
    else:
        result = RESULT_CONFORMS
        rule = None
        words = ()
        evidence = (
            f"read as conforming at p={value:.3f}, below the adopted threshold "
            f"{limit:.3f}"
        )
    return AdoptedNameRead(
        sn_id=name,
        result=result,
        rule=rule,
        words=words,
        evidence=evidence,
        probability=value,
        refusal="",
        rules_version=version,
        domain=domain,
        string_result=string_read.result,
        string_rules=string_rules,
    )


def ask_adopted(row: Mapping[str, Any]) -> tuple[float | None, float]:
    """Put one name's record to the adopted reader's configured seat.

    Returns the probability of a break and the call's cost. The state and the
    question are the ones the measurement asked, so the fixed threshold
    applies unchanged.
    """
    from iter_codex.discovery.base.llm import call_decisions
    from iter_codex.settings import get_model

    answers, cost = call_decisions(
        get_model(ADOPTED_SEAT),
        {"record": record_text(row)},
        whole_rule_question(),
        service="standard-names",
    )
    return _answer_probability(answers), float(cost or 0.0)


def _answer_probability(answers: Mapping[str, Any]) -> float | None:
    value = answers.get("breaks")
    if not isinstance(value, Mapping):
        return None
    probability = value.get("noul")
    if not isinstance(probability, int | float):
        return None
    number = float(probability)
    if not 0.0 <= number <= 1.0:
        return None
    return number


AdoptedAsk = Callable[[Mapping[str, Any]], tuple[float | None, float]]


def build_adopted_read(
    rows: Sequence[Mapping[str, Any]],
    *,
    ask: AdoptedAsk | None = None,
    rules_version_value: str | None = None,
    threshold: float | None = None,
    workers: int = 8,
    checkpoint: Path | None = None,
) -> AdoptedCatalogRead:
    """Read every row (one live name each) once with the adopted reader.

    ``checkpoint`` is a JSON-lines file appended to as each name completes and
    read back on a restart. A record written at another rules version is read
    again, because a ruling that raised the version asks a different question
    of that name. A rules version older than the adopted one is refused before
    any call is spent.
    """
    from concurrent.futures import ThreadPoolExecutor

    from iter_codex.standard_names.audits import build_rules_read

    version = rules_version_value or rules_version()
    refuse_behind_adopted(version)
    limit = adopted_threshold() if threshold is None else float(threshold)
    reader = ask or ask_adopted
    string_read = build_rules_read(list(rows), version)
    ordered = sorted(rows, key=lambda item: str(item.get("sn_id") or ""))
    open_cases = set(open_edge_case_names())

    done: dict[str, AdoptedNameRead] = {}
    if checkpoint is not None and checkpoint.is_file():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            state = _state_from_adopted_record(json.loads(line))
            if state.rules_version == version:
                done[state.sn_id] = state
    lock = threading.Lock()

    def read(row: Mapping[str, Any]) -> AdoptedNameRead | None:
        name = str(row.get("sn_id") or "")
        prior = string_read.state_for(name)
        if prior is None:
            return None
        if name in done:
            return done[name]
        probability: float | None = None
        usd = 0.0
        if name not in open_cases:
            for attempt in range(_READ_ATTEMPTS):
                try:
                    probability, cost = reader(row)
                    usd += cost
                    break
                except Exception as exc:  # noqa: BLE001 - re-raised unless transient
                    if attempt + 1 == _READ_ATTEMPTS or not _transient(exc):
                        raise
                    time.sleep(_READ_RETRY_SECONDS * (2**attempt))
        state = read_adopted(
            row,
            probability,
            prior,
            rules_version_value=version,
            threshold=limit,
        )
        if usd:
            state = replace(state, usd=usd)
        if checkpoint is not None:
            with lock, checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(state.to_dict()) + "\n")
        return state

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(read, ordered))
    else:
        results = [read(row) for row in ordered]

    states = tuple(state for state in results if state is not None)
    return AdoptedCatalogRead(
        live_names=len(states),
        rules_version=version,
        model=_configured_reader_model(),
        threshold=limit,
        states=states,
        model_calls=sum(1 for state in states if state.probability is not None),
        usd=sum(state.usd for state in states),
    )


def _configured_reader_model() -> str:
    from iter_codex.settings import get_model

    return get_model(ADOPTED_SEAT)


def repair_set(reading: AdoptedCatalogRead) -> tuple[dict[str, Any], ...]:
    """The repair input: every name one reading found breaking, with evidence.

    A repair step consumes this rather than reading the names again, so one
    record is one reading and every repair cites the verdict it acts on.
    """
    return tuple(
        {
            "name": state.sn_id,
            "domain": state.domain,
            "rule": state.rule,
            "words": list(state.words),
            "evidence": state.evidence,
            "probability": state.probability,
            "rules_version": state.rules_version,
        }
        for state in reading.breaks
    )


def read_live_names_adopted(gc: Any | None = None, **kwargs: Any) -> AdoptedCatalogRead:
    """Read every live standard name once with the adopted reader. Read-only.

    The population is the live-name stage set the rules reader already reads,
    now carrying each name's physics domain so counts by domain land in the
    same record as counts by rule.
    """
    from iter_codex.standard_names.audits import live_name_rows

    return build_adopted_read(live_name_rows(gc), **kwargs)
