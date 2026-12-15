"""Ask whether any member breaks a family, one member at a time.

The family-consistency judgement used to be asked of a generative model as one
free verdict over a whole family, with a cut nobody fitted. A whole-family
verdict is a single sample from a judgement over many members: it moves between
identical reads on borderline families, and its instability is what made a bar
unfittable. This module asks a decomposition instead.

Every question is about one member against its family: the probability that
this member breaks the family on one of three dimensions, each stated with what
counts as a break and what does not. A family's probability on a dimension is
the largest probability any of its members gave it, because the family is
inconsistent exactly when some member breaks it.

The questions go to a decisions endpoint rather than a chat completion, so each
answer is a typed probability the endpoint validates: an answer whose
probability cannot be read is refused or abstains rather than being parsed out
of prose.

A member whose answer cannot be read abstains from its family's probability and
is reported, so a silent refusal never reads as consistency.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from iter_codex.standard_names.name_reading import (
    SeatCalibration,
    SeatCalibrationMismatch,
)

DIMENSIONS: tuple[str, str, str] = ("quantity", "spelling", "template")

#: What of a family a reader is shown, added one thing at a time.
CONTEXT_LEVELS: tuple[str, ...] = (
    "ids",
    "grammar",
    "unit_domain",
    "definition",
    "source_paths",
    "documentation",
)

_RULES = {
    "quantity": (
        "Does this member measure the family's one base quantity?\n"
        "A break: the member's base quantity is a different physical quantity "
        "from the family's, even though it shares the family's words or parent. "
        "Worked example: in the family of electron densities the member "
        "'time_derivative_of_electron_density' states a rate of change (unit "
        "m^-3.s^-1), not a density (m^-3), so it breaks the family's quantity. "
        "Second example: 'radial_momentum' in a family whose members' base is "
        "plasma momentum states a momentum flux (kg.m^-1.s^-2), a different "
        "quantity from momentum (kg.m.s^-1). Third: a member that is a ratio of "
        "two family quantities (unit 1) belongs to another family and breaks it.\n"
        "Not a break: a different species, component, location, averaging, "
        "population, position, process, real or imaginary part, or normalization "
        "filling the family's varying segment. 'ion_absorbed_wave_power' and "
        "'total_absorbed_wave_power' are one quantity scoped to ions and to the "
        "whole; 'line_averaged_electron_density' is a density averaged along a "
        "chord. A unit written differently for the same dimension is not a break."
    ),
    "spelling": (
        "Does this member's name follow the spelling construction its family "
        "shares?\n"
        "A break: the member writes the family's shared part in a different "
        "word order, inserts or omits a connector the family does not use, or "
        "uses a different phrase for the same transported quantity. Worked "
        "example: in the family whose members read '<scope>_current_due_to_"
        "wave_driven_current_drive', the member 'current_per_toroidal_mode_due_"
        "to_wave_driven_current_drive' puts the scope after the base while its "
        "siblings put it before, so it breaks the family's spelling. Second: "
        "'ratio_of_ion_density_to_electron_density' inserts 'ratio_of_..._to_...' "
        "where the family's members read '<qualifier>_electron_density'.\n"
        "Not a break: the value a qualifier takes, the number of qualifier "
        "tokens, the order of tokens inside the varying segment, or the family's "
        "base word repeated in a compound. 'fast_electron_density' and "
        "'thermal_electron_density' share one construction."
    ),
    "template": (
        "Is this member's definition built to the sentence template its family "
        "shares?\n"
        "A break: the opening construction of the definition differs, or the "
        "definition is built to a different shape even where it means the same "
        "thing. Worked example: in the family of volume-of-flux-surface "
        "derivatives one member reads 'Geometric rate of change of the "
        "cumulative volume ... as its signed poloidal flux coordinate varies' "
        "while its sibling reads 'Geometric rate at which the cumulative volume "
        "... changes with its dimensionful toroidal-flux coordinate', so the "
        "sibling breaks the template. Second: a member that opens 'Number "
        "density of electrons in the edge pedestal differentiated with respect "
        "to ...' inside a family whose members open 'Number density of X is the "
        "local concentration of ...'.\n"
        "Not a break: vocabulary, clause order after the opening, the equations "
        "or normalization a definition adds, or the length of the definition. "
        "Members that differ only in the words of a clause, keeping one sentence "
        "shape, share a template. A member with no definition cannot be judged "
        "on template and abstains."
    ),
}

QUESTION_PREFIX = (
    "You read one family of IMAS standard names. Every member is a child of the "
    "same parent name, so the family states one quantity in one form. Answer "
    "about the one member named in this question, against the family shown in "
    "the state. Return the probability, between 0 and 1, that the member breaks "
    "the family on this dimension. Read only what the state shows: a field the "
    "state leaves out is not evidence that anything is wrong.\n\n"
)


def question_sha256() -> str:
    """Digest of every rule text and the state renderer's own source."""
    digest = hashlib.sha256()
    for dimension in DIMENSIONS:
        digest.update(_RULES[dimension].encode())
    digest.update(json.dumps(list(CONTEXT_LEVELS)).encode())
    digest.update(json.dumps(_GRAMMAR_FIELDS).encode())
    return digest.hexdigest()


#: The seat whose pyproject section holds the model and the three bars.
FAMILY_BREAK_SEAT = "sn-family-consistency"

#: The version of this question's own rule text. The digest below covers the
#: wording, so the version is the human-readable label the fit record carries.
FAMILY_BREAK_RULES_VERSION = "1"

#: The context level the bars were fitted at. The context study measured
#: definitions as the addition that moves the reading; a state at another level
#: poses a question the bars were not fitted for.
FAMILY_BREAK_LEVEL = "definition"

#: The digest of the question text the bars were fitted on. Production compares
#: the live question against it, so a rule wording change refuses the bar rather
#: than answering a question nobody measured.
FAMILY_BREAK_QUESTION_SHA256 = (
    "8ac8a0c89b2a4ed0f18f49526fd9629167fa5da35b4d17b8e8dd3aef19b18497"
)

#: The decision model the bars were fitted for. It answers each member's three
#: questions as typed probabilities and repeated the same answer on 0.983 of
#: members over two reads, where the generative whole-family readers moved on
#: most families between reads.
FAMILY_BREAK_MODEL = "microsoft/microsoft-decision-1.1"

#: One bar per dimension, fitted on the blind family sample: the median of the
#: bars 20 seeded half splits fitted at a 0.20 false-alarm bound. The three base
#: rates differ by a factor of nine (quantity 4 of 59, spelling 7 of 59,
#: template 37 of 59), which is why one bar across them was measured to flag the
#: whole population rather than separate it.
FAMILY_BREAK_BARS: dict[str, float] = {
    "quantity": 0.8185,
    "spelling": 0.1463,
    "template": 0.3088,
}

#: Each dimension's calibration: the model and the bar, refused against each
#: other and against the question digest they were measured with.
FAMILY_BREAK_CALIBRATIONS: dict[str, SeatCalibration] = {
    dimension: SeatCalibration(
        model=FAMILY_BREAK_MODEL,
        threshold=FAMILY_BREAK_BARS[dimension],
        rules_version=FAMILY_BREAK_RULES_VERSION,
        question_sha256=FAMILY_BREAK_QUESTION_SHA256,
    )
    for dimension in DIMENSIONS
}


def family_break_seats(
    model: str | None = None, thresholds: Mapping[str, float] | None = None
) -> dict[str, SeatCalibration]:
    """The three measured bars, refusing a pairing nobody measured.

    The model and the bars are configured together under
    ``[tool.iter-codex.sn-family-consistency]``; each bar is refused unless the
    resolved model, threshold and question digest are the measured trio, so a
    section edit, a settings default or an environment override that moves any
    of them reaches this check instead of running unmeasured.
    """
    from iter_codex.settings import get_model, get_sn_family_break_threshold

    if model is None:
        model = get_model(FAMILY_BREAK_SEAT)
    if question_sha256() != FAMILY_BREAK_QUESTION_SHA256:
        raise SeatCalibrationMismatch(
            "the family break question text has changed since its bars were "
            f"fitted; the measured digest is {FAMILY_BREAK_QUESTION_SHA256} and "
            f"the live one is {question_sha256()}"
        )
    seats: dict[str, SeatCalibration] = {}
    for dimension in DIMENSIONS:
        threshold = (
            thresholds[dimension]
            if thresholds is not None and dimension in thresholds
            else get_sn_family_break_threshold(dimension)
        )
        seats[dimension] = FAMILY_BREAK_CALIBRATIONS[dimension].for_pairing(
            model, threshold
        )
    return seats


def _trim(text: str | None, limit: int = 400) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


_GRAMMAR_FIELDS = (
    "base",
    "qualifiers",
    "operators",
    "locus",
    "mechanism",
    "projection",
)


def _grammar_view(grammar: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(grammar, Mapping):
        return None
    view: dict[str, Any] = {}
    base = grammar.get("base")
    if isinstance(base, Mapping):
        view["base"] = {"token": base.get("token"), "kind": base.get("kind")}
    qualifiers = [
        {"token": item.get("token"), "category": item.get("category")}
        for item in grammar.get("qualifiers") or []
        if isinstance(item, Mapping)
    ]
    if qualifiers:
        view["qualifiers"] = qualifiers
    operators = []
    for item in grammar.get("operators") or []:
        if isinstance(item, Mapping):
            operators.append(
                {
                    "token": item.get("token"),
                    "args": [
                        arg.get("token") if isinstance(arg, Mapping) else arg
                        for arg in item.get("args") or []
                    ],
                }
            )
    if operators:
        view["operators"] = operators
    for name in ("locus", "mechanism", "projection"):
        value = grammar.get(name)
        if isinstance(value, Mapping):
            view[name] = {
                key: value.get(key) for key in ("token", "kind", "coordinate")
            }
        elif value:
            view[name] = value
    return view or None


def family_state(record: Mapping[str, Any], level: str) -> dict[str, Any]:
    """The state one read is shown at one context level.

    The level names the last field added; every earlier level's fields are
    present. ``record`` is a family as :func:`family_record` writes it, so the
    study and production render from one shape.
    """
    if level not in CONTEXT_LEVELS:
        raise ValueError(f"unknown context level {level!r}")
    reached = CONTEXT_LEVELS.index(level)
    state: dict[str, Any] = {"family": record["family"]}
    if reached >= CONTEXT_LEVELS.index("unit_domain"):
        state["domain"] = record.get("domain") or ""
    members = []
    for member in record["members"]:
        entry: dict[str, Any] = {"id": member["id"]}
        if reached >= CONTEXT_LEVELS.index("grammar"):
            view = _grammar_view(member.get("grammar"))
            if view:
                entry["grammar"] = view
        if reached >= CONTEXT_LEVELS.index("unit_domain"):
            entry["unit"] = member.get("unit") or ""
        if reached >= CONTEXT_LEVELS.index("definition"):
            entry["definition"] = _trim(member.get("definition"))
        if reached >= CONTEXT_LEVELS.index("source_paths"):
            entry["source_paths"] = list(member.get("source_paths") or [])
        if reached >= CONTEXT_LEVELS.index("documentation"):
            entry["documentation"] = _trim(member.get("documentation"))
        members.append(entry)
    state["members"] = members
    return state


def family_record(family: Any) -> dict[str, Any]:
    """Convert a :class:`family_consistency.Family` to the measured record.

    The study reads this shape off a committed corpus and production reads it
    off the graph, so both ask a question over identical fields.
    """
    from iter_codex.standard_names import grammar_adapter

    members = []
    for member in family.members:
        try:
            grammar = grammar_adapter._ir_payload(
                grammar_adapter.parse_canonical_name(member.id).ir
            )
        except Exception:
            grammar = None
        members.append(
            {
                "id": member.id,
                "definition": member.description,
                "documentation": member.documentation,
                "unit": member.unit,
                "source_paths": list(member.source_paths),
                "grammar": grammar,
            }
        )
    return {
        "family": family.parent,
        "domain": family.domain,
        "members": members,
    }


def readable_members(record: Mapping[str, Any], level: str) -> list[str]:
    """Members the level lets a reader judge on every dimension."""
    reached = CONTEXT_LEVELS.index(level)
    needs = ("definition",)
    if reached < CONTEXT_LEVELS.index(needs[0]):
        return [member["id"] for member in record["members"]]
    return [
        member["id"] for member in record["members"] if _trim(member.get("definition"))
    ]


def member_questions(
    record: Mapping[str, Any], level: str
) -> dict[str, dict[str, Any]]:
    """One decisions question per (member, dimension) the level can judge."""
    readable = set(readable_members(record, level))
    questions: dict[str, dict[str, Any]] = {}
    for member in record["members"]:
        if member["id"] not in readable:
            continue
        for dimension in DIMENSIONS:
            questions[f"{dimension}::{member['id']}"] = {
                "type": "noul",
                "instructions": (
                    QUESTION_PREFIX
                    + _RULES[dimension]
                    + "\n\nFamily: "
                    + record["family"]
                    + "\nMember this question is about: "
                    + member["id"]
                ),
            }
    return questions


Ask = Callable[
    [Mapping[str, Any], Mapping[str, dict[str, Any]]],
    tuple[Mapping[str, Any], float],
]


@dataclass(frozen=True)
class FamilyBreakReads:
    """One family's per-member break probabilities, with what could not be read."""

    family: str
    level: str
    probabilities: dict[str, dict[str, float]] = field(default_factory=dict)
    abstained: tuple[str, ...] = ()
    calls: int = 0
    cost_usd: float = 0.0
    question_sha256: str = ""

    def family_probability(self, dimension: str) -> float | None:
        """The largest member probability; ``None`` when every member abstained."""
        values = [
            answers[dimension]
            for answers in self.probabilities.values()
            if dimension in answers
        ]
        return max(values) if values else None

    def as_record(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "level": self.level,
            "probabilities": self.probabilities,
            "family_probabilities": {
                dimension: self.family_probability(dimension)
                for dimension in DIMENSIONS
            },
            "abstained": list(self.abstained),
            "calls": self.calls,
            "cost_usd": self.cost_usd,
            "question_sha256": self.question_sha256,
        }


def _chunks(items: Sequence[str], size: int = 16) -> list[Sequence[str]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def read_family_breaks(
    record: Mapping[str, Any],
    *,
    level: str,
    ask: Ask,
    reads: int = 1,
) -> FamilyBreakReads:
    """Ask every member's three questions and keep the largest per member.

    ``reads`` repeats each call and keeps the largest probability an answer
    gave a member, so a single quiet read cannot make a member look sound.
    A question absent from the answers, or carrying a value outside [0, 1],
    abstains; the abstention is listed rather than scored as a zero.
    """
    if level not in CONTEXT_LEVELS:
        raise ValueError(f"unknown context level {level!r}")
    members = readable_members(record, level)
    if len(members) < 2:
        return FamilyBreakReads(
            family=str(record["family"]),
            level=level,
            question_sha256=question_sha256(),
        )
    state = family_state(record, level)
    questions = member_questions(record, level)
    probabilities: dict[str, dict[str, float]] = {member: {} for member in members}
    calls = 0
    usd = 0.0
    for _read in range(max(1, reads)):
        for chunk in _chunks(sorted(questions)):
            asked = {name: questions[name] for name in chunk}
            answers, cost = ask(state, asked)
            calls += 1
            usd += float(cost or 0.0)
            for name in asked:
                dimension, _, member = name.partition("::")
                answer = answers.get(name)
                value = answer.get("noul") if isinstance(answer, Mapping) else None
                if (
                    isinstance(value, int | float)
                    and not isinstance(value, bool)
                    and 0.0 <= float(value) <= 1.0
                    and member in probabilities
                ):
                    previous = probabilities[member].get(dimension)
                    value = float(value)
                    probabilities[member][dimension] = (
                        value if previous is None else max(previous, value)
                    )
    abstained = tuple(
        sorted(
            member
            for member, answers in probabilities.items()
            if len(answers) < len(DIMENSIONS)
        )
    )
    return FamilyBreakReads(
        family=str(record["family"]),
        level=level,
        probabilities=probabilities,
        abstained=abstained,
        calls=calls,
        cost_usd=usd,
        question_sha256=question_sha256(),
    )


@dataclass(frozen=True)
class FamilyBreakVerdict:
    """One family's measured answer: a probability per dimension and a decision.

    A dimension whose members all abstained carries no probability and is not
    flagged; it is listed, so a silent refusal never reads as consistency. A
    family is flagged when any dimension clears its own bar, because each bar
    was fitted on that dimension's own base rate.
    """

    family: str
    level: str
    probabilities: dict[str, float | None]
    bars: dict[str, float]
    abstained_members: tuple[str, ...] = ()
    calls: int = 0
    cost_usd: float = 0.0
    question_sha256: str = ""

    def flagged_on(self) -> tuple[str, ...]:
        """The dimensions whose family probability clears that dimension's bar."""
        return tuple(
            dimension
            for dimension in DIMENSIONS
            if self.probabilities.get(dimension) is not None
            and self.probabilities[dimension] >= self.bars[dimension]
        )

    def flagged(self) -> bool:
        """Whether the family is flagged for harmonization on any dimension."""
        return bool(self.flagged_on())

    def as_record(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "level": self.level,
            "probabilities": dict(self.probabilities),
            "bars": dict(self.bars),
            "flagged_on": list(self.flagged_on()),
            "flagged": self.flagged(),
            "abstained_members": list(self.abstained_members),
            "calls": self.calls,
            "cost_usd": self.cost_usd,
            "question_sha256": self.question_sha256,
        }


def judge_family_breaks(
    record: Mapping[str, Any],
    *,
    level: str = FAMILY_BREAK_LEVEL,
    ask: Ask | None = None,
    reads: int = 2,
    seats: Mapping[str, SeatCalibration] | None = None,
) -> FamilyBreakVerdict:
    """Read one family at the measured level and decide it at the fitted bars.

    The seat is resolved before any call, so a model or bar nobody measured is
    refused without spending. A family with fewer than two readable members is
    not sent. ``reads`` repeats the read and keeps the largest probability a
    member gave, so a single quiet answer cannot make a family look sound.
    """
    resolved = dict(seats) if seats is not None else family_break_seats()
    if level != FAMILY_BREAK_LEVEL:
        raise SeatCalibrationMismatch(
            f"the family break bars were fitted at {FAMILY_BREAK_LEVEL!r} and "
            f"cannot decide a state read at {level!r}"
        )
    bars = {dimension: resolved[dimension].threshold for dimension in DIMENSIONS}
    model = resolved[DIMENSIONS[0]].model
    reader = ask if ask is not None else decisions_ask(model)
    reads_out = read_family_breaks(record, level=level, ask=reader, reads=reads)
    probabilities = {
        dimension: reads_out.family_probability(dimension) for dimension in DIMENSIONS
    }
    return FamilyBreakVerdict(
        family=reads_out.family,
        level=level,
        probabilities=probabilities,
        bars=bars,
        abstained_members=reads_out.abstained,
        calls=reads_out.calls,
        cost_usd=reads_out.cost_usd,
        question_sha256=reads_out.question_sha256,
    )


def decisions_ask(model: str, *, service: str = "standard-names") -> Ask:
    """The production ask: one decisions call to ``model``."""

    def ask(
        state: Mapping[str, Any], questions: Mapping[str, dict[str, Any]]
    ) -> tuple[Mapping[str, Any], float]:
        from iter_codex.discovery.base.llm import call_decisions

        answers, cost = call_decisions(
            model, dict(state), dict(questions), service=service
        )
        return answers, float(cost or 0.0)

    return ask
