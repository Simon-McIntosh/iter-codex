"""Deterministic construction checks over live Standard Name families.

A family is the live children of one parent name. Two checks are defined here,
each answering one question about the family's *construction* rather than about
its physics.

The **spelling** check flags a family whose member names do not build the shared
part of the name with one grammar construction. Four things are free and never
count as a fault: the value of an axis qualifier, of a population qualifier, of
a location qualifier, and of an averaging qualifier. A fault is one of:

* a different operator structure, such as a ratio or a time derivative beside a
  plain name;
* a free phrase in a different position relative to the shared skeleton, which
  is a word-order difference;
* a different connector for the same slot, such as ``power_at_wall`` beside
  ``power_of_divertor``;
* two phrases for the same component, such as ``ion_state`` beside
  ``ion_charge_state``.

The real-part, imaginary-part and amplitude operators fill one grammatical slot
in front of the base, so they count as one construction; averaging operators are
dropped entirely, because the averaging qualifier is free.

The **template** check flags a family whose member definitions open with
different constructions once qualifier values are set aside. The opening frame
is equative, a bare nominal phrase, a named verb, or absent. The majority frame
is the family's template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

#: Averaging operators collapse to one grammatical slot when names are compared.
_AVERAGING = frozenset({"volume_averaged", "line_averaged"})
_REPRESENTATION = frozenset({"real_part", "imaginary_part", "amplitude"})
#: Tokens that join two parts of a name rather than name a component.
_CONNECTORS = frozenset(
    {"of", "at", "over", "in", "per", "for", "on", "with", "due", "from", "to"}
)
#: Verb openings a definition may use instead of an equative or bare phrase.
_NAMED = frozenset(
    {
        "measures",
        "describes",
        "quantifies",
        "represents",
        "characterises",
        "characterizes",
        "defines",
        "denotes",
        "gives",
        "sets",
        "governs",
        "comprises",
        "equals",
        "marks",
        "scales",
        "holds",
        "expresses",
    }
)


@dataclass(frozen=True)
class SpellingReading:
    """One family's spelling construction."""

    flagged: bool
    reasons: tuple[str, ...] = ()
    majority_construction: dict[str, Any] = field(default_factory=dict)
    constructions: tuple[dict[str, Any], ...] = ()
    outliers: tuple[str, ...] = ()
    unparsed: tuple[str, ...] = ()


@dataclass(frozen=True)
class TemplateReading:
    """One family's definition openings."""

    flagged: bool
    frames: tuple[tuple[str, str], ...] = ()
    template: str | None = None
    outliers: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Name construction
# ---------------------------------------------------------------------------


def _parse(name: str) -> Any | None:
    from imas_standard_names.grammar.parser import parse as isn_parse

    try:
        ir = isn_parse(name).ir
    except Exception:
        return None
    if ir is None:
        return None
    return ir


def _operator_root(op: str) -> str:
    if op in _AVERAGING:
        return "averaging"
    if op in _REPRESENTATION:
        return "representation"
    if op.startswith("derivative_with_respect_to_"):
        return "derivative"
    return op


def _signature(ir: Any) -> tuple[Any, ...]:
    """A name's construction with every free qualifier value removed."""
    binary = [operator for operator in ir.operators if operator.kind.value == "binary"]
    if binary:
        operator = binary[0]
        return (
            "binary",
            operator.op,
            operator.separator,
            tuple(
                _signature(argument) + (argument.base.token,)
                for argument in operator.args
            ),
        )
    return (
        "plain",
        tuple(
            sorted(
                {
                    _operator_root(operator.op)
                    for operator in ir.operators
                    if operator.op not in _AVERAGING
                }
            )
        ),
        ir.base.token,
        ir.locus.relation.value if ir.locus is not None else None,
        ir.mechanism.token if ir.mechanism is not None else None,
    )


def _qualifier_tokens(ir: Any, out: list[str]) -> None:
    for qualifier in ir.qualifiers:
        out.append(qualifier.token)
    for operator in ir.operators:
        for argument in operator.args:
            _qualifier_tokens(argument, out)


def _free_phrases(ir: Any) -> set[str]:
    """Every multi-token phrase that occupies one grammatical slot."""
    phrases: list[str] = []
    for qualifier in ir.qualifiers:
        phrases.append(qualifier.token)
    if ir.projection is not None and ir.projection.axis is not None:
        axis = ir.projection.axis
        phrases.append(axis.value if hasattr(axis, "value") else str(axis))
    if ir.locus is not None:
        phrases.append(ir.locus.token)
    if ir.mechanism is not None:
        phrases.append(ir.mechanism.token)
    for operator in ir.operators:
        phrases.append(operator.op)
    return {phrase for phrase in phrases if "_" in phrase}


def _units(name: str, phrases: set[str]) -> tuple[str, ...]:
    """Tokenise *name*, keeping each free phrase in one slot.

    Averaging operators are dropped: the averaging qualifier is free, so it
    neither adds nor moves a slot.
    """
    tokens = [token for token in name.split("_") if token not in _AVERAGING]
    ordered = sorted(phrases, key=lambda phrase: -len(phrase.split("_")))
    units: list[str] = []
    index = 0
    while index < len(tokens):
        match = None
        for phrase in ordered:
            parts = phrase.split("_")
            if tokens[index : index + len(parts)] == parts:
                match = parts
                break
        if match is None:
            units.append(tokens[index])
            index += 1
        else:
            units.append("_".join(match))
            index += len(match)
    return tuple(units)


def _longest_common_subsequence(sequences: list[tuple[str, ...]]) -> tuple[str, ...]:
    current = list(sequences[0])
    for sequence in sequences[1:]:
        rows, columns = len(current), len(sequence)
        table = [[0] * (columns + 1) for _ in range(rows + 1)]
        for row in range(rows - 1, -1, -1):
            for column in range(columns - 1, -1, -1):
                if current[row] == sequence[column]:
                    table[row][column] = table[row + 1][column + 1] + 1
                else:
                    table[row][column] = max(
                        table[row + 1][column], table[row][column + 1]
                    )
        row = column = 0
        common: list[str] = []
        while row < rows and column < columns:
            if current[row] == sequence[column]:
                common.append(current[row])
                row += 1
                column += 1
            elif table[row + 1][column] >= table[row][column + 1]:
                row += 1
            else:
                column += 1
        current = common
    return tuple(current)


def _layout(
    units: tuple[str, ...], core: tuple[str, ...]
) -> tuple[frozenset[int], frozenset[tuple[int, str]]]:
    """Where a member's extra tokens sit relative to the shared core."""
    gaps: set[int] = set()
    connectors: set[tuple[int, str]] = set()
    index = 0
    for position, core_token in enumerate(core):
        while index < len(units) and units[index] != core_token:
            gaps.add(position)
            for part in units[index].split("_"):
                if part in _CONNECTORS:
                    connectors.add((position, part))
            index += 1
        index += 1
    while index < len(units):
        gaps.add(len(core))
        for part in units[index].split("_"):
            if part in _CONNECTORS:
                connectors.add((len(core), part))
        index += 1
    return frozenset(gaps), frozenset(connectors)


def _colliding_phrases(tokens: list[str]) -> list[tuple[str, str]]:
    """Pairs of qualifier phrases naming the same component two ways."""
    ordered = sorted(set(tokens))
    collisions: list[tuple[str, str]] = []
    for index, first in enumerate(ordered):
        for second in ordered[index + 1 :]:
            first_parts, second_parts = first.split("_"), second.split("_")
            if (
                first_parts[0] == second_parts[0]
                and first_parts[-1] == second_parts[-1]
            ):
                collisions.append((first, second))
    return collisions


def check_spelling(family: Any) -> SpellingReading:
    """Flag *family* when its members build the shared part differently."""
    signatures: dict[str, tuple[Any, ...] | None] = {}
    layouts: dict[str, tuple[frozenset[int], frozenset[tuple[int, str]]]] = {}
    units: dict[str, tuple[str, ...]] = {}
    qualifiers: list[str] = []
    unparsed: list[str] = []

    for member in family.members:
        ir = _parse(member.id)
        if ir is None:
            unparsed.append(member.id)
            signatures[member.id] = None
            continue
        signatures[member.id] = _signature(ir)
        _qualifier_tokens(ir, qualifiers)
        units[member.id] = _units(member.id, _free_phrases(ir))

    reasons: list[str] = []
    if unparsed:
        reasons.append("unparsed")
    parsed = [name for name in signatures if signatures[name] is not None]
    if len({signatures[name] for name in parsed}) > 1:
        reasons.append("structure")

    collisions = _colliding_phrases(qualifiers)
    if collisions:
        reasons.append("phrase-collision")

    if len(units) > 1:
        core = _longest_common_subsequence(list(units.values()))
        for name, member_units in units.items():
            layouts[name] = _layout(member_units, core)
        if len({gaps for gaps, _ in layouts.values()}) > 1:
            reasons.append("word-order")
        elif len({connectors for _, connectors in layouts.values()}) > 1:
            reasons.append("connector")

    outliers = set(unparsed)
    majority: dict[str, Any] = {}
    constructions: list[dict[str, Any]] = []
    if parsed:
        keys = {name: (signatures[name], layouts.get(name)) for name in parsed}
        counts: dict[tuple[Any, ...], list[str]] = {}
        for name in parsed:
            counts.setdefault(keys[name], []).append(name)
        ordered = sorted(counts.items(), key=lambda item: (-len(item[1]), str(item[0])))
        dominant, dominant_members = ordered[0]
        tie = len(ordered) > 1 and len(ordered[1][1]) == len(dominant_members)
        outliers.update(name for name in parsed if keys[name] != dominant)
        majority = {
            "construction": repr(dominant),
            "members": sorted(dominant_members),
            "tie": tie,
        }
        constructions = [
            {"construction": repr(key), "members": sorted(members)}
            for key, members in ordered
        ]
        if collisions:
            memberships = {
                phrase: [name for name in units if phrase in units[name]]
                for pair in collisions
                for phrase in pair
            }
            phrases = []
            for pair in collisions:
                first, second = pair
                first_members, second_members = memberships[first], memberships[second]
                if len(first_members) != len(second_members):
                    minority = (
                        first if len(first_members) < len(second_members) else second
                    )
                    outliers.update(memberships[minority])
                phrases.append(
                    {
                        "phrases": [first, second],
                        "members": {
                            first: sorted(first_members),
                            second: sorted(second_members),
                        },
                    }
                )
            majority["phrases"] = phrases

    return SpellingReading(
        flagged=bool(reasons),
        reasons=tuple(reasons),
        majority_construction=majority,
        constructions=tuple(constructions),
        outliers=tuple(sorted(outliers)),
        unparsed=tuple(sorted(unparsed)),
    )


# ---------------------------------------------------------------------------
# Definition openings
# ---------------------------------------------------------------------------


def _first_sentence(text: str) -> str:
    text = text.strip().replace("\n", " ")
    text = re.split(r"\$\$|\$", text)[0]
    text = re.split(r"(?<=[a-z0-9\)])\.\s", text)[0]
    return re.split(r"[:;]", text)[0].strip()


def definition_frame(definition: str | None) -> str:
    """The opening frame of a definition: ``EQ``, ``NOM``, ``VERB`` or ``NONE``."""
    sentence = _first_sentence(definition or "")
    words = re.findall(r"[a-z]+", sentence.lower())
    if not words:
        return "NONE"
    opening = (
        sentence.lower().split(" whose ")[0].split(" that ")[0].split(" which ")[0]
    )
    if re.search(r"\b(is|are)\b", opening):
        return "EQ"
    if words[0] in _NAMED:
        return "VERB"
    return "NOM"


def check_template(family: Any) -> TemplateReading:
    """Flag *family* when its members' definitions open differently."""
    frames: list[tuple[str, str]] = []
    missing: list[str] = []
    for member in family.members:
        frame = definition_frame(member.description)
        frames.append((member.id, frame))
        if frame == "NONE":
            missing.append(member.id)
    present = [frame for _, frame in frames if frame != "NONE"]
    counts: dict[str, int] = {}
    for frame in present:
        counts[frame] = counts.get(frame, 0) + 1
    template = (
        max(counts, key=lambda frame: (counts[frame], frame)) if counts else "NONE"
    )
    outliers = tuple(sorted(name for name, frame in frames if frame != template))
    return TemplateReading(
        flagged=bool(outliers),
        frames=tuple(frames),
        template=template,
        outliers=outliers,
        missing=tuple(sorted(missing)),
    )
