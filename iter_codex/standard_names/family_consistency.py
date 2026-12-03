"""Consistency of a standard-name family, read as one record.

A family is the live children of one parent ``StandardName``. Names are
written one at a time, so no author sees the ensemble: one member may state a
qualifier its siblings omit, define the same operator over a different operand,
use the opposite sign convention, carry a different unit basis, or break the
naming pattern its siblings share. This module reads one family's names,
definitions, documentation, units and source text together, flags the
inconsistencies that change meaning or break a shared form, and proposes a
repair of the flagged field of the flagged members.

The classes are fixed in advance and closed. A difference of wording alone is
not one of them: each detector compares a feature whose variation changes what
the member says, never the words it says it in.

Nothing here writes to the graph. A proposed repair is returned as text and is
applied to nothing stored; the caller records it as evidence.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

#: The closed set of inconsistency classes. Each entry is the change it
#: catches, in the words the evidence reports it with.
CLASSES: tuple[tuple[str, str], ...] = (
    (
        "qualifier",
        "a qualifier is stated by some members of the family and omitted by "
        "others, in a definition that is otherwise the same form",
    ),
    (
        "operator",
        "the same operator (a flux-surface average, a volume average, a "
        "maximum) is defined over a different operand by different members",
    ),
    (
        "convention",
        "a sign or coordinate convention differs between members",
    ),
    (
        "unit_basis",
        "members state the quantity on a different unit basis",
    ),
    (
        "naming_pattern",
        "one member breaks the naming pattern its siblings share",
    ),
)

CLASS_BY_ID = dict(CLASSES)

#: Typed reasons a flagged inconsistency is left unresolved.
UNRESOLVED_REASONS: tuple[str, ...] = (
    "no_modal_form",  # no strict majority agrees, so there is no form to repair to
    "field_not_locatable",  # the differing words could not be found in the field
    "repair_leaves_flag",  # the proposed repair still fails the same detector
    "no_shared_attribute",  # no other member carries the attribute at all
    "no_proposed_repair",  # the model's quoted words could not be replaced
)

# ---------------------------------------------------------------------------
# Reading a family
# ---------------------------------------------------------------------------

#: Name stages that are not live members of a family.
_DEAD_STAGES = ("superseded", "exhausted", "contested")

_FAMILY_DOMAIN_QUERY = """
// FAMILY_CONSISTENCY_DOMAIN
MATCH (parent:StandardName {id: $parent})
RETURN coalesce(parent.physics_domain, '') AS domain
"""

_SOURCE_TEXT_QUERY = """
// FAMILY_CONSISTENCY_SOURCE_TEXT
UNWIND $paths AS pid
OPTIONAL MATCH (n:IMASNode {id: pid})
WHERE n IS NOT NULL
RETURN pid AS id,
       coalesce(n.documentation, '') AS documentation,
       coalesce(n.description, '') AS description
"""


@dataclass(frozen=True)
class FamilyMember:
    id: str
    description: str = ""
    documentation: str = ""
    unit: str | None = None
    source_paths: tuple[str, ...] = ()
    source_text: str = ""
    in_group: bool = False


@dataclass(frozen=True)
class Family:
    parent: str
    domain: str = ""
    members: tuple[FamilyMember, ...] = ()
    group_members: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Flag:
    """One flagged inconsistency.

    ``members`` are the flagged members; ``differing`` carries, per flagged
    member, the words that member writes and the family's agreed words, so the
    record says what differs rather than only that something does.
    """

    cls: str
    field: str
    members: tuple[str, ...]
    differing: tuple[tuple[str, str, str], ...]  # (member, written, agreed)
    expected: str

    def as_record(self) -> dict[str, Any]:
        return {
            "class": self.cls,
            "field": self.field,
            "members": list(self.members),
            "differing": [
                {"member": member, "written": written, "agreed": agreed}
                for member, written, agreed in self.differing
            ],
            "expected": self.expected,
        }


@dataclass(frozen=True)
class Repair:
    """A proposed change to one field of one member. Applied to nothing."""

    member: str
    field: str
    cls: str
    before: str
    after: str

    def as_record(self) -> dict[str, Any]:
        return {
            "member": self.member,
            "field": self.field,
            "class": self.cls,
            "before": self.before,
            "after": self.after,
        }


@dataclass(frozen=True)
class Unresolved:
    cls: str
    members: tuple[str, ...]
    reason: str
    detail: str = ""

    def as_record(self) -> dict[str, Any]:
        return {
            "class": self.cls,
            "members": list(self.members),
            "reason": self.reason,
            "detail": self.detail,
        }


# ---------------------------------------------------------------------------
# Text primitives
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+")

#: Tokens that qualify a quantity without changing which kind it is.
QUALIFIERS: frozenset[str] = frozenset(
    {
        "absolute",
        "average",
        "averaged",
        "effective",
        "equilibrium",
        "external",
        "local",
        "maximum",
        "minimum",
        "normalised",
        "normalized",
        "perturbed",
        "reference",
        "signed",
        "thermal",
        "total",
        "vacuum",
    }
)

#: Tokens naming a locus rather than a qualifier: two members naming different
#: loci are describing different places, not stating one form two ways.
LOCUS_TOKENS: frozenset[str] = frozenset(
    {
        "top",
        "bottom",
        "upper",
        "lower",
        "inner",
        "outer",
        "high",
        "low",
        "inboard",
        "outboard",
        "left",
        "right",
        "upstream",
        "downstream",
        "near",
        "far",
        "parallel",
        "perpendicular",
        "poloidal",
        "radial",
        "toroidal",
        "vertical",
    }
)

_CONNECTORS = ("of", "at", "over", "in", "per", "for", "on", "with", "due", "from")

#: Words that end the head noun phrase of a definition. Prepositions that own
#: a modifier of the head ("of the local total induction") do not end it; the
#: words below introduce a new clause or a second predicate.
_HEAD_ENDS = frozenset(
    {
        "along",
        "across",
        "within",
        "over",
        "in",
        "for",
        "that",
        "which",
        "where",
        "when",
        "while",
        "evaluated",
        "gives",
        "give",
        "used",
        "measured",
        "defined",
        "rather",
        "and",
        "with",
        "to",
        "by",
        "from",
        "at",
        "on",
        "is",
        "are",
    }
)

_COPULA_RE = re.compile(r"\b(?:is|are|is defined as|describes|represents|gives)\b")


def tokenize(text: str) -> list[str]:
    """Lower-case alphabet/digit tokens, with digits collapsed to ``#``."""
    return ["#" if tok.isdigit() else tok.lower() for tok in _TOKEN_RE.findall(text)]


def token_spans(text: str) -> list[tuple[str, int, int]]:
    """Return ``(normalized token, start, end)`` for each token in *text*."""
    return [
        (
            "#" if match.group().isdigit() else match.group().lower(),
            match.start(),
            match.end(),
        )
        for match in _TOKEN_RE.finditer(text)
    ]


def sentences(text: str) -> list[str]:
    return [part for part in re.split(r"(?<=[.!?])\s+|\n+", text or "") if part.strip()]


_MATH_SPAN_RE = re.compile(r"\$\$.*?\$\$|\$[^$]*\$", re.DOTALL)
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_LATEX_COMMAND_RE = re.compile(r"\\[A-Za-z]+")


def plain_text(text: str) -> str:
    """The prose of a field: math spans, link targets and LaTeX markup removed.

    Stored documentation carries markdown links to related names and LaTeX
    formulas. Neither is a word of the definition, so neither may enter a
    comparison of definitions.
    """
    text = _MATH_SPAN_RE.sub(" ", text or "")
    text = _LINK_RE.sub(r"\1", text)
    text = _LATEX_COMMAND_RE.sub(" ", text)
    return text


def head_phrase(text: str) -> str:
    """The predicate noun phrase of the first sentence that carries one.

    A definition states its kind in the phrase after the copula and before the
    first preposition ("the signed component … of the local total magnetic
    induction"). Two members stating the same kind in the same words yield one
    head; a member that omits a qualifier yields a shorter one.
    """
    for sentence in sentences(plain_text(text)):
        match = _COPULA_RE.search(sentence)
        if not match:
            continue
        rest = sentence[match.end() :]
        tokens = token_spans(rest)
        kept: list[str] = []
        for token, start, end in tokens:
            if token in _HEAD_ENDS:
                break
            kept.append(rest[start:end])
        phrase = " ".join(kept).strip()
        if len(tokenize(phrase)) >= 2:
            return phrase
    return ""


def normalize_head(phrase: str) -> tuple[str, ...]:
    """Normalize a head phrase: hyphenation split, locus tokens masked."""
    return tuple(
        "_locus_" if token in LOCUS_TOKENS else token for token in tokenize(phrase)
    )


def _multiset(tokens: Sequence[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return counts


def _difference(longer: Sequence[str], shorter: Sequence[str]) -> dict[str, int] | None:
    """Return tokens present in *longer* beyond *shorter*, or None if not one."""
    counts = _multiset(longer)
    for token, count in _multiset(shorter).items():
        counts[token] = counts.get(token, 0) - count
        if counts[token] < 0:
            return None
    extra = {token: count for token, count in counts.items() if count > 0}
    if sum(extra.values()) != 1:
        return None
    return extra


def _modal(values: Sequence[str]) -> tuple[str, int]:
    """Return the strict modal value and its count.

    A strict majority is required: a tie leaves the family with no agreed form,
    and this function returns ``("", 0)`` so the caller reports an unresolved
    inconsistency instead of repairing to an arbitrary member.
    """
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    if not counts:
        return "", 0
    best = max(counts.values())
    winners = [value for value, count in counts.items() if count == best]
    if len(winners) != 1:
        return "", 0
    if best * 2 <= len(values):
        return "", 0
    return winners[0], best


def insert_token(text: str, token: str, *, after: int) -> str:
    """Insert *token* into *text* after the token at index ``after``."""
    spans = token_spans(text)
    if not spans:
        return text
    if after < 0:
        position = spans[0][1]
        return f"{text[:position]}{token} {text[position:]}"
    _, _start, end = spans[min(after, len(spans) - 1)]
    return f"{text[:end]} {token}{text[end:]}"


def substitute(text: str, old: str, new: str) -> str | None:
    """Replace the first case-insensitive occurrence of *old* with *new*."""
    if not old:
        return None
    match = re.search(re.escape(old), text, flags=re.IGNORECASE)
    if not match:
        return None
    replacement = new
    if match.group()[:1].isupper() and new[:1].islower():
        replacement = new[:1].upper() + new[1:]
    return text[: match.start()] + replacement + text[match.end() :]


def _field_text(member: FamilyMember, field: str) -> str:
    return getattr(member, field) or ""


def _text_fields() -> tuple[str, str]:
    return ("documentation", "description")


# ---------------------------------------------------------------------------
# Detector: a qualifier present on some members and absent on others
# ---------------------------------------------------------------------------


def _qualifier_form(phrase: str) -> tuple[str, ...]:
    """The head phrase with locus words dropped.

    A locus is a different place, not a different qualifier: a member stating
    "… parallel to the axis" and one stating no locus are deciding the same
    qualifier question, so the masked locus token is left out of the form this
    detector compares.
    """
    return tuple(token for token in normalize_head(phrase) if token != "_locus_")


def _detect_qualifier(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    """Flag the members whose head phrase departs from the family's modal form.

    The agreed form is the one a strict majority of the members write, counted
    over members rather than over distinct wordings: a family of five is not
    decided by the largest of two rival spellings when three members share a
    third. A member is flagged when its phrase differs from the modal form in
    qualifier tokens only — a qualifier omitted, added or replaced. A
    different base noun names a different quantity, not this class, and no
    strict majority leaves the family unresolved rather than repairing it to
    whichever form happens to be longest.
    """
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    for field_name in _text_fields():
        forms: dict[tuple[str, ...], list[str]] = {}
        written: dict[tuple[str, ...], str] = {}
        for member in family.members:
            phrase = head_phrase(_field_text(member, field_name))
            if not phrase:
                continue
            form = _qualifier_form(phrase)
            forms.setdefault(form, []).append(member.id)
            written.setdefault(form, phrase)
        if len(forms) < 2:
            continue
        modal, _count = _modal([form for form, ids in forms.items() for _ in ids])
        if not modal:
            # Only forms whose non-qualifier words agree are deciding the same
            # question. A family holding ratios, squares and magnitudes states
            # different quantities, so those forms are not rival answers and
            # their plurality is not an ambiguity.
            bases: dict[tuple[str, ...], int] = {}
            for form in forms:
                base = tuple(token for token in form if token not in QUALIFIERS)
                bases[base] = bases.get(base, 0) + 1
            if any(count > 1 for count in bases.values()):
                unresolved.append(
                    Unresolved(
                        "qualifier",
                        tuple(sorted(m for ids in forms.values() for m in ids)),
                        "no_modal_form",
                        f"{field_name}: {len(forms)} head forms, none a strict majority",
                    )
                )
            continue
        flagged: list[str] = []
        differing: list[tuple[str, str, str]] = []
        for form, ids in sorted(forms.items()):
            if form == modal:
                continue
            delta = _difference(modal, form) or _difference(form, modal)
            if not delta or not set(delta) <= QUALIFIERS:
                continue
            for member_id in sorted(ids):
                flagged.append(member_id)
                differing.append((member_id, written[form], written[modal]))
        if flagged:
            flags.append(
                Flag(
                    cls="qualifier",
                    field=field_name,
                    members=tuple(flagged),
                    differing=tuple(differing),
                    expected=written[modal],
                )
            )
    return flags, unresolved


def _repair_qualifier(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    """Rewrite the flagged members' head phrase to the family's modal form.

    The two forms differ in qualifier tokens only, so replacing the phrase
    changes only qualifiers; every other word of the member's definition is
    left exactly as the member wrote it.
    """
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    accepted = _qualifier_form(flag.expected)
    for member_id in flag.members:
        member = _member(family, member_id)
        text = _field_text(member, flag.field)
        phrase = head_phrase(text)
        if not phrase:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "field_not_locatable", member_id)
            )
            continue
        form = _qualifier_form(phrase)
        delta = _difference(accepted, form) or _difference(form, accepted)
        if not delta:
            continue
        if not set(delta) <= QUALIFIERS:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "field_not_locatable", member_id)
            )
            continue
        new_text = text.replace(phrase, flag.expected, 1)
        if new_text == text:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "repair_leaves_flag", member_id)
            )
            continue
        repairs.append(Repair(member_id, flag.field, flag.cls, text, new_text))
    return repairs, unresolved


# ---------------------------------------------------------------------------
# Detector: the same operator defined over a different operand
# ---------------------------------------------------------------------------

#: Operator classes and the wordings that name them. An operator is the same
#: operator when its wording maps to one class; a different operand is a
#: different thing being averaged, which changes what the member states.
#: Operator classes a member's *name* can carry, with the regex that names
#: one. Which operator a member is is decided by its name, because the name is
#: the only place the family records it; the definition then states the
#: operand, and two members naming the same operator must state the same one.
_OPERATOR_NAME_PATTERNS: tuple[tuple[str, str], ...] = (
    ("flux_surface_average", r"flux[\s_-]*surface[\s_-]*averag\w*"),
    ("volume_average", r"volume[\s_-]*averag\w*"),
    ("line_average", r"line[\s_-]*averag\w*"),
    ("time_average", r"time[\s_-]*averag\w*"),
    ("toroidal_average", r"toroid\w*[\s_-]*averag\w*"),
    ("poloidal_average", r"poloidal\w*[\s_-]*averag\w*"),
    ("spatial_maximum", r"(?:maximum|maximum_over|max)\w*"),
    ("spatial_minimum", r"(?:minimum|minimum_over|min)\w*"),
)

_NAME_OPERATOR_RES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (cls, re.compile(pattern, re.IGNORECASE))
    for cls, pattern in _OPERATOR_NAME_PATTERNS
)

#: Where in a definition each operator's own phrase starts reading, so the
#: operand that follows belongs to the operator the member's name carries. A
#: definition can mention another operator earlier ("evaluated from the volume
#: average before the flux-surface average of …"), and the operand must come
#: from the named operator's phrase, not the first verb in the text.
_OPERATOR_ANCHORS: dict[str, re.Pattern[str]] = {
    "flux_surface_average": re.compile(r"flux[\s-]*surface", re.IGNORECASE),
    "volume_average": re.compile(r"\bvolume\b", re.IGNORECASE),
    "line_average": re.compile(r"\bline\b", re.IGNORECASE),
    "time_average": re.compile(r"\btime\b", re.IGNORECASE),
    "toroidal_average": re.compile(r"\btoroid\w*", re.IGNORECASE),
    "poloidal_average": re.compile(r"\bpoloid\w*", re.IGNORECASE),
    "spatial_maximum": re.compile(r"\b(?:maximum|max)\b", re.IGNORECASE),
    "spatial_minimum": re.compile(r"\b(?:minimum|min)\b", re.IGNORECASE),
}

#: The verb of an operator in a definition, used when the definition names the
#: operator's phrase without a noun anchor of its own.
_OPERATOR_VERB_RE = re.compile(
    r"(?:averag\w*|maxim\w*|minim\w*|reduc\w*|integrat\w*)", re.IGNORECASE
)
_OPERAND_CONNECTOR_RE = re.compile(r"\b(over|along|across|within|of)\b", re.IGNORECASE)

#: Words that end an operand phrase: the member starts saying something else.
_OPERAND_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "gives",
        "give",
        "is",
        "are",
        "was",
        "were",
        "that",
        "which",
        "and",
        "with",
        "to",
        "for",
        "in",
        "at",
        "on",
        "from",
        "by",
        "where",
        "as",
        "rather",
        "while",
        "when",
        "used",
        "using",
        "defined",
        "taken",
        "so",
        "its",
    }
)


def _name_operator(name: str) -> str | None:
    for cls, pattern in _NAME_OPERATOR_RES:
        if pattern.search(name):
            return cls
    return None


def _singular(token: str) -> str:
    """A simple plural folded to its singular, so ``surfaces`` equals ``surface``."""
    lowered = token.lower()
    if (
        len(lowered) > 3
        and lowered.endswith("s")
        and not lowered.endswith(("ss", "us", "is"))
    ):
        return lowered[:-1]
    return lowered


#: Words that end the operand phrase: after one the member names something
#: else ("... over the plasma at the pedestal").
_OPERAND_BOUNDARIES: frozenset[str] = _OPERAND_STOPWORDS | {"before", "after"}

#: Articles carry no content; two members differing only by one state the
#: same operand.
_OPERAND_ARTICLES: frozenset[str] = frozenset({"a", "an", "the"})


def _operand_offset(text: str, start: int) -> int | None:
    """The position just past the connector that introduces an operand.

    The connector is looked for only before the first boundary word, so a
    definition that mentions another operator earlier in the sentence cannot
    hand over a connector from a later clause.
    """
    tail = text[start : start + 400]
    limit = len(tail)
    for token, token_start, _end in token_spans(tail):
        if token in _OPERAND_BOUNDARIES:
            limit = token_start
            break
    match = _OPERAND_CONNECTOR_RE.search(tail[:limit])
    return start + match.end() if match else None


def _operator_operand(text: str, operator: str) -> tuple[str, str, int, int] | None:
    """Return ``(as written, normalised key, start, end)`` of the operand.

    The operand follows a connector (``over``, ``of``...) introducing what the
    operator acts on. The operator's own noun phrase is preferred as the place
    to start reading, with the definition's operator verb as the fallback for
    a definition that says only "averaged over ...". The key is every content
    word of the operand phrase — articles and connectors dropped, simple
    plurals folded, word order ignored — so two members restating one operand
    in different words agree, while two naming different operands that merely
    share a head noun ("a closed flux surface", "the plasma surface") do not.
    The returned span is the phrase as written, so a repair replaces exactly
    what the member wrote.
    """
    text = plain_text(text or "")
    anchor = _OPERATOR_ANCHORS.get(operator)
    found = anchor.search(text) if anchor else None
    offset = _operand_offset(text, found.end()) if found else None
    if offset is None:
        verb = _OPERATOR_VERB_RE.search(text)
        offset = _operand_offset(text, verb.end()) if verb else None
    if offset is None:
        return None
    kept: list[tuple[str, int, int]] = []
    for token, token_start, token_end in token_spans(text[offset:]):
        if token in _OPERAND_ARTICLES:
            continue
        if token in _OPERAND_STOPWORDS:
            if kept:
                break
            continue
        kept.append((token, offset + token_start, offset + token_end))
    if not kept:
        return None
    words = sorted(
        _singular(token) for token, _start, _end in kept if token not in _CONNECTORS
    )
    if not words:
        return None
    return (
        text[kept[0][1] : kept[-1][2]],
        " ".join(words),
        kept[0][1],
        kept[-1][2],
    )


def _detect_operator(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    for field_name in _text_fields():
        by_cls: dict[str, dict[str, list[str]]] = {}
        written_of: dict[tuple[str, str], str] = {}
        for member in family.members:
            operator = _name_operator(member.id)
            if not operator:
                continue
            operand = _operator_operand(_field_text(member, field_name), operator)
            if operand is None:
                continue
            written, head, _start, _end = operand
            by_cls.setdefault(operator, {}).setdefault(head, []).append(member.id)
            written_of[(operator, member.id)] = written
        for operator, operands in by_cls.items():
            if len(operands) < 2:
                continue
            modal, _count = _modal(
                [head for head, members in operands.items() for _ in members]
            )
            members_all = tuple(sorted({m for ids in operands.values() for m in ids}))
            if not modal:
                unresolved.append(
                    Unresolved(
                        cls="operator",
                        members=members_all,
                        reason="no_modal_form",
                        detail=f"{field_name}: {operator} over {sorted(operands)}",
                    )
                )
                continue
            agreed = written_of[(operator, sorted(operands[modal])[0])]
            flagged: list[str] = []
            differing: list[tuple[str, str, str]] = []
            for head, members in sorted(operands.items()):
                if head == modal:
                    continue
                for member_id in sorted(members):
                    flagged.append(member_id)
                    differing.append(
                        (member_id, written_of[(operator, member_id)], agreed)
                    )
            if flagged:
                flags.append(
                    Flag(
                        cls="operator",
                        field=field_name,
                        members=tuple(flagged),
                        differing=tuple(differing),
                        expected=f"{operator} over {agreed}",
                    )
                )
    return flags, unresolved


def _repair_operator(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    agreed = flag.expected.rsplit(" over ", 1)[-1]
    operator = flag.expected.split(" over ", 1)[0]
    for member_id, written, _agreed in flag.differing:
        member = _member(family, member_id)
        text = _field_text(member, flag.field)
        operand = _operator_operand(text, operator)
        if operand is None or operand[0] != written:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "field_not_locatable", member_id)
            )
            continue
        _written, _head, start, end = operand
        new_text = f"{text[:start]}{agreed}{text[end:]}"
        if new_text == text:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "repair_leaves_flag", member_id)
            )
            continue
        repairs.append(Repair(member_id, flag.field, flag.cls, text, new_text))
    return repairs, unresolved


# ---------------------------------------------------------------------------
# Detector: a sign or coordinate convention that differs
# ---------------------------------------------------------------------------

_CONVENTION_PATTERNS: tuple[tuple[str, str], ...] = (
    ("sign", r"positive\s+(outward|inward|upward|downward|towards? [a-z]+)"),
    ("handedness", r"(right|left)[\s-]*handed"),
    ("frame_order", r"\(\s*([rR])\s*,\s*([φΦpP][a-zA-Z]*)\s*,\s*([zZ])\s*\)"),
    (
        "direction",
        r"(?:along|in the direction of)\s+(increasing|decreasing)\s+([a-z][a-z ]{2,40}?)(?=[,.;]| in |$)",
    ),
)


def _convention_uses(text: str) -> list[tuple[str, str, str]]:
    uses: list[tuple[str, str, str]] = []
    for axis, pattern in _CONVENTION_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            use_axis = axis
            if axis == "frame_order":
                value = ",".join(
                    "z" if part.lower() in ("z",) else "r" for part in match.groups()
                )
            elif axis == "direction":
                # Two members naming *different* axes are stating their own
                # loci, not disagreeing about one convention. Only a different
                # sense along the same named axis is a convention conflict.
                target = " ".join(tokenize(match.group(2)))
                use_axis = f"direction:{target}"
                value = match.group(1).lower()
            else:
                value = " ".join(tokenize(match.group(0)))
            uses.append((use_axis, value, match.group(0).strip()))
    return uses


def _detect_convention(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    for field_name in _text_fields():
        by_axis: dict[str, dict[str, list[str]]] = {}
        written_of: dict[tuple[str, str, str], str] = {}
        for member in family.members:
            for axis, value, written in _convention_uses(
                _field_text(member, field_name)
            ):
                by_axis.setdefault(axis, {}).setdefault(value, []).append(member.id)
                written_of[(axis, value, member.id)] = written
        for axis, values in by_axis.items():
            if len(values) < 2:
                continue
            modal, _count = _modal(
                [value for value, members in values.items() for _ in members]
            )
            members_all = tuple(
                sorted({member for ids in values.values() for member in ids})
            )
            if not modal:
                unresolved.append(
                    Unresolved(
                        cls="convention",
                        members=members_all,
                        reason="no_modal_form",
                        detail=f"{field_name}: {axis} {sorted(values)}",
                    )
                )
                continue
            flagged: list[str] = []
            differing: list[tuple[str, str, str]] = []
            for value, members in sorted(values.items()):
                if value == modal:
                    continue
                for member_id in sorted(members):
                    flagged.append(member_id)
                    differing.append(
                        (
                            member_id,
                            written_of.get((axis, value, member_id), value),
                            written_of.get((axis, modal, member_id), modal),
                        )
                    )
            if flagged:
                flags.append(
                    Flag(
                        cls="convention",
                        field=field_name,
                        members=tuple(flagged),
                        differing=tuple(differing),
                        expected=modal,
                    )
                )
    return flags, unresolved


def _repair_convention(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    for member_id, written, agreed in flag.differing:
        member = _member(family, member_id)
        text = _field_text(member, flag.field)
        new_text = substitute(text, written, agreed)
        if new_text is None or new_text == text:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "repair_leaves_flag", member_id)
            )
            continue
        repairs.append(Repair(member_id, flag.field, flag.cls, text, new_text))
    return repairs, unresolved


# ---------------------------------------------------------------------------
# Detector: a unit basis that differs
# ---------------------------------------------------------------------------

_SI_PREFIXES: tuple[tuple[str, int], ...] = (
    ("Y", 24),
    ("Z", 21),
    ("E", 18),
    ("P", 15),
    ("k", 3),
    ("h", 2),
    ("da", 1),
    ("d", -1),
    ("c", -2),
    ("m", -3),
    ("u", -6),
    ("µ", -6),
    ("n", -9),
    ("p", -12),
    ("f", -15),
    ("a", -18),
    ("z", -21),
    ("y", -24),
    ("M", 6),
    ("G", 9),
    ("T", 12),
)

#: Unit symbols whose leading letter is part of the symbol, not a prefix.
_UNPREFIXABLE = frozenset({"kg", "mol", "rad", "eV", "Pa", "Hz", "S", "T", "K"})


def parse_unit(unit: str | None) -> tuple[str, int]:
    """Split a unit expression into its dimension and its SI scale exponent.

    ``"cm"`` and ``"m"`` share a dimension and differ by two decades;
    ``"m^-1"`` is a different dimension from ``"m"``. A dimensionless unit
    (``"1"``, ``"-"``, empty) has dimension ``""`` and scale ``0``.
    """
    text = (unit or "").strip()
    if not text or text in {"1", "-", "—"}:
        return "", 0
    scale = 0
    dimension = ""
    for part in re.split(r"([.\s*/])", text):
        if not part or part in {".", " ", "*", "/"}:
            dimension += part
            continue
        symbol, exponent = part, 1
        if "^" in part:
            base, _, exp = part.partition("^")
            try:
                exponent = int(exp.strip("{}()"))
            except ValueError:
                exponent = 1
            symbol = base
        if not symbol or symbol[0].isdigit():
            dimension += part
            continue
        base_symbol = _strip_prefix(symbol)
        if base_symbol != symbol:
            scale += _prefix_exponent(symbol) * exponent
        dimension += base_symbol + (f"^{exponent}" if "^" in part else "")
    return dimension, scale


def _strip_prefix(symbol: str) -> str:
    """Return *symbol* without a multiplicative SI prefix, when it has one."""
    if symbol in _UNPREFIXABLE:
        return symbol
    for candidate, _value in sorted(_SI_PREFIXES, key=lambda item: -len(item[0])):
        if symbol.startswith(candidate) and len(symbol) > len(candidate):
            return symbol[len(candidate) :]
    return symbol


def _prefix_exponent(symbol: str) -> int:
    if symbol in _UNPREFIXABLE:
        return 0
    for candidate, value in sorted(_SI_PREFIXES, key=lambda item: -len(item[0])):
        if symbol.startswith(candidate) and len(symbol) > len(candidate):
            return value
    return 0


def _prefix_for(scale: int) -> str:
    for candidate, value in _SI_PREFIXES:
        if value == scale:
            return candidate
    return ""


def _unit_with_scale(unit: str | None, scale: int) -> str | None:
    """Return a simple unit restated at SI scale *scale*, or None.

    Only the multiplicative prefix changes; the dimension is untouched, so a
    proposed repair can never change what the member measures. A compound or
    powered unit is left for the caller to report unresolved.
    """
    text = (unit or "").strip()
    if not text or any(ch in text for ch in ".*/^ "):
        return None
    base = _strip_prefix(text)
    prefix = _prefix_for(scale)
    if not prefix and scale != 0:
        return None
    return f"{prefix}{base}"


_NORMALIZATION_RE = re.compile(
    r"(?:normalized|normalised|rescaled|scaled)\s+(?:to|by|with|against)\s+"
    r"(?:the |a |an )?([a-z][a-z ]{2,40}?)(?=[,.;)]|$)",
    re.IGNORECASE,
)


def _normalization_basis(text: str) -> str:
    match = _NORMALIZATION_RE.search(text or "")
    if not match:
        return ""
    return " ".join(tokenize(match.group(1)))


def _normalization_phrase(text: str, basis: str) -> str:
    """Return the normalization phrase of *text* whose tokens match *basis*."""
    for match in _NORMALIZATION_RE.finditer(text or ""):
        if " ".join(tokenize(match.group(1))) == basis:
            return match.group(0).strip()
    return basis


def _detect_unit_basis(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    by_dimension: dict[str, dict[int, list[str]]] = {}
    for member in family.members:
        dimension, scale = parse_unit(member.unit)
        if not dimension:
            continue
        by_dimension.setdefault(dimension, {}).setdefault(scale, []).append(member.id)
    for dimension, scales in sorted(by_dimension.items()):
        if len(scales) < 2:
            continue
        modal, _count = _modal(
            [str(scale) for scale, ids in scales.items() for _ in ids]
        )
        all_members = tuple(sorted({m for ids in scales.values() for m in ids}))
        flagged: list[str] = []
        differing: list[tuple[str, str, str]] = []
        if not modal:
            unresolved.append(
                Unresolved(
                    cls="unit_basis",
                    members=all_members,
                    reason="no_modal_form",
                    detail=f"dimension {dimension}: scales {sorted(scales)}",
                )
            )
            continue
        for scale, members in sorted(scales.items()):
            if str(scale) == modal:
                continue
            for member_id in sorted(members):
                member = _member(family, member_id)
                agreed = _unit_with_scale(member.unit, int(modal))
                if agreed is None:
                    unresolved.append(
                        Unresolved(
                            "unit_basis",
                            (member_id,),
                            "field_not_locatable",
                            f"compound unit {member.unit!r}",
                        )
                    )
                    continue
                flagged.append(member_id)
                differing.append((member_id, member.unit or "", agreed))
        if flagged:
            flags.append(
                Flag(
                    cls="unit_basis",
                    field="unit",
                    members=tuple(flagged),
                    differing=tuple(differing),
                    expected=f"SI scale 10^{modal}",
                )
            )
    # Dimensionless members whose definitions state different normalization
    # bases are measuring against different references.
    for field_name in _text_fields():
        by_basis: dict[str, list[str]] = {}
        written_of: dict[tuple[str, str], str] = {}
        for member in family.members:
            if parse_unit(member.unit)[0]:
                continue
            text = _field_text(member, field_name)
            basis = _normalization_basis(text)
            if basis:
                by_basis.setdefault(basis, []).append(member.id)
                written_of[(basis, member.id)] = _normalization_phrase(text, basis)
        if len(by_basis) < 2:
            continue
        modal, _count = _modal([basis for basis, ids in by_basis.items() for _ in ids])
        if not modal:
            unresolved.append(
                Unresolved(
                    cls="unit_basis",
                    members=tuple(
                        sorted({m for ids in by_basis.values() for m in ids})
                    ),
                    reason="no_modal_form",
                    detail=f"{field_name}: {sorted(by_basis)}",
                )
            )
            continue
        differing = []
        for basis, members in sorted(by_basis.items()):
            if basis == modal:
                continue
            for member_id in sorted(members):
                differing.append(
                    (
                        member_id,
                        written_of.get((basis, member_id), basis),
                        written_of.get((modal, member_id), modal),
                    )
                )
        if differing:
            flags.append(
                Flag(
                    cls="unit_basis",
                    field=field_name,
                    members=tuple(member for member, _w, _a in differing),
                    differing=tuple(differing),
                    expected=modal,
                )
            )
    return flags, unresolved


def _repair_unit_basis(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    for member_id, written, agreed in flag.differing:
        member = _member(family, member_id)
        if flag.field == "unit":
            if written == agreed:
                unresolved.append(
                    Unresolved(flag.cls, flag.members, "repair_leaves_flag", member_id)
                )
                continue
            repairs.append(Repair(member_id, "unit", flag.cls, written, agreed))
            continue
        text = _field_text(member, flag.field)
        new_text = substitute(text, written, agreed)
        if new_text is None or new_text == text:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "repair_leaves_flag", member_id)
            )
            continue
        repairs.append(Repair(member_id, flag.field, flag.cls, text, new_text))
    return repairs, unresolved


# ---------------------------------------------------------------------------
# Detector: a naming pattern broken by one member
# ---------------------------------------------------------------------------

_SPELLING_MIN = 5


def _edit_distance_one(left: str, right: str) -> bool:
    if left == right or abs(len(left) - len(right)) > 1:
        return False
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right, strict=True)) == 1
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    for index in range(len(longer)):
        if longer[:index] + longer[index + 1 :] == shorter:
            return True
    return False


def _shape(name: str, parent_tokens: Sequence[str]) -> tuple[str, ...]:
    """The naming pattern, with runs of distinctive words collapsed.

    Members share a pattern when they name the parent and connect their own
    distinctive words to it the same way. How many distinctive words there
    are is the member's content, not its pattern, so a run of them counts
    once: ``radial_coordinate_of_a_b_c`` and ``radial_coordinate_of_d`` are
    the same pattern.
    """
    parent = set(parent_tokens)
    categories: list[str] = []
    for token in tokenize(name):
        if token in parent:
            categories.append("P")
        elif token in _CONNECTORS:
            categories.append(token)
        elif token in LOCUS_TOKENS:
            categories.append("_locus_")
        elif token == "#":
            categories.append("#")
        else:
            categories.append("X")
    collapsed: list[str] = []
    for category in categories:
        if category == "X" and collapsed and collapsed[-1] == "X":
            continue
        collapsed.append(category)
    return tuple(collapsed)


def _member_token_key(member_id: str, parent_tokens: Sequence[str]) -> str:
    """The member's distinctive words, sorted, with its own locus masked."""
    tokens = [
        "_locus_" if token in LOCUS_TOKENS else token
        for token in tokenize(member_id)
        if token not in parent_tokens and token not in _CONNECTORS
    ]
    return " ".join(sorted(tokens))


def _detect_naming_pattern(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    parent_tokens = tokenize(family.parent)
    if len(family.members) < 2:
        return flags, unresolved
    shapes = {member.id: _shape(member.id, parent_tokens) for member in family.members}
    joined = {member_id: " ".join(shape) for member_id, shape in shapes.items()}
    modal, count = _modal(list(joined.values()))
    if modal and count < len(joined):
        peers: dict[str, list[str]] = {}
        for member_id in sorted(shapes):
            if joined[member_id] == modal:
                peers.setdefault(
                    _member_token_key(member_id, parent_tokens), []
                ).append(member_id)
        for member_id in sorted(shapes):
            if joined[member_id] == modal:
                continue
            matches = peers.get(_member_token_key(member_id, parent_tokens))
            if not matches:
                continue
            agreed = matches[0]
            flags.append(
                Flag(
                    cls="naming_pattern",
                    field="name",
                    members=(member_id,),
                    differing=((member_id, member_id, agreed),),
                    expected=agreed,
                )
            )
    # A spelling variant of a term the family shares.
    member_tokens = {member.id: tokenize(member.id) for member in family.members}
    token_counts: dict[str, int] = {}
    for tokens in member_tokens.values():
        for token in set(tokens):
            token_counts[token] = token_counts.get(token, 0) + 1
    for member_id in sorted(member_tokens):
        tokens = member_tokens[member_id]
        if "#" in tokens or "_".join(tokens) != member_id:
            continue
        typo: str | None = None
        agreed_token: str | None = None
        for token in tokens:
            if len(token) < _SPELLING_MIN or token_counts.get(token, 0) > 1:
                continue
            if token in QUALIFIERS or token in _CONNECTORS or token in LOCUS_TOKENS:
                continue
            for other in sorted(token_counts):
                if other == token or token_counts[other] < 2:
                    continue
                if other in QUALIFIERS or other in _CONNECTORS:
                    continue
                if len(other) < _SPELLING_MIN:
                    continue
                if _edit_distance_one(token, other):
                    typo, agreed_token = token, other
                    break
            if typo:
                break
        if typo is None or agreed_token is None:
            continue
        agreed = "_".join(agreed_token if token == typo else token for token in tokens)
        flags.append(
            Flag(
                cls="naming_pattern",
                field="name",
                members=(member_id,),
                differing=((member_id, member_id, agreed),),
                expected=agreed_token,
            )
        )
    return flags, unresolved


def _repair_naming_pattern(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    for member_id, written, agreed in flag.differing:
        if written == agreed:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "repair_leaves_flag", member_id)
            )
            continue
        repairs.append(Repair(member_id, "name", flag.cls, written, agreed))
    return repairs, unresolved


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

_DETECTORS = (
    ("qualifier", _detect_qualifier, _repair_qualifier),
    ("operator", _detect_operator, _repair_operator),
    ("convention", _detect_convention, _repair_convention),
    ("unit_basis", _detect_unit_basis, _repair_unit_basis),
    ("naming_pattern", _detect_naming_pattern, _repair_naming_pattern),
)


def _member(family: Family, member_id: str) -> FamilyMember:
    for member in family.members:
        if member.id == member_id:
            return member
    raise KeyError(member_id)


def render_family(family: Family) -> str:
    """Render the record one pass is shown: every member, every field."""
    lines = [f"FAMILY {family.parent} ({len(family.members)} members)"]
    if family.domain:
        lines.append(f"domain: {family.domain}")
    for member in family.members:
        lines.append("")
        lines.append(f"== {member.id}")
        lines.append(f"name: {member.id}")
        lines.append(f"definition: {member.description}")
        lines.append(f"documentation: {member.documentation}")
        lines.append(f"unit: {member.unit or ''}")
        if member.source_paths:
            for path in member.source_paths:
                lines.append(f"source {path}")
        lines.append(f"source text: {member.source_text}")
    return "\n".join(lines)


def check_family(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    """Flag every inconsistency the fixed classes name, and nothing else."""
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    for _cls, detect, _repair in _DETECTORS:
        found, left = detect(family)
        flags.extend(found)
        unresolved.extend(left)
    return _dedupe(flags), _dedupe_unresolved(unresolved)


def _dedupe(flags: Sequence[Flag]) -> list[Flag]:
    seen: dict[tuple[str, str, tuple[str, ...]], Flag] = {}
    for flag in flags:
        key = (flag.cls, flag.field, flag.members)
        if key not in seen:
            seen[key] = flag
    return list(seen.values())


def _dedupe_unresolved(items: Sequence[Unresolved]) -> list[Unresolved]:
    seen: dict[tuple[str, tuple[str, ...], str], Unresolved] = {}
    for item in items:
        key = (item.cls, item.members, item.reason)
        seen.setdefault(key, item)
    return list(seen.values())


def apply_repairs(family: Family, repairs: Sequence[Repair]) -> Family:
    """Return the family with each proposed repair applied to its one field."""
    by_member: dict[str, dict[str, str]] = {}
    for repair in repairs:
        by_member.setdefault(repair.member, {})[repair.field] = repair.after
    members = []
    for member in family.members:
        changes = by_member.get(member.id)
        if not changes:
            members.append(member)
            continue
        members.append(
            FamilyMember(
                id=changes.get("name", member.id),
                description=changes.get("description", member.description),
                documentation=changes.get("documentation", member.documentation),
                unit=changes.get("unit", member.unit),
                source_paths=member.source_paths,
                source_text=member.source_text,
                in_group=member.in_group,
            )
        )
    return Family(
        parent=family.parent,
        domain=family.domain,
        members=tuple(members),
        group_members=family.group_members,
    )


@dataclass
class FamilyResult:
    """The pass over one family: what it read, flagged, repaired, left open."""

    family: Family
    flags: list[Flag]
    repairs: list[Repair]
    unresolved: list[Unresolved]
    after_flags: list[Flag]
    after_unresolved: list[Unresolved]
    rule_flags: list[Flag] = field(default_factory=list)
    model_flags: list[Flag] = field(default_factory=list)
    model_rejected: list[dict[str, str]] = field(default_factory=list)
    model_calls: int = 0
    usd: float = 0.0

    @property
    def consistent_before(self) -> bool:
        return not self.flags and not self.unresolved

    @property
    def unresolved_after(self) -> bool:
        return bool(self.after_flags or self.after_unresolved)

    def as_record(self) -> dict[str, Any]:
        return {
            "parent": self.family.parent,
            "domain": self.family.domain,
            "members_read": [member.id for member in self.family.members],
            "members_outside_group": [
                member.id for member in self.family.members if not member.in_group
            ],
            "flags": [flag.as_record() for flag in self.flags],
            "flags_by_class": _by_class(self.flags),
            "repairs": [repair.as_record() for repair in self.repairs],
            "unresolved": [item.as_record() for item in self.unresolved],
            "after_flags": [flag.as_record() for flag in self.after_flags],
            "after_unresolved": [item.as_record() for item in self.after_unresolved],
            "by_reader": {
                "rules": len(self.rule_flags),
                "model": len(self.model_flags),
            },
            "model_rejected": list(self.model_rejected),
            "model_calls": self.model_calls,
            "usd": round(self.usd, 6),
            "outcome": (
                ("unresolved" if self.unresolved_after else "proposed")
                if not self.consistent_before
                else ("read, no accepted flag" if self.model_rejected else "unchanged")
            ),
        }


def _by_class(flags: Sequence[Flag]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for flag in flags:
        counts[flag.cls] = counts.get(flag.cls, 0) + 1
    return counts


def run_family(family: Family) -> FamilyResult:
    """Run the pass once, propose repairs once, and re-run to test them."""
    flags, unresolved = check_family(family)
    repairs: list[Repair] = []
    repair_unresolved: list[Unresolved] = list(unresolved)
    for flag in flags:
        repair = {cls: fn for cls, _d, fn in _DETECTORS}[flag.cls]
        made, left = repair(family, flag)
        repairs.extend(made)
        repair_unresolved.extend(left)
    after = apply_repairs(family, repairs)
    after_flags, after_unresolved = check_family(after)
    # A repair that leaves the same flag is reported unresolved, not counted
    # as a proposed repair, so the evidence never overstates what it fixed.
    if after_flags:
        broken = {(flag.cls, member) for flag in after_flags for member in flag.members}
        made = {(repair.cls, repair.member) for repair in repairs}
        repairs = [
            repair for repair in repairs if (repair.cls, repair.member) not in broken
        ]
        after = apply_repairs(family, repairs)
        after_flags, after_unresolved = check_family(after)
        # Only a member a repair was actually proposed for can have a repair
        # that left the flag; an unrepairable member is already reported with
        # the reason its field could not be located.
        for cls, member in sorted(broken & made):
            repair_unresolved.append(Unresolved(cls, (member,), "repair_leaves_flag"))
    return FamilyResult(
        family=family,
        flags=flags,
        repairs=repairs,
        unresolved=_dedupe_unresolved(repair_unresolved),
        after_flags=after_flags,
        after_unresolved=_dedupe_unresolved(after_unresolved),
        rule_flags=flags,
    )


# ---------------------------------------------------------------------------
# The model reader
# ---------------------------------------------------------------------------

#: The pyproject seat the reader's model is chosen from. The rule detectors
#: stay as a cheap pre-filter; this seat reads each family whole.
MODEL_SEAT = "sn-family-consistency"

#: Reads per family. The reader finds a real defect on one family in some runs
#: and not others, so each family is read this many times and the flags are
#: unioned before validation; one read leaves most of a family's defects
#: unadjudicated.
MODEL_READS = 3

#: The fields a flag may name, as stored on a member.
MODEL_FIELDS: tuple[str, ...] = ("name", "description", "documentation", "unit")

#: The words a model may use for a field, mapped to the member attribute that
#: stores it. The corpus labels the definition as "definition", so the model
#: names it the same way it read it.
MODEL_FIELD_ALIASES: dict[str, str] = {
    "definition": "description",
    "definitions": "description",
    "docs": "documentation",
    "doc": "documentation",
}


class ModelDiffering(BaseModel):
    """One member's words beside the words the family agrees on.

    ``agreed_member`` names the sibling that writes ``agreed`` verbatim in the
    same field, so the agreed form is a form the family actually uses rather
    than one the reader composed. It is optional in the payload because a
    model may state only the two spans; the validator then locates the sibling
    itself and rejects the flag when no sibling writes the agreed form.
    """

    model_config = ConfigDict(extra="allow")

    member: str
    written: str
    agreed: str
    agreed_member: str = ""


class ModelFlag(BaseModel):
    """One inconsistency the model reader reports.

    A model states a single divergent form either per member, as
    ``differing`` entries, or once for the whole flag in ``written`` and
    ``agreed``. Both shapes describe the same finding, so both are accepted
    and ``quoted`` unifies them; the validation then applies the same tests
    to either.
    """

    model_config = ConfigDict(extra="allow")

    cls: str
    field: str
    members: list[str] = Field(default_factory=list)
    differing: list[ModelDiffering] = Field(default_factory=list)
    written: str = ""
    agreed: str = ""
    agreed_member: str = ""

    def quoted(self) -> list[ModelDiffering]:
        if self.differing:
            return self.differing
        if self.written.strip() and self.agreed.strip():
            return [
                ModelDiffering(
                    member=m,
                    written=self.written,
                    agreed=self.agreed,
                    agreed_member=self.agreed_member,
                )
                for m in self.members
                if m.strip()
            ]
        return []


class ModelAnswer(BaseModel):
    """What the model returns for one family: no flags, or the flags it found."""

    flags: list[ModelFlag] = Field(default_factory=list)


MODEL_INSTRUCTIONS = """You read one family of standard names. Every member is a
child of the same parent name, so the family should state one quantity in one
form. Read every member whole: its name, definition, documentation, unit and
source text, all given below.

Flag an inconsistency ONLY when it falls in exactly one of these fixed classes:
{classes}

A difference of wording alone is NOT an inconsistency, and it is not one of the
classes. Do not flag a member because it describes the same thing in different
words; flag it only when a class above applies. The test is whether the two
members measure the same quantity and produce the same value: if they do, the
difference is wording, however unlike the sentences look.

Members that name the same quantity at different locations (the same parent
pattern with a different locus qualifier) must define that quantity the same
way. Two of them that measure it differently — a member that takes a linear
fraction where the family writes its square root, or a magnitude where the
family writes a signed component — are an operator or qualifier difference and
must be flagged.

Each flag names: the class (`cls`), the field (`field`, one of name,
description, documentation, unit), every member that states the divergent form
(`members`), and for each of those members the words it writes (`written`) and
the family's agreed words (`agreed`), both quoted EXACTLY as they appear in
that member's field. The agreed words are not your own phrasing: they must be
copied verbatim from the same field of another member that writes them, and
`agreed_member` names that member. If no other member writes the agreed words
in that field, there is no agreement to state and there is no flag.

Quote whole phrases, never a single word. The written span is replaced by the
agreed span and the field must then read as a sentence, so carry the articles
and the words the phrase attaches to. Quote the two spans so that swapping one
for the other leaves the same words around them in place. Return
{{"flags": []}} when the family is consistent.

The answer is JSON, one object with a `flags` list. One member's flag looks
like this, and a flag naming two members carries one entry per member in
`differing`:

{{"flags": [{{"cls": "qualifier", "field": "description",
  "members": ["a_member_id"], "differing": [{{"member": "a_member_id",
  "written": "the words that member writes", "agreed": "the words another member writes",
  "agreed_member": "the_member_whose_words_these_are"}}]}}]}}

The corpus follows. Members are separated by "== <member id>" lines.
----------
{family}
"""


def _class_list() -> str:
    return "\n".join(f"- {cls}: {text}" for cls, text in CLASSES)


def model_messages(family: Family) -> list[dict[str, str]]:
    """The two messages the reader sees: the classes, then the whole family."""
    instructions = MODEL_INSTRUCTIONS.format(
        classes=_class_list(), family=render_family(family)
    )
    return [
        {"role": "system", "content": instructions},
        {
            "role": "user",
            "content": (
                "Read the family above and return the flags, or an empty list "
                "if it is consistent."
            ),
        },
    ]


def ask_model(messages: list[dict[str, str]]) -> tuple[ModelAnswer, float]:
    """Ask the local lane's model for one family's flags.

    The seat is resolved through the shared call layer, so the endpoint and
    credential are the ones every local-lane caller uses and the call is
    tagged for spend. One call per family; the cost it returns is what the
    evidence adds to the section's total.
    """
    from iter_codex.discovery.base.llm import call_llm_structured
    from iter_codex.settings import get_model

    result = call_llm_structured(
        model=get_model(MODEL_SEAT),
        messages=messages,
        response_model=ModelAnswer,
        timeout=600,
        service="standard-names",
    )
    answer, cost, _tokens = result
    return answer, float(cost or 0.0)


def _member_field(member: FamilyMember, field_name: str) -> str:
    if field_name == "name":
        return member.id
    return getattr(member, field_name) or ""


#: Words that carry no claim, so two phrases of the same content words state
#: the same thing and a difference between them is wording alone.
_MODEL_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "at",
        "of",
        "in",
        "on",
        "for",
        "to",
        "by",
        "with",
        "and",
        "or",
        "is",
        "are",
        "that",
        "which",
        "as",
        "its",
        "it",
    }
)


def _content_words(words: Sequence[str]) -> frozenset[str]:
    return frozenset(word for word in words if word not in _MODEL_FUNCTION_WORDS)


def _agreed_in(source: str, agreed: str, field_name: str) -> str:
    """The field's own spelling of ``agreed``, or "" when it is not written there.

    A name and a unit are whole-field values, so a sibling writes the agreed
    form only by carrying it exactly: a longer id that merely ends with the
    shorter one is a different name, and ``m`` is not written by ``m.s^-1``.
    Prose carries the form inside a sentence, so there it is located by its
    words and returned in the field's own punctuation.
    """
    if field_name in {"name", "unit"}:
        return agreed if source.strip() == agreed else ""
    return _locate_span(source, agreed)


def _grounded_agreement(
    family: Family, field_name: str, agreed: str, flagged: set[str], named_member: str
) -> tuple[str, str, str, str]:
    """The sibling that writes the agreed form: span, member id, source, reason.

    An agreement is evidence only when the family's own text states it. A
    reader that composes a tidier phrasing, or that invents a name no member
    carries, produces a repair that changes meaning the family never had, so
    the words must be found in the same field of a member that is not itself
    being flagged. When the reader names that member it is checked; when it
    names none, the family is searched for one, which lets a payload that
    states only the two spans still be grounded. The located form is the
    sibling's own spelling, which is what the repair grafts in.
    """
    if named_member:
        if named_member not in {member.id for member in family.members}:
            return "", "", "", "agreed_member_not_in_family"
        if named_member in flagged:
            return "", "", "", "agreed_member_flagged"
        source = _member_field(_member(family, named_member), field_name)
        return (
            _agreed_in(source, agreed, field_name),
            named_member,
            source,
            "agreed_not_written",
        )
    for member in family.members:
        if member.id in flagged:
            continue
        source = _member_field(member, field_name)
        found = _agreed_in(source, agreed, field_name)
        if found:
            return found, member.id, source, ""
    return "", "", "", "agreed_not_written"


def _same_quantity_names(family: Family, member_id: str, sibling_id: str) -> bool:
    """Whether two member ids name one measured quantity under different qualifiers.

    Both names must end in the family's parent name, so the head noun is the
    same quantity, and both must carry the same transformation words: a member
    named for a square and a sibling named for a ratio state different
    quantities however much of their wording they share.
    """
    head = tokenize(family.parent)
    here = tokenize(member_id)
    there = tokenize(sibling_id)
    if not head or len(here) < len(head) or len(there) < len(head):
        return False
    if here[-len(head) :] != head or there[-len(head) :] != head:
        return False
    return (set(here) & _OPERATOR_WORDS) == (set(there) & _OPERATOR_WORDS)


#: Words that name a transformation of the quantity, so a difference carrying
#: one states a different value however differently the two sentences are built.
_OPERATOR_WORDS: frozenset[str] = frozenset(
    {
        "absolute",
        "average",
        "averaged",
        "derivative",
        "differentiated",
        "gradient",
        "integral",
        "inverse",
        "linear",
        "magnitude",
        "maximum",
        "mean",
        "minimum",
        "normalized",
        "normalised",
        "ratio",
        "signed",
        "square",
        "squared",
        "root",
        "sum",
        "summed",
    }
)

_NEIGHBOUR_WORD = re.compile(r"[0-9A-Za-z_][0-9A-Za-z_'’-]*")
_COPULA = frozenset(
    {"is", "are", "was", "were", "be", "being", "becomes", "remains", "means"}
)
_PREPOSITIONS = frozenset(
    {"as", "in", "at", "on", "by", "for", "with", "from", "to", "of"}
)
_DETERMINERS = frozenset({"the", "a", "an", "this", "that", "its", "their"})


def _drop_leading_preposition(agreed: str, written: str) -> str:
    """The agreed span without a leading preposition the slot does not take.

    A sibling writes its form after its own preposition — "locating the pedestal
    as a linear flux fraction" — so a reader quoting from there carries the
    ``as`` into a complement slot that already has the copula, and the repair
    reads "is as a linear flux fraction". The written span shows which frame
    the slot has: where it begins with a determiner, the preposition goes.
    """
    written_words, agreed_words = tokenize(written), tokenize(agreed)
    if not written_words or not agreed_words:
        return agreed
    if (
        written_words[0].lower() in _DETERMINERS
        and agreed_words[0].lower() in _PREPOSITIONS
    ):
        at = agreed.find(agreed_words[0])
        rest = agreed[at + len(agreed_words[0]) :].lstrip()
        if rest:
            return rest
    return agreed


def _drop_leading_copula(written: str, agreed: str) -> str:
    """The written span without a leading copula the agreed span does not carry.

    A reader often quotes from the sentence's verb onwards, so substituting the
    agreed phrase deletes the copula and leaves the definition without one:
    ``... position locating the pedestal ...`` is not a sentence. The copula
    belongs to the frame, not to the defect site, so it stays and only the
    words after it are swapped.
    """
    words, agreed_words = tokenize(written), tokenize(agreed)
    if not words or not agreed_words:
        return written
    if words[0].lower() in _COPULA and agreed_words[0].lower() not in _COPULA:
        at = written.find(words[0])
        rest = written[at + len(words[0]) :].lstrip()
        if rest:
            return rest
    return written


_ID_STOP = frozenset(
    {
        "the",
        "and",
        "of",
        "at",
        "in",
        "to",
        "for",
        "with",
        "from",
        "on",
        "by",
        "as",
        "a",
        "an",
    }
)


def _member_branch_words(family: Family, member_id: str) -> set[str]:
    """The id words that distinguish this member from its parent and siblings."""
    own = set(family.parent.split("_"))
    return {
        word
        for word in member_id.split("_")
        if word not in own and word not in _ID_STOP and len(word) > 2
    }


def _word_present(word: str, tokens: set[str]) -> bool:
    for token in tokens:
        if token == word:
            return True
        if len(word) >= 4 and (token.startswith(word) or word.startswith(token)):
            return True
    return False


def _keeps_member_words(
    family: Family, member_id: str, before: str, after: str
) -> bool:
    """Whether the repaired field keeps the member's own words it already stated.

    A member's id words that its parent's id lacks are the member's own
    qualifier or locus. Where the field says one of them, the repair must not
    delete it: swapping the line-of-sight selector for the parent quantity's
    definition, or removing an "excluding bootstrap" clause the name carries,
    leaves a field that contradicts the name it is filed under. A word the
    field never stated is not required of it.
    """
    before_tokens = {token.lower() for token in tokenize(before)}
    after_tokens = {token.lower() for token in tokenize(after)}
    return all(
        _word_present(word, after_tokens)
        for word in _member_branch_words(family, member_id)
        if _word_present(word, before_tokens)
    )


_PROSE_FIELDS = ("name", "description", "documentation")


def _member_elsewhere_states(
    family: Family, member_id: str, field_name: str, written: str, agreed: str
) -> bool:
    """Whether another field of the same member still states the replaced words.

    A member whose definition is repaired to say what another field of the same
    member denies asserts both forms at once. The repair is a decision about
    what the member measures, and a family that states it in one field and
    contradicts it in another has not settled it.
    """
    removed = _content_words(tokenize(written)) - _content_words(tokenize(agreed))
    if not removed:
        return False
    member = _member(family, member_id)
    for other in _PROSE_FIELDS:
        if other == field_name:
            continue
        source = member.id if other == "name" else getattr(member, other) or ""
        if removed & _content_words(tokenize(source)):
            return True
    return False


def _is_whole_sentence(text: str, span: str) -> bool:
    """Whether ``span`` occupies a whole sentence of ``text``."""
    at = text.find(span)
    if at < 0 or span[-1:] not in ".!?":
        return False
    before = text[:at].rstrip()
    return not before or before[-1] in ".!?:"


def _imports_sibling_locus(
    family: Family, member_id: str, sibling_id: str, written: str, agreed: str
) -> bool:
    """Whether the agreed words name the sibling's own locus, not this member's.

    A definition states which quantity the member is; the words in its id that
    the sibling does not share are that member's locus or qualifier. A repair
    that imports one of them into a different member makes the definition
    contradict the name it is filed under — the reflectometer coordinate would
    be defined at the pedestal, or a squared local gradient would be defined
    as a flux-surface average. The family's agreed form must not carry a
    sibling's distinguishing words that the written span does not.
    """
    own = set(member_id.split("_")) | set(family.parent.split("_"))
    branch = _member_branch_words(family, sibling_id) - own
    if not branch:
        return False
    here = {word.lower() for word in tokenize(written)}
    there = {word.lower() for word in tokenize(agreed)}
    return bool(branch & there) and not bool(branch & here)


_WORD = re.compile(r"[0-9A-Za-z]+")


def _locate_span(text: str, span: str) -> str:
    """The field's own spelling of ``span``, or "" when it is not written there.

    A reader quotes the words it read but not always their punctuation: it may
    write ``poloidal flux fraction`` where the field hyphenates ``poloidal-flux
    fraction``. Matching on the words alone and returning the field's own text
    grounds the quote in what is stored rather than in the reader's rendering
    of it.
    """
    at = text.find(span)
    if at >= 0:
        return span
    wanted = [word.lower() for word in _WORD.findall(span)]
    if not wanted:
        return ""
    matches = list(_WORD.finditer(text))
    words = [m.group(0).lower() for m in matches]
    for i in range(len(words) - len(wanted) + 1):
        if words[i : i + len(wanted)] == wanted:
            return text[matches[i].start() : matches[i + len(wanted) - 1].end()]
    return ""


def _neighbour_words(text: str, span: str) -> tuple[str, str] | None:
    at = text.find(span)
    if at < 0:
        return None
    before = _NEIGHBOUR_WORD.findall(text[:at])
    after = _NEIGHBOUR_WORD.findall(text[at + len(span) :])
    return (
        before[-1].lower() if before else "",
        after[0].lower() if after else "",
    )


def _same_slot(member_text: str, written: str, agreed: str, sibling_text: str) -> bool:
    """Whether the agreed words occupy the written words' place in the sentence.

    A qualifier, operator or convention difference is a swap inside one slot,
    so the word before and the word after the span are the same in both
    readings. A phrase lifted from the opening of one definition into the
    middle of another reads as a different sentence however plausible each
    half is, which is the rewording the class rules out. Words added to or
    removed from inside the span are the qualifier-presence case, where one
    phrase contains the other, and those are allowed.
    """
    if not sibling_text:
        return True
    differing = _content_words(tokenize(written)) ^ _content_words(tokenize(agreed))
    if differing & _OPERATOR_WORDS:
        # Words that name a transformation state a different value even when
        # the two sentences are built differently: a square root in one member
        # and a linear fraction in another is the operator difference itself.
        return True
    here = _neighbour_words(member_text, written)
    there = _neighbour_words(sibling_text, agreed)
    if here is None or there is None:
        return True
    return here == there or agreed in written or written in agreed


def _validate_model_flag(
    family: Family, item: ModelFlag
) -> tuple[Flag | None, Repair | None, Unresolved | None, str]:
    """Turn one model flag into the record types, or reject it with a reason."""
    cls = item.cls.strip()
    if cls not in CLASS_BY_ID:
        return None, None, None, "unknown_class"
    field_name = item.field.strip().lower()
    field_name = MODEL_FIELD_ALIASES.get(field_name, field_name)
    if field_name not in MODEL_FIELDS:
        return None, None, None, "unknown_field"
    entries = item.quoted()
    members = tuple(
        dict.fromkeys(
            m.strip()
            for m in [*item.members, *(entry.member for entry in entries)]
            if m.strip()
        )
    )
    known = {member.id for member in family.members}
    if not members or not set(members) <= known:
        return None, None, None, "member_not_in_family"
    quoted = {d.member.strip(): d for d in entries}
    members = tuple(member_id for member_id in members if member_id in quoted)
    if not members:
        return None, None, None, "member_not_quoted"
    differing: list[tuple[str, str, str]] = []
    for member_id in members:
        entry = quoted.get(member_id)
        if entry is None:
            return None, None, None, "member_not_quoted"
        written, agreed = entry.written.strip(), entry.agreed.strip()
        if not written or not agreed:
            return None, None, None, "quote_mismatch"
        written_words, agreed_words = tokenize(written), tokenize(agreed)
        content = _content_words(written_words)
        if not written_words or (content and content == _content_words(agreed_words)):
            return None, None, None, "wording_only"
        member = _member(family, member_id)
        text = _member_field(member, field_name)
        if not text:
            return None, None, None, "quote_mismatch"
        written = _agreed_in(text, written, field_name)
        if not written:
            return None, None, None, "quote_mismatch"
        if field_name == "name" and any(
            agreed == other.id for other in family.members if other.id != member_id
        ):
            # A member id is unique, so a rename that adopts a sibling's own
            # name would fold two quantities into one identifier. That is a
            # duplicate to adjudicate, never a pattern repair.
            return None, None, None, "agreed_duplicates_member"
        if field_name in {"description", "documentation"} and written == text.strip():
            # Replacing a whole definition is a named defect, but replacing the
            # whole of a definition is a rewrite: the class must identify words
            # inside the field.
            return None, None, None, "whole_field_rewrite"
        dimension_moves = False
        if cls == "unit_basis":
            written_dim, _written_scale = parse_unit(written)
            agreed_dim, _agreed_scale = parse_unit(agreed)
            if not written_dim:
                return None, None, None, "different_dimension"
            # A unit's dimension follows from the quantity a member names, so a
            # change of dimension is only ever a basis statement between two
            # members naming the same quantity. That is decided against the
            # sibling once the agreed form is grounded.
            dimension_moves = written_dim != agreed_dim
        agreed, sibling_id, sibling, reason = _grounded_agreement(
            family, field_name, agreed, set(members), entry.agreed_member.strip()
        )
        if not agreed:
            if dimension_moves:
                # A change of dimension needs a member of the same quantity
                # writing the agreed form, and none does.
                return None, None, None, "different_dimension"
            return None, None, None, reason
        if dimension_moves and not _same_quantity_names(family, member_id, sibling_id):
            # Two dimensions are two quantities; a family that states different
            # quantities has no one unit basis to agree on.
            return None, None, None, "different_dimension"
        if _imports_sibling_locus(family, member_id, sibling_id, written, agreed):
            return None, None, None, "imports_sibling_locus"
        if field_name in {"description", "documentation"}:
            trimmed = _drop_leading_copula(written, agreed)
            if trimmed != written:
                found = _agreed_in(text, trimmed, field_name)
                if found:
                    written = found
            cleaned = _drop_leading_preposition(agreed, written)
            if cleaned != agreed:
                found = _agreed_in(sibling, cleaned, field_name)
                if found:
                    agreed = found
        if cls == "qualifier":
            here_words = _content_words(tokenize(written))
            there_words = _content_words(tokenize(agreed))
            if not (here_words <= there_words or there_words <= here_words):
                # Qualifier presence is one member saying the words the other
                # omits. When neither span contains the other, the difference
                # is a different subject, not a missing qualifier.
                return None, None, None, "rewording"
        if (
            field_name in {"description", "documentation"}
            and _is_whole_sentence(text, written)
            and agreed[-1:] not in ".!?"
        ):
            # A whole sentence replaced by a phrase leaves the next sentence
            # joined to it with no verb of its own.
            return None, None, None, "sentence_fragment"
        if field_name in {"description", "documentation"} and not _same_slot(
            text, written, agreed, sibling
        ):
            # The agreed words must replace the written ones in the same
            # sentence slot: a span swapped for a phrase that does not sit
            # where it does produces a different sentence, not the family's
            # one form. An insertion or omission of words inside the span is
            # the qualifier-presence case and is allowed.
            return None, None, None, "rewording"
        after = substitute(text, written, agreed)
        if after is None:
            return None, None, None, "quote_mismatch"
        if not _keeps_member_words(family, member_id, text, after):
            return None, None, None, "drops_member_words"
        if field_name in {"description", "documentation"} and _member_elsewhere_states(
            family, member_id, field_name, written, agreed
        ):
            # The repair drops words the member states in another field, so
            # the member would then assert the replaced form and its
            # replacement at once. That is a decision about what the member
            # measures, which the family does not settle for the pass.
            return None, None, None, "member_contradicts_repair"
        differing.append((member_id, written, agreed))
    if not differing:
        return None, None, None, "quote_mismatch"
    return (
        Flag(
            cls=cls,
            field=field_name,
            members=members,
            differing=tuple(differing),
            expected=differing[0][2],
        ),
        None,
        None,
        "",
    )


def _model_repairs(
    family: Family, flags: Sequence[Flag]
) -> tuple[list[Repair], list[Unresolved]]:
    """A repair per model-flagged member, derived from its quoted words.

    The model names the words it read and the words the family agrees on; the
    repair replaces exactly that span in that field and nothing else, and is
    refused as unresolved when the quoted words cannot be located.
    """
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    for flag in flags:
        for member_id, written, agreed in flag.differing:
            member = _member(family, member_id)
            text = _member_field(member, flag.field)
            after = substitute(text, written, agreed)
            if after is None or after == text:
                unresolved.append(
                    Unresolved(flag.cls, flag.members, "no_proposed_repair", member_id)
                )
                continue
            repairs.append(Repair(member_id, flag.field, flag.cls, text, after))
    return repairs, unresolved


def read_family_with_model(
    family: Family,
    ask: Callable[[list[dict[str, str]]], tuple[ModelAnswer, float]] | None = None,
    reads: int = MODEL_READS,
) -> FamilyResult:
    """Run the rule pre-filter, then read the family whole with the model.

    A family of one member has nothing to compare, so it is not sent to the
    model. The reader's flag rate on one family varies from run to run, so each
    family is read ``reads`` times and the flags are unioned: a defect any one
    read names is adjudicated, and validation decides whether it stands. The
    returned flags, repairs and unresolved items are the two readers together,
    and the model's own count and cost travel with them so the evidence can
    state what the section spent.
    """
    ask = ask or ask_model
    rule = run_family(family)
    model_flags: list[Flag] = []
    model_repairs: list[Repair] = []
    model_unresolved: list[Unresolved] = []
    rejected: list[dict[str, str]] = []
    calls = 0
    usd = 0.0
    if len(family.members) > 1:
        seen_flags: set[tuple[str, str, tuple[str, ...]]] = set()
        for _read in range(max(1, reads)):
            answer, cost = ask(model_messages(family))
            calls += 1
            usd += float(cost or 0.0)
            for item in answer.flags:
                flag, _repair, _unres, reason = _validate_model_flag(family, item)
                if flag is None:
                    rejected.append(
                        {
                            "class": item.cls,
                            "field": item.field,
                            "reason": reason,
                            "differing": [
                                [entry.member, entry.written, entry.agreed]
                                for entry in item.quoted()
                            ],
                        }
                    )
                    continue
                key = (flag.cls, flag.field, flag.members)
                if key in seen_flags:
                    continue
                seen_flags.add(key)
                model_flags.append(flag)
        # The same rejected payload arrives once per read that produced it; the
        # record states each distinct rejection once.
        deduped: dict[tuple[str, str, str, str], dict[str, str]] = {}
        for item in rejected:
            key2 = (
                item["class"],
                item["field"],
                item["reason"],
                json.dumps(item["differing"]),
            )
            deduped.setdefault(key2, item)
        rejected = list(deduped.values())
        model_repairs, model_unresolved = _model_repairs(family, model_flags)
    flags = _dedupe([*rule.flags, *model_flags])
    repairs = [*rule.repairs, *model_repairs]
    unresolved = _dedupe_unresolved([*rule.unresolved, *model_unresolved])
    after = apply_repairs(family, repairs)
    after_flags, after_unresolved = check_family(after)
    if after_flags:
        broken = {(flag.cls, member) for flag in after_flags for member in flag.members}
        made = {
            (repair.cls, repair.member)
            for repair_set in (rule.repairs, model_repairs)
            for repair in repair_set
        }
        kept = [
            repair for repair in repairs if (repair.cls, repair.member) not in broken
        ]
        if len(kept) != len(repairs):
            repairs = kept
            after = apply_repairs(family, repairs)
            after_flags, after_unresolved = check_family(after)
        for cls, member in sorted(broken & made):
            unresolved.append(Unresolved(cls, (member,), "repair_leaves_flag"))
        unresolved = _dedupe_unresolved(unresolved)
    return FamilyResult(
        family=family,
        flags=flags,
        repairs=repairs,
        unresolved=unresolved,
        after_flags=after_flags,
        after_unresolved=after_unresolved,
        rule_flags=rule.flags,
        model_flags=model_flags,
        model_rejected=rejected,
        model_calls=calls,
        usd=usd,
    )


# ---------------------------------------------------------------------------
# The three verdicts a family is judged on
# ---------------------------------------------------------------------------

#: The three questions a family answers about itself, in the order they are
#: reported. Membership of one quantity, one spelling pattern and one
#: description template are independent: a family can name one quantity in one
#: pattern and still describe it in two.
FAMILY_VERDICTS: tuple[tuple[str, str], ...] = (
    ("quantity", "every member measures the family's one quantity"),
    ("spelling", "the members share one spelling pattern"),
    ("template", "the members share one description template"),
)

VERDICT_BY_ID = dict(FAMILY_VERDICTS)

#: The rule detector classes that decide each verdict. The detectors have no
#: class for a description template, so the rule reader has nothing to say on
#: that verdict and is scored as refusing it rather than as passing it.
VERDICT_CLASSES: dict[str, tuple[str, ...]] = {
    "quantity": ("qualifier", "operator", "convention", "unit_basis"),
    "spelling": ("naming_pattern",),
    "template": (),
}


class VerdictAnswer(BaseModel):
    """One verdict on a family, with the confidence and the members it excludes.

    ``confidence`` is the reader's confidence in the answer it gave, so an
    inconsistent verdict scores high when the reader is sure and a consistent
    verdict scores high conversely. A refusal is carried by the caller as a
    missing answer, never as a low confidence.
    """

    model_config = ConfigDict(extra="allow")

    consistent: bool
    confidence: float = 1.0
    outlying_members: list[str] = Field(default_factory=list)
    reason: str = ""


class FamilyVerdicts(BaseModel):
    """The three verdicts one read of a family returns."""

    model_config = ConfigDict(extra="allow")

    quantity: VerdictAnswer
    spelling: VerdictAnswer
    template: VerdictAnswer

    def inconsistent_probability(self) -> dict[str, float]:
        """Each verdict's probability that the family is inconsistent."""
        return {
            verdict: verdict_probability(getattr(self, verdict))
            for verdict, _ in FAMILY_VERDICTS
        }

    def as_record(self) -> dict[str, Any]:
        return {
            verdict: {
                "consistent": getattr(self, verdict).consistent,
                "confidence": getattr(self, verdict).confidence,
                "outlying_members": list(getattr(self, verdict).outlying_members),
                "reason": getattr(self, verdict).reason,
            }
            for verdict, _ in FAMILY_VERDICTS
        }


def verdict_probability(answer: VerdictAnswer) -> float:
    """The probability that the answer's verdict is inconsistent."""
    confidence = min(1.0, max(0.0, float(answer.confidence)))
    return (1.0 - confidence) if answer.consistent else confidence


def rules_verdicts(result: FamilyResult) -> dict[str, float | None]:
    """The rule pass's verdicts, derived from the classes it can flag.

    The pass answers a verdict it has a detector for and refuses the rest, so
    a verdict with no class is ``None`` rather than a pass. The combined
    verdict is reported separately by the caller from the verdicts the rules
    do answer.
    """
    named = {flag.cls for flag in result.flags} | {
        item.cls for item in result.unresolved
    }
    return {
        verdict: (1.0 if named & set(classes) else 0.0) if classes else None
        for verdict, classes in VERDICT_CLASSES.items()
    }


def render_family_fields(family: Family) -> str:
    """Render the family's own names and descriptions, without DD source text.

    The verdicts ask whether the family shares one form. That is a fact about
    the family's own fields; a member's external source description is evidence
    about what one member measures, not about the form the family shares, so it
    is left out of the read.
    """
    lines = [f"FAMILY {family.parent} ({len(family.members)} members)"]
    if family.domain:
        lines.append(f"domain: {family.domain}")
    for member in family.members:
        lines.extend(
            [
                "",
                f"== {member.id}",
                f"name: {member.id}",
                f"definition: {member.description}",
                f"documentation: {member.documentation}",
                f"unit: {member.unit or ''}",
            ]
        )
    return "\n".join(lines)


VERDICT_INSTRUCTIONS = """You read one family of IMAS standard names. Every
member is a child of the same parent name, so the family is meant to state one
quantity in one form. Judge the family on three questions, each answered yes or
no:

- quantity: does every member measure the family's one quantity? Answer no when
  a member measures a different physical quantity from the rest. A different
  location, species, component or qualifier that the parent already scopes is
  not a different quantity, and neither is different wording.
- spelling: do the members share one spelling pattern in their names? Answer no
  when a member writes the same construction in a different word order, or with
  a different phrase for the same transported quantity, where its siblings use
  another. A qualifier the parent scopes the family by is not a spelling
  difference.
- template: do the members share one description template? A template is the
  shape of the definition sentence, not its wording: which clause opens it, and
  where the qualifier, the location and the convention sit. Answer no when a
  member's definition is built to a different shape from its siblings', even
  when it means the same thing. Members that differ only in the vocabulary of a
  clause, keeping the same sentence shape, share one template.

A family of one member is consistent on all three.

For each verdict return `consistent` (true or false), `confidence` in [0, 1]
for the answer you gave, and, when the answer is false, `outlying_members` (the
member ids that differ from the family) and `reason` (one sentence naming the
difference). Return one JSON object with the keys quantity, spelling and
template, each shaped like:

{{"consistent": false, "confidence": 0.8,
  "outlying_members": ["one_member_id"], "reason": "one sentence"}}

The family follows. Members are separated by "== <member id>" lines.
----------
{family}
"""


def verdict_messages(family: Family) -> list[dict[str, str]]:
    """The two messages the verdict reader sees: the questions, then the family."""
    return [
        {
            "role": "system",
            "content": VERDICT_INSTRUCTIONS.format(family=render_family_fields(family)),
        },
        {
            "role": "user",
            "content": "Read the family above and return the three verdicts as JSON.",
        },
    ]


def ask_family_verdicts(
    messages: list[dict[str, str]],
) -> tuple[FamilyVerdicts, float]:
    """Ask the local lane's model for one family's three verdicts."""
    from iter_codex.discovery.base.llm import call_llm_structured
    from iter_codex.settings import get_model

    result = call_llm_structured(
        model=get_model(MODEL_SEAT),
        messages=messages,
        response_model=FamilyVerdicts,
        timeout=600,
        service="standard-names",
    )
    answer, cost, _tokens = result
    return answer, float(cost or 0.0)


def read_family_verdicts(
    family: Family,
    ask: Callable[[list[dict[str, str]]], tuple[FamilyVerdicts, float]] | None = None,
    reads: int = 2,
) -> tuple[FamilyVerdicts, int, float]:
    """Read one family's three verdicts, unioning the reads that find a defect.

    A single read varies from run to run on a borderline family. Each read is
    kept, and the union is taken: a verdict is inconsistent when any read says
    so, and its confidence is the largest inconsistent probability any read
    gave it, so two reads that disagree report the read that found the defect
    rather than averaging it away. The outlying members are the union of those
    the inconsistent reads named. A family of one member is consistent by
    construction and is not sent to the model.
    """
    ask = ask or ask_family_verdicts
    if len(family.members) <= 1:
        consistent = VerdictAnswer(consistent=True, confidence=1.0)
        return (
            FamilyVerdicts(
                quantity=consistent, spelling=consistent, template=consistent
            ),
            0,
            0.0,
        )
    calls = 0
    usd = 0.0
    reads_out: list[FamilyVerdicts] = []
    for _read in range(max(1, reads)):
        answer, cost = ask(verdict_messages(family))
        calls += 1
        usd += float(cost or 0.0)
        reads_out.append(answer)
    combined: dict[str, VerdictAnswer] = {}
    for verdict, _text in FAMILY_VERDICTS:
        answers = [getattr(read, verdict) for read in reads_out]
        inconsistent = [a for a in answers if not a.consistent]
        if not inconsistent:
            combined[verdict] = VerdictAnswer(
                consistent=True,
                confidence=min(a.confidence for a in answers),
            )
            continue
        outliers: list[str] = []
        for a in inconsistent:
            for member in a.outlying_members:
                if member not in outliers:
                    outliers.append(member)
        combined[verdict] = VerdictAnswer(
            consistent=False,
            confidence=max(verdict_probability(a) for a in inconsistent),
            outlying_members=outliers,
            reason=next((a.reason for a in inconsistent if a.reason), ""),
        )
    return FamilyVerdicts(**combined), calls, usd


# ---------------------------------------------------------------------------
# Reading from the graph (read-only)
# ---------------------------------------------------------------------------


def _source_texts(paths: set[str], gc: Any) -> dict[str, str]:
    """The DD source text of each path, documentation first and description after."""
    texts: dict[str, str] = {}
    if paths:
        for row in gc.query(_SOURCE_TEXT_QUERY, paths=sorted(paths)):
            row = dict(row)
            text = " ".join(str(row.get("documentation") or "").split())
            if not text:
                text = " ".join(str(row.get("description") or "").split())
            texts[str(row.get("id"))] = text
    return texts


def _members_from_rows(
    rows: Sequence[dict[str, Any]], gc: Any, group: set[str]
) -> tuple[FamilyMember, ...]:
    paths = {str(path) for row in rows for path in (row.get("source_paths") or ())}
    texts = _source_texts(paths, gc)
    members: list[FamilyMember] = []
    for row in rows:
        member_paths = tuple(str(path) for path in row.get("source_paths") or ())
        member_id = str(row.get("id"))
        members.append(
            FamilyMember(
                id=member_id,
                description=str(row.get("description") or ""),
                documentation=str(row.get("documentation") or ""),
                unit=(str(row["unit"]) if row.get("unit") is not None else None),
                source_paths=member_paths,
                source_text="\n".join(
                    texts[path] for path in member_paths if texts.get(path)
                ),
                in_group=(not group) or member_id in group,
            )
        )
    return tuple(members)


def family_members(parent: str, gc: Any) -> tuple[FamilyMember, ...]:
    """One parent's live children, read through the shared parent-family reader."""
    from iter_codex.standard_names.families import fetch_parent_family

    rows = fetch_parent_family(parent, gc, dead_stages=_DEAD_STAGES)["members"]
    return _members_from_rows(rows, gc, set())


def read_family(parent: str, gc: Any, *, group_members: Iterable[str] = ()) -> Family:
    """Read *parent*'s family whole; every live child is a member of it."""
    from iter_codex.standard_names.families import fetch_parent_family

    read = fetch_parent_family(parent, gc, dead_stages=_DEAD_STAGES)
    domain_rows = [dict(row) for row in gc.query(_FAMILY_DOMAIN_QUERY, parent=parent)]
    domain = str((domain_rows[0] if domain_rows else {}).get("domain") or "")
    group = set(group_members)
    return Family(
        parent=parent,
        domain=domain,
        members=_members_from_rows(read["members"], gc, group),
        group_members=tuple(sorted(group)),
    )


def group_families(group_ids: Iterable[str], gc: Any) -> list[dict[str, Any]]:
    """The families of a group, each with all its live children.

    The grouping is the parent family
    :func:`iter_codex.standard_names.families.fetch_parent_families` and is not
    restated here, so the two cannot disagree about what makes a family.
    """
    from iter_codex.standard_names.families import fetch_parent_families

    return fetch_parent_families(group_ids, gc, dead_stages=_DEAD_STAGES)


def families_from_rows(
    rows: Sequence[dict[str, Any]], gc: Any, *, group_members: Iterable[str] = ()
) -> list[Family]:
    """Build families from shared-reader rows, reading each family's source text.

    This is the bulk path: a caller that already holds the rows
    :func:`group_families` returned pays one source-text read for the whole
    population instead of one per family.
    """
    group = set(group_members)
    return [
        Family(
            parent=str(row.get("parent") or ""),
            domain=str(row.get("domain") or ""),
            members=_members_from_rows(row.get("members") or (), gc, group),
            group_members=tuple(sorted(group)),
        )
        for row in rows
    ]
