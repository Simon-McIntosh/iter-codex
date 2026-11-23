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

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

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
)

# ---------------------------------------------------------------------------
# Reading a family
# ---------------------------------------------------------------------------

#: Name stages that are not live members of a family.
_DEAD_STAGES = ("superseded", "exhausted", "contested")

_FAMILY_MEMBERS_QUERY = """
// FAMILY_CONSISTENCY_MEMBERS
MATCH (child:StandardName)-[:HAS_PARENT]->(parent:StandardName {id: $parent})
WHERE NOT coalesce(child.name_stage, '') IN $dead
RETURN child.id AS id,
       coalesce(child.description, '') AS description,
       coalesce(child.documentation, '') AS documentation,
       child.unit AS unit,
       coalesce(child.source_paths, []) AS source_paths
ORDER BY child.id
"""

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

#: The families of a group: every parent with a child in the group, or that is
#: itself in the group. A family is never subdivided, so its members are all
#: the parent's live children.
_GROUP_FAMILIES_QUERY = """
// FAMILY_CONSISTENCY_GROUP_FAMILIES
MATCH (child:StandardName)-[:HAS_PARENT]->(parent:StandardName)
WHERE NOT coalesce(child.name_stage, '') IN $dead
  AND NOT coalesce(parent.name_stage, '') IN $dead
WITH parent, collect(child.id) AS children
WHERE any(id IN children WHERE id IN $ids) OR parent.id IN $ids
RETURN parent.id AS parent,
       coalesce(parent.physics_domain, '') AS domain,
       children
ORDER BY parent.id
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


def _detect_qualifier(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    for field_name in _text_fields():
        heads: dict[tuple[str, ...], list[str]] = {}
        raw: dict[str, str] = {}
        for member in family.members:
            phrase = head_phrase(_field_text(member, field_name))
            if not phrase:
                continue
            normalized = normalize_head(phrase)
            heads.setdefault(normalized, []).append(member.id)
            raw[member.id] = phrase
        if len(heads) < 2:
            continue
        cohorts = sorted(heads.items(), key=lambda item: -len(item[1]))
        # A shorter head that is a longer head minus exactly one qualifier.
        for shorter, short_members in cohorts:
            for longer, _long_members in cohorts:
                if shorter == longer or len(shorter) >= len(longer):
                    continue
                extra = _difference(longer, shorter)
                if extra is None:
                    continue
                token = next(iter(extra))
                if token not in QUALIFIERS or token == "_locus_":
                    continue
                agreed = " ".join(longer)
                differing = tuple(
                    (member, " ".join(shorter), agreed) for member in short_members
                )
                flags.append(
                    Flag(
                        cls="qualifier",
                        field=field_name,
                        members=tuple(short_members),
                        differing=differing,
                        expected=token,
                    )
                )
                break
    return flags, unresolved


def _repair_qualifier(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    agreed_tokens = flag.expected.split()
    agreed = next(
        (agreed for _member, _written, agreed in flag.differing),
        "",
    )
    if not agreed_tokens:
        agreed_tokens = [flag.expected]
    for member_id in flag.members:
        member = _member(family, member_id)
        text = _field_text(member, flag.field)
        phrase = head_phrase(text)
        if not phrase:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "field_not_locatable", member_id)
            )
            continue
        shorter = normalize_head(phrase)
        longer = tuple(agreed.split())
        extra = _difference(longer, shorter)
        token = next(iter(extra)) if extra else flag.expected
        # Place the missing token where the agreed form carries it, inside the
        # head phrase rather than at the same index of the whole definition.
        phrase_start = text.find(phrase)
        spans = token_spans(phrase)
        if phrase_start < 0 or not spans:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "field_not_locatable", member_id)
            )
            continue
        if token in longer:
            position = phrase_start + spans[min(longer.index(token), len(spans) - 1)][1]
        else:
            position = phrase_start + spans[-1][2]
        new_text = f"{text[:position]}{token} {text[position:]}"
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

#: The verb of an operator in a definition, and the connector that introduces
#: its operand.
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


def _operator_operand(text: str) -> tuple[str, int, int] | None:
    """Return ``(head noun, start, end)`` of the operand the text states.

    The operator's verb is followed by a connector (``over``, ``along``, …)
    and then the thing operated on. Only the phrase's head noun is kept: it is
    what the operand *is*, and it is what survives a member restating the same
    operand in different words.
    """
    verb = _OPERATOR_VERB_RE.search(text or "")
    if not verb:
        return None
    window = text[verb.end() : verb.end() + 160]
    connector = _OPERAND_CONNECTOR_RE.search(window)
    if not connector:
        return None
    offset = verb.end() + connector.end()
    tokens = token_spans(text[offset:])
    kept: list[tuple[str, int, int]] = []
    for token, start, end in tokens:
        if token in _OPERAND_STOPWORDS:
            if kept:
                break
            continue
        kept.append((token, offset + start, offset + end))
    if not kept:
        return None
    head, start, end = kept[-1]
    return head, start, end


def _detect_operator(family: Family) -> tuple[list[Flag], list[Unresolved]]:
    flags: list[Flag] = []
    unresolved: list[Unresolved] = []
    for field_name in _text_fields():
        by_cls: dict[str, dict[str, list[str]]] = {}
        operand_of: dict[tuple[str, str, str], tuple[str, int, int]] = {}
        for member in family.members:
            operator = _name_operator(member.id)
            if not operator:
                continue
            operand = _operator_operand(_field_text(member, field_name))
            if operand is None:
                continue
            by_cls.setdefault(operator, {}).setdefault(operand[0], []).append(member.id)
            operand_of[(operator, member.id, field_name)] = operand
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
            flagged: list[str] = []
            differing: list[tuple[str, str, str]] = []
            for head, members in sorted(operands.items()):
                if head == modal:
                    continue
                for member_id in sorted(members):
                    flagged.append(member_id)
                    differing.append((member_id, head, modal))
            if flagged:
                flags.append(
                    Flag(
                        cls="operator",
                        field=field_name,
                        members=tuple(flagged),
                        differing=tuple(differing),
                        expected=f"{operator} over {modal}",
                    )
                )
    return flags, unresolved


def _repair_operator(
    family: Family, flag: Flag
) -> tuple[list[Repair], list[Unresolved]]:
    repairs: list[Repair] = []
    unresolved: list[Unresolved] = []
    agreed = flag.expected.rsplit(" over ", 1)[-1]
    for member_id, written, _agreed in flag.differing:
        member = _member(family, member_id)
        text = _field_text(member, flag.field)
        operand = _operator_operand(text)
        if operand is None or operand[0] != written:
            unresolved.append(
                Unresolved(flag.cls, flag.members, "field_not_locatable", member_id)
            )
            continue
        _head, start, end = operand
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
            "outcome": (
                "unchanged"
                if self.consistent_before
                else ("proposed" if not self.unresolved_after else "unresolved")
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
    )


# ---------------------------------------------------------------------------
# Reading from the graph (read-only)
# ---------------------------------------------------------------------------


def family_members(parent: str, gc: Any) -> tuple[FamilyMember, ...]:
    rows = [
        dict(row)
        for row in gc.query(
            _FAMILY_MEMBERS_QUERY, parent=parent, dead=list(_DEAD_STAGES)
        )
    ]
    paths = sorted({path for row in rows for path in row.get("source_paths") or ()})
    texts: dict[str, str] = {}
    if paths:
        for row in gc.query(_SOURCE_TEXT_QUERY, paths=paths):
            row = dict(row)
            text = " ".join(str(row.get("documentation") or "").split())
            if not text:
                text = " ".join(str(row.get("description") or "").split())
            texts[str(row.get("id"))] = text
    members = []
    for row in rows:
        member_paths = tuple(str(path) for path in row.get("source_paths") or ())
        members.append(
            FamilyMember(
                id=str(row.get("id")),
                description=str(row.get("description") or ""),
                documentation=str(row.get("documentation") or ""),
                unit=(str(row["unit"]) if row.get("unit") is not None else None),
                source_paths=member_paths,
                source_text="\n".join(
                    texts.get(path, "") for path in member_paths if texts.get(path)
                ),
            )
        )
    return tuple(members)


def read_family(parent: str, gc: Any, *, group_members: Iterable[str] = ()) -> Family:
    domain_rows = [dict(row) for row in gc.query(_FAMILY_DOMAIN_QUERY, parent=parent)]
    domain = str((domain_rows[0] if domain_rows else {}).get("domain") or "")
    group = set(group_members)
    members = tuple(
        FamilyMember(
            id=member.id,
            description=member.description,
            documentation=member.documentation,
            unit=member.unit,
            source_paths=member.source_paths,
            source_text=member.source_text,
            in_group=(not group) or member.id in group,
        )
        for member in family_members(parent, gc)
    )
    return Family(
        parent=parent,
        domain=domain,
        members=members,
        group_members=tuple(sorted(group)),
    )


def group_families(group_ids: Iterable[str], gc: Any) -> list[dict[str, Any]]:
    """The families of a group, each with all its live children."""
    rows = [
        dict(row)
        for row in gc.query(
            _GROUP_FAMILIES_QUERY,
            ids=sorted(set(group_ids)),
            dead=list(_DEAD_STAGES),
        )
    ]
    return rows
