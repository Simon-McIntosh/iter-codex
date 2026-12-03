"""Parse Standard Name references from documentation text."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any, Literal

from iter_codex.units import validate_unit

ReferenceSyntax = Literal["bare_bracket", "inline_name"]
KnownNameResolver = Callable[[tuple[str, ...]], Collection[str]]

_MATH_RE = re.compile(
    r"\$\$.+?\$\$|(?<!\$)\$(?!\$).+?(?<!\$)\$(?!\$)|"
    r"\\\[.+?\\\]|\\\(.+?\\\)",
    re.DOTALL,
)
_CODE_RE = re.compile(r"```.*?```|`[^`\n]+`", re.DOTALL)
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\([^)]+\)")
_BARE_BRACKET_RE = re.compile(r"(?<![!\\A-Za-z0-9_])\[([a-z][a-z0-9_]+)\](?!\()")
_INLINE_NAME_RE = re.compile(r"(?<![A-Za-z0-9_])name:([a-z][a-z0-9_]+)\b")
_NAME_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(name:([a-z][a-z0-9_]+)\)")
_BRACKET_CONTENT_RE = re.compile(r"\[([^\[\]\n]+)\]")
_UNIT_MAGNITUDE_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:\^[+-]?\d+|[eE][+-]?\d+)?"
)
_UNIT_FACTOR_RE = re.compile(r"([A-Za-zµμ]+)(?:\^-?\d+)?")


@dataclass(frozen=True)
class NameReference:
    """One reference occurrence and the syntax that expressed it."""

    name: str
    start: int
    end: int
    syntax: ReferenceSyntax


def _masked_spans(text: str) -> list[tuple[int, int]]:
    """Return spans whose bracket content is not documentation prose."""

    spans = [match.span() for match in _MATH_RE.finditer(text)]
    spans.extend(match.span() for match in _CODE_RE.finditer(text))
    spans.extend(match.span() for match in _MARKDOWN_LINK_RE.finditer(text))
    return sorted(spans)


def _inside_any_span(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(
        span_start <= start and end <= span_end for span_start, span_end in spans
    )


def find_name_references(
    text: str,
    *,
    known: Collection[str] | KnownNameResolver | None = None,
) -> tuple[NameReference, ...]:
    """Return explicit references and bare-bracket reference candidates.

    Mathematical notation, code, images, and the label portion of an already
    formed Markdown link are not bare references. Explicit ``name:identity``
    references remain references wherever they occur, including as Markdown
    link targets.

    When *known* is a collection or resolver, bare candidates are retained only
    when they name a known identity. A resolver is called once with the unique
    candidate names; its exceptions propagate so an unavailable authority
    cannot be mistaken for proof that a candidate is unresolved. With
    ``known=None``, candidates are returned without resolution.
    """

    masked = _masked_spans(text)
    references = [
        NameReference(match.group(1), *match.span(), "inline_name")
        for match in _INLINE_NAME_RE.finditer(text)
    ]
    bare_candidates = [
        NameReference(match.group(1), *match.span(), "bare_bracket")
        for match in _BARE_BRACKET_RE.finditer(text)
        if not _inside_any_span(*match.span(), masked)
    ]

    if known is not None and bare_candidates:
        candidate_names = tuple(dict.fromkeys(ref.name for ref in bare_candidates))
        resolved_names = set(known(candidate_names) if callable(known) else known)
        bare_candidates = [
            reference
            for reference in bare_candidates
            if reference.name in resolved_names
        ]

    references.extend(bare_candidates)
    return tuple(sorted(references, key=lambda reference: reference.start))


@dataclass(frozen=True)
class NameMention:
    """One catalog name written in prose outside a ``name:`` link.

    ``name`` is the catalog identity the phrase resolves to, ``phrase`` the
    text as written, and ``start`` and ``end`` the phrase's span in the source
    text.
    """

    name: str
    phrase: str
    start: int
    end: int


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def find_name_mentions(text: str, *, known: Collection[str]) -> tuple[NameMention, ...]:
    """Return every catalog name written in prose without a ``name:`` link.

    A phrase is a mention when its word tokens, ignoring separators such as
    spaces, underscores and hyphens case-insensitively, spell a known
    identity's own tokens. Separators are normalised because documentation
    writes a catalog identity as prose (``magnetic-field strength`` for
    ``magnetic_field_strength``). Where one identity's tokens spell a prefix of
    a longer identity's, the longest match wins, so ``poloidal magnetic flux``
    inside ``poloidal magnetic flux at constraint position`` is one mention of
    the longer identity rather than a nested pair.

    Mathematical notation, code, and the whole span of an already formed
    Markdown link are not prose for this purpose: a name the text already links
    is linked, and notation names no quantity.
    """

    tokens = [
        (match.group(0).lower(), match.start(), match.end())
        for match in _TOKEN_RE.finditer(text)
    ]
    if not tokens:
        return ()
    index: dict[str, list[tuple[tuple[str, ...], str]]] = {}
    for identity in sorted(set(known)):
        identity_tokens = tuple(
            match.group(0).lower() for match in _TOKEN_RE.finditer(identity)
        )
        if identity_tokens:
            index.setdefault(identity_tokens[0], []).append((identity_tokens, identity))
    for candidates in index.values():
        candidates.sort(key=lambda item: len(item[0]), reverse=True)

    masked = _masked_spans(text)
    words = [token[0] for token in tokens]
    mentions: list[NameMention] = []
    position = 0
    while position < len(tokens):
        matched = 0
        for identity_tokens, identity in index.get(words[position], ()):
            end = position + len(identity_tokens)
            if tuple(words[position:end]) != identity_tokens:
                continue
            start_offset = tokens[position][1]
            end_offset = tokens[end - 1][2]
            if not _inside_any_span(start_offset, end_offset, masked):
                mentions.append(
                    NameMention(
                        identity,
                        text[start_offset:end_offset],
                        start_offset,
                        end_offset,
                    )
                )
                matched = len(identity_tokens)
            break
        position += matched or 1
    return tuple(mentions)


def _is_prose_bracket(content: str) -> bool:
    """Return whether a bracket's content is documentation prose, not notation.

    A bracket holding a unit (``m^-3``, ``K``, ``10^20 m^-3``) carries notation
    a reader reads directly, so it names nothing and makes no claim about a
    standard name. Whether a factor is a unit is the unit owner's judgment
    (``iter_codex.units.validate_unit``), not a vocabulary repeated here.
    Anything else that holds words is prose: it is either a bracket of numbers
    and symbols with no letter in it, a named identity the gate's reference
    rule already governs, or a phrase that should have been written as a link.
    """

    stripped = content.strip()
    if not re.search(r"[A-Za-z]", stripped):
        return False
    tokens = stripped.split()
    if not tokens:
        return False
    if len(tokens) > 1 and _UNIT_MAGNITUDE_RE.fullmatch(tokens[0]):
        tokens = tokens[1:]
    factors = [factor for token in tokens for factor in re.split(r"[*/]", token)]
    if factors and all(
        _UNIT_FACTOR_RE.fullmatch(factor) and validate_unit(factor)
        for factor in factors
    ):
        return False
    return True


def find_prose_bracket_spans(text: str) -> tuple[tuple[str, int, int], ...]:
    """Return prose phrase text and its complete bracket span in *text*.

    A bracketed phrase is prose when it is not inside mathematics or code and
    not the label of an already formed Markdown link — those brackets are
    notation and link text, not documentation prose — and its content is not a
    unit or a numeric interval.
    """

    masked = _masked_spans(text)
    return tuple(
        (match.group(1), *match.span())
        for match in _BRACKET_CONTENT_RE.finditer(text)
        if not _inside_any_span(*match.span(), masked)
        and _is_prose_bracket(match.group(1))
    )


def find_prose_bracket_phrases(text: str) -> tuple[str, ...]:
    """Return the bracketed prose phrases in *text*."""

    return tuple(phrase for phrase, _, _ in find_prose_bracket_spans(text))


@dataclass(frozen=True)
class NameLink:
    """One documentation link whose target names a standard name.

    ``label`` is the visible link text and ``target`` is the identity in the
    link's ``name:`` target, without the ``name:`` prefix.
    """

    label: str
    target: str
    start: int
    end: int


def find_name_links(text: str) -> tuple[NameLink, ...]:
    """Return every Markdown link whose target names a standard name.

    A link to a standard name is written ``[label](name:identity)``; images and
    links to any other target (a URL, an anchor) are not name links. The
    reference parser reads the *targets* of these links as name references, so
    this returns the label-and-target pairs the reference parser deliberately
    discards.
    """

    return tuple(
        NameLink(match.group(1), match.group(2), *match.span())
        for match in _NAME_LINK_RE.finditer(text)
    )


def find_self_links(text: str, documenting_name: str) -> tuple[NameLink, ...]:
    """Return the name links in *text* whose target is *documenting_name* itself.

    A name's documentation that links ``name:`` back to the documenting name
    points at itself where it should point at a neighbour, so this is the
    deterministic half of link-label analysis.
    """

    return tuple(
        link for link in find_name_links(text) if link.target == documenting_name
    )


LINK_LABEL_QUESTION_NAME = "label_describes_target"


def link_label_question() -> dict[str, Any]:
    """The one Noul asked of one documentation link: does the label fit the target.

    The question is shared by every link in a run, so it is built once and the
    per-link values ride in the state (:func:`link_judgement_state`).
    """

    return {
        LINK_LABEL_QUESTION_NAME: {
            "type": "noul",
            "instructions": (
                "The state describes one link inside a standard name's "
                "documentation. `link_text` is the link's visible text, "
                "`documenting_name` is the name whose documentation holds the "
                "link, `target_name` is the standard name the link points to, "
                "and `target_description` is that target's own description. "
                "Does the link text describe the target's description?"
            ),
            "criteria": {
                "true": (
                    "The link text names the quantity or concept the target's "
                    "description describes."
                ),
                "false": (
                    "The link text names a different quantity than the target "
                    "describes, including the documenting name's own quantity."
                ),
            },
        }
    }


def link_judgement_state(
    link: NameLink,
    *,
    documenting_name: str,
    target_description: str,
) -> dict[str, Any]:
    """The judgement context for one link: its text, target, and the target's description."""

    return {
        "documenting_name": documenting_name,
        "link_text": link.label,
        "target_name": link.target,
        "target_description": target_description,
    }
