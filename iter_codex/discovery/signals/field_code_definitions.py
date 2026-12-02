"""Read the definitions naming conventions state for field codes.

A naming convention defines a field code by naming it in its own text, under a
section heading, for a plant domain. This module reads those definitions out of
an extracted document's text and holds each one with the document identity, the
version read and the section it is stated under, so nothing about a code's
meaning has to be inferred from the letters of the code or from one signal's
context.

A definition is accepted only when the section it cites contains the code. A
citation that names a section where the code does not appear is refused, so a
meaning cannot be attached to a code the document never defines.

The documents are read-only and private; their text and the definitions taken
from them stay under the private cache and never enter the repository.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CODE_TOKEN = re.compile(r"\b[A-Z]{1,4}\b")


class DefinitionRefused(ValueError):
    """A definition the cited section of its document does not support."""


@dataclass(frozen=True)
class DefinitionSection:
    """One headed block of a document that states code definitions.

    ``start_pattern`` locates the heading, ``row_pattern`` matches one entry
    inside the convention's own layout, and ``stop_pattern`` ends the block at
    the next heading that is not part of it.
    """

    heading: str
    start_pattern: str
    row_pattern: str
    stop_pattern: str | None = None
    continuation: bool = False


@dataclass(frozen=True)
class DefinitionSource:
    """A naming convention, read from one version of one document."""

    document_uid: str
    document_version: str
    document_title: str
    domain: str | None
    sections: tuple[DefinitionSection, ...] = field(default_factory=tuple)

    def definition_id(self, code: str, section: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", section.lower()).strip("-")
        return f"{self.document_uid}:{self.document_version}:{code}:{slug}"


@dataclass(frozen=True)
class FieldCodeDefinition:
    """One convention's own wording for one field code, with its citation."""

    code: str
    meaning: str
    domain: str | None
    source_document_uid: str
    source_document_version: str
    source_section: str
    source_entry: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "meaning": self.meaning,
            "domain": self.domain,
            "source_document_uid": self.source_document_uid,
            "source_document_version": self.source_document_version,
            "source_section": self.source_section,
            "source_entry": self.source_entry,
        }

    def node_id(self, facility: str) -> str:
        slug = re.sub(r"[^A-Za-z0-9]+", "-", self.source_section).strip("-").lower()
        return (
            f"{facility}:archive_field_code_definition:"
            f"{self.code}:{self.source_document_uid}:"
            f"{self.source_document_version}:{slug}"
        )


def _slice(text: str, section: DefinitionSection) -> str:
    """The section's own text, or an empty string when the heading is absent."""
    start = re.search(section.start_pattern, text, re.MULTILINE)
    if start is None:
        return ""
    rest = text[start.end() :]
    if section.stop_pattern:
        stop = re.search(section.stop_pattern, rest, re.MULTILINE)
        if stop is not None:
            rest = rest[: stop.start()]
    return rest


def parse_source(text: str, source: DefinitionSource) -> list[FieldCodeDefinition]:
    definitions: list[FieldCodeDefinition] = []
    for section in source.sections:
        block = _slice(text, section)
        if not block:
            continue
        row = re.compile(section.row_pattern)
        lines = block.splitlines()
        index = 0
        while index < len(lines):
            match = row.match(lines[index])
            if match is None:
                index += 1
                continue
            groups = match.groupdict()
            code = (groups.get("code") or "").strip()
            parts = [(groups.get("meaning") or "").strip()]
            index += 1
            if section.continuation:
                while index < len(lines):
                    nxt = lines[index].strip()
                    if not nxt or row.match(lines[index]) or "codes for" in nxt:
                        break
                    parts.append(nxt)
                    index += 1
            meaning = " ".join(" ".join(parts).split())
            entry = (groups.get("entry") or "").strip() or None
            if not code or not meaning:
                continue
            definitions.append(
                FieldCodeDefinition(
                    code=code,
                    meaning=meaning,
                    domain=source.domain,
                    source_document_uid=source.document_uid,
                    source_document_version=source.document_version,
                    source_section=section.heading,
                    source_entry=entry,
                )
            )
    return definitions


def validate_definition(
    definition: FieldCodeDefinition,
    text: str,
    source: DefinitionSource,
) -> None:
    """Refuse a definition whose cited section does not contain the code."""
    section = next(
        (item for item in source.sections if item.heading == definition.source_section),
        None,
    )
    if section is None:
        raise DefinitionRefused(
            f"{definition.code}: {definition.source_document_uid} "
            f"{definition.source_document_version} cites an unknown section "
            f"{definition.source_section!r}"
        )
    block = _slice(text, section)
    if not block:
        raise DefinitionRefused(
            f"{definition.code}: section {definition.source_section!r} is absent "
            f"from {definition.source_document_uid} {definition.source_document_version}"
        )
    if not re.search(rf"\b{re.escape(definition.code)}\b", block):
        raise DefinitionRefused(
            f"{definition.code}: section {definition.source_section!r} of "
            f"{definition.source_document_uid} {definition.source_document_version} "
            "does not contain the code"
        )


def load_definitions(payload: Any) -> list[FieldCodeDefinition]:
    """Read definitions from the private JSON a document reading wrote.

    Every field is required and empty fields are refused, so a partial record
    can never become a citation. The payload carries no document text, only the
    identities, versions and the conventions' own wording.
    """
    entries = payload.get("definitions") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise ValueError("definitions payload carries no definition list")
    definitions: list[FieldCodeDefinition] = []
    seen: set[tuple[str, str, str, str]] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("a definition entry is not an object")
        values = {
            key: str(entry.get(key) or "").strip()
            for key in (
                "code",
                "meaning",
                "source_document_uid",
                "source_document_version",
                "source_section",
            )
        }
        missing = [key for key, value in values.items() if not value]
        if missing:
            raise ValueError(f"definition entry is missing {missing}")
        if not CODE_TOKEN.fullmatch(values["code"]):
            raise ValueError(f"definition code {values['code']!r} is not a field code")
        domain = entry.get("domain") or None
        key = (
            values["code"],
            values["source_document_uid"],
            values["source_document_version"],
            values["source_section"],
        )
        if key in seen:
            continue
        seen.add(key)
        definitions.append(
            FieldCodeDefinition(
                code=values["code"],
                meaning=values["meaning"],
                domain=str(domain) if domain else None,
                source_document_uid=values["source_document_uid"],
                source_document_version=values["source_document_version"],
                source_section=values["source_section"],
                source_entry=str(entry.get("source_entry") or "") or None,
            )
        )
    return definitions


def definitions_by_code(
    definitions: list[FieldCodeDefinition],
) -> dict[str, list[FieldCodeDefinition]]:
    grouped: dict[str, list[FieldCodeDefinition]] = {}
    for definition in definitions:
        grouped.setdefault(definition.code, []).append(definition)
    for group in grouped.values():
        group.sort(
            key=lambda item: (
                item.source_document_uid,
                item.source_document_version,
                item.source_section,
            )
        )
    return grouped


def first_meaning(definitions: list[FieldCodeDefinition]) -> str | None:
    """The code's generic meaning, taken from its first cited definition.

    A code with several definitions has no single meaning; this helper gives a
    stable representative only where a caller needs one line, and never
    replaces the full list the code carries.
    """
    return definitions[0].meaning if definitions else None


def _cited_sections(entry: Any) -> tuple[DefinitionSection, ...]:
    """The section locators a private document record declares for its citations."""
    raw = entry.get("sections") if isinstance(entry, dict) else None
    if not isinstance(raw, list) or not raw:
        return ()
    sections: list[DefinitionSection] = []
    for item in raw:
        if not isinstance(item, dict) or not all(
            item.get(key) for key in ("heading", "start_pattern", "row_pattern")
        ):
            raise DefinitionRefused("a private document declares an incomplete section")
        sections.append(
            DefinitionSection(
                heading=str(item["heading"]),
                start_pattern=str(item["start_pattern"]),
                row_pattern=str(item["row_pattern"]),
                stop_pattern=(
                    str(item["stop_pattern"]) if item.get("stop_pattern") else None
                ),
                continuation=bool(item.get("continuation", False)),
            )
        )
    return tuple(sections)


def validate_payload(
    payload: Any,
    definitions: list[FieldCodeDefinition],
    documents_dir: str | Path,
) -> None:
    """Refuse any definition the private document text does not support.

    The payload must declare the sections each convention cites and the text
    that was read must sit beside it, so a stale or edited payload cannot
    attach a meaning the document never states.
    """
    sources: dict[tuple[str, str], DefinitionSource] = {}
    documents = payload.get("documents") if isinstance(payload, dict) else None
    for entry in documents or []:
        if not isinstance(entry, dict):
            continue
        uid = str(entry.get("document_uid") or "")
        version = str(entry.get("document_version") or "")
        if not uid or not version:
            continue
        sources[(uid, version)] = DefinitionSource(
            document_uid=uid,
            document_version=version,
            document_title=str(entry.get("document_title") or ""),
            domain=entry.get("domain") or None,
            sections=_cited_sections(entry),
        )
    directory = Path(documents_dir)
    texts: dict[tuple[str, str], str] = {}
    for definition in definitions:
        key = (definition.source_document_uid, definition.source_document_version)
        source = sources.get(key)
        if source is None or not source.sections:
            raise DefinitionRefused(
                f"{definition.code}: no section citation is declared for "
                f"{key[0]} {key[1]}"
            )
        text = texts.get(key)
        if text is None:
            document = directory / f"{key[0]}-v{key[1]}.txt"
            if not document.is_file():
                raise DefinitionRefused(
                    f"{definition.code}: no private text for {key[0]} {key[1]}"
                )
            text = document.read_text(encoding="utf-8", errors="replace")
            texts[key] = text
        validate_definition(definition, text, source)


def read_private_definitions(
    path: str | Path, documents_dir: str | Path | None = None
) -> list[FieldCodeDefinition]:
    """Read and verify the private definition payload a document reading wrote.

    Every citation is checked against the private text, which defaults to the
    ``documents`` directory beside the payload.
    """
    import json

    payload_path = Path(path)
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    definitions = load_definitions(payload)
    validate_payload(
        payload,
        definitions,
        documents_dir or payload_path.parent / "documents",
    )
    return definitions
