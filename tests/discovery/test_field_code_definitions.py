"""Field-code definitions: what a convention states, with its citation.

Every code, wording and section here is invented and written for the test. The
behaviours a reader depends on: a definition keeps the document identity, its
version and the section it was stated under; one code may hold several
definitions from different conventions and domains; a citation naming a section
that does not contain the code is refused; and the private store checks every
citation against its own document text before loading it.
"""

from __future__ import annotations

import json

import pytest

from iter_codex.discovery.signals.field_code_definitions import (
    DefinitionRefused,
    DefinitionSection,
    DefinitionSource,
    FieldCodeDefinition,
    definitions_by_code,
    first_meaning,
    load_definitions,
    parse_source,
    read_private_definitions,
    validate_definition,
)

PLANT_TEXT = """\
Naming rules

AAAA codes:
 QA: First invented code entry
 QB: Second invented code entry

SSS codes:
 001: not a field code
"""

DOMAIN_TEXT = """\
Appendix tables

Invented codes for State Signals:
Sr.
Nos. Code Description
1 QC A state word
2 QA A different state word

Invented codes for Command Signals:
Sr.
Nos. Code Description
3 QD A command word
"""

PLANT = DefinitionSource(
    document_uid="ZZZ001",
    document_version="1.0",
    document_title="Invented plant-wide naming convention",
    domain=None,
    sections=(
        DefinitionSection(
            heading="Invented plant-wide table",
            start_pattern=r"^AAAA codes:\s*$",
            stop_pattern=r"^SSS codes:",
            row_pattern=r"^[^A-Za-z0-9]*(?P<code>[A-Za-z]{1,4}): (?P<meaning>.+)$",
        ),
    ),
)

DOMAIN = DefinitionSource(
    document_uid="ZZZ002",
    document_version="2.0",
    document_title="Invented domain naming convention",
    domain="invented domain",
    sections=(
        DefinitionSection(
            heading="Invented codes for State Signals",
            start_pattern=r"codes for State Signals:",
            stop_pattern=r"^.*codes for Command Signals:",
            row_pattern=r"^\s*(?P<entry>\d+)\s+(?P<code>[A-Z]{1,4})\s+(?P<meaning>\S.*)$",
        ),
        DefinitionSection(
            heading="Invented codes for Command Signals",
            start_pattern=r"codes for Command Signals:",
            row_pattern=r"^\s*(?P<entry>\d+)\s+(?P<code>[A-Z]{1,4})\s+(?P<meaning>\S.*)$",
        ),
    ),
)


def _payload(**overrides) -> dict:
    entry = {
        "code": "QA",
        "meaning": "an invented meaning",
        "domain": None,
        "source_document_uid": "ZZZ001",
        "source_document_version": "1.0",
        "source_section": "Invented plant-wide table",
        "source_entry": None,
    }
    entry.update(overrides)
    return {"definitions": [entry]}


class TestReadingAConvention:
    def test_a_plant_wide_list_yields_one_definition_per_code(self):
        found = parse_source(PLANT_TEXT, PLANT)
        assert [(item.code, item.meaning) for item in found] == [
            ("QA", "First invented code entry"),
            ("QB", "Second invented code entry"),
        ]

    def test_a_definition_keeps_its_document_version_and_section(self):
        definition = parse_source(PLANT_TEXT, PLANT)[0]
        assert definition.source_document_uid == "ZZZ001"
        assert definition.source_document_version == "1.0"
        assert definition.source_section == "Invented plant-wide table"
        assert definition.domain is None

    def test_a_domain_convention_keeps_its_domain_and_entry_number(self):
        found = parse_source(DOMAIN_TEXT, DOMAIN)
        assert [(item.code, item.source_entry) for item in found] == [
            ("QC", "1"),
            ("QA", "2"),
            ("QD", "3"),
        ]
        assert {item.domain for item in found} == {"invented domain"}

    def test_a_section_heading_absent_from_the_text_yields_nothing(self):
        assert parse_source("no headings here", PLANT) == []


class TestOneCodeMayHoldSeveralDefinitions:
    def test_two_conventions_defining_one_code_are_both_kept(self):
        found = parse_source(PLANT_TEXT, PLANT) + parse_source(DOMAIN_TEXT, DOMAIN)
        grouped = definitions_by_code(found)
        assert [item.source_document_uid for item in grouped["QA"]] == [
            "ZZZ001",
            "ZZZ002",
        ]

    def test_a_code_the_conventions_define_once_holds_one_definition(self):
        found = parse_source(PLANT_TEXT, PLANT) + parse_source(DOMAIN_TEXT, DOMAIN)
        assert len(definitions_by_code(found)["QD"]) == 1

    def test_the_representative_meaning_is_the_first_cited_definition(self):
        found = definitions_by_code(
            parse_source(PLANT_TEXT, PLANT) + parse_source(DOMAIN_TEXT, DOMAIN)
        )
        assert first_meaning(found["QA"]) == "First invented code entry"

    def test_a_code_with_no_definition_has_no_representative_meaning(self):
        assert first_meaning([]) is None


class TestACitationMustMatchTheText:
    def test_a_definition_the_section_states_is_accepted(self):
        definition = parse_source(PLANT_TEXT, PLANT)[0]
        validate_definition(definition, PLANT_TEXT, PLANT)

    def test_a_citation_naming_an_unknown_section_is_refused(self):
        definition = FieldCodeDefinition(
            code="QA",
            meaning="an invented meaning",
            domain=None,
            source_document_uid="ZZZ001",
            source_document_version="1.0",
            source_section="A section this convention does not have",
        )
        with pytest.raises(DefinitionRefused, match="unknown section"):
            validate_definition(definition, PLANT_TEXT, PLANT)

    def test_a_citation_whose_section_lacks_the_code_is_refused(self):
        definition = FieldCodeDefinition(
            code="QZ",
            meaning="a meaning the section does not state",
            domain=None,
            source_document_uid="ZZZ001",
            source_document_version="1.0",
            source_section="Invented plant-wide table",
        )
        with pytest.raises(DefinitionRefused, match="does not contain the code"):
            validate_definition(definition, PLANT_TEXT, PLANT)

    def test_a_citation_to_a_section_absent_from_the_text_is_refused(self):
        definition = FieldCodeDefinition(
            code="QA",
            meaning="an invented meaning",
            domain=None,
            source_document_uid="ZZZ001",
            source_document_version="1.0",
            source_section="Invented plant-wide table",
        )
        with pytest.raises(DefinitionRefused, match="is absent"):
            validate_definition(definition, "a text with no headings", PLANT)


class TestReadingThePrivatePayload:
    def test_a_complete_entry_loads_with_its_citation(self):
        definition = load_definitions(_payload())[0]
        assert (
            definition.code,
            definition.meaning,
            definition.source_document_uid,
            definition.source_document_version,
            definition.source_section,
        ) == (
            "QA",
            "an invented meaning",
            "ZZZ001",
            "1.0",
            "Invented plant-wide table",
        )

    def test_an_entry_missing_a_citation_field_is_refused(self):
        with pytest.raises(ValueError, match="missing"):
            load_definitions(_payload(source_section=" "))

    def test_a_code_that_is_not_a_field_code_is_refused(self):
        with pytest.raises(ValueError, match="not a field code"):
            load_definitions(_payload(code="q1"))

    def test_a_repeated_definition_is_kept_once(self):
        payload = _payload()
        payload["definitions"].append(dict(payload["definitions"][0]))
        assert len(load_definitions(payload)) == 1

    def test_a_payload_without_a_definition_list_is_refused(self):
        with pytest.raises(ValueError, match="no definition list"):
            load_definitions({"documents": []})


def _private_store(tmp_path, **overrides):
    """A payload with its text, shaped as the private reading writes them."""
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "ZZZ001-v1.0.txt").write_text(PLANT_TEXT, encoding="utf-8")
    entry = _payload(**overrides)["definitions"]
    payload = {
        "definitions": entry,
        "documents": [
            {
                "document_uid": "ZZZ001",
                "document_version": "1.0",
                "document_title": "Invented plant-wide naming convention",
                "domain": None,
                "sections": [
                    {
                        "heading": section.heading,
                        "start_pattern": section.start_pattern,
                        "row_pattern": section.row_pattern,
                        "stop_pattern": section.stop_pattern,
                        "continuation": section.continuation,
                    }
                    for section in PLANT.sections
                ],
            }
        ],
    }
    path = tmp_path / "definitions.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestTheStoreChecksItsOwnText:
    def test_a_supported_citation_loads_from_the_private_store(self, tmp_path):
        definitions = read_private_definitions(_private_store(tmp_path))
        assert [(item.code, item.meaning) for item in definitions] == [
            ("QA", "an invented meaning")
        ]

    def test_a_code_the_cited_section_does_not_state_is_refused(self, tmp_path):
        with pytest.raises(DefinitionRefused, match="does not contain the code"):
            read_private_definitions(
                _private_store(tmp_path, code="QZ", meaning="a meaning not stated")
            )

    def test_a_citation_to_a_section_the_payload_does_not_declare_is_refused(
        self, tmp_path
    ):
        with pytest.raises(DefinitionRefused, match="unknown section"):
            read_private_definitions(
                _private_store(tmp_path, source_section="An undeclared section")
            )

    def test_a_load_with_no_private_text_is_refused(self, tmp_path):
        path = _private_store(tmp_path)
        (tmp_path / "documents" / "ZZZ001-v1.0.txt").unlink()
        with pytest.raises(DefinitionRefused, match="no private text"):
            read_private_definitions(path)
