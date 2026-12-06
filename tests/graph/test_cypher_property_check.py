"""Specification for schema-checked Cypher property literals."""

from __future__ import annotations

import importlib
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from iter_codex.graph.schema import GraphSchema

REPO_ROOT = Path(__file__).resolve().parents[2]
STANDARD_NAME_SCHEMA = REPO_ROOT / "iter_codex" / "schemas" / "standard_name.yaml"
FACILITY_SCHEMA = REPO_ROOT / "iter_codex" / "schemas" / "facility.yaml"


def _graph_schema_paths() -> tuple[Path, ...]:
    """Return LinkML schemas that declare graph-node identifiers."""
    paths: list[Path] = []
    for path in sorted((REPO_ROOT / "iter_codex" / "schemas").glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        classes = document.get("classes", {}) if isinstance(document, dict) else {}
        declares_node = any(
            isinstance(class_definition, dict)
            and isinstance(class_definition.get("attributes"), dict)
            and isinstance(class_definition["attributes"].get("id"), dict)
            and class_definition["attributes"]["id"].get("identifier") is True
            for class_definition in classes.values()
        )
        if declares_node:
            paths.append(path)
    return tuple(paths)


def _checker_module() -> ModuleType:
    try:
        return importlib.import_module("iter_codex.graph.cypher_property_check")
    except ModuleNotFoundError as exc:
        if exc.name != "iter_codex.graph.cypher_property_check":
            raise
        raise AssertionError(
            "repository Cypher-property checking is not implemented: "
            "iter_codex.graph.cypher_property_check is missing"
        ) from None


def _review_axis_slot(schema: GraphSchema) -> tuple[str, str]:
    matches = [
        (label, slot_name)
        for label in schema.node_labels
        for slot_name, metadata in schema.get_all_slots(label).items()
        if metadata["type"] == "StandardNameReviewMode"
    ]
    assert len(matches) == 1, (
        "LinkML must expose exactly one property with the review-mode range; "
        f"found {matches}"
    )
    return matches[0]


def _audit(checker: ModuleType, *args: Any, **kwargs: Any) -> Any:
    audit = getattr(checker, "audit_cypher_properties", None)
    assert callable(audit), (
        "repository Cypher-property checking is not implemented: "
        "audit_cypher_properties is missing"
    )
    return audit(*args, **kwargs)


def test_misspelled_property_literal_is_reported_from_linkml(
    tmp_path: Path,
    monkeypatch,
) -> None:
    schema = GraphSchema(STANDARD_NAME_SCHEMA)
    label, property_name = _review_axis_slot(schema)
    misspelled = f"{property_name}_misspelled"
    fixture = tmp_path / "query_fixture.py"
    fixture.write_text(
        "QUERY = '''\n"
        f"MATCH (review:{label})\n"
        f"WHERE review.{misspelled} = 'docs'\n"
        "RETURN count(review) AS count\n"
        "'''\n",
        encoding="utf-8",
    )

    requested_labels: list[str] = []
    get_all_slots = schema.get_all_slots

    def recording_get_all_slots(requested_label: str):
        requested_labels.append(requested_label)
        return get_all_slots(requested_label)

    monkeypatch.setattr(schema, "get_all_slots", recording_get_all_slots)
    report = _audit(_checker_module(), fixture, schemas=(schema,))

    assert report.checked_properties == 1
    assert len(report.violations) == 1
    violation = report.violations[0]
    assert violation.label == label
    assert violation.property_name == misspelled
    assert violation.path == fixture
    assert label in requested_labels, (
        "the declared-property universe must be read from GraphSchema.get_all_slots"
    )


def test_undeclared_facility_path_write_is_reported(tmp_path: Path) -> None:
    fixture = tmp_path / "path_write.py"
    fixture.write_text(
        "QUERY = '''MATCH (p:FacilityPath {id: $id}) "
        "SET p.undeclared_path_marker = true'''\n",
        encoding="utf-8",
    )

    report = _audit(_checker_module(), fixture, schemas=(GraphSchema(FACILITY_SCHEMA),))

    assert report.checked_properties >= 1
    assert [(item.label, item.property_name) for item in report.violations] == [
        ("FacilityPath", "undeclared_path_marker")
    ]


def test_repository_cypher_literals_have_declared_properties() -> None:
    checker = _checker_module()
    schemas = tuple(GraphSchema(schema_path) for schema_path in _graph_schema_paths())
    assert schemas
    assert any(schema.node_labels for schema in schemas), (
        "the LinkML class universe must be populated before a zero-violation result "
        "can be trusted"
    )

    report = _audit(checker, REPO_ROOT / "iter_codex", schemas=schemas)

    assert report.checked_properties > 0, (
        "a zero-violation result is not evidence unless properties were checked"
    )
    assert not report.violations, (
        "Cypher properties absent from their labels' LinkML slots:\n"
        + "\n".join(str(violation) for violation in report.violations)
    )
    incomplete_allowlist = [
        entry
        for entry in report.allowlisted
        if not entry.path or not entry.line or not entry.reason.strip()
    ]
    assert not incomplete_allowlist, (
        "every statically unresolved Cypher property needs a path, line, and reason: "
        f"{incomplete_allowlist}"
    )


@pytest.mark.parametrize("category", ["runtime", "retired", "archive_transition"])
def test_inventory_allows_repairs_and_line_shifts_but_rejects_growth(
    tmp_path: Path,
    monkeypatch,
    category: str,
) -> None:
    checker = _checker_module()
    schema = GraphSchema(STANDARD_NAME_SCHEMA)
    source_root = tmp_path / "iter_codex"
    source_root.mkdir()
    fixture = source_root / "query_fixture.py"
    relative_path = "iter_codex/query_fixture.py"
    label = "StandardNameReview"
    undeclared_property = "inventory_only_property"

    monkeypatch.setattr(checker, "_REPO_ROOT", tmp_path)

    def set_inventory(category: str) -> None:
        inventory = {name: Counter() for name in checker._ADJUDICATION_REASONS}
        inventory[category][(relative_path, 3, label, undeclared_property)] = 1
        monkeypatch.setattr(checker, "_ADJUDICATIONS", inventory)

    set_inventory("defect")
    fixture.write_text(
        f"QUERY = 'MATCH (review:{label}) RETURN review.id'\n",
        encoding="utf-8",
    )
    repaired = _audit(checker, source_root, schemas=(schema,))
    assert repaired.checked_properties == 1
    assert not repaired.violations
    assert not [entry for entry in repaired.allowlisted if entry.category == "defect"]

    set_inventory(category)
    fixture.write_text(
        "QUERY = '''\n\n\n"
        f"MATCH (review:{label})\n"
        f"WHERE review.{undeclared_property} = true\n"
        "RETURN review\n"
        "'''\n",
        encoding="utf-8",
    )
    shifted = _audit(checker, source_root, schemas=(schema,))
    shifted_entries = [
        entry for entry in shifted.allowlisted if entry.category == category
    ]
    assert not shifted.violations
    assert len(shifted_entries) == 1
    assert shifted_entries[0].line != 3

    fixture.write_text(
        "QUERY = '''\n"
        f"MATCH (review:{label})\n"
        f"WHERE review.{undeclared_property} = true\n"
        f"RETURN review.{undeclared_property}\n"
        "'''\n",
        encoding="utf-8",
    )
    grown = _audit(checker, source_root, schemas=(schema,))
    assert (
        len([entry for entry in grown.allowlisted if entry.category == category]) == 1
    )
    assert len(grown.violations) == 1
    assert grown.violations[0].property_name == undeclared_property


def test_interpolated_property_keeps_adjacent_static_properties_checked(tmp_path: Path):
    fixture = tmp_path / "dynamic_property.py"
    fixture.write_text(
        "QUERY = f'''MATCH (sn:StandardName) "
        "SET sn.reviewer_comments_{axis} = $reason, "
        "sn.undeclared_marker = true RETURN sn.id'''\n"
    )
    report = _audit(
        _checker_module(), fixture, schemas=(GraphSchema(STANDARD_NAME_SCHEMA),)
    )
    assert [finding.property_name for finding in report.violations] == [
        "undeclared_marker"
    ]
    assert [finding.property_name for finding in report.allowlisted] == [
        "reviewer_comments_{dynamic}"
    ]
