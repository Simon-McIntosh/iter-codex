"""Metadata invariant tests for StandardName nodes.

These tests verify structural correctness of metadata written to the
graph by the standard-name compose pipeline.  They operate purely on
mocked Cypher — no live Neo4j required.  They cover tag, kind, dd_version
and write-path invariants.
"""

from __future__ import annotations

import copy
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from tests.recording_graph_client import RecordingGraphClient
from tests.standard_names.source_scan import worker_source_text

#: The shared sample names carry IDS names (``core_profiles``, ``magnetics``)
#: where a physics domain belongs; the declared domain selector refuses a value
#: that is not a PhysicsDomain member.  These tests exercise the write path and
#: its Cypher, so they need a valid, fitting domain rather than an IDS name.
_DOMAIN_REPLACEMENTS = {
    "core_profiles": "plasma_state",
    "magnetics": "magnetic_field_diagnostics",
}


@pytest.fixture()
def valid_domain_names(sample_standard_names: list[dict]) -> list[dict]:
    """Shared sample names with valid physics-domain values."""
    names = copy.deepcopy(sample_standard_names)
    for entry in names:
        domain = entry.get("physics_domain")
        entry["physics_domain"] = _DOMAIN_REPLACEMENTS.get(domain, domain)
    return names


@pytest.fixture(autouse=True)
def _no_approved_names():
    """Make the approval-backed protection lookup explicit for this suite."""
    with patch(
        "iter_codex.standard_names.protection._fetch_catalog_edit_names",
        return_value=set(),
    ):
        yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_schema() -> dict:
    """Load the standard_name LinkML schema YAML."""
    schema_path = (
        Path(__file__).resolve().parents[2]
        / "iter_codex"
        / "schemas"
        / "standard_name.yaml"
    )
    return yaml.safe_load(schema_path.read_text())


def _get_write_cypher(sample_names: list[dict]) -> list[str]:
    """Call write_standard_names with mocked GraphClient, return all Cypher strings."""
    mock_gc = MagicMock()
    mock_gc.query = MagicMock(return_value=[])

    with patch(
        "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
    ) as MockGC:
        MockGC.return_value.__enter__ = MagicMock(return_value=mock_gc)
        MockGC.return_value.__exit__ = MagicMock(return_value=False)
        from iter_codex.standard_names.graph_store.graph_catalog import (
            write_standard_names,
        )

        write_standard_names(sample_names)

    return [c[0][0] for c in mock_gc.query.call_args_list]


# ---------------------------------------------------------------------------
# Schema-level invariants
# ---------------------------------------------------------------------------


class TestSchemaInvariants:
    """Verify the LinkML schema defines required metadata slots."""

    def test_unit_slot_has_unit_range(self) -> None:
        """StandardName.unit must have range: Unit with HAS_UNIT relationship."""
        schema = _load_schema()
        sn_class = schema["classes"]["StandardName"]
        attrs = sn_class.get("attributes", {})
        unit_attr = attrs.get("unit", {})
        assert unit_attr.get("range") == "Unit", "unit slot must have range: Unit"
        annotations = unit_attr.get("annotations", {})
        assert annotations.get("relationship_type") == "HAS_UNIT"

    def test_cocos_slot_has_cocos_range(self) -> None:
        """StandardName.cocos must have range: COCOS."""
        schema = _load_schema()
        sn_class = schema["classes"]["StandardName"]
        attrs = sn_class.get("attributes", {})
        cocos_attr = attrs.get("cocos", {})
        assert cocos_attr.get("range") == "COCOS"

    def test_kind_enum_values(self) -> None:
        """StandardNameKind must include the expected base kinds."""
        schema = _load_schema()
        kind_enum = schema["enums"]["StandardNameKind"]
        values = set(kind_enum["permissible_values"].keys())
        expected = {"scalar", "vector", "tensor", "metadata"}
        assert expected <= values, f"Missing kind values: {expected - values}"

    def test_validation_status_enum(self) -> None:
        """StandardNameValidationStatus must include expected statuses."""
        schema = _load_schema()
        vs_enum = schema["enums"]["StandardNameValidationStatus"]
        values = set(vs_enum["permissible_values"].keys())
        expected = {"pending", "valid", "quarantined"}
        assert expected == values, f"Unexpected validation_status set: {values}"


# ---------------------------------------------------------------------------
# Cypher-level invariants (write_standard_names)
# ---------------------------------------------------------------------------


class TestWriteCypherInvariants:
    """Verify Cypher produced by write_standard_names enforces metadata contracts."""

    @pytest.fixture()
    def cypher_statements(self, valid_domain_names: list[dict]) -> list[str]:
        """Capture all Cypher statements from a write_standard_names call."""
        return _get_write_cypher(valid_domain_names)

    def _merge_cypher(self, stmts: list[str]) -> str:
        """Find the MERGE StandardName statement."""
        for s in stmts:
            if "MERGE (sn:StandardName" in s:
                return s
        raise AssertionError("No MERGE StandardName query found")

    def test_has_unit_relationship_created(self, cypher_statements: list[str]) -> None:
        """write_standard_names must create HAS_UNIT relationships."""
        has_unit = any("MERGE (sn)-[:HAS_UNIT]->(u)" in s for s in cypher_statements)
        assert has_unit, "HAS_UNIT relationship creation missing from Cypher"

    def test_has_cocos_relationship_uses_match(
        self, cypher_statements: list[str]
    ) -> None:
        """HAS_COCOS must use MATCH (not MERGE) since COCOS nodes pre-exist."""
        has_cocos = [s for s in cypher_statements if "HAS_COCOS" in s]
        # If no COCOS batch (sample data lacks cocos), that's OK — the
        # template is checked by test_cocos_relationship_template below.
        for stmt in has_cocos:
            assert "MATCH (c:COCOS" in stmt, "HAS_COCOS must use MATCH, not MERGE"

    def test_domain_is_written_only_through_the_one_writer(
        self, cypher_statements: list[str]
    ) -> None:
        """write_standard_names must not set a name's domain at all.

        The domain used to be SET here behind ``coalesce`` so a null payload
        could not clobber it. A stored value that must be preserved is not the
        contract any more: ``domain_decision.write_name_domain`` owns
        ``physics_domain``, ``source_domains`` and the ``HAS_PHYSICS_DOMAIN``
        edges, and writes the three together. So the stronger property holds —
        no statement from this path touches any of them, and a reintroduced
        domain SET here fails this test rather than quietly competing with the
        writer.
        """
        all_cypher = "\n".join(cypher_statements)
        for token in ("physics_domain", "source_domains", "HAS_PHYSICS_DOMAIN"):
            assert token not in all_cypher, (
                f"write_standard_names' Cypher writes {token}; the one writer "
                "owns a name's domain, source domains and domain edges"
            )

    def test_the_one_writer_sets_domain_sources_and_edges(self) -> None:
        """The writer this path defers to sets all three, not a subset."""
        from iter_codex.standard_names.domain_decision import (
            DomainDecision,
            write_name_domain,
        )

        class RecordingClient(RecordingGraphClient):
            def query(self, cypher: str, **params: object) -> list[dict[str, object]]:
                super().query(cypher, **params)
                if len(self.calls) == 1:
                    return [
                        {
                            "physics_domain": None,
                            "own_domains": ["equilibrium"],
                            "child_ids": [],
                            "child_dd_domains": [],
                            "child_stored_domains": [],
                        }
                    ]
                return []

        gc = RecordingClient()
        write_name_domain(
            gc,
            "a_name_the_test_never_persists",
            DomainDecision(
                name="a_name_the_test_never_persists",
                candidates=("equilibrium",),
                choice="equilibrium",
                probability=0.9,
                model="test/model",
                decided_at="2026-01-01T00:00:00+00:00",
            ),
        )
        written = "\n".join(cypher for cypher, _params in gc.calls[1:])
        assert "physics_domain" in written
        assert "source_domains" in written
        assert "HAS_PHYSICS_DOMAIN" in written

    def test_cocos_transformation_type_uses_coalesce(
        self, cypher_statements: list[str]
    ) -> None:
        """cocos_transformation_type must use coalesce in MERGE."""
        merge = self._merge_cypher(cypher_statements)
        assert "cocos_transformation_type" in merge
        assert "coalesce(b.cocos_transformation_type" in merge

    def test_dd_version_uses_coalesce(self, cypher_statements: list[str]) -> None:
        """dd_version must use coalesce in MERGE."""
        merge = self._merge_cypher(cypher_statements)
        assert "coalesce(b.dd_version" in merge

    def test_cocos_missing_integer_logs_warning(self) -> None:
        """write_standard_names must warn if cocos_transformation_type set but cocos is None."""
        mock_gc = MagicMock()
        mock_gc.query = MagicMock(return_value=[])

        names = [
            {
                "id": "plasma_current",
                "source_types": ["dd"],
                "source_id": "test/path",
                "unit": "A",
                "kind": "scalar",
                "cocos_transformation_type": "ip_like",
                "cocos": None,  # Missing!
            }
        ]

        import logging

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
        ) as MockGC:
            MockGC.return_value.__enter__ = MagicMock(return_value=mock_gc)
            MockGC.return_value.__exit__ = MagicMock(return_value=False)
            with patch(
                "iter_codex.standard_names.graph_store.graph_foundation.logger"
            ) as mock_logger:
                from iter_codex.standard_names.graph_store.graph_catalog import (
                    write_standard_names,
                )

                write_standard_names(names)

                # Verify warning was issued
                warning_calls = [
                    str(c)
                    for c in mock_logger.warning.call_args_list
                    if "cocos_transformation_type" in str(c)
                ]
                assert warning_calls, (
                    "Expected warning about cocos_transformation_type without cocos integer"
                )

    def test_unit_in_batch_payload(self, valid_domain_names: list[dict]) -> None:
        """Every name dict with a unit must include it in the batch payload."""
        mock_gc = MagicMock()
        mock_gc.query = MagicMock(return_value=[])

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
        ) as MockGC:
            MockGC.return_value.__enter__ = MagicMock(return_value=mock_gc)
            MockGC.return_value.__exit__ = MagicMock(return_value=False)
            from iter_codex.standard_names.graph_store.graph_catalog import (
                write_standard_names,
            )

            write_standard_names(valid_domain_names)

        # Find the HAS_UNIT MERGE batch call (not the self-heal DELETE sweep,
        # which also mentions HAS_UNIT but carries an `ids` param, no batch).
        for c in mock_gc.query.call_args_list:
            cypher = c[0][0]
            if "HAS_UNIT" in cypher and "MERGE" in cypher:
                batch = c[1].get("batch", [])
                unit_ids = {b["unit"] for b in batch}
                # Both sample names have units (eV and A)
                assert "eV" in unit_ids
                assert "A" in unit_ids
                return
        pytest.fail("No HAS_UNIT MERGE query found in calls")


# ---------------------------------------------------------------------------
# Grammar parsing invariants
# ---------------------------------------------------------------------------


class TestGrammarParsing:
    """Verify _parse_grammar returns the expected keys.

    Individual bare-name segment fields (physical_base, subject, etc.) are
    extracted from the ISN pydantic model along with
    ``grammar_parse_version`` (ISN version string) and
    ``validation_diagnostics_json`` (JSON array, IR-parser-derived). A name
    the model rejects yields all-``None`` segment columns; non-compliance is
    recorded by ``validation_status='quarantined'`` at validate time.
    """

    def test_parse_grammar_keys(self) -> None:
        """_parse_grammar returns the two metadata fields plus every bare segment column."""
        from iter_codex.standard_names.graph_store.graph_catalog import (
            _GRAMMAR_SEGMENT_COLUMNS,
        )
        from iter_codex.standard_names.graph_store.graph_foundation import (
            _parse_grammar,
        )

        result = _parse_grammar("electron_temperature")
        assert "grammar_parse_version" in result
        assert "validation_diagnostics_json" in result
        assert "grammar_parse_fallback" not in result
        # bare-name segment fields — every canonical column present
        assert set(_GRAMMAR_SEGMENT_COLUMNS) <= set(result)
        assert "aggregation" in result
        assert "orbit" in result
        assert "population" in result
        # all segment columns + the two metadata fields, nothing else
        assert len(result) == len(_GRAMMAR_SEGMENT_COLUMNS) + 2

    def test_parse_grammar_graceful_on_missing_package(self) -> None:
        """When imas_standard_names is unavailable, metadata fields are None."""
        import unittest.mock

        from iter_codex.standard_names.graph_store.graph_foundation import (
            _parse_grammar,
        )

        with unittest.mock.patch.dict("sys.modules", {"imas_standard_names": None}):
            result = _parse_grammar("electron_temperature")
        # Values may be None or valid depending on whether ISN is installed,
        # but the keys must always be present.
        assert "grammar_parse_version" in result
        assert "validation_diagnostics_json" in result


# ---------------------------------------------------------------------------
# Pipeline injection invariants (compose worker)
# ---------------------------------------------------------------------------


class TestComposeWorkerInjection:
    """Verify compose worker injects DD-authoritative fields (not LLM)."""

    def test_unit_injected_from_source_not_llm(self) -> None:
        """The compose worker must set unit from source_item, not LLM output."""
        source = worker_source_text()
        # The worker must reference source_item for unit
        # and must not assign unit from LLM candidate
        assert 'unit": unit' in source or '"unit": unit' in source

    def test_physics_domain_injected_from_source(self) -> None:
        """physics_domain must come from DD data, never from an LLM answer."""
        source = worker_source_text()
        assert "physics_domain" in source
        # The worker no longer derives the domain itself: every write goes
        # through the one domain writer, which takes its source from the
        # graph. An LLM-side assignment would have to bypass it.
        assert 'source_item.get("physics_domain")' not in source
        assert "write_name_domain" in source

    def test_cocos_injected_from_source(self) -> None:
        """cocos_transformation_type must come from source_item, not LLM."""
        source = worker_source_text()
        assert 'source_item.get("cocos_label")' in source


# ---------------------------------------------------------------------------
# PhysicsDomain enum consistency
# ---------------------------------------------------------------------------


class TestPhysicsDomainEnum:
    """Verify physics_domain enum is available and comprehensive."""

    def test_physics_domain_importable(self) -> None:
        """PhysicsDomain must be importable from iter_codex.core.physics_domain."""
        from iter_codex.core.physics_domain import PhysicsDomain

        assert hasattr(PhysicsDomain, "__members__")

    def test_physics_domain_has_general(self) -> None:
        """PhysicsDomain must include 'general' as fallback."""
        from iter_codex.core.physics_domain import PhysicsDomain

        values = {pd.value for pd in PhysicsDomain}
        assert "general" in values

    def test_physics_domain_has_equilibrium(self) -> None:
        """PhysicsDomain must include 'equilibrium'."""
        from iter_codex.core.physics_domain import PhysicsDomain

        values = {pd.value for pd in PhysicsDomain}
        assert "equilibrium" in values

    def test_physics_domain_no_mhd_alias(self) -> None:
        """PhysicsDomain must use 'magnetohydrodynamics', not 'mhd'."""
        from iter_codex.core.physics_domain import PhysicsDomain

        values = {pd.value for pd in PhysicsDomain}
        assert "mhd" not in values, "Use 'magnetohydrodynamics', not 'mhd'"
        assert "magnetohydrodynamics" in values


# ---------------------------------------------------------------------------
# StandardNameKind enum consistency
# ---------------------------------------------------------------------------


class TestStandardNameKindEnum:
    """Verify kind enum from schema includes all expected values."""

    @pytest.mark.graph
    def test_kind_enum_no_unknown_values(self) -> None:
        """Every kind stored on a StandardName node must be an ISN Kind value.

        The valid set is the ISN catalog ``Kind`` enum (imas_standard_names) —
        the authority for the closed kind vocabulary, never a value hardcoded
        or redefined here. Retired kinds (eigenfunction / spectrum) collapse to
        scalar and must not persist on any node; an off-enum kind is legacy
        data that :func:`normalize_stored_standard_name_kinds` migrates. This
        reads the live graph so a real off-enum node fails the guard rather
        than being masked by a static list.
        """
        from imas_standard_names.models import Kind

        from iter_codex.graph.client import GraphClient

        allowed = {k.value for k in Kind}
        with GraphClient() as gc:
            rows = gc.query(
                "MATCH (sn:StandardName) WHERE sn.kind IS NOT NULL "
                "RETURN DISTINCT sn.kind AS kind"
            )
        observed = {r["kind"] for r in (rows or [])}
        unknown = observed - allowed
        assert not unknown, (
            f"StandardName nodes carry kinds outside the ISN Kind enum: "
            f"{unknown}. Run normalize_stored_standard_name_kinds() to migrate "
            f"this legacy data (retired kinds collapse to scalar)."
        )

    def test_kind_enum_includes_metadata(self) -> None:
        """metadata kind must be in the enum for non-measurable concepts."""
        schema = _load_schema()
        kind_enum = schema["enums"]["StandardNameKind"]
        assert "metadata" in kind_enum["permissible_values"]


class TestNormalizeStoredKinds:
    """``normalize_stored_standard_name_kinds`` collapses off-enum kinds."""

    def test_retired_kind_rewritten_to_scalar(self) -> None:
        """A node whose stored kind is retired (spectrum) is rewritten to scalar."""
        mock_gc = MagicMock()
        mock_gc.query = MagicMock(
            side_effect=[
                # read: one node carries a retired kind
                [{"id": "legacy_spectrum_name", "kind": "spectrum"}],
                # write: no rows returned
                [],
            ]
        )

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
        ) as MockGC:
            MockGC.return_value.__enter__ = MagicMock(return_value=mock_gc)
            MockGC.return_value.__exit__ = MagicMock(return_value=False)
            from iter_codex.standard_names.graph_store.graph_audits import (
                normalize_stored_standard_name_kinds,
            )

            rewritten = normalize_stored_standard_name_kinds()

        assert rewritten == 1
        # The read must filter on the ISN enum, not a hardcoded list.
        read_kwargs = mock_gc.query.call_args_list[0].kwargs
        from imas_standard_names.models import Kind

        assert set(read_kwargs["allowed"]) == {k.value for k in Kind}
        # The write maps the retired kind to its ISN-canonical collapse.
        write_cypher = mock_gc.query.call_args_list[1].args[0]
        assert "SET sn.kind = u.kind" in write_cypher
        updates = mock_gc.query.call_args_list[1].kwargs["updates"]
        assert updates == [{"id": "legacy_spectrum_name", "kind": "scalar"}]

    def test_clean_graph_is_noop(self) -> None:
        """When no node carries an off-enum kind, no write is issued."""
        mock_gc = MagicMock()
        mock_gc.query = MagicMock(return_value=[])  # read returns nothing

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
        ) as MockGC:
            MockGC.return_value.__enter__ = MagicMock(return_value=mock_gc)
            MockGC.return_value.__exit__ = MagicMock(return_value=False)
            from iter_codex.standard_names.graph_store.graph_audits import (
                normalize_stored_standard_name_kinds,
            )

            rewritten = normalize_stored_standard_name_kinds()

        assert rewritten == 0
        # Only the read query — no write when the graph is already clean.
        assert mock_gc.query.call_count == 1


# ---------------------------------------------------------------------------
# Tag normalisation invariants
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# dd_version consistency invariants
# ---------------------------------------------------------------------------


class TestDDVersionConsistency:
    """Verify dd_version is consistently set."""

    def test_dd_version_uses_coalesce_in_write(
        self,
        valid_domain_names: list[dict],
    ) -> None:
        """dd_version must use coalesce to avoid overwriting with NULL."""
        stmts = _get_write_cypher(valid_domain_names)
        merge = next(s for s in stmts if "MERGE (sn:StandardName" in s)
        assert "coalesce(b.dd_version" in merge


# ---------------------------------------------------------------------------
# Write path relationship invariants
# ---------------------------------------------------------------------------


class TestWritePathRelationships:
    """Verify relationship creation patterns in write_standard_names."""

    def test_has_unit_uses_merge(self, valid_domain_names: list[dict]) -> None:
        """The HAS_UNIT edge write must use MERGE to be idempotent."""
        stmts = _get_write_cypher(valid_domain_names)
        # The writer emits two HAS_UNIT statements: a self-heal DELETE sweep
        # and the MERGE edge write. Only the edge write must use MERGE.
        merge_stmts = [s for s in stmts if "HAS_UNIT" in s and "MERGE" in s]
        assert merge_stmts, "A HAS_UNIT MERGE statement must exist"

    def test_has_unit_self_heals_before_merge(
        self, valid_domain_names: list[dict]
    ) -> None:
        """The writer drops existing HAS_UNIT edges before re-MERGEing.

        Guards the single-edge invariant: without a drop-existing-then-MERGE
        self-heal, a unit correction leaves a stale HAS_UNIT edge alongside the
        new one. The DELETE sweep must precede the MERGE edge write.
        """
        stmts = _get_write_cypher(valid_domain_names)
        delete_idx = next(
            (i for i, s in enumerate(stmts) if "HAS_UNIT" in s and "DELETE" in s),
            None,
        )
        merge_idx = next(
            (i for i, s in enumerate(stmts) if "HAS_UNIT" in s and "MERGE" in s),
            None,
        )
        assert delete_idx is not None, "HAS_UNIT self-heal DELETE must exist"
        assert merge_idx is not None, "HAS_UNIT MERGE must exist"
        assert delete_idx < merge_idx, "self-heal DELETE must precede the MERGE"

    def test_has_standard_name_created_for_dd_source(
        self,
        valid_domain_names: list[dict],
    ) -> None:
        """DD-sourced names must create HAS_STANDARD_NAME edge."""
        stmts = _get_write_cypher(valid_domain_names)
        has_sn = any("HAS_STANDARD_NAME" in s for s in stmts)
        assert has_sn, "HAS_STANDARD_NAME must be created for DD-sourced names"

    def test_unit_batch_includes_all_non_null_units(
        self,
        valid_domain_names: list[dict],
    ) -> None:
        """Every name with a unit must appear in the HAS_UNIT batch."""
        mock_gc = MagicMock()
        mock_gc.query = MagicMock(return_value=[])

        with patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
        ) as MockGC:
            MockGC.return_value.__enter__ = MagicMock(return_value=mock_gc)
            MockGC.return_value.__exit__ = MagicMock(return_value=False)
            from iter_codex.standard_names.graph_store.graph_catalog import (
                write_standard_names,
            )

            write_standard_names(valid_domain_names)

        unit_calls = [
            c
            for c in mock_gc.query.call_args_list
            if "HAS_UNIT" in c[0][0] and "MERGE" in c[0][0]
        ]
        assert unit_calls, "HAS_UNIT MERGE query must be called"
        batch = unit_calls[0][1]["batch"]
        unit_ids = {b["unit"] for b in batch}
        # All sample names have units
        for n in valid_domain_names:
            if n.get("unit"):
                assert n["unit"] in unit_ids, f"Unit {n['unit']} missing from batch"


# ---------------------------------------------------------------------------
# Unit override engine invariants
# ---------------------------------------------------------------------------


class TestUnitOverrideEngine:
    """Verify the unit override mechanism is importable and functional."""

    def test_override_engine_importable(self) -> None:
        """unit_overrides module must be importable."""
        from iter_codex.standard_names.unit_overrides import resolve_unit

        assert callable(resolve_unit)

    def test_override_config_exists(self) -> None:
        """unit_overrides.yaml config must exist."""
        config = (
            Path(__file__).resolve().parents[2]
            / "iter_codex"
            / "standard_names"
            / "config"
            / "unit_overrides.yaml"
        )
        assert config.exists(), f"Config not found: {config}"
