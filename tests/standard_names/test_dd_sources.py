"""Integration tests for DD source extraction with unit overrides.

Focuses on ``_apply_unit_overrides`` — the helper that runs after the
Cypher result set is assembled but before enrichment. Verifies that
override rules rewrite ``row['unit']`` and skip rules drop rows while
writing StandardNameSource records via graph_ops.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from iter_codex.standard_names.sources.dd import _apply_unit_overrides


@pytest.fixture
def _signal_container_graph(seed_dd_resolutions):
    from iter_codex.graph.client import GraphClient

    seed_dd_resolutions([{"path": "synthetic_ids/signal/value", "effective": "A"}])
    paths = ("magnetics/ip", "magnetics/rogowski_coil/current")
    with GraphClient() as graph:
        graph.query(
            """
            MATCH (version:DDVersion {id: '4.1.1'})
            SET version.is_current = true
            MERGE (ids:IDS {id: 'magnetics'})
            WITH ids
            UNWIND $paths AS path
            MERGE (signal:IMASNode {id: path})
            SET signal.node_category = 'quantity',
                signal.data_type = 'STRUCTURE',
                signal.description = 'Measured magnetic current',
                signal.documentation = 'Magnetic current signal container.',
                signal.physics_domain = 'magnetics',
                signal.unit = 'A'
            MERGE (signal)-[:IN_IDS]->(ids)
            MERGE (data:IMASNode {id: path + '/data'})
            SET data.node_category = 'data', data.data_type = 'FLT_1D'
            MERGE (data)-[:HAS_PARENT]->(signal)
            """,
            paths=list(paths),
        )
    yield
    with GraphClient() as graph:
        graph.query(
            "MATCH (node:IMASNode) WHERE node.id IN $paths DETACH DELETE node",
            paths=[item for path in paths for item in (path, path + "/data")],
        )


@pytest.mark.graph
class TestSignalSignatureAdmission:
    """STRUCTURE/STRUCT_ARRAY signal nodes (a `/data` child quantity,
    no quantity child) are admitted as SN sources despite the leaf invariant."""

    def test_signal_structs_admitted(self, _signal_container_graph) -> None:
        from iter_codex.standard_names.sources.dd import extract_dd_candidates

        batches = extract_dd_candidates(
            ids_filter="magnetics", force=True, write_skipped=False, limit=400
        )
        paths = {
            it.get("path") or it.get("source_id") for b in batches for it in b.items
        }
        # magnetics/ip (STRUCT_ARRAY) and rogowski_coil/current (STRUCTURE)
        # are signal containers: the leaf invariant alone would exclude them.
        assert "magnetics/ip" in paths
        assert "magnetics/rogowski_coil/current" in paths


class TestApplyUnitOverrides:
    """Pure-Python behavior of ``_apply_unit_overrides``."""

    def test_override_rewrites_unit_and_records_provenance(self) -> None:
        rows = [
            {
                "path": "core_profiles/profiles_1d/ion/element/multiplicity",
                "unit": "Elementary Charge Unit",
                "description": "multiplicity of element",
            }
        ]
        kept = _apply_unit_overrides(rows, write_skipped=False)
        assert len(kept) == 1
        assert kept[0]["unit"] == "1"
        assert kept[0]["_unit_override"]["rule"] == "override"
        assert kept[0]["_unit_override"]["original_unit"] == "Elementary Charge Unit"

    def test_unresolvable_unit_retains_row_without_skip_record(self) -> None:
        rows = [
            {
                "path": "equilibrium/time_slice/ggd/grid/space/"
                "objects_per_dimension/object/measure",
                "unit": "m^dimension",
                "description": "cell measure",
            },
            # A second row that should pass through unchanged:
            {
                "path": "core_profiles/profiles_1d/electrons/temperature",
                "unit": "eV",
                "description": "electron temp",
            },
        ]
        with patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.write_skipped_sources"
        ) as mock_write:
            mock_write.return_value = 1
            kept = _apply_unit_overrides(rows, write_skipped=True)

        # Both rows survive: a unit the DD leaves to a runtime template does
        # not by itself make the path non-nameable.
        assert len(kept) == 2
        measure = next(r for r in kept if r["path"].endswith("/measure"))
        assert measure["unit"] is None
        assert measure["_unit_unresolved"] == "m^dimension"
        assert kept[1]["path"].endswith("/temperature")

        # No skip record is queued for a retained row.
        mock_write.assert_not_called()

    def test_no_graph_write_when_no_skips(self) -> None:
        """Critical: when no rows are skipped, we must NOT call into the
        graph. Other extraction tests (e.g. gyrokinetics) mock GraphClient
        with fixed-length side_effect iterators — an unexpected extra
        query would break them."""
        rows = [
            {
                "path": "core_profiles/profiles_1d/electrons/temperature",
                "unit": "eV",
                "description": "",
            }
        ]
        with patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.write_skipped_sources"
        ) as mock_write:
            kept = _apply_unit_overrides(rows, write_skipped=True)
            mock_write.assert_not_called()
        assert len(kept) == 1

    def test_write_skipped_false_suppresses_graph_call(self) -> None:
        rows = [
            {
                "path": "pulse_schedule/ec/beam/power_launched/reference",
                "unit": "1",
                "description": "",
            }
        ]
        with patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.write_skipped_sources"
        ) as mock_write:
            kept = _apply_unit_overrides(rows, write_skipped=False)
            mock_write.assert_not_called()
        assert kept == []

    def test_pass_through_preserves_row(self) -> None:
        rows = [
            {
                "path": "equilibrium/time_slice/profiles_1d/psi",
                "unit": "Wb",
                "description": "poloidal flux",
                "_extra": "preserved",
            }
        ]
        kept = _apply_unit_overrides(rows, write_skipped=False)
        assert kept[0]["unit"] == "Wb"
        assert "_unit_override" not in kept[0]
        assert kept[0]["_extra"] == "preserved"

    def test_mixed_batch(self) -> None:
        rows = [
            # override
            {
                "path": "spectrometer_mass/channel/atomic_mass",
                "unit": "Atomic Mass Unit",
                "description": "",
            },
            # skip
            {
                "path": "pulse_schedule/pf_active/coil/resistance_additional/reference",
                "unit": "1",
                "description": "",
            },
            # pass-through
            {
                "path": "equilibrium/time_slice/profiles_1d/psi",
                "unit": "Wb",
                "description": "",
            },
            # override to different unit
            {
                "path": "core_profiles/profiles_1d/ion/z_ion",
                "unit": "e",
                "description": "",
            },
        ]
        with patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.write_skipped_sources"
        ) as mock_write:
            mock_write.return_value = 1
            kept = _apply_unit_overrides(rows, write_skipped=True)

        # 3 kept, 1 skipped
        assert len(kept) == 3
        by_path = {r["path"]: r for r in kept}
        assert by_path["spectrometer_mass/channel/atomic_mass"]["unit"] == "u"
        assert by_path["equilibrium/time_slice/profiles_1d/psi"]["unit"] == "Wb"
        assert by_path["core_profiles/profiles_1d/ion/z_ion"]["unit"] == "1"

        mock_write.assert_called_once()
        records = mock_write.call_args[0][0]
        assert len(records) == 1
        assert "pulse_schedule" in records[0]["source_id"]

    def test_empty_input(self) -> None:
        assert _apply_unit_overrides([], write_skipped=True) == []


class TestApplyUnitOverridesErrorHandling:
    """Graph failures must not block extraction."""

    def test_graph_exception_is_logged_not_raised(self, caplog) -> None:
        rows = [
            {
                "path": "pulse_schedule/ec/beam/power_launched/reference",
                "unit": "1",
                "description": "",
            }
        ]
        with patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.write_skipped_sources",
            side_effect=RuntimeError("neo4j unreachable"),
        ):
            import logging as _logging

            with caplog.at_level(_logging.WARNING):
                kept = _apply_unit_overrides(rows, write_skipped=True)

        # The skip still took effect on the returned list
        assert kept == []
        # A warning was logged
        assert any(
            "Failed to write skipped DD sources" in rec.message
            for rec in caplog.records
        )


class TestUnresolvedUnitRetention:
    """An unparseable unit keeps the path and records the unresolved unit."""

    def test_as_parent_level_2_is_retained(self) -> None:
        """``as_parent_level_2`` is not a valid SI unit; the path is kept."""
        rows = [
            {
                "path": "some/ggd/path/measure",
                "unit": "as_parent_level_2",
                "description": "inherited measure",
            }
        ]
        kept = _apply_unit_overrides(rows, write_skipped=False)
        assert len(kept) == 1
        assert kept[0]["unit"] is None
        assert kept[0]["_unit_unresolved"] == "as_parent_level_2"

    def test_m_dimension_is_retained(self) -> None:
        """``m^dimension`` names a grid-cell measure; the path is kept."""
        rows = [
            {
                "path": "equilibrium/time_slice/ggd/grid/space/"
                "objects_per_dimension/object/measure",
                "unit": "m^dimension",
                "description": "",
            }
        ]
        kept = _apply_unit_overrides(rows, write_skipped=False)
        assert len(kept) == 1
        assert kept[0]["unit"] is None
        assert kept[0]["_unit_unresolved"] == "m^dimension"

    def test_whitespace_unit_is_retained(self) -> None:
        """A unit string with whitespace (e.g. ``'kg m'``
        ) keeps its path."""
        rows = [
            {
                "path": "some/path/with/bad/unit",
                "unit": "kg m",
                "description": "",
            }
        ]
        kept = _apply_unit_overrides(rows, write_skipped=False)
        assert len(kept) == 1
        assert kept[0]["unit"] is None
        assert kept[0]["_unit_unresolved"] == "kg m"

    def test_valid_unit_passes_through(self) -> None:
        """``m^-3`` is a valid SI unit → kept."""
        rows = [
            {
                "path": "core_profiles/profiles_1d/electrons/density",
                "unit": "m^-3",
                "description": "electron density",
            }
        ]
        kept = _apply_unit_overrides(rows, write_skipped=False)
        assert len(kept) == 1
        assert kept[0]["unit"] == "m^-3"

    def test_unresolved_unit_queues_no_skip_record(self) -> None:
        """Retention writes no ``dd_unit_unresolvable`` skip record."""
        rows = [
            {
                "path": "some/path",
                "unit": "as_parent_level_2",
                "description": "",
            }
        ]
        with patch(
            "iter_codex.standard_names.graph_store.graph_source_bindings.write_skipped_sources"
        ) as mock_write:
            mock_write.return_value = 1
            _apply_unit_overrides(rows, write_skipped=True)

        mock_write.assert_not_called()
