"""Tests for DD source qualifier.

The DD qualifier consolidates all DD-specific qualification logic into
``qualify_dd()``: structural Python predicates (S0-S11) and unit eligibility.
There are no YAML deny rules: all semantic quality judgments are delegated
to the LLM at compose time. These tests cover every structural check and
verify that semantically-questionable-but-structurally-sound paths (geometry,
constraints, forces) reach compose rather than being dropped here.
"""

from __future__ import annotations

import pytest

from iter_codex.standard_names.sources.base import (
    ExtractionBatch,
    QualificationStatus,
    SourceCandidate,
)
from iter_codex.standard_names.sources.dd_qualifier import (
    SHARED_TIME_BASE_NAME,
    qualify_dd,
)

# ============================================================================
# Helpers
# ============================================================================


def _candidate(path: str, **overrides: object) -> SourceCandidate:
    """Build a minimal SourceCandidate for testing."""
    row = {
        "path": path,
        "data_type": overrides.pop("data_type", "FLT_1D"),
        "unit": overrides.pop("unit", "m"),
        "description": overrides.pop("description", "Test quantity"),
        "documentation": overrides.pop("documentation", ""),
        "node_category": overrides.pop("node_category", "quantity"),
        **overrides,
    }
    return SourceCandidate.from_dd_row(row)


_CONSTRAINT_WEIGHT_PATH = "equilibrium/time_slice/constraints/faraday_angle/weight"


class _ExtractionGraph:
    """Return one ineligible node only when an explicit path bypasses filtering."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def __enter__(self) -> _ExtractionGraph:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def query(self, query: str, **_params: object) -> list[dict]:
        self.queries.append(query)
        if "MATCH (dv:DDVersion" in query:
            return [
                {
                    "dd_version": "4.1.1",
                    "cocos_version": None,
                    "cocos_params": None,
                }
            ]
        if "n.id IN $explicit_paths" in query:
            return [
                {
                    "path": _CONSTRAINT_WEIGHT_PATH,
                    "description": "Weight of the constraint",
                    "documentation": "Weight used by the equilibrium fit.",
                    "unit": "1",
                    "unit_from_rel": "1",
                    "unit_relationships": ["1"],
                    "data_type": "FLT_0D",
                    "node_category": "fit_artifact",
                    "ids_name": "equilibrium",
                    "cluster_id": None,
                    "error_node_ids": [],
                }
            ]
        return []


def _extract_with_graph(
    monkeypatch: pytest.MonkeyPatch,
    graph: _ExtractionGraph,
    **kwargs: object,
) -> list[ExtractionBatch]:
    from iter_codex.standard_names.sources import dd

    monkeypatch.setattr("iter_codex.graph.client.GraphClient", lambda: graph)
    monkeypatch.setattr(dd, "_apply_typed_dd_resolutions", lambda rows, _version: rows)
    monkeypatch.setattr(dd, "_apply_unit_overrides", lambda rows, **_kwargs: rows)
    monkeypatch.setattr(
        "iter_codex.standard_names.enrichment.enrich_paths", lambda rows: rows
    )
    monkeypatch.setattr(
        "iter_codex.standard_names.enrichment.group_by_concept_and_unit",
        lambda *_args, **_kwargs: [
            ExtractionBatch(
                source="dd",
                group_key="counterfactual",
                items=[],
                context="",
            )
        ],
    )
    return dd.extract_dd_candidates(write_skipped=False, **kwargs)


def test_normal_extraction_excludes_fit_artifact_by_node_category(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The normal graph query excludes an ineligible category."""
    graph = _ExtractionGraph()

    batches = _extract_with_graph(monkeypatch, graph, force=True)

    assert batches == []
    assert any("n.node_category IN $sn_categories" in query for query in graph.queries)


def test_explicit_extraction_enforces_the_same_node_category_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fixed-path extraction cannot bypass the shared category authority."""
    graph = _ExtractionGraph()

    batches = _extract_with_graph(
        monkeypatch,
        graph,
        explicit_paths=[_CONSTRAINT_WEIGHT_PATH],
    )

    assert batches == []
    assert any("n.id IN $explicit_paths" in query for query in graph.queries)


def test_category_authority_preserves_measurements_and_excludes_bookkeeping() -> None:
    """Node category alone separates measurements from fit bookkeeping."""
    humidity = _candidate(
        "camera_x_rays/detector_humidity",
        data_type="FLT_0D",
        unit="1",
        documentation=("Fraction of humidity (0-1) measured at the detector level"),
        node_category="quantity",
    )
    assert qualify_dd(humidity).eligible

    ineligible_paths = (
        _CONSTRAINT_WEIGHT_PATH,
        "equilibrium/time_slice/convergence/iterations_n",
        "transport_solver_numerics/solver_1d/equation/convergence/iterations_n",
    )
    for path in ineligible_paths:
        result = qualify_dd(
            _candidate(
                path,
                data_type="INT_0D" if path.endswith("iterations_n") else "FLT_0D",
                unit="1",
                node_category="fit_artifact",
            )
        )
        assert not result.eligible
        assert result.reason_code == "node_category_ineligible"
        assert result.status == QualificationStatus.not_physical_quantity


# ============================================================================
# Gold set — parametrised testing
# ============================================================================

# Format: (path, expected_eligible, expected_reason_code_prefix)
GOLD_SET: list[tuple[str, bool, str]] = [
    # -------------------------------------------------------------------
    # Eligible — normal physics paths
    # -------------------------------------------------------------------
    ("core_profiles/profiles_1d/electrons/temperature", True, ""),
    ("equilibrium/time_slice/profiles_1d/psi", True, ""),
    ("equilibrium/time_slice/global_quantities/ip", True, ""),
    ("core_profiles/profiles_1d/electrons/density", True, ""),
    ("magnetics/flux_loop/flux/data", True, ""),
    ("equilibrium/time_slice/profiles_1d/phi", True, ""),
    ("barometry/gauge/pressure", True, ""),
    # -------------------------------------------------------------------
    # Eligible — semantic judgment deferred to compose, not decided here
    # -------------------------------------------------------------------
    # Generic cross-section geometry
    ("pf_active/coil/element/geometry/oblique/alpha", True, ""),
    ("pf_active/coil/element/geometry/rectangle/height", True, ""),
    ("pf_active/coil/element/geometry/annulus/radius_inner", True, ""),
    ("pf_passive/loop/element/geometry/oblique/alpha", True, ""),
    ("ferritic/element/geometry/thick_line/first_point/r", True, ""),
    # Boolean constraint selectors
    ("equilibrium/time_slice/constraints/flux_loop/exact", True, ""),
    ("equilibrium/time_slice/constraints/q/exact", True, ""),
    # Control-system force parameters
    ("pf_active/coil/force_self_per_unit_length", True, ""),
    ("pf_active/coil/force_other_per_unit_length", True, ""),
    # Boundary geometry — valuable physics
    ("equilibrium/time_slice/boundary/outline/r", True, ""),
    # -------------------------------------------------------------------
    # Settled — top-level IDS time is the coordinate its data are sampled on
    # -------------------------------------------------------------------
    ("magnetics/time", False, "shared_time_base"),
    ("equilibrium/time", False, "shared_time_base"),
    ("barometry/time", False, "shared_time_base"),
    # -------------------------------------------------------------------
    # Ineligible — S1: core_instant_changes
    # -------------------------------------------------------------------
    (
        "core_instant_changes/change/profiles_1d/electrons/density",
        False,
        "duplicate_ids",
    ),
    ("core_instant_changes/vacuum_toroidal_field/b0", False, "duplicate_ids"),
    # -------------------------------------------------------------------
    # Ineligible — S2: error companion fields
    # -------------------------------------------------------------------
    (
        "core_profiles/profiles_1d/grid/rho_tor_norm_error_upper",
        False,
        "error_companion_field",
    ),
    (
        "equilibrium/time_slice/profiles_1d/psi_error_lower",
        False,
        "error_companion_field",
    ),
    (
        "equilibrium/time_slice/profiles_1d/psi_error_index",
        False,
        "error_companion_field",
    ),
    # -------------------------------------------------------------------
    # Ineligible — S3: placeholder containers
    # -------------------------------------------------------------------
    (
        "summary/local/parameter/value/constant_float_value",
        False,
        "placeholder_container",
    ),
    (
        "summary/local/parameter/value/constant_integer_value",
        False,
        "placeholder_container",
    ),
    # -------------------------------------------------------------------
    # Eligible — S4: a /process/ slot states its quantity in its path and
    # documentation, so it reaches composition.
    # -------------------------------------------------------------------
    (
        "edge_transport/model/ggd/process/density",
        True,
        "",
    ),
    # -------------------------------------------------------------------
    # Eligible — S8: local coordinate frame unit-vector components are
    # geometric quantities.
    # -------------------------------------------------------------------
    (
        "bolometer/channel/line_of_sight/x1_unit_vector/r",
        True,
        "",
    ),
    (
        "camera_visible/channel/detector/x3_unit_vector/phi",
        True,
        "",
    ),
    (
        "interferometer/channel/line_of_sight/x2_unit_vector/z",
        True,
        "",
    ),
    # -------------------------------------------------------------------
    # Ineligible — S9: GGD structural metadata
    # -------------------------------------------------------------------
    (
        "edge_profiles/grid_ggd/grid_subset/dimension",
        False,
        "ggd_structural_metadata",
    ),
    (
        "edge_profiles/grid_ggd/identifier/index",
        False,
        "ggd_structural_metadata",
    ),
    (
        "edge_profiles/grid_ggd/path",
        False,
        "ggd_structural_metadata",
    ),
    # -------------------------------------------------------------------
    # Ineligible — S10: GGD grid back-reference indices
    # -------------------------------------------------------------------
    (
        "edge_profiles/ggd/a_field/grid_index",
        False,
        "ggd_structural_metadata",
    ),
    (
        "edge_profiles/ggd/j_total/grid_subset_index",
        False,
        "ggd_structural_metadata",
    ),
]


@pytest.mark.parametrize(
    "path,expected_eligible,expected_code_prefix",
    GOLD_SET,
    ids=[g[0].rsplit("/", 1)[-1] for g in GOLD_SET],
)
def test_qualify_dd_gold_set(
    path: str,
    expected_eligible: bool,
    expected_code_prefix: str,
) -> None:
    """Gold-set parametrised test."""
    q = qualify_dd(_candidate(path))
    assert q.eligible == expected_eligible
    if expected_code_prefix:
        assert q.reason_code.startswith(expected_code_prefix)


# ============================================================================
# S0: String-typed leaves
# ============================================================================


class TestS0StringTypes:
    """S0: STR_* data types → skip."""

    def test_str_0d(self) -> None:
        q = qualify_dd(
            _candidate("core_profiles/profiles_1d/electrons/label", data_type="STR_0D")
        )
        assert not q.eligible
        assert q.reason_code == "string_data_type"

    def test_str_1d(self) -> None:
        q = qualify_dd(
            _candidate("core_profiles/profiles_1d/ion/label", data_type="STR_1D")
        )
        assert not q.eligible
        assert q.reason_code == "string_data_type"

    def test_flt_passes(self) -> None:
        q = qualify_dd(
            _candidate(
                "core_profiles/profiles_1d/electrons/temperature", data_type="FLT_1D"
            )
        )
        assert q.eligible

    def test_struct_array_not_skipped_as_string(self) -> None:
        """STRUCT_ARRAY/STRUCTURE begin 'STR' but are signal containers, not
        string leaves — S0 matches 'STR_' only, so they pass the qualifier."""
        for dt in ("STRUCT_ARRAY", "STRUCTURE"):
            q = qualify_dd(_candidate("magnetics/ip", data_type=dt))
            assert q.eligible, f"{dt} wrongly skipped: {q.reason_code}"

    def test_empty_data_type_passes(self) -> None:
        q = qualify_dd(
            _candidate("core_profiles/profiles_1d/electrons/temperature", data_type="")
        )
        assert q.eligible


# ============================================================================
# S5: Mixed units
# ============================================================================


class TestS5MixedUnits:
    """S5: mixed units → ineligible."""

    def test_mixed_unit_rejected(self) -> None:
        q = qualify_dd(_candidate("some/path/value", unit="mixed"))
        assert not q.eligible
        assert q.reason_code == "dd_unit_mixed_non_standard"

    def test_normal_unit_passes(self) -> None:
        q = qualify_dd(_candidate("some/path/value", unit="Pa"))
        assert q.eligible


# ============================================================================
# S6: Unparseable units
# ============================================================================


class TestS6UnparseableUnits:
    """S6: units that can't be parsed as valid SI → ineligible."""

    def test_unit_with_whitespace(self) -> None:
        q = qualify_dd(_candidate("some/path/value", unit="kg m"))
        assert not q.eligible
        assert q.reason_code == "dd_unit_unresolvable"

    def test_dimensionless_passes(self) -> None:
        q = qualify_dd(_candidate("some/path/value", unit="-"))
        assert q.eligible

    def test_empty_unit_passes(self) -> None:
        """Empty unit is valid (dimensionless quantity)."""
        q = qualify_dd(_candidate("some/path/value", unit=""))
        assert q.eligible


# ============================================================================
# S7: Temporal coordinate arrays
# ============================================================================


class TestS7TemporalCoordinates:
    """S7: a "time" that names no physical time is a source of the shared name.

    A time base is the coordinate its sibling data are sampled on, whatever
    its depth or data type: the DD writes a per-slice coordinate as a scalar
    and a whole-pulse axis as an array, and both index sibling values. Every
    such path is settled onto one shared identity rather than composed, so a
    single name states all of them. A time whose documentation or description
    names an event time or a duration is a physical quantity and passes.
    """

    @pytest.mark.parametrize(
        "path",
        [
            "equilibrium/time_slice/time",
            "magnetics/ip/time",
            "magnetics/bpol_probe/field/time",
            "pf_active/circuit/current/time",
            "bolometer/camera/channel/power/time",
        ],
    )
    def test_nested_time_base_assigned(self, path: str) -> None:
        """A nested time base is settled onto the shared time name."""
        c = _candidate(path, data_type="FLT_1D", unit="s")
        # Simulate node_category=coordinate via the raw row
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.status == QualificationStatus.assigned
        assert q.assigned_name == SHARED_TIME_BASE_NAME
        assert not q.eligible

    def test_nested_time_quantity_documentation_eligible(self) -> None:
        """An array whose documentation names an event time is a quantity."""
        c = _candidate(
            "langmuir_probes/reciprocating/plunge/time",
            data_type="FLT_0D",
            unit="s",
            documentation="Time of maximum penetration of the probe during a given plunge",
        )
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.eligible

    @pytest.mark.parametrize(
        "path",
        [
            "core_profiles/statistics/time",
            "breeding_blanket/time_slice/time",
            "camera_ir/channel/camera/frame/time",
        ],
    )
    def test_nested_scalar_time_base_assigned(self, path: str) -> None:
        """A nested scalar is still the axis its sibling data is sampled on."""
        c = _candidate(
            path,
            data_type="FLT_0D",
            unit="s",
            description="Time base for time slice.",
            documentation="Time",
        )
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.status == QualificationStatus.assigned
        assert q.assigned_name == SHARED_TIME_BASE_NAME

    def test_nested_scalar_time_quantity_eligible(self) -> None:
        """A scalar whose documentation names an event time is a quantity."""
        c = _candidate(
            "equilibrium/time_slice/global_quantities/time_of_current_quench",
            data_type="FLT_0D",
            unit="s",
            documentation="Time at which the plasma current reaches zero",
        )
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.eligible

    @pytest.mark.parametrize(
        "documentation",
        [
            "Time base over the discharge duration",
            "Time of the acquisition window",
            "Time axis spanning the pulse duration",
            "Time interval sampled during the discharge duration",
            "Time coordinates stored for the whole discharge duration",
        ],
    )
    def test_time_word_in_an_axis_description_stays_dropped(
        self, documentation: str
    ) -> None:
        """A duration word does not turn a described time base into a quantity."""
        c = _candidate(
            "thomson_scattering/channel/line_of_sight/time",
            data_type="FLT_1D",
            unit="s",
            documentation=documentation,
            description="Time base for the measurement.",
        )
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.status == QualificationStatus.assigned
        assert q.assigned_name == SHARED_TIME_BASE_NAME

    @pytest.mark.parametrize(
        "documentation",
        [
            "Time of the current quench",
            "Confinement time of the plasma",
            "Energy confinement time",
            "Pulse duration",
            "Thermal quench time",
        ],
    )
    def test_physical_time_still_passes(self, documentation: str) -> None:
        """An event time or a duration named by the record is a quantity."""
        c = _candidate(
            "equilibrium/time_slice/global_quantities/time",
            data_type="FLT_0D",
            unit="s",
            documentation=documentation,
            description="Physical time.",
        )
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.eligible


class TestTemporalLeafUnderAnotherSpelling:
    """A temporal leaf names the coordinate when its own record names a set."""

    @pytest.mark.parametrize(
        ("path", "data_type", "documentation"),
        [
            (
                "distribution_sources/source/markers/orbit_integrals_instant/time_orbit",
                "FLT_1D",
                "Time array along the markers last orbit",
            ),
            (
                "ntms/time_slice/mode/detailed_evolution/time_detailed",
                "FLT_1D",
                "Time array used to describe the detailed evolution of the NTM",
            ),
            (
                "langmuir_probes/reciprocating/plunge/time_within_plunge",
                "FLT_1D",
                "Time vector for describing the dynamics within the plunge",
            ),
            (
                "refractometer/channel/bandwidth/time_detector",
                "FLT_2D",
                "High sampling timebase of the IQ-detector signal measurements",
            ),
            (
                "real_time_data/topic/time_stamp",
                "FLT_1D",
                "Time of creation for all signals belonging to this topic. "
                "A set of time stamps can be recorded if needed",
            ),
        ],
    )
    def test_coordinate_named_by_its_record_is_assigned(
        self, path: str, data_type: str, documentation: str
    ) -> None:
        c = _candidate(path, data_type=data_type, unit="s", documentation=documentation)
        q = qualify_dd(c)
        assert q.status == QualificationStatus.assigned
        assert q.assigned_name == SHARED_TIME_BASE_NAME

    @pytest.mark.parametrize(
        ("path", "data_type", "documentation"),
        [
            ("pulse_schedule/event/time_stamp", "FLT_0D", "Time stamp of this event"),
            (
                "spi/injector/optical_pellet_diagnostic/time_arrival",
                "FLT_1D",
                "Arrival time at the optical pellet diagnostic, for each object",
            ),
            (
                "summary/simulation/time_end",
                "FLT_0D",
                "Stop time (relative to the beginning of the pulse)",
            ),
            (
                "core_profiles/profiles_1d/zeff_fit/time_measurement_width",
                "FLT_1D",
                "In case the measurements are averaged over a time interval, "
                "this node is the full width of this time interval",
            ),
        ],
    )
    def test_instant_or_length_stays_a_quantity(
        self, path: str, data_type: str, documentation: str
    ) -> None:
        c = _candidate(path, data_type=data_type, unit="s", documentation=documentation)
        q = qualify_dd(c)
        assert not q.assigned_name
        assert q.eligible

    def test_slice_selected_from_another_records_array_is_a_quantity(self) -> None:
        """The array belongs to the other record; this one reports instants."""
        c = _candidate(
            "equilibrium/time_slice/constraints/ip/time_measurement",
            data_type="FLT_0D",
            unit="s",
            documentation=(
                "Exact time slice used from the time array of the measurement "
                "source data."
            ),
        )
        q = qualify_dd(c)
        assert not q.assigned_name
        assert q.eligible

    def test_phrase_letters_inside_a_word_do_not_count(self) -> None:
        """The phrase "time of" is not found inside "time offset"."""
        c = _candidate(
            "magnetics/bpol_probe/field/time",
            data_type="FLT_0D",
            unit="s",
            documentation="Time offset of the sample window",
            description="Time base.",
        )
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.status == QualificationStatus.assigned

    @pytest.mark.parametrize(
        "path",
        [
            "magnetics/time",
            "equilibrium/time",
            "barometry/time",
            "pf_active/time",
        ],
    )
    def test_top_level_time_base_assigned(self, path: str) -> None:
        """Top-level <ids>/time is the IDS time coordinate, not a new quantity."""
        c = _candidate(path, data_type="FLT_1D", unit="s")
        c.metadata["node_category"] = "coordinate"
        q = qualify_dd(c)
        assert q.status == QualificationStatus.assigned, (
            f"{path} is the time coordinate its IDS data are sampled on"
        )
        assert q.assigned_name == SHARED_TIME_BASE_NAME

    def test_time_quantity_ignores_node_category(self) -> None:
        """A record naming a physical time is a quantity whatever its category.

        summary/disruption/time states the time of the disruption, so it is a
        measured time rather than an axis, although its path leaf is "time".
        """
        c = _candidate(
            "summary/disruption/time",
            data_type="FLT_0D",
            unit="s",
            documentation="Time of the disruption",
        )
        c.metadata["node_category"] = "quantity"
        q = qualify_dd(c)
        assert q.eligible


# ============================================================================
# S8: Local coordinate frame unit vectors
# ============================================================================


class TestS8UnitVectors:
    """S8: unit-vector components are geometric quantities and pass."""

    def test_unit_vector_component_eligible(self) -> None:
        q = qualify_dd(
            _candidate(
                "bolometer/channel/line_of_sight/x1_unit_vector/r",
                unit="-",
                data_type="FLT_0D",
            )
        )
        assert q.eligible

    def test_non_unit_vector_geometry_eligible(self) -> None:
        """Normal line_of_sight geometry is eligible."""
        q = qualify_dd(
            _candidate(
                "bolometer/channel/line_of_sight/first_point/r",
                unit="m",
                data_type="FLT_0D",
            )
        )
        assert q.eligible


# ============================================================================
# S9: GGD structural metadata (grid_ggd subtree)
# ============================================================================


class TestS9GGDMetadata:
    """S9: grid_ggd subtree → skip."""

    def test_grid_ggd_subtree_skipped(self) -> None:
        q = qualify_dd(
            _candidate(
                "edge_profiles/grid_ggd/grid_subset/dimension",
                unit="-",
                data_type="INT_0D",
            )
        )
        assert not q.eligible
        assert q.reason_code == "ggd_structural_metadata"

    def test_ggd_physics_value_eligible(self) -> None:
        """Physics values inside ggd/* (not grid_ggd/) are eligible."""
        q = qualify_dd(
            _candidate(
                "edge_profiles/ggd/electrons/temperature",
                unit="eV",
                data_type="FLT_1D",
            )
        )
        assert q.eligible


# ============================================================================
# S10: GGD grid back-reference indices
# ============================================================================


class TestS10GGDBackReferences:
    """S10: grid_index/grid_subset_index inside ggd paths → skip."""

    def test_grid_index_skipped(self) -> None:
        q = qualify_dd(
            _candidate(
                "edge_profiles/ggd/a_field/grid_index",
                unit="-",
                data_type="INT_0D",
            )
        )
        assert not q.eligible
        assert q.reason_code == "ggd_structural_metadata"

    def test_grid_subset_index_skipped(self) -> None:
        q = qualify_dd(
            _candidate(
                "edge_profiles/ggd/j_total/grid_subset_index",
                unit="-",
                data_type="INT_0D",
            )
        )
        assert not q.eligible
        assert q.reason_code == "ggd_structural_metadata"


# ============================================================================
# S11: Configuration flags
# ============================================================================


class TestS11ConfigurationFlags:
    """S11: boolean configuration flags → not_physical."""

    def test_flag_with_documentation(self) -> None:
        q = qualify_dd(
            _candidate(
                "gyrokinetics/wavevector/eigenmode/initial_value_run",
                unit="-",
                data_type="INT_0D",
                documentation="Flag = 1 if initial-value run; 0 if eigenvalue run",
            )
        )
        assert not q.eligible
        assert q.reason_code == "configuration_flag"
        assert q.status == QualificationStatus.not_physical_quantity

    def test_flag_zero_one_documentation(self) -> None:
        q = qualify_dd(
            _candidate(
                "some_ids/some_path/use_exact_boundary",
                unit="",
                data_type="INT_0D",
                documentation="1 if exact boundary is used, 0 if not",
            )
        )
        assert not q.eligible
        assert q.reason_code == "configuration_flag"

    def test_int_with_units_eligible(self) -> None:
        """INT_0D with real units is not a config flag."""
        q = qualify_dd(
            _candidate(
                "magnetics/bpol_probe/turns",
                unit="-",
                data_type="INT_0D",
                documentation="Number of turns in the coil",
            )
        )
        assert q.eligible

    def test_int_with_no_flag_docs_eligible(self) -> None:
        """INT_0D without flag-style docs is eligible."""
        q = qualify_dd(
            _candidate(
                "equilibrium/time_slice/boundary/type",
                unit="-",
                data_type="INT_0D",
                documentation="Index for the type of plasma boundary shape",
            )
        )
        assert q.eligible


# ============================================================================
# Semantic judgment is delegated to compose, not made by the qualifier
# ============================================================================


class TestSemanticJudgmentDeferredToCompose:
    """Structurally sound paths reach compose even if their value is arguable.

    Whether a generic cross-section dimension or a boolean constraint selector
    deserves a standard name is a semantic call that needs enriched context, so
    the compose step makes it at runtime. A structural qualifier that guessed
    here would drop the path before any context existed.
    """

    @pytest.mark.parametrize(
        "path",
        [
            # Generic cross-section geometry
            "pf_active/coil/element/geometry/oblique/alpha",
            "pf_active/coil/element/geometry/rectangle/height",
            "pf_active/coil/element/geometry/annulus/radius_inner",
            "pf_passive/loop/element/geometry/oblique/alpha",
            "ic_antennas/antenna/module/strap/geometry/oblique/alpha",
            # Boolean constraint selectors
            "equilibrium/time_slice/constraints/flux_loop/exact",
            "equilibrium/time_slice/constraints/bpol_probe/exact",
            # Control system parameters
            "pf_active/coil/force_self_per_unit_length",
            "pf_active/coil/force_other_per_unit_length",
        ],
    )
    def test_structurally_sound_path_is_eligible(self, path: str) -> None:
        q = qualify_dd(_candidate(path))
        assert q.eligible, (
            f"{path} should be eligible — semantic quality judgment "
            "is delegated to LLM compose, not the qualifier."
        )


# ============================================================================
# Qualification result invariants
# ============================================================================


class TestQualificationInvariants:
    """Invariants that all qualification results must satisfy."""

    def test_eligible_has_no_reason(self) -> None:
        q = qualify_dd(_candidate("equilibrium/time_slice/profiles_1d/psi"))
        assert q.eligible
        assert q.reason_code == ""
        assert q.reason_detail == ""

    def test_ineligible_has_reason(self) -> None:
        q = qualify_dd(_candidate("core_instant_changes/vacuum_toroidal_field/b0"))
        assert not q.eligible
        assert q.reason_code != ""
        assert q.reason_detail != ""

    def test_status_is_enum(self) -> None:
        q = qualify_dd(_candidate("equilibrium/time_slice/profiles_1d/psi"))
        assert isinstance(q.status, QualificationStatus)


# ============================================================================
# SourceCandidate factory
# ============================================================================


class TestSourceCandidateFactory:
    """Test SourceCandidate.from_dd_row()."""

    def test_from_dd_row_basic(self) -> None:
        row = {
            "path": "equilibrium/time_slice/profiles_1d/psi",
            "data_type": "FLT_1D",
            "unit": "Wb",
            "description": "Poloidal flux",
            "documentation": "Full poloidal magnetic flux.",
        }
        c = SourceCandidate.from_dd_row(row)
        assert c.source_id == "equilibrium/time_slice/profiles_1d/psi"
        assert c.source_kind == "dd"
        assert c.unit == "Wb"
        assert c.hierarchy == ("equilibrium", "time_slice", "profiles_1d", "psi")
        assert c.metadata["ids_name"] == "equilibrium"
        assert c.raw is row

    def test_from_dd_row_missing_fields(self) -> None:
        """Missing fields default to empty strings."""
        c = SourceCandidate.from_dd_row({"path": "some/path"})
        assert c.unit == ""
        assert c.description == ""
        assert c.value_type == ""

    def test_from_signal_row(self) -> None:
        row = {
            "signal_id": "ip/measured",
            "description": "Plasma current",
            "units": "A",
            "physics_domain": "magnetics",
            "diagnostic": "magnetics",
            "facility": "tcv",
        }
        c = SourceCandidate.from_signal_row(row)
        assert c.source_id == "ip/measured"
        assert c.source_kind == "signals"
        assert c.unit == "A"
        assert c.metadata["facility"] == "tcv"
