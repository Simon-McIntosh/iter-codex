"""One quantity, one name."""

from iter_codex.standard_names.name_consistency import (
    STRUCTURAL_LEAVES,
    adopt_for_run,
    adopt_one_spelling,
    group_quantities,
    quantity_key,
)


def test_a_state_quantity_is_one_key_within_its_population():
    edge = "edge_profiles/profiles_1d/ion/state/vibrational_level"
    core = "core_profiles/profiles_2d/neutral/state/vibrational_level"
    source = "edge_sources/source/species/ion/state/vibrational_level"
    assert quantity_key(edge, "1") == quantity_key(source, "1")
    assert quantity_key(edge, "1") != quantity_key(core, "1")
    assert quantity_key(edge, "1") == ("vibrational_level", "1", "", "ion")


def test_a_coordinate_keeps_its_owner_in_the_key():
    coil = "pf_active/coil/element/geometry/oblique/r"
    straps = "ic_antennas/antenna/module/strap/geometry/oblique/r"
    assert quantity_key(coil) != quantity_key(straps)
    assert "r" in STRUCTURAL_LEAVES


def test_a_placeholder_keeps_its_owner_in_the_key():
    ec = "summary/heating_current_drive/ec/position/value"
    ic = "summary/heating_current_drive/ic/position/value"
    assert quantity_key(ec) != quantity_key(ic)


def test_hostile_paths_do_not_collide():
    assert quantity_key("") == ("", None, None, None)
    assert quantity_key("time", "s") == ("time", "s", "", None)
    assert quantity_key("a/x/position/value", "1") != quantity_key(
        "b/y/position/value", "1"
    )


def test_the_same_leaf_in_one_dimension_is_one_quantity():
    density = "pellet/species/density"
    assert quantity_key(density, "m^-3") == quantity_key(
        "distributions/distribution/species/density", "m^-3"
    )
    assert quantity_key(density, "m^-3") != quantity_key(
        "distributions/distribution/species/density", "m^-2"
    )
    assert quantity_key(density, "m^-3") != quantity_key(
        "core_profiles/profiles_1d/ion/density", "m^-3"
    )


def test_each_population_adopts_its_own_spelling():
    ion_short = "plasma_profiles/profiles_1d/ion/state/vibrational_level"
    ion_long = "edge_profiles/profiles_1d/ion/state/vibrational_level"
    neutral_short = "core_profiles/profiles_1d/neutral/state/vibrational_level"
    neutral_long = "edge_profiles/profiles_1d/neutral/state/vibrational_level"
    entries = {
        ion_short: {"name": "vibrational_level", "unit": "1", "probability": 0.1},
        ion_long: {
            "name": "ion_state_vibrational_level",
            "unit": "1",
            "probability": 0.2,
        },
        neutral_short: {"name": "vibrational_level", "unit": "1", "probability": 0.1},
        neutral_long: {
            "name": "neutral_state_vibrational_level",
            "unit": "1",
            "probability": 0.2,
        },
    }
    names, changes = adopt_one_spelling(entries)
    assert names[ion_short] == names[ion_long] == "ion_state_vibrational_level"
    assert (
        names[neutral_short] == names[neutral_long] == "neutral_state_vibrational_level"
    )
    assert len(changes) == 2


def test_a_population_prefers_the_shortest_spelling_that_states_it():
    entries = {
        "a/ion/state/vibrational_level": {
            "name": "ion_charge_state_vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
        "b/ion/state/vibrational_level": {
            "name": "ion_state_vibrational_level",
            "unit": "1",
            "probability": 0.4,
        },
    }
    names, _changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"ion_state_vibrational_level"}


def test_a_population_keeps_a_short_spelling_when_none_states_it():
    entries = {
        "a/ion/state/vibrational_level": {
            "name": "vibrational_level",
            "unit": "1",
            "probability": 0.3,
        },
        "b/ion/state/vibrational_level": {
            "name": "state_vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
    }
    names, _changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"vibrational_level"}


def test_the_shortest_spelling_wins_even_when_a_longer_one_was_produced_more():
    entries = {
        "a/ion/state/vibrational_level": {
            "name": "ion_state_vibrational_level",
            "unit": "1",
            "probability": 0.3,
        },
        "b/ion/state/vibrational_level": {
            "name": "ion_charge_state_vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
        "c/ion/state/vibrational_level": {
            "name": "ion_charge_state_vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
    }
    names, _changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"ion_state_vibrational_level"}


def test_equal_length_spellings_keep_the_one_the_reader_ranked_lower():
    entries = {
        "a/ion/state/vibrational_level": {
            "name": "ion_vibrational_level",
            "unit": "1",
            "probability": 0.4,
        },
        "b/ion/state/vibrational_level": {
            "name": "ion_vibrational_number",
            "unit": "1",
            "probability": 0.2,
        },
    }
    names, _changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"ion_vibrational_number"}


def test_a_quantity_carried_once_keeps_its_name():
    entries = {
        "equilibrium/time_slice/profiles_2d/psi": {
            "name": "poloidal_flux",
            "unit": "Wb",
            "probability": 0.4,
        }
    }
    names, changes = adopt_one_spelling(entries)
    assert names["equilibrium/time_slice/profiles_2d/psi"] == "poloidal_flux"
    assert changes == []
    assert group_quantities(entries) == {}


def test_property_leaves_keep_the_object_that_carries_them():
    paths = [
        "pellets/latency",
        "spi/latency",
        "gas_injection/latency",
        "pf_active/latency",
    ]
    keys = {path: quantity_key(path, "s") for path in paths}
    assert len(set(keys.values())) == 4
    assert all(key[0] for key in keys.values())


def test_a_stokes_component_is_not_shared_across_the_measured_states():
    output = "focs/stokes_output/s0"
    initial = "focs/stokes_initial/s0"
    assert quantity_key(output, "1") != quantity_key(initial, "1")


def test_moment_orders_are_different_quantities():
    zero = (
        "gyrokinetics_local/linear/wavevector/eigenmode/"
        "moments_norm_gyrocenter_bessel_0/v_perpendicular_square_energy"
    )
    one = zero.replace("bessel_0", "bessel_1")
    assert quantity_key(zero, "1") != quantity_key(one, "1")


def test_a_decomposed_part_keeps_the_species_it_belongs_to():
    ion = "core_sources/source/profiles_1d/ion/state/energy_decomposed/explicit_part"
    electron = (
        "core_sources/source/profiles_1d/electrons/energy_decomposed/explicit_part"
    )
    assert quantity_key(ion, "W.m^-3") != quantity_key(electron, "W.m^-3")


def test_a_species_in_a_compound_segment_is_not_a_species():
    cyclotron = "ec_launchers/beam/ion_cyclotron/power"
    plain = "ec_launchers/beam/power"
    assert quantity_key(cyclotron, "W") == quantity_key(plain, "W")


def test_a_metric_tensor_keeps_its_locus():
    vacuum = (
        "mhd_linear/time_slice/toroidal_mode/vacuum/"
        "coordinate_system/tensor_contravariant"
    )
    plasma = (
        "mhd_linear/time_slice/toroidal_mode/coordinate_system/tensor_contravariant"
    )
    assert quantity_key(vacuum) != quantity_key(plasma)


def test_adoption_leaves_the_four_latencies_and_the_stokes_components_alone():
    entries = {
        "pellets/latency": {
            "name": "upper_bound_delay_of_pellet_injector",
            "unit": "s",
        },
        "spi/latency": {
            "name": "upper_bound_delay_of_shatter_cone",
            "unit": "s",
        },
        "gas_injection/latency": {
            "name": "upper_bound_delay_of_valve",
            "unit": "s",
        },
        "pf_active/latency": {
            "name": "upper_bound_delay_of_plant_subsystem",
            "unit": "s",
        },
        "focs/stokes_output/s0": {
            "name": "s0_final_stokes_parameter_normalized_of_fiber_optic_current_sensor",
            "unit": "1",
        },
        "focs/stokes_initial/s0": {
            "name": "s0_initial_stokes_parameter_normalized_of_fiber_optic_current_sensor",
            "unit": "1",
        },
    }
    names, changes = adopt_one_spelling(entries)
    assert changes == []
    assert names == {path: entry["name"] for path, entry in entries.items()}


def test_adoption_is_off_until_a_run_asks_for_it(monkeypatch):
    monkeypatch.delenv("ITER_CODEX_SN_NAME_ADOPTION", raising=False)
    entries = {
        "a/ion/state/vibrational_level": {"name": "vibrational_level", "unit": "1"},
        "b/ion/state/vibrational_level": {
            "name": "ion_state_vibrational_level",
            "unit": "1",
        },
    }
    names, changes = adopt_for_run(entries)
    assert changes == []
    assert names["a/ion/state/vibrational_level"] == "vibrational_level"
