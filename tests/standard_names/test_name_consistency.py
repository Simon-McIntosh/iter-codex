"""One quantity, one name."""

from iter_codex.standard_names.name_consistency import (
    STRUCTURAL_LEAVES,
    adopt_one_spelling,
    group_quantities,
    quantity_key,
)


def test_a_quantity_shared_across_idds_has_one_key():
    edge = "edge_profiles/profiles_1d/ion/state/vibrational_level"
    core = "core_profiles/profiles_2d/neutral/state/vibrational_level"
    source = "edge_sources/source/species/ion/state/vibrational_level"
    keys = {quantity_key(path, "1") for path in (edge, core, source)}
    assert keys == {("vibrational_level", "1")}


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
    assert quantity_key("") == ("", None)
    assert quantity_key("time", "s") == ("time", "s")
    assert quantity_key("a/x/position/value", "1") != quantity_key(
        "b/y/position/value", "1"
    )


def test_the_same_leaf_in_one_dimension_is_one_quantity():
    density = "pellet/species/density"
    assert quantity_key(density, "m^-3") == quantity_key(
        "core_profiles/profiles_1d/ion/density", "m^-3"
    )
    assert quantity_key(density, "m^-3") != quantity_key(
        "core_profiles/profiles_1d/ion/density", "m^-2"
    )


def test_one_spelling_is_adopted_for_a_quantity():
    entries = {
        "edge_profiles/profiles_1d/ion/state/vibrational_level": {
            "name": "ion_state_vibrational_level",
            "unit": "1",
            "probability": 0.2,
        },
        "core_profiles/profiles_2d/neutral/state/vibrational_level": {
            "name": "vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
        "edge_sources/source/species/neutral/state/vibrational_level": {
            "name": "vibrational_level",
            "unit": "1",
            "probability": 0.3,
        },
    }
    names, changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"vibrational_level"}
    assert len(changes) == 1
    assert changes[0]["path"].endswith("ion/state/vibrational_level")
    assert changes[0]["before"] == "ion_state_vibrational_level"


def test_the_shortest_spelling_wins_even_when_a_longer_one_was_produced_more():
    entries = {
        "a/state/vibrational_level": {
            "name": "vibrational_level",
            "unit": "1",
            "probability": 0.3,
        },
        "b/state/vibrational_level": {
            "name": "ion_state_vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
        "c/state/vibrational_level": {
            "name": "ion_state_vibrational_level",
            "unit": "1",
            "probability": 0.1,
        },
    }
    names, _changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"vibrational_level"}


def test_equal_length_spellings_keep_the_one_the_reader_ranked_lower():
    entries = {
        "a/state/vibrational_level": {
            "name": "ion_vibrational_level",
            "unit": "1",
            "probability": 0.4,
        },
        "b/state/vibrational_level": {
            "name": "neutral_vibrational_level",
            "unit": "1",
            "probability": 0.2,
        },
    }
    names, _changes = adopt_one_spelling(entries)
    assert set(names.values()) == {"neutral_vibrational_level"}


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
