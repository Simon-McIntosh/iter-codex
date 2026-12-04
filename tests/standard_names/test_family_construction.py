"""Tests for the deterministic family-construction checks.

Each test builds a family in memory from member names and definitions and asks
the checks the question they exist to answer: does every member build the
family's shared part the same way, and do the definitions open the same way.
A conforming family is returned unflagged, a planted fault is flagged on the
member that carries it, and a difference of qualifier value alone is left alone.
"""

from __future__ import annotations

from iter_codex.standard_names.family_consistency import Family, FamilyMember
from iter_codex.standard_names.family_construction import (
    check_spelling,
    check_template,
    definition_frame,
)


def family(names: list[str]) -> Family:
    return Family(
        parent="parent",
        members=tuple(
            FamilyMember(id=name, description="", documentation="", unit=None)
            for name in names
        ),
    )


def defined_family(descriptions: list[str]) -> Family:
    return Family(
        parent="parent",
        members=tuple(
            FamilyMember(
                id=f"member_{index}",
                description=description,
                documentation="",
                unit=None,
            )
            for index, description in enumerate(descriptions)
        ),
    )


# ---------------------------------------------------------------------------
# Free qualifier values are never a construction fault
# ---------------------------------------------------------------------------


def test_differing_axis_coordinates_are_not_a_fault():
    reading = check_spelling(
        family(
            [
                "derivative_of_volume_of_flux_surface_with_respect_to_"
                "poloidal_magnetic_flux_coordinate",
                "derivative_of_volume_of_flux_surface_with_respect_to_"
                "toroidal_flux_coordinate",
            ]
        )
    )

    assert not reading.flagged
    assert reading.reasons == ()
    assert reading.outliers == ()


def test_differing_axis_values_are_not_a_fault():
    reading = check_spelling(
        family(["radial_electron_heat_flux", "poloidal_electron_heat_flux"])
    )

    assert not reading.flagged


def test_differing_averaging_is_not_a_fault():
    reading = check_spelling(
        family(
            [
                "radial_electron_heat_flux",
                "volume_averaged_electron_heat_flux",
                "line_averaged_electron_heat_flux",
            ]
        )
    )

    assert not reading.flagged
    assert reading.majority_construction["members"] == [
        "line_averaged_electron_heat_flux",
        "radial_electron_heat_flux",
        "volume_averaged_electron_heat_flux",
    ]


# ---------------------------------------------------------------------------
# Each fault class is flagged
# ---------------------------------------------------------------------------


def test_ratio_beside_plain_members_is_a_structure_fault():
    reading = check_spelling(
        family(
            [
                "ion_density",
                "fast_ion_density",
                "ratio_of_ion_density_to_electron_density",
            ]
        )
    )

    assert reading.flagged
    assert "structure" in reading.reasons


def test_word_order_fault_is_flagged():
    reading = check_spelling(
        family(["parallel_electron_heat_flux", "electron_parallel_heat_flux"])
    )

    assert reading.flagged
    assert reading.reasons == ("word-order",)
    assert "electron_parallel_heat_flux" in reading.outliers


def test_connector_fault_is_flagged():
    reading = check_spelling(family(["electron_flux_at_wall", "electron_flux_of_wall"]))

    assert reading.flagged
    assert "connector" in reading.reasons
    assert "electron_flux_of_wall" in reading.outliers


def test_two_phrases_for_one_component_is_a_collision():
    reading = check_spelling(
        family(
            [
                "ion_state_particle_flux_limiter_coefficient",
                "ion_charge_state_particle_flux_limiter_coefficient",
            ]
        )
    )

    assert reading.flagged
    assert reading.reasons == ("phrase-collision",)
    phrases = reading.majority_construction["phrases"]
    assert phrases[0]["phrases"] == ["ion_charge_state", "ion_state"]
    assert phrases[0]["members"]["ion_state"] == [
        "ion_state_particle_flux_limiter_coefficient"
    ]


def test_unparseable_member_is_reported():
    reading = check_spelling(family(["ion_density", "zzz_not_a_standard_name"]))

    assert reading.flagged
    assert "unparsed" in reading.reasons
    assert reading.unparsed == ("zzz_not_a_standard_name",)
    assert "zzz_not_a_standard_name" in reading.outliers


# ---------------------------------------------------------------------------
# Definition openings
# ---------------------------------------------------------------------------


def test_definition_frame_reads_the_opening_construction():
    assert definition_frame("Ion temperature is the thermal energy per ion.") == "EQ"
    assert definition_frame("Thermal ion temperature at the plasma boundary.") == "NOM"
    assert definition_frame("Measures the average ion temperature.") == "VERB"
    assert definition_frame("") == "NONE"
    assert definition_frame(None) == "NONE"


def test_definition_frame_sets_aside_a_relative_clause():
    frame = definition_frame("The ion temperature that is measured by the diagnostic.")

    assert frame == "NOM"


def test_minority_definition_opening_is_a_template_fault():
    reading = check_template(
        defined_family(
            [
                "Ion temperature is the thermal energy per ion.",
                "Electron temperature is the electron thermal energy.",
                "Thermal ion temperature at the plasma boundary.",
            ]
        )
    )

    assert reading.flagged
    assert reading.template == "EQ"
    assert reading.outliers == ("member_2",)


def test_shared_definition_opening_is_not_a_template_fault():
    reading = check_template(
        defined_family(
            [
                "Ion temperature is the thermal energy per ion.",
                "Electron temperature is the electron thermal energy.",
            ]
        )
    )

    assert not reading.flagged
    assert reading.template == "EQ"


def test_missing_definition_is_listed_as_missing():
    reading = check_template(
        defined_family(
            [
                "Ion temperature is the thermal energy per ion.",
                "",
            ]
        )
    )

    assert reading.flagged
    assert reading.missing == ("member_1",)
    assert "member_1" in reading.outliers
