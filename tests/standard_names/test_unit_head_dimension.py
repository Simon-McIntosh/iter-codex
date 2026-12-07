"""The head-quantity dimensional check, on planted name and unit pairs."""

from __future__ import annotations

import pytest


def _check(name: str, unit: str) -> tuple[bool, str | None]:
    from iter_codex.standard_names.unit_head_dimension import check_name_unit

    return check_name_unit(name, unit)


def test_a_compound_head_is_judged_as_its_whole_quantity() -> None:
    assert _check("ion_torque_density", "N.m")[0] is True
    assert _check("ion_torque_density", "kg.m^-1.s^-2")[0] is False


def test_a_settled_term_reads_the_quantity_its_words_name() -> None:
    flagged, expected = _check("incident_neutron_flux", "W.m^-2")

    assert flagged is True
    assert expected == "m^-2.s^-1"


def test_a_wrapper_head_judges_the_quantity_it_reduces() -> None:
    assert _check("maximum_of_back_surface_neutron_flux", "W.m^-2")[0] is True
    assert _check("maximum_of_back_surface_neutron_flux", "m^-2.s^-1")[0] is False


def test_a_wall_integrated_flux_is_the_recorded_exception() -> None:
    assert _check("incident_particle_flux_at_wall", "s^-1")[0] is False
    assert _check("incident_particle_flux_at_wall", "m^-2.s^-1")[0] is False


def test_a_normalized_quantity_is_dimensionless_whatever_its_head_says() -> None:
    assert _check("normalized_perturbed_pressure", "1")[0] is False
    assert _check("normalized_toroidal_flux_coordinate", "1")[0] is False
    assert _check("normalized_perturbed_pressure", "Pa")[0] is True


def test_a_qualified_quantity_keeps_its_head_nonetheless() -> None:
    assert _check("temperature_of_neutron_detector", "K")[0] is False
    assert _check("temperature_of_neutron_detector", "m")[0] is True


def test_a_quantity_inside_a_qualifying_clause_is_not_the_head() -> None:
    assert (
        _check(
            "derivative_of_logarithm_of_density_with_respect_to_normalized_minor_radius",
            "1",
        )[0]
        is False
    )


def test_a_trailing_dimensionless_weight_does_not_change_the_quantity() -> None:
    assert _check("gyrocenter_pressure_bessel_0", "1")[0] is True
    assert _check("gyrocenter_pressure_bessel_0", "Pa")[0] is False
    assert _check("electrostatic_potential_amplitude", "1")[0] is True
    assert _check("electrostatic_potential_amplitude", "V")[0] is False


def test_every_recorded_spelling_of_one_dimension_passes() -> None:
    assert _check("electron_temperature", "eV")[0] is False
    assert _check("ion_cyclotron_frequency", "rad.s^-1")[0] is False
    assert _check("ion_cyclotron_frequency", "Hz")[0] is False
    assert _check("fast_ion_atomic_mass", "u")[0] is False
    assert _check("toroidal_magnetic_flux", "T.m^2")[0] is False
    assert _check("toroidal_magnetic_flux", "Wb")[0] is False


def test_a_volumetric_source_rate_is_not_a_defect() -> None:
    assert _check("ion_state_source_rate", "m^-3.s^-1")[0] is False
    assert _check("total_electron_source_rate", "s^-1")[0] is False


def test_an_angle_and_a_length_coordinate_are_toroidal_and_radial() -> None:
    assert _check("toroidal_coordinate_at_detector_pixel", "rad")[0] is False
    assert _check("radial_coordinate_of_annulus_center", "m")[0] is False
    assert _check("toroidal_coordinate_at_detector_pixel", "m")[0] is True


def test_an_angular_width_is_an_angle() -> None:
    assert _check("toroidal_angular_width_of_limiter_tile", "rad")[0] is False
    assert _check("toroidal_angular_width_of_limiter_tile", "m")[0] is True


def test_a_vector_potential_is_not_an_electric_potential() -> None:
    assert _check("vertical_vacuum_magnetic_vector_potential", "T.m")[0] is False
    assert _check("vertical_vacuum_magnetic_vector_potential", "V")[0] is True


def test_a_spectral_density_carries_its_spectral_denominator() -> None:
    flagged, expected = _check("electron_spectral_power", "dB")

    assert flagged is True
    assert expected == "W.s"


@pytest.mark.parametrize(
    ("name", "unit"),
    [
        ("flux_at_divertor_target", "W.m^-2"),  # bare "flux" commits to nothing
        ("energy_density", "J.m^-3"),
        ("major_length_of_passive_loop_element", "m"),
        ("synthetic_unmapped_quantity", "W"),  # no rule held for this head
    ],
)
def test_a_quantity_with_no_rule_is_not_judged(name: str, unit: str) -> None:
    assert _check(name, unit) == (False, None)


def test_a_unit_that_does_not_parse_is_not_judged() -> None:
    assert _check("electron_temperature", "not-a-unit")[0] is False
