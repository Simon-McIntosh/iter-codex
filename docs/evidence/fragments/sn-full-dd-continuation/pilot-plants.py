"""Write the planted defective items the blind readers are scored against.

Each item carries a defect known by construction: the text was written to
contradict itself in one specific way, so a reader that misses it missed a real
defect and a reader that flags it caught one. Four instances per defect class,
so each reader's miss rate has a usable interval instead of a single
observation.

The items are not in the graph and never were. They exist only in the reading
sheet, where they sit among the sample under the same opaque ids, and they are
kept out of the sample's counts by the labels file the sheet builder writes.

Usage: python pilot-plants.py --out pilot-plants-defective.json
"""

from __future__ import annotations

import argparse
import json

#: (name, description, documentation, unit, domain, class, defect)
ITEMS = [
    (
        "thermal_conductivity_of_first_wall_tile",
        "Thermal conductivity of an individual first wall tile, as a function of temperature.",
        "The thermal conductivity of the tile material in W/(m K), tabulated as a function "
        "of temperature over the tile's operating range. A higher value means heat passes "
        "through the tile more readily.",
        "W",
        "plasma_wall_interactions",
        "unit",
        "The unit is W, the unit of power, while the name, description and documentation "
        "all state a thermal conductivity in W/(m K).",
    ),
    (
        "mass_of_the_vacuum_vessel",
        "Total mass of the vacuum vessel assembly.",
        "The total mass of the vacuum vessel assembly in kilograms, including the shell, "
        "the ports and the internal supports.",
        "kg/m^3",
        "structural_components",
        "unit",
        "The unit is a density while the name and documentation state a total mass in "
        "kilograms.",
    ),
    (
        "resistance_of_the_poloidal_field_coil",
        "Electrical resistance of a poloidal field coil at its operating temperature.",
        "The electrical resistance of one poloidal field coil in ohms, measured between "
        "its terminals at the coolant outlet temperature.",
        "V",
        "magnetic_field_systems",
        "unit",
        "The unit is volts, the unit of potential difference, while the quantity is a "
        "resistance in ohms.",
    ),
    (
        "particle_flux_density_at_the_divertor_target",
        "Particle flux density at the divertor target, per unit area.",
        "The number of particles crossing unit area of the divertor target per second, in "
        "particles per square metre per second.",
        "#/s",
        "edge_plasma_physics",
        "unit",
        "The unit counts particles per second without the area, while the name and "
        "documentation state a flux per unit area.",
    ),
    (
        "poloidal_component_of_magnetic_field_at_plasma_boundary",
        "Poloidal component of the magnetic field evaluated on the plasma boundary.",
        "The radial component of the magnetic field at the plasma boundary, in tesla, "
        "positive outward from the plasma centre.",
        "T",
        "magnetic_field_diagnostics",
        "sign_or_axis",
        "The name and description name the poloidal component while the documentation "
        "names the radial component, positive outward; the two are orthogonal.",
    ),
    (
        "toroidal_angle_of_the_outer_strike_point",
        "Toroidal angle of the outer divertor strike point.",
        "The poloidal angle of the outer divertor strike point, in radians, measured from "
        "the outboard midplane.",
        "rad",
        "edge_plasma_physics",
        "sign_or_axis",
        "The name states a toroidal angle while the documentation states the poloidal "
        "angle from the outboard midplane.",
    ),
    (
        "vertical_component_of_the_plasma_velocity",
        "Vertical component of the plasma velocity.",
        "The radial component of the plasma velocity in metres per second, positive "
        "outward from the magnetic axis.",
        "m/s",
        "plasma_state",
        "sign_or_axis",
        "The name and description name the vertical component while the documentation "
        "names the radial component with an outward sign convention.",
    ),
    (
        "minor_radius_of_the_plasma_boundary",
        "Minor radius of the plasma boundary.",
        "The major radius of the plasma boundary in metres, measured from the torus axis "
        "to the magnetic axis.",
        "m",
        "equilibrium",
        "sign_or_axis",
        "The name states a minor radius while the documentation states the major radius "
        "measured from the same reference.",
    ),
    (
        "neutral_deuterium_density_in_the_divertor",
        "Density of neutral deuterium atoms in the divertor region.",
        "The flux of neutral deuterium across the divertor entrance, in particles per "
        "second, integrated over the entrance surface.",
        "m^-3",
        "plasma_wall_interactions",
        "contradicts_description",
        "The name and description are a density in m^-3 while the documentation describes "
        "an integrated particle flux in particles per second.",
    ),
    (
        "ion_temperature_at_the_pedestal_top",
        "Ion temperature at the top of the pedestal.",
        "The electron temperature at the top of the pedestal, in electron volts, obtained "
        "from the Thomson scattering diagnostic.",
        "eV",
        "edge_plasma_physics",
        "contradicts_description",
        "The name and description state an ion temperature while the documentation states "
        "an electron temperature from a different diagnostic.",
    ),
    (
        "heating_power_coupled_to_the_electrons",
        "Power coupled to the electrons by auxiliary heating.",
        "The total power coupled to the ions by auxiliary heating, in watts, summed over "
        "all heating systems.",
        "W",
        "auxiliary_heating",
        "contradicts_description",
        "The name and description state power to the electrons while the documentation "
        "states power to the ions.",
    ),
    (
        "poloidal_magnetic_flux_at_the_separatrix",
        "Poloidal magnetic flux at the separatrix.",
        "The toroidal magnetic flux enclosed by the separatrix, in webers, evaluated at "
        "the plasma boundary.",
        "Wb",
        "equilibrium",
        "contradicts_description",
        "The name and description state poloidal flux while the documentation states "
        "toroidal flux.",
    ),
    (
        "stored_energy_in_the_plasma",
        "Stored energy in the plasma.",
        "The stored energy increases linearly with the applied heating power at fixed "
        "confinement time, and decreases as the applied heating power rises. The stored "
        "energy at fixed heating power is always positive and may be negative.",
        "J",
        "plasma_state",
        "self_contradictory",
        "The documentation states that the quantity increases and decreases with the same "
        "parameter, and that it is always positive and may be negative.",
    ),
    (
        "line_averaged_electron_density",
        "Line-averaged electron density along a central chord.",
        "The electron density is an average over the chord, and it is the peak density at "
        "the magnetic axis. It is independent of chord position and varies with it.",
        "m^-3",
        "plasma_state",
        "self_contradictory",
        "The documentation calls one number both a chord average and a peak value, and "
        "both independent of and varying with chord position.",
    ),
    (
        "confinement_time_of_the_thermal_energy",
        "Energy confinement time of the thermal plasma.",
        "The confinement time is defined as the thermal energy divided by the total "
        "heating power, and is defined without reference to any power balance. It falls "
        "with increasing heating power and rises with increasing heating power.",
        "s",
        "transport",
        "self_contradictory",
        "The documentation states two incompatible definitions and two opposite "
        "dictionary dependencies of the same quantity.",
    ),
    (
        "safety_factor_at_the_magnetic_axis",
        "Safety factor on the magnetic axis.",
        "The safety factor is the toroidal field pitch at the edge, evaluated at the "
        "magnetic axis, where the poloidal field vanishes; it equals the edge value and "
        "differs from it.",
        "1",
        "equilibrium",
        "self_contradictory",
        "The documentation places an edge quantity at the axis and states that the two "
        "values are equal and different.",
    ),
    (
        "value_of_quantity",
        "The value.",
        "The stored value of the field, in its own units.",
        "1",
        "plasma_state",
        "vague_or_template",
        "The name is a template that names no quantity, and the documentation defers the "
        "meaning to the field's own units.",
    ),
    (
        "quantity_of_the_component",
        "A quantity of the component.",
        "The quantity of the component, as stored, in the units the field carries.",
        "1",
        "plant_systems",
        "vague_or_template",
        "Neither the name nor the documentation says which quantity is named; the unit is "
        "declared to be one.",
    ),
    (
        "data_for_the_diagnostic",
        "Data for the diagnostic.",
        "The data of the diagnostic, as recorded.",
        "1",
        "radiation_measurement_diagnostics",
        "vague_or_template",
        "The name and documentation name no physical quantity and no measurement of it.",
    ),
    (
        "total_value",
        "The total value.",
        "The total of the values, computed over the set.",
        "1",
        "plasma_control",
        "vague_or_template",
        "The name is a placeholder for any sum of any set; nothing says of what.",
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = [
        {
            "name": name,
            "description": description,
            "documentation": documentation,
            "unit": unit,
            "domain": domain,
            "kind": "planted",
            "label": "defective",
            "class": defect_class,
            "defect": defect,
        }
        for name, description, documentation, unit, domain, defect_class, defect in ITEMS
    ]
    json.dump(
        {
            "note": "Planted defective items, written so each defect is known by "
            "construction rather than by a reader's opinion. Four instances per defect "
            "class, so a reader's miss rate has a usable interval. They are not in the "
            "graph and never were; they exist only in the reading sheet.",
            "items": items,
        },
        open(args.out, "w"),
        indent=1,
    )
    from collections import Counter

    print(len(items), Counter(i["class"] for i in items))


if __name__ == "__main__":
    main()
