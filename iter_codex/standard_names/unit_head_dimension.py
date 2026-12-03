"""Judge a standard name's unit against the dimension of its head quantity.

The head quantity is the one the name states: the part of the name before the
first qualifying clause (``_due_to_``, ``_at_``, ``_of_``, ``_with_respect_to_``
and the rest), with compound heads (``torque_density`` before ``density``)
taking precedence. A wrapper head — ``maximum_of_…``, ``total_…`` — names how
a quantity is reduced rather than which quantity it is, so the wrapper is
stripped and the remainder judged. A trailing dimensionless modifier is
stripped the same way: a Bessel-weighted moment of a pressure is still a
pressure, and the Bessel weight carries no dimension.

The expected units come from the committed records rather than from physics
computed here: the spellings and exceptions in
``iter_codex/standard_names/config/unit_overrides.yaml``, the quantity
expectations in :data:`iter_codex.standard_names.audits._NAME_TOKEN_UNIT_EXPECTATIONS`,
and the settled-term readings that a neutron flux counts neutrons, that a
magnetization is a moment per unit volume, and that a spectral density is per
unit frequency.

A unit is judged by dimension, so a spelling the record accepts for the same
dimension passes: ``eV`` for a kinetic temperature, ``Hz`` for a frequency and
``kg.m^-1.s^-2`` for a torque density all agree with their quantity. A name
stating a normalized quantity is dimensionless whatever its head word says,
which is the same reading the settled terms give a unit of one. Only a unit
whose dimension differs from the quantity's is flagged, and a quantity this
module holds no rule for is not judged at all.
"""

from __future__ import annotations

import re

from iter_codex.standard_names import unit_audit
from iter_codex.standard_names.unit_audit import QUANTITY_HEADS, unit_dimension

# Heads that name a reduction of a technical quantity rather than the quantity.
_WRAPPER_HEADS = frozenset(
    {
        "average",
        "maximum",
        "mean",
        "median",
        "minimum",
        "peak",
        "sum",
        "total",
        "value",
    }
)

# Trailing words that modify a quantity without changing its dimension.
_MODIFIER_TAILS = ("amplitude", "real_part", "imaginary_part")

# A Bessel index names a weighting applied to the quantity, not a quantity.
_BESSEL_TAIL = re.compile(r"_bessel_[0-9]+$")

# Words that state a normalized (dimensionless) quantity.
_NORMALIZED_WORDS = frozenset({"normalized", "normalised"})

# Quantity phrase → the units the committed record accepts for it. Longest
# phrase first, so ``momentum_flux`` is read before ``flux`` and
# ``torque_density`` before ``torque``. A phrase matches the head when the head
# equals it or ends with ``_<phrase>``.
_EXPECTED_UNITS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Compound heads whose unit is not the unit of their last word.
    ("volumetric_angular_momentum", ("kg.m^-1.s^-1",)),
    ("torque_density", ("N.m^-2",)),
    ("momentum_flux", ("kg.m^-1.s^-2",)),
    ("angular_momentum", ("kg.m^2.s^-1",)),
    ("magnetic_vector_potential", ("T.m",)),
    ("vector_potential", ("T.m",)),
    ("unit_vector", ("1",)),
    ("magnetic_flux", ("Wb",)),
    ("flux_coordinate", ("m",)),
    ("current_density", ("A.m^-2",)),
    ("power_density", ("W.m^-3",)),
    ("energy_density", ("J.m^-3",)),
    ("neutron_flux", ("m^-2.s^-1",)),
    ("particle_flux", ("m^-2.s^-1", "s^-1")),
    ("energy_flux", ("W.m^-2",)),
    ("heat_flux", ("W.m^-2",)),
    ("spectral_power", ("W.s",)),
    ("magnetization", ("A.m^-1",)),
    ("source_rate", ("s^-1", "Hz", "m^-3.s^-1")),
    ("flow_rate", ()),  # states no dimension of its own: the unit of what flows
    ("diffusion_coefficient", ("m^2.s^-1",)),
    ("mass_diffusivity", ("m^2.s^-1",)),
    ("thermal_diffusivity", ("m^2.s^-1",)),
    ("diffusivity", ("m^2.s^-1",)),
    ("magnetic_field", ("T",)),
    ("angular_width", ("rad",)),
    ("angular_velocity", ("rad.s^-1",)),
    ("angular_frequency", ("rad.s^-1",)),
    ("toroidal_coordinate", ("rad",)),
    ("poloidal_coordinate", ("rad",)),
    ("radial_coordinate", ("m",)),
    ("vertical_coordinate", ("m",)),
    ("horizontal_coordinate", ("m",)),
    # Single-word heads.
    ("torque", ("N.m",)),
    ("pressure", ("Pa",)),
    ("temperature", ("K", "eV")),
    ("frequency", ("Hz", "s^-1", "rad.s^-1")),
    ("voltage", ("V",)),
    ("potential", ("V",)),
    ("current", ("A",)),
    ("charge", ("C",)),
    ("velocity", ("m.s^-1",)),
    ("speed", ("m.s^-1",)),
    ("density", ("m^-3",)),
    ("energy", ("J", "eV")),
    ("power", ("W",)),
    ("momentum", ("kg.m.s^-1",)),
    ("mass", ("kg", "u")),
    ("area", ("m^2",)),
    ("volume", ("m^3",)),
    ("length", ("m",)),
    ("width", ("m",)),
    ("height", ("m",)),
    ("thickness", ("m",)),
    ("radius", ("m",)),
    ("outline", ("m",)),
    ("wavelength", ("m",)),
    ("distance", ("m",)),
    ("angle", ("rad",)),
    ("phase", ("rad",)),
    ("time", ("s",)),
    ("duration", ("s",)),
    ("period", ("s",)),
    ("rate", ("s^-1", "Hz")),
    ("count", ("1",)),
    ("multiplicity", ("1",)),
    ("fraction", ("1",)),
    ("coefficient", ("1",)),
    ("efficiency", ("1",)),
    ("factor", ("1",)),
    ("squareness", ("1",)),
    ("triangularity", ("1",)),
    ("elongation", ("1",)),
    ("refractive_index", ("1",)),
    ("conductivity", ("S.m^-1",)),
    ("resistivity", ("ohm.m",)),
)


def _clause(name: str) -> str:
    """The part of *name* before its first qualifying clause.

    The cut is at the earliest qualifier in the string, which is the reading
    of "the first qualifying clause"; the marker list itself is the one owned
    by :mod:`iter_codex.standard_names.unit_audit`, so the two readings cannot
    drift apart.
    """
    lowered = (name or "").lower()
    cut = len(lowered)
    for marker in unit_audit._QUALIFIER_MARKERS:
        index = lowered.find(marker)
        if 0 < index < cut:
            cut = index
    return lowered[:cut]


def _head_clause(name: str) -> str:
    """The head clause, reduced to its compound head when it ends with one."""
    head = _clause(name)
    for compound in QUANTITY_HEADS:
        if head == compound or head.endswith("_" + compound):
            return compound
    return head


def _is_normalized(name: str) -> bool:
    """Whether the head clause states a normalized quantity."""
    return bool(set(_clause(name).split("_")) & _NORMALIZED_WORDS)


def _strip_modifiers(head: str) -> str:
    """Remove a trailing dimensionless modifier from *head*."""
    for _ in range(4):
        stripped = _BESSEL_TAIL.sub("", head)
        for tail in _MODIFIER_TAILS:
            if stripped == tail:
                stripped = ""
            elif stripped.endswith(f"_{tail}"):
                stripped = stripped[: -len(tail) - 1]
        if stripped == head:
            return head
        head = stripped
    return head


def _head_phrase(name: str) -> str:
    """The head quantity of *name*, with wrappers reduced to what they reduce."""
    head = _head_clause(name)
    seen: set[str] = set()
    while head and head not in seen:
        seen.add(head)
        stripped = _strip_modifiers(head)
        if stripped != head:
            head = stripped
            continue
        if head in _WRAPPER_HEADS:
            lowered = (name or "").lower()
            index = lowered.find("_of_")
            if index < 0:
                return ""
            head = _head_clause(lowered[index + 4 :])
            continue
        return head
    return ""


def expected_units(name: str) -> tuple[str, ...] | None:
    """The units the record accepts for the quantity *name* states."""
    if _is_normalized(name):
        return ("1",)
    head = _head_phrase(name)
    if not head:
        return None
    for phrase, units in _EXPECTED_UNITS:
        if head == phrase or head.endswith(f"_{phrase}"):
            return units or None
    return None


def judgement(name: str, unit: str) -> str:
    """Classify *name* and *unit* as ``flag``, ``accept`` or ``unknown``.

    ``accept`` means the record holds a rule for the head quantity and the
    declared unit carries its dimension; ``flag`` means it holds one and the
    dimension differs; ``unknown`` means the record holds no rule, or the unit
    does not parse, so this check has nothing to say.
    """
    units = expected_units(name)
    if not units:
        return "unknown"
    declared = unit_dimension(unit or "")
    if declared is None:
        return "unknown"
    if declared in {unit_dimension(candidate) for candidate in units}:
        return "accept"
    return "flag"


def check_name_unit(name: str, unit: str) -> tuple[bool, str | None]:
    """Return whether *unit* is dimensionally wrong for the quantity *name* states.

    The second element is the first expected unit when the check flags a
    defect, and ``None`` otherwise. A name the record holds no rule for, or a
    unit that does not parse, is not flagged: the check reports what it can
    establish from the name and the unit alone.
    """
    verdict = judgement(name, unit)
    if verdict != "flag":
        return False, None
    units = expected_units(name)
    return True, units[0] if units else None
