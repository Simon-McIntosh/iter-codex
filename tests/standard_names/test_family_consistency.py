"""Tests for the family-consistency pass.

Each test builds a family in memory and asks the pass the questions the plan
fixes in advance: a planted inconsistency of one class is flagged on the member
that carries it, a family that is already consistent is returned unchanged, and
a difference of wording alone is left alone.
"""

from __future__ import annotations

from iter_codex.standard_names.family_consistency import (
    CLASS_BY_ID,
    CLASSES,
    Family,
    FamilyMember,
    apply_repairs,
    check_family,
    head_phrase,
    parse_unit,
    render_family,
    run_family,
)


def family(parent: str, members: list[FamilyMember]) -> Family:
    return Family(parent=parent, members=tuple(members))


def member(
    name: str,
    *,
    description: str = "",
    documentation: str = "",
    unit: str | None = None,
) -> FamilyMember:
    return FamilyMember(
        id=name,
        description=description,
        documentation=documentation,
        unit=unit,
    )


def flag_cls(flags) -> list[str]:
    return [flag.cls for flag in flags]


# ---------------------------------------------------------------------------
# The class list is fixed in advance
# ---------------------------------------------------------------------------


class TestClasses:
    def test_five_classes_are_named(self):
        assert set(CLASS_BY_ID) == {
            "qualifier",
            "operator",
            "convention",
            "unit_basis",
            "naming_pattern",
        }

    def test_wording_is_not_a_class(self):
        assert not any("wording" in text for _cls, text in CLASSES)


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


class TestControls:
    def test_consistent_family_is_returned_unchanged(self):
        fam = family(
            "magnetic_field_magnitude",
            [
                member(
                    "toroidal_magnetic_field_magnitude",
                    description=(
                        "Toroidal magnitude is the strength of the toroidal "
                        "component of the local magnetic induction."
                    ),
                    unit="T",
                ),
                member(
                    "poloidal_magnetic_field_magnitude",
                    description=(
                        "Poloidal magnitude is the strength of the poloidal "
                        "component of the local magnetic induction."
                    ),
                    unit="T",
                ),
            ],
        )
        result = run_family(fam)
        assert result.flags == []
        assert result.unresolved == []
        assert result.consistent_before
        assert result.as_record()["outcome"] == "unchanged"

    def test_wording_different_in_the_same_form_is_not_flagged(self):
        fam = family(
            "magnetic_field_magnitude",
            [
                member(
                    "toroidal_magnetic_field_magnitude",
                    documentation=(
                        "Toroidal magnitude is the strength of the toroidal "
                        "component of the local magnetic induction vector."
                    ),
                    unit="T",
                ),
                member(
                    "poloidal_magnetic_field_magnitude",
                    documentation=(
                        "Poloidal magnitude is the size of that component of the "
                        "local magnetic induction which lies in the poloidal plane."
                    ),
                    unit="T",
                ),
            ],
        )
        assert check_family(fam)[0] == []

    def test_one_planted_operator_difference_is_flagged_on_that_member(self):
        fam = family(
            "quantity",
            [
                member(
                    "flux_surface_averaged_quantity_at_pedestal_top",
                    description=(
                        "Quantity averaged over a flux surface gives the mean "
                        "at the pedestal top."
                    ),
                    unit="m",
                ),
                member(
                    "flux_surface_averaged_quantity_at_magnetic_axis",
                    description=(
                        "Quantity averaged over a flux surface gives the mean at "
                        "the magnetic axis."
                    ),
                    unit="m",
                ),
                member(
                    "flux_surface_averaged_quantity_at_x_point",
                    description=(
                        "Quantity averaged over the plasma volume gives the mean "
                        "at the x-point."
                    ),
                    unit="m",
                ),
            ],
        )
        flags, _unresolved = check_family(fam)
        operator_flags = [flag for flag in flags if flag.cls == "operator"]
        assert operator_flags, "the planted operator difference was not flagged"
        flagged = {name for flag in operator_flags for name in flag.members}
        assert flagged == {"flux_surface_averaged_quantity_at_x_point"}
        assert all(
            flag.field in {"description", "documentation"} for flag in operator_flags
        )


# ---------------------------------------------------------------------------
# One test per class
# ---------------------------------------------------------------------------


class TestQualifier:
    def test_a_missing_qualifier_is_flagged_on_the_member_that_omits_it(self):
        fam = family(
            "magnetic_field",
            [
                member(
                    "radial_magnetic_field",
                    documentation=(
                        "Radial magnetic field is the signed component of the local "
                        "total magnetic induction along increasing major radius."
                    ),
                    unit="T",
                ),
                member(
                    "vertical_magnetic_field",
                    documentation=(
                        "Vertical magnetic field is the signed component of the "
                        "local total magnetic induction parallel to the axis."
                    ),
                    unit="T",
                ),
                member(
                    "poloidal_magnetic_field",
                    documentation=(
                        "Poloidal magnetic field is the signed component of the "
                        "local magnetic induction in the poloidal plane."
                    ),
                    unit="T",
                ),
            ],
        )
        flags, _ = check_family(fam)
        qualifier = [flag for flag in flags if flag.cls == "qualifier"]
        assert qualifier, "the omitted qualifier was not flagged"
        flagged = {name for flag in qualifier for name in flag.members}
        assert flagged == {"poloidal_magnetic_field"}
        assert qualifier[0].expected == (
            "the signed component of the local total magnetic induction"
        )
        assert qualifier[0].differing[0][1] == (
            "the signed component of the local magnetic induction"
        )


class TestConvention:
    def test_a_differing_sign_convention_is_flagged(self):
        fam = family(
            "radial_coordinate",
            [
                member(
                    "radial_coordinate_of_flux_surface",
                    description=(
                        "The radial coordinate is positive outward from the "
                        "toroidal symmetry axis."
                    ),
                    unit="m",
                ),
                member(
                    "radial_coordinate_of_vacuum_vessel",
                    description=(
                        "The radial coordinate is positive outward from the "
                        "toroidal symmetry axis."
                    ),
                    unit="m",
                ),
                member(
                    "radial_coordinate_of_control_surface",
                    description=(
                        "The radial coordinate is positive inward from the "
                        "toroidal symmetry axis."
                    ),
                    unit="m",
                ),
            ],
        )
        flags, _ = check_family(fam)
        convention = [flag for flag in flags if flag.cls == "convention"]
        assert convention, "the differing sign convention was not flagged"
        assert set(convention[0].members) == {"radial_coordinate_of_control_surface"}

    def test_different_named_axes_are_not_a_convention_conflict(self):
        fam = family(
            "total_current_density",
            [
                member(
                    "toroidal_total_current_density",
                    documentation=(
                        "The toroidal total current density is positive along "
                        "increasing toroidal angle."
                    ),
                    unit="A.m^-2",
                ),
                member(
                    "vertical_total_current_density",
                    documentation=(
                        "The vertical total current density is positive along "
                        "increasing vertical height. It differs from the radial "
                        "component, which resolves increasing major radius."
                    ),
                    unit="A.m^-2",
                ),
            ],
        )
        flags, unresolved = check_family(fam)
        assert [flag for flag in flags if flag.cls == "convention"] == []
        assert [item for item in unresolved if item.cls == "convention"] == []

    def test_the_same_named_axis_with_opposite_sense_is_flagged(self):
        fam = family(
            "radial_coordinate",
            [
                member(
                    "radial_coordinate_of_flux_surface",
                    documentation=(
                        "The coordinate grows along increasing major radius."
                    ),
                    unit="m",
                ),
                member(
                    "radial_coordinate_of_vacuum_vessel",
                    documentation=(
                        "The coordinate grows along increasing major radius."
                    ),
                    unit="m",
                ),
                member(
                    "radial_coordinate_of_control_surface",
                    documentation=(
                        "The coordinate grows along decreasing major radius."
                    ),
                    unit="m",
                ),
            ],
        )
        flags, _ = check_family(fam)
        convention = [flag for flag in flags if flag.cls == "convention"]
        assert convention, "the opposite sense along one axis was not flagged"
        assert set(convention[0].members) == {"radial_coordinate_of_control_surface"}


class TestUnitBasis:
    def test_a_differing_unit_scale_is_flagged(self):
        fam = family(
            "major_radius",
            [
                member("reference_major_radius", unit="m"),
                member("perturbed_major_radius", unit="cm"),
                member("flux_surface_averaged_major_radius", unit="m"),
            ],
        )
        flags, _ = check_family(fam)
        unit = [flag for flag in flags if flag.cls == "unit_basis"]
        assert unit
        assert {name for flag in unit for name in flag.members} == {
            "perturbed_major_radius"
        }
        assert unit[0].differing[0][2] == "m"

    def test_units_of_different_dimension_are_not_flagged(self):
        fam = family(
            "major_radius",
            [
                member("reference_major_radius", unit="m"),
                member("inverse_of_major_radius", unit="m^-1"),
            ],
        )
        assert [flag for flag in check_family(fam)[0] if flag.cls == "unit_basis"] == []


class TestNamingPattern:
    def test_a_spelling_break_is_flagged_on_one_member(self):
        fam = family(
            "magnetic_field",
            [
                member("radial_magnetic_field", unit="T"),
                member("toroidal_magnetic_field", unit="T"),
                member("total_toroidal_magnetic_field", unit="T"),
                member("toridal_magnetic_field", unit="T"),
            ],
        )
        flags, _ = check_family(fam)
        naming = [flag for flag in flags if flag.cls == "naming_pattern"]
        assert naming, "the spelling break was not flagged"
        assert {name for flag in naming for name in flag.members} == {
            "toridal_magnetic_field"
        }
        assert naming[0].expected == "toroidal"


# ---------------------------------------------------------------------------
# Repairs
# ---------------------------------------------------------------------------


class TestRepairs:
    def test_a_repair_changes_only_the_flagged_field_of_the_flagged_member(self):
        fam = family(
            "magnetic_field",
            [
                member(
                    "radial_magnetic_field",
                    description="Radial magnetic field is the total local field.",
                    documentation="Radial magnetic field is the signed component.",
                    unit="T",
                ),
                member(
                    "vertical_magnetic_field",
                    description="Vertical magnetic field is the local field.",
                    documentation="Vertical magnetic field is the signed component.",
                    unit="T",
                ),
                member(
                    "toroidal_magnetic_field",
                    description="Toroidal magnetic field is the total local field.",
                    documentation="Toroidal magnetic field is the signed component.",
                    unit="T",
                ),
            ],
        )
        result = run_family(fam)
        assert result.repairs, "no repair was proposed for a flagged family"
        for repair in result.repairs:
            assert repair.field in {"description", "documentation", "unit", "name"}
        after = apply_repairs(fam, result.repairs)
        by_id = {entry.id: entry for entry in after.members}
        untouched = result.family.members[0]
        assert by_id[untouched.id] == untouched

    def test_a_family_with_two_conflicting_forms_is_unresolved(self):
        fam = family(
            "major_radius",
            [
                member("reference_major_radius", unit="m"),
                member("perturbed_major_radius", unit="cm"),
            ],
        )
        result = run_family(fam)
        assert any(item.reason == "no_modal_form" for item in result.unresolved), (
            result.as_record()
        )
        assert result.as_record()["outcome"] == "unresolved"


# ---------------------------------------------------------------------------
# The record and the render
# ---------------------------------------------------------------------------


class TestRecord:
    def test_render_holds_every_field_of_every_member(self):
        fam = family(
            "major_radius",
            [
                FamilyMember(
                    id="reference_major_radius",
                    description="A radius.",
                    documentation="Documented.",
                    unit="m",
                    source_paths=(
                        "dd:equilibrium/time_slice/boundary/geometric_axis/r",
                    ),
                    source_text="Major radius of the geometric axis.",
                )
            ],
        )
        rendered = render_family(fam)
        assert "FAMILY major_radius" in rendered
        for needle in (
            "name: reference_major_radius",
            "definition: A radius.",
            "documentation: Documented.",
            "unit: m",
            "dd:equilibrium/time_slice/boundary/geometric_axis/r",
            "source text: Major radius of the geometric axis.",
        ):
            assert needle in rendered

    def test_a_record_names_the_members_read_and_the_class_counts(self):
        fam = family(
            "major_radius",
            [
                member("reference_major_radius", unit="m"),
                member("perturbed_major_radius", unit="cm"),
                member("flux_surface_averaged_major_radius", unit="m"),
            ],
        )
        record = run_family(fam).as_record()
        assert record["members_read"] == [
            "reference_major_radius",
            "perturbed_major_radius",
            "flux_surface_averaged_major_radius",
        ]
        assert record["flags_by_class"].get("unit_basis") == 1
        assert record["outcome"] in {"proposed", "unresolved"}


class TestUnits:
    def test_parse_unit_splits_dimension_from_scale(self):
        assert parse_unit("m") == ("m", 0)
        assert parse_unit("cm") == ("m", -2)
        assert parse_unit("m^-1") == ("m^-1", 0)
        assert parse_unit("1") == ("", 0)
        assert parse_unit("") == ("", 0)

    def test_head_phrase_keeps_prepositional_modifiers_of_the_head(self):
        assert (
            head_phrase(
                "Radial magnetic field is the signed component of the local field."
            )
            == "the signed component of the local field"
        )
