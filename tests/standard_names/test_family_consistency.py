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
    ModelAnswer,
    ModelDiffering,
    ModelFlag,
    apply_repairs,
    check_family,
    head_phrase,
    parse_unit,
    read_family_with_model,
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


def rejected_reasons(result) -> list[str]:
    return [item["reason"] for item in result.model_rejected]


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


# ---------------------------------------------------------------------------
# The model reader
# ---------------------------------------------------------------------------


def model_flag(
    cls: str, field: str, members: list[str], written: str, agreed: str
) -> ModelFlag:
    return ModelFlag(
        cls=cls,
        field=field,
        members=members,
        differing=[
            ModelDiffering(member=name, written=written, agreed=agreed)
            for name in members
        ],
    )


def operator_family() -> tuple[Family, str, str]:
    """A family whose rules see one operator difference and no other."""
    fam = family(
        "quantity",
        [
            member(
                "flux_surface_averaged_quantity_at_pedestal_top",
                description=(
                    "Quantity averaged over a flux surface gives the mean at "
                    "the pedestal top."
                ),
            ),
            member(
                "flux_surface_averaged_quantity_at_magnetic_axis",
                description=(
                    "Quantity averaged over a flux surface gives the mean at "
                    "the magnetic axis."
                ),
            ),
            member(
                "flux_surface_averaged_quantity_at_x_point",
                description=(
                    "Quantity averaged over the plasma volume gives the mean "
                    "at the x-point."
                ),
            ),
        ],
    )
    return fam, "over the plasma volume", "over a flux surface"


class TestModelReader:
    def test_a_valid_model_flag_becomes_a_flag_and_a_repair(self):
        fam, written, agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "definition",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    written,
                    agreed,
                )
            ]
        )
        seen = []

        def ask(messages):
            seen.append(messages)
            return answer, 0.0

        result = read_family_with_model(fam, ask=ask, reads=1)
        assert seen, "the model was not asked"
        assert result.model_calls == 1
        assert flag_cls(result.model_flags) == ["operator"]
        assert result.model_flags[0].field == "description"
        for repair in result.repairs:
            assert repair.member == "flux_surface_averaged_quantity_at_x_point"
            assert repair.field == "description"
        assert result.as_record()["by_reader"]["model"] == 1

    def test_a_single_member_family_is_not_sent_to_the_model(self):
        fam = family(
            "major_radius",
            [member("reference_major_radius", unit="m")],
        )
        seen = []
        result = read_family_with_model(
            fam, ask=lambda m: seen.append(m) or (ModelAnswer(), 0.0)
        )
        assert seen == [], "a one-member family was sent to the model"
        assert result.model_calls == 0

    def test_a_flag_any_one_read_names_is_adjudicated(self):
        fam, written, agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "description",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    written,
                    agreed,
                )
            ]
        )
        reads = []

        def ask(_):
            reads.append(1)
            return (ModelAnswer() if len(reads) < 2 else answer), 0.0

        result = read_family_with_model(fam, ask=ask, reads=3)
        assert result.model_calls == 3
        assert flag_cls(result.model_flags) == ["operator"]

    def test_an_unknown_class_is_rejected(self):
        fam, written, agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "tone",
                    "description",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    written,
                    agreed,
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["unknown_class"]

    def test_an_unknown_field_is_rejected(self):
        fam, written, agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "colours",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    written,
                    agreed,
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["unknown_field"]

    def test_a_member_outside_the_family_is_rejected(self):
        fam, written, agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag("operator", "description", ["not_a_member"], written, agreed)
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["member_not_in_family"]

    def test_a_wording_only_difference_is_rejected(self):
        fam, _written, _agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "description",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    "the mean at the x-point",
                    "the x-point mean",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["wording_only"]

    def test_words_not_written_in_the_field_are_rejected(self):
        fam, _written, _agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "description",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    "over a bean shape",
                    "over a flux surface",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["quote_mismatch"]

    def test_the_cost_the_model_reports_is_recorded(self):
        fam, written, agreed = operator_family()
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "description",
                    ["flux_surface_averaged_quantity_at_x_point"],
                    written,
                    agreed,
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0125), reads=1)
        assert result.usd == 0.0125
        assert result.as_record()["usd"] == 0.0125

    def test_a_whole_definition_rewrite_is_rejected(self):
        fam = family(
            "cross_sectional_area",
            [
                member(
                    "area_of_flux_surface",
                    description="Local geometric rate of change of the area.",
                ),
                member(
                    "area_of_plasma_boundary",
                    description=(
                        "Rate at which the poloidal-plane area enclosed by a "
                        "nested magnetic flux surface changes; it supplies a "
                        "geometric metric for flux-surface averages."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "qualifier",
                    "description",
                    ["area_of_plasma_boundary"],
                    "Rate at which the poloidal-plane area enclosed by a nested "
                    "magnetic flux surface changes; it supplies a geometric "
                    "metric for flux-surface averages.",
                    "Local geometric rate of change of the area.",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["whole_field_rewrite"]

    def test_a_unit_of_another_dimension_is_not_a_unit_basis_difference(self):
        fam = family(
            "derivative_of_volume",
            [
                member("volume_derivative_along_poloidal_flux", unit="Wb^-1.m^3"),
                member("volume_derivative_along_toroidal_flux", unit="m^2"),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="unit_basis",
                    field="unit",
                    members=[
                        "volume_derivative_along_poloidal_flux",
                        "volume_derivative_along_toroidal_flux",
                    ],
                    differing=[
                        ModelDiffering(
                            member="volume_derivative_along_poloidal_flux",
                            written="Wb^-1.m^3",
                            agreed="m^2",
                        ),
                        ModelDiffering(
                            member="volume_derivative_along_toroidal_flux",
                            written="m^2",
                            agreed="Wb^-1.m^3",
                        ),
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["different_dimension"]

    def test_a_unit_scale_difference_is_accepted(self):
        fam = family(
            "major_radius",
            [
                member("reference_major_radius", unit="m"),
                member("perturbed_major_radius", unit="cm"),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "unit_basis",
                    "unit",
                    ["perturbed_major_radius"],
                    "cm",
                    "m",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["unit_basis"]
        assert any(
            repair.member == "perturbed_major_radius" and repair.after == "m"
            for repair in result.repairs
        )

    def test_a_dimension_change_between_two_names_of_one_quantity_is_a_basis(self):
        fam = family(
            "magnetic_field_magnitude",
            [
                member(
                    "ratio_of_parallel_ion_velocity_to_magnetic_field_magnitude",
                    unit="m.s^-1",
                ),
                member(
                    "ratio_of_parallel_plasma_velocity_to_magnetic_field_magnitude",
                    unit="T^-1.m.s^-1",
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "unit_basis",
                    "unit",
                    ["ratio_of_parallel_ion_velocity_to_magnetic_field_magnitude"],
                    "m.s^-1",
                    "T^-1.m.s^-1",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["unit_basis"]
        assert [
            (repair.member, repair.before, repair.after) for repair in result.repairs
        ] == [
            (
                "ratio_of_parallel_ion_velocity_to_magnetic_field_magnitude",
                "m.s^-1",
                "T^-1.m.s^-1",
            )
        ]

    def test_a_dimension_change_across_two_transformations_is_not_a_basis(self):
        fam = family(
            "magnetic_field_magnitude",
            [
                member("square_of_magnetic_field_magnitude", unit="T^-2"),
                member(
                    "ratio_of_parallel_ion_velocity_to_magnetic_field_magnitude",
                    unit="T^-1.m.s^-1",
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "unit_basis",
                    "unit",
                    ["square_of_magnetic_field_magnitude"],
                    "T^-2",
                    "T^-1.m.s^-1",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["different_dimension"]

    def test_an_agreed_form_no_sibling_writes_is_rejected(self):
        fam = family(
            "current_density_due_to_wave_driven_current_drive",
            [
                member(
                    "parallel_current_density_due_to_wave_driven_current_drive",
                    description="Parallel current density driven by waves.",
                ),
                member(
                    "flux_surface_averaged_current_density_due_to_wave_driven_current_drive",
                    description="Current density averaged over a flux surface.",
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "naming_pattern",
                    "name",
                    [
                        "flux_surface_averaged_current_density_due_to_wave_driven_current_drive"
                    ],
                    "flux_surface_averaged_current_density_due_to_wave_driven_current_drive",
                    "current_density_due_to_wave_driven_current_drive",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["agreed_not_written"]

    def test_an_agreed_member_outside_the_family_is_rejected(self):
        fam, written, agreed = operator_family()
        flag = model_flag(
            "operator",
            "description",
            ["flux_surface_averaged_quantity_at_x_point"],
            written,
            agreed,
        )
        flag.differing[0].agreed_member = "not_a_member"
        result = read_family_with_model(
            fam, ask=lambda _: (ModelAnswer(flags=[flag]), 0.0)
        )
        assert result.model_flags == []
        assert rejected_reasons(result) == ["agreed_member_not_in_family"]

    def test_an_agreed_member_that_is_itself_flagged_is_rejected(self):
        fam, written, agreed = operator_family()
        flag = model_flag(
            "operator",
            "description",
            ["flux_surface_averaged_quantity_at_x_point"],
            written,
            agreed,
        )
        flag.differing[0].agreed_member = "flux_surface_averaged_quantity_at_x_point"
        result = read_family_with_model(
            fam, ask=lambda _: (ModelAnswer(flags=[flag]), 0.0)
        )
        assert result.model_flags == []
        assert rejected_reasons(result) == ["agreed_member_flagged"]

    def test_a_named_agreed_member_must_write_the_words(self):
        fam, written, agreed = operator_family()
        flag = model_flag(
            "operator",
            "description",
            ["flux_surface_averaged_quantity_at_x_point"],
            written,
            agreed,
        )
        flag.differing[
            0
        ].agreed_member = "flux_surface_averaged_quantity_at_pedestal_top"
        result = read_family_with_model(
            fam, ask=lambda _: (ModelAnswer(flags=[flag]), 0.0)
        )
        assert flag_cls(result.model_flags) == ["operator"]

    def test_an_opening_clause_is_not_a_qualifier_difference(self):
        fam = family(
            "poloidal_plane_cross_sectional_area_of_flux_surface",
            [
                member(
                    "area_derivative_along_poloidal_flux",
                    description=(
                        "Rate at which the poloidal-plane area enclosed by a "
                        "nested magnetic flux surface changes with signed "
                        "poloidal magnetic flux."
                    ),
                ),
                member(
                    "area_derivative_along_toroidal_flux",
                    description=(
                        "Local geometric rate of change of a flux surface's "
                        "enclosed poloidal cross-sectional area as its "
                        "toroidal-flux coordinate varies."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "qualifier",
                    "description",
                    ["area_derivative_along_toroidal_flux"],
                    "Local geometric rate of change",
                    "Rate at which",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["rewording"]

    def test_an_inserted_disclaimer_is_not_an_operator_difference(self):
        fam = family(
            "toroidal_flux_coordinate",
            [
                member(
                    "coordinate_at_pedestal_top",
                    documentation=(
                        "It is a local flux-surface label, not a flux-surface "
                        "or volume average, and it has no species aggregation."
                    ),
                ),
                member(
                    "coordinate_at_plasma_boundary",
                    documentation=(
                        "It is the value for the selected boundary, not a "
                        "flux-surface average or an integral over a region."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "operator",
                    "documentation",
                    ["coordinate_at_plasma_boundary"],
                    "not a flux-surface average",
                    "not a flux-surface or volume average",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["rewording"]

    def test_a_qualifier_added_inside_the_span_is_accepted(self):
        fam = family(
            "measured_quantity",
            [
                member(
                    "measured_quantity_at_probe",
                    description=(
                        "Quantity averaged over a flux surface, excluding the "
                        "bootstrap contribution, gives the mean."
                    ),
                ),
                member(
                    "measured_quantity_at_antenna",
                    description="Quantity gives the mean.",
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "qualifier",
                    "description",
                    ["measured_quantity_at_antenna"],
                    "Quantity",
                    "Quantity averaged over a flux surface",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["qualifier"]
        (repair,) = result.repairs
        assert "averaged over a flux surface" in repair.after

    def test_removing_a_qualifier_the_members_name_carries_is_not_a_repair(self):
        fam = family(
            "quantity",
            [
                member(
                    "averaged_quantity_excluding_bootstrap",
                    description=(
                        "Quantity averaged over a flux surface, excluding the "
                        "bootstrap contribution, gives the mean."
                    ),
                ),
                member(
                    "averaged_quantity",
                    description=(
                        "Quantity averaged over a flux surface gives the mean."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                model_flag(
                    "qualifier",
                    "description",
                    ["averaged_quantity_excluding_bootstrap"],
                    "over a flux surface, excluding the bootstrap contribution",
                    "over a flux surface",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["drops_member_words"]

    def test_an_operator_word_is_a_class_across_different_sentences(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    description=(
                        "Normalized poloidal flux coordinate at the cutoff "
                        "position is the square root of the poloidal-flux "
                        "fraction between the magnetic axis and the boundary."
                    ),
                ),
                member(
                    "coordinate_of_pedestal",
                    description=(
                        "Normalized poloidal flux coordinate locating the "
                        "pedestal as a linear flux fraction, referenced to zero "
                        "at the magnetic axis."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="description",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written="the square root of the poloidal-flux fraction",
                            agreed="a linear flux fraction",
                            agreed_member="coordinate_of_pedestal",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["operator"]
        assert any(
            repair.member == "coordinate_at_reflectometer_cutoff_position"
            and "a linear flux fraction" in repair.after
            for repair in result.repairs
        )

    def test_a_quote_that_differs_only_in_hyphenation_still_binds(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    description=(
                        "Normalized poloidal flux coordinate at the cutoff "
                        "position is the square root of the poloidal-flux "
                        "fraction between the magnetic axis and the boundary."
                    ),
                ),
                member(
                    "coordinate_of_poloidal_flux_radius",
                    description=(
                        "Normalized poloidal flux coordinate written as a "
                        "linear fraction of the poloidal-flux range."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="description",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written="square root of the poloidal flux fraction",
                            agreed="a linear fraction",
                            agreed_member="coordinate_of_poloidal_flux_radius",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["operator"]
        (differing,) = result.model_flags[0].differing
        # The recorded spans are the field's own spelling, not the reader's.
        assert differing[1] == "square root of the poloidal-flux fraction"

    def test_a_siblings_preposition_does_not_follow_the_copula(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    description=(
                        "Normalized poloidal flux coordinate at the reflectometer "
                        "cutoff position is the square root of the poloidal-flux "
                        "fraction between the magnetic axis and the boundary."
                    ),
                ),
                member(
                    "coordinate_of_pedestal",
                    description=(
                        "Normalized poloidal flux coordinate locating the pedestal "
                        "as a linear flux fraction, referenced to the magnetic axis."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="description",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written="the square root of the poloidal-flux fraction",
                            agreed="as a linear flux fraction, referenced to the magnetic axis",
                            agreed_member="coordinate_of_pedestal",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["operator"]
        (repair,) = result.repairs
        assert " position is a linear flux fraction, referenced" in repair.after
        assert "is as a" not in repair.after

    def test_a_repair_cannot_replace_the_members_own_selector(self):
        fam = family(
            "normalized_toroidal_flux_coordinate",
            [
                member(
                    "coordinate_of_line_of_sight",
                    documentation=(
                        "The magnitude of this quantity is the minimum unsigned "
                        "coordinate attained along the line of sight where that "
                        "coordinate is defined."
                    ),
                ),
                member(
                    "coordinate_at_measurement_position",
                    documentation=(
                        "The quantity is the toroidal magnetic flux labeling the "
                        "magnetic surface through that position."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="documentation",
                    members=["coordinate_of_line_of_sight"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_of_line_of_sight",
                            written=(
                                "the minimum unsigned coordinate attained along the "
                                "line of sight where that coordinate is defined"
                            ),
                            agreed=(
                                "the toroidal magnetic flux labeling the magnetic "
                                "surface through that position"
                            ),
                            agreed_member="coordinate_at_measurement_position",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["imports_sibling_locus"]

    def test_a_repair_keeps_the_copula_it_quoted_past(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    description=(
                        "Normalized poloidal flux coordinate at the reflectometer "
                        "cutoff position is the square root of the poloidal-flux "
                        "fraction between the magnetic axis and the boundary."
                    ),
                ),
                member(
                    "coordinate_of_pedestal",
                    description=(
                        "Normalized poloidal flux coordinate locating the pedestal "
                        "as a linear flux fraction, referenced to the magnetic axis."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="description",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written="is the square root of the poloidal-flux fraction",
                            agreed="a linear flux fraction",
                            agreed_member="coordinate_of_pedestal",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert flag_cls(result.model_flags) == ["operator"]
        (repair,) = result.repairs
        assert " position is a linear flux fraction " in repair.after
        (differing,) = result.model_flags[0].differing
        assert differing[1] == "the square root of the poloidal-flux fraction"

    def test_an_agreed_form_cannot_import_a_siblings_locus(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    description=(
                        "Normalized poloidal flux coordinate at the reflectometer "
                        "cutoff position is the square root of the poloidal-flux "
                        "fraction between the magnetic axis and the boundary."
                    ),
                ),
                member(
                    "coordinate_of_pedestal",
                    description=(
                        "Normalized poloidal flux coordinate locating the pedestal "
                        "as a linear flux fraction, referenced to the magnetic axis."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="description",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written="is the square root of the poloidal-flux fraction",
                            agreed="locating the pedestal as a linear flux fraction",
                            agreed_member="coordinate_of_pedestal",
                        )
                    ],
                    agreed_member="coordinate_of_pedestal",
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["imports_sibling_locus"]

    def test_a_whole_sentence_is_not_replaced_by_a_phrase(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    documentation=(
                        "This quantity is the square root of the flux fraction. "
                        "It ranges from zero to one."
                    ),
                ),
                member(
                    "coordinate_of_plasma_boundary",
                    documentation="The coordinate is defined by the linear fraction.",
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="documentation",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written=(
                                "This quantity is the square root of the flux fraction."
                            ),
                            agreed="The coordinate is defined by",
                            agreed_member="coordinate_of_plasma_boundary",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["sentence_fragment"]
        assert result.as_record()["outcome"] == "read, no accepted flag"

    def test_a_repair_cannot_leave_the_member_denying_itself(self):
        fam = family(
            "normalized_poloidal_flux_coordinate",
            [
                member(
                    "coordinate_at_reflectometer_cutoff_position",
                    description=(
                        "Normalized poloidal flux coordinate at the reflectometer "
                        "cutoff position is the square root of the poloidal-flux "
                        "fraction between the magnetic axis and the last closed "
                        "flux surface."
                    ),
                    documentation=(
                        "This quantity is the square root of the linear normalized "
                        "flux fraction."
                    ),
                ),
                member(
                    "coordinate_of_plasma_boundary",
                    description=(
                        "Normalized poloidal flux coordinate of the plasma boundary "
                        "is the linear normalized poloidal flux value, increasing "
                        "from zero at the magnetic axis to one at the separatrix."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="operator",
                    field="description",
                    members=["coordinate_at_reflectometer_cutoff_position"],
                    differing=[
                        ModelDiffering(
                            member="coordinate_at_reflectometer_cutoff_position",
                            written=(
                                "the square root of the poloidal-flux fraction between "
                                "the magnetic axis and the last closed flux surface"
                            ),
                            agreed=(
                                "the linear normalized poloidal flux value, increasing "
                                "from zero at the magnetic axis to one at the separatrix"
                            ),
                            agreed_member="coordinate_of_plasma_boundary",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["member_contradicts_repair"]

    def test_a_substitution_cannot_swap_one_quantitys_subject_for_anothers(self):
        fam = family(
            "toroidal_flux_coordinate_gradient_magnitude",
            [
                member(
                    "square_of_toroidal_flux_coordinate_gradient_magnitude",
                    description=(
                        "Squared toroidal-flux-coordinate gradient measuring local "
                        "magnetic-flux-surface spacing through the contravariant "
                        "metric coefficient."
                    ),
                ),
                member(
                    "flux_surface_averaged_toroidal_flux_coordinate_gradient_magnitude",
                    description=(
                        "Flux-surface-averaged toroidal-flux-coordinate gradient "
                        "magnitude measures how rapidly the flux coordinate changes "
                        "across neighboring magnetic surfaces."
                    ),
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="qualifier",
                    field="description",
                    members=["square_of_toroidal_flux_coordinate_gradient_magnitude"],
                    differing=[
                        ModelDiffering(
                            member="square_of_toroidal_flux_coordinate_gradient_magnitude",
                            written=(
                                "Squared toroidal-flux-coordinate gradient measuring "
                                "local magnetic-flux-surface spacing"
                            ),
                            agreed=(
                                "Flux-surface-averaged toroidal-flux-coordinate "
                                "gradient magnitude measures how rapidly the flux "
                                "coordinate changes across neighboring magnetic surfaces"
                            ),
                            agreed_member=(
                                "flux_surface_averaged_toroidal_flux_coordinate_gradient_magnitude"
                            ),
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["rewording"]

    def test_a_rename_onto_a_siblings_id_is_not_a_pattern_repair(self):
        fam = family(
            "toroidal_flux_coordinate_gradient_magnitude",
            [
                member("square_of_toroidal_flux_coordinate_gradient_magnitude"),
                member(
                    "flux_surface_averaged_toroidal_flux_coordinate_gradient_magnitude"
                ),
            ],
        )
        answer = ModelAnswer(
            flags=[
                ModelFlag(
                    cls="naming_pattern",
                    field="name",
                    members=["square_of_toroidal_flux_coordinate_gradient_magnitude"],
                    differing=[
                        ModelDiffering(
                            member="square_of_toroidal_flux_coordinate_gradient_magnitude",
                            written="square_of_toroidal_flux_coordinate_gradient_magnitude",
                            agreed="flux_surface_averaged_toroidal_flux_coordinate_gradient_magnitude",
                            agreed_member="flux_surface_averaged_toroidal_flux_coordinate_gradient_magnitude",
                        )
                    ],
                )
            ]
        )
        result = read_family_with_model(fam, ask=lambda _: (answer, 0.0))
        assert result.model_flags == []
        assert rejected_reasons(result) == ["agreed_duplicates_member"]

    def test_a_member_with_no_quoted_words_is_dropped_not_the_whole_flag(self):
        fam, written, agreed = operator_family()
        flag = ModelFlag(
            cls="operator",
            field="description",
            members=[
                "flux_surface_averaged_quantity_at_x_point",
                "flux_surface_averaged_quantity_at_pedestal_top",
            ],
            differing=[
                ModelDiffering(
                    member="flux_surface_averaged_quantity_at_x_point",
                    written=written,
                    agreed=agreed,
                )
            ],
        )
        result = read_family_with_model(
            fam, ask=lambda _: (ModelAnswer(flags=[flag]), 0.0)
        )
        assert flag_cls(result.model_flags) == ["operator"]
        assert list(result.model_flags[0].members) == [
            "flux_surface_averaged_quantity_at_x_point"
        ]
