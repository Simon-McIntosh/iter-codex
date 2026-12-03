"""Tests for the three verdicts a family is judged on.

A family is asked whether every member measures its own quantity, whether the
members share one spelling pattern, and whether the members share one
description template. The rule pass answers the verdicts its fixed classes
cover and refuses the one it has no class for. The decision reader answers all
three, and its reads are unioned so a defect one read finds is not lost.
"""

from __future__ import annotations

import pytest

from iter_codex.standard_names.family_consistency import (
    FAMILY_VERDICTS,
    VERDICT_BY_ID,
    Family,
    FamilyMember,
    FamilyVerdicts,
    VerdictAnswer,
    read_family_verdicts,
    render_family_fields,
    run_family,
    verdict_messages,
    verdict_probability,
    verdicts_from_flags,
)


def member(
    name: str,
    *,
    description: str = "",
    documentation: str = "",
    unit: str | None = None,
):
    return FamilyMember(
        id=name, description=description, documentation=documentation, unit=unit
    )


def family(parent: Family, members: list[FamilyMember]):
    return Family(parent=parent, members=tuple(members))


# ---------------------------------------------------------------------------
# The verdicts are the three questions a family answers
# ---------------------------------------------------------------------------


def test_three_verdicts_are_the_three_questions():
    assert [verdict for verdict, _ in FAMILY_VERDICTS] == [
        "quantity",
        "spelling",
        "template",
    ]
    assert set(VERDICT_BY_ID) == {"quantity", "spelling", "template"}


# ---------------------------------------------------------------------------
# The rule pass answers what it can and refuses what it cannot
# ---------------------------------------------------------------------------


def test_rule_pass_flags_a_spelling_break_and_refuses_the_template():
    family_ = family(
        "magnetic_field",
        [
            member("radial_magnetic_field", unit="T"),
            member("toroidal_magnetic_field", unit="T"),
            member("total_toroidal_magnetic_field", unit="T"),
            member("toridal_magnetic_field", unit="T"),
        ],
    )
    result = run_family(family_)
    assert "naming_pattern" in {flag.cls for flag in result.flags}
    verdicts = verdicts_from_flags(result)
    assert verdicts["spelling"] == 1.0
    assert verdicts["quantity"] == 0.0
    assert verdicts["template"] is None


def test_rule_pass_flags_a_quantity_break():
    family_ = family(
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
                "poloidal_magnetic_field",
                documentation=(
                    "Poloidal magnetic field is the signed component of the "
                    "local magnetic induction in the poloidal plane."
                ),
                unit="T",
            ),
        ],
    )
    verdicts = verdicts_from_flags(run_family(family_))
    assert verdicts["quantity"] == 1.0


# ---------------------------------------------------------------------------
# An answer's confidence becomes an inconsistent probability
# ---------------------------------------------------------------------------


def test_a_confident_consistent_verdict_scores_low():
    answer = VerdictAnswer(consistent=True, confidence=0.8)
    assert verdict_probability(answer) == pytest.approx(0.2)


def test_a_confident_inconsistent_verdict_scores_high():
    answer = VerdictAnswer(consistent=False, confidence=0.8)
    assert verdict_probability(answer) == pytest.approx(0.8)


def test_confidence_is_clamped():
    assert verdict_probability(
        VerdictAnswer(consistent=False, confidence=4.0)
    ) == pytest.approx(1.0)
    assert verdict_probability(
        VerdictAnswer(consistent=True, confidence=-1.0)
    ) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# The reads are unioned, and a family of one is never asked
# ---------------------------------------------------------------------------


def all_consistent(**overrides: VerdictAnswer) -> FamilyVerdicts:
    base = {
        "quantity": VerdictAnswer(consistent=True, confidence=0.9),
        "spelling": VerdictAnswer(consistent=True, confidence=0.9),
        "template": VerdictAnswer(consistent=True, confidence=0.9),
    }
    base.update(overrides)
    return FamilyVerdicts(**base)


def test_a_family_of_one_is_consistent_without_a_model_call():
    def ask(_messages):
        raise AssertionError("a family of one must not be sent to the model")

    answer, calls, _usd = read_family_verdicts(
        family("solo", [member("solo")]), ask=ask, reads=2
    )
    assert calls == 0
    assert all(getattr(answer, verdict).consistent for verdict, _ in FAMILY_VERDICTS)


def test_a_defect_one_read_finds_is_not_lost():
    reads = iter(
        [
            all_consistent(),
            all_consistent(
                template=VerdictAnswer(
                    consistent=False,
                    confidence=0.7,
                    outlying_members=["a_member"],
                    reason="a different opening construction",
                )
            ),
        ]
    )

    def ask(_messages):
        return next(reads), 0.0

    answer, calls, _usd = read_family_verdicts(
        family("two", [member("a_member"), member("b_member")]), ask=ask, reads=2
    )
    assert calls == 2
    assert answer.template.consistent is False
    assert answer.template.outlying_members == ["a_member"]
    assert answer.quantity.consistent is True


def test_the_union_keeps_the_reads_that_disagree():
    first = all_consistent(
        spelling=VerdictAnswer(consistent=False, confidence=0.6, outlying_members=["a"])
    )
    second = all_consistent(
        spelling=VerdictAnswer(consistent=False, confidence=0.9, outlying_members=["b"])
    )

    reads = iter([first, second])

    def ask(_messages):
        return next(reads), 0.0

    answer, _calls, _usd = read_family_verdicts(
        family("two", [member("a"), member("b")]), ask=ask, reads=2
    )
    assert answer.spelling.outlying_members == ["a", "b"]
    assert answer.spelling.confidence == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# The read carries the family and nothing the arms produce
# ---------------------------------------------------------------------------


def test_the_read_carries_every_member_and_the_three_questions():
    family_ = family(
        "some_flux",
        [
            member("radial_some_flux", description="Flux through a radial surface."),
            member(
                "poloidal_some_flux", description="Flux through a poloidal surface."
            ),
        ],
    )
    text = verdict_messages(family_)[0]["content"]
    for member_ in family_.members:
        assert member_.id in text
        assert member_.description in text
    for verdict, _ in FAMILY_VERDICTS:
        assert verdict in text


def test_the_read_does_not_leak_the_rule_classes():
    family_ = family("x", [member("x", description="A description.")])
    text = verdict_messages(family_)[0]["content"]
    for cls in ("unit_basis", "naming_pattern", "no_modal_form"):
        assert cls not in text


def test_the_rendered_fields_omit_source_text():
    family_ = family(
        "x",
        [FamilyMember(id="x", description="A description.", source_text="DD SOURCE")],
    )
    rendered = render_family_fields(family_)
    assert "DD SOURCE" not in rendered
