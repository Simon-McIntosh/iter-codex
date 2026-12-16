"""The per-member family break questions and their reading."""

from __future__ import annotations

import pytest

from iter_codex.standard_names import family_break_reading as fbr


def _record(*, members: int = 3, definition: bool = True) -> dict:
    return {
        "family": "electron_density",
        "domain": "plasma_state",
        "members": [
            {
                "id": f"member_{index}_electron_density",
                "definition": f"Number density of electrons labelled {index}."
                if definition
                else "",
                "documentation": f"Documentation for member {index}.",
                "unit": "m^-3",
                "source_paths": [f"core_profiles/density_{index}"],
                "grammar": {
                    "base": {"token": "density", "kind": "quantity"},
                    "qualifiers": [{"token": "electron", "category": None}],
                    "operators": [],
                    "locus": None,
                    "mechanism": None,
                    "projection": None,
                },
            }
            for index in range(members)
        ],
    }


def test_state_adds_one_field_per_level():
    record = _record()
    ids = fbr.family_state(record, "ids")
    assert set(ids["members"][0]) == {"id"}
    grammar = fbr.family_state(record, "grammar")
    assert set(grammar["members"][0]) == {"id", "grammar"}
    units = fbr.family_state(record, "unit_domain")
    assert {"id", "grammar", "unit"} == set(units["members"][0])
    assert units["domain"] == "plasma_state"
    definition = fbr.family_state(record, "definition")
    assert "definition" in definition["members"][0]
    assert "documentation" not in definition["members"][0]
    full = fbr.family_state(record, "documentation")
    assert {
        "id",
        "grammar",
        "unit",
        "definition",
        "source_paths",
        "documentation",
    } == set(full["members"][0])


def test_unknown_level_is_refused():
    with pytest.raises(ValueError):
        fbr.family_state(_record(), "everything")


def test_one_question_per_member_and_dimension():
    questions = fbr.member_questions(_record(members=3), "definition")
    assert len(questions) == 9
    assert set(questions) == {
        f"{dimension}::member_{index}_electron_density"
        for index in range(3)
        for dimension in fbr.DIMENSIONS
    }
    for question in questions.values():
        assert question["type"] == "noul"
        assert question["instructions"]


def test_a_member_without_a_definition_abstains_on_template():
    record = _record(members=2)
    record["members"][1]["definition"] = ""
    assert fbr.readable_members(record, "definition") == ["member_0_electron_density"]
    questions = fbr.member_questions(record, "definition")
    assert all("member_1" not in name for name in questions)


def test_family_probability_is_the_largest_member():
    record = _record(members=3)

    def ask(state, questions):
        answers = {}
        for name in questions:
            dimension, _, member = name.partition("::")
            index = int(member.split("_")[1])
            answers[name] = {
                "noul": 0.1 * (index + 1) if dimension == "quantity" else 0.2
            }
        return answers, 0.0

    reads = fbr.read_family_breaks(record, level="definition", ask=ask)
    assert reads.family_probability("quantity") == pytest.approx(0.3)
    assert reads.family_probability("spelling") == pytest.approx(0.2)
    assert reads.abstained == ()


def test_a_second_read_never_makes_a_member_look_sounder():
    record = _record(members=2)
    calls = {"n": 0}

    def ask(state, questions):
        calls["n"] += 1
        value = 0.9 if calls["n"] == 1 else 0.2
        return {name: {"noul": value} for name in questions}, 0.0

    reads = fbr.read_family_breaks(record, level="ids", ask=ask, reads=2)
    assert all(
        answers["quantity"] == pytest.approx(0.9)
        for answers in reads.probabilities.values()
    )
    # six questions fit in one call, so two reads are two calls
    assert reads.calls == 2


def test_an_unreadable_answer_abstains_and_is_listed():
    record = _record(members=2)

    def ask(state, questions):
        answers = {}
        for name in questions:
            if name.startswith("template::member_1"):
                continue
            answers[name] = {"noul": 0.4}
        answers["spelling::member_0_electron_density"] = {"noul": 1.7}
        return answers, 0.0

    reads = fbr.read_family_breaks(record, level="definition", ask=ask)
    assert reads.probabilities["member_0_electron_density"] == {
        "quantity": pytest.approx(0.4),
        "template": pytest.approx(0.4),
    }
    assert "member_0_electron_density" in reads.abstained
    assert "member_1_electron_density" in reads.abstained
    # spelling still has member_1's readable answer; only template lost both
    assert reads.family_probability("spelling") == pytest.approx(0.4)
    assert reads.family_probability("template") == pytest.approx(0.4)


def test_a_family_of_one_is_not_sent():
    record = _record(members=1)
    sent = []

    def ask(state, questions):
        sent.append(questions)
        return {}, 0.0

    reads = fbr.read_family_breaks(record, level="definition", ask=ask)
    assert sent == []
    assert reads.calls == 0
    assert reads.family_probability("quantity") is None


def test_question_digest_covers_every_dimension_rule():
    digest = fbr.question_sha256()
    assert len(digest) == 64
    assert digest == fbr.question_sha256()


def _seats() -> dict:
    return fbr.family_break_seats(
        model=fbr.FAMILY_BREAK_MODEL, thresholds=dict(fbr.FAMILY_BREAK_BARS)
    )


def test_the_seat_refuses_a_model_the_bars_were_not_fitted_for():
    with pytest.raises(fbr.SeatCalibrationMismatch):
        fbr.family_break_seats(
            model="local/deepseek-v4.1-flash",
            thresholds=dict(fbr.FAMILY_BREAK_BARS),
        )


def test_the_seat_refuses_a_bar_the_model_was_not_fitted_with():
    thresholds = dict(fbr.FAMILY_BREAK_BARS)
    thresholds["template"] = 0.5
    with pytest.raises(fbr.SeatCalibrationMismatch):
        fbr.family_break_seats(model=fbr.FAMILY_BREAK_MODEL, thresholds=thresholds)


def test_the_seat_refuses_a_question_whose_wording_drifted(monkeypatch):
    monkeypatch.setattr(fbr, "FAMILY_BREAK_QUESTION_SHA256", "0" * 64)
    with pytest.raises(fbr.SeatCalibrationMismatch):
        fbr.family_break_seats(
            model=fbr.FAMILY_BREAK_MODEL, thresholds=dict(fbr.FAMILY_BREAK_BARS)
        )


def test_the_seat_answers_each_dimension_at_its_own_bar():
    readers = fbr.judge_family_breaks(
        _record(),
        ask=lambda state, questions: (
            {name: {"noul": 1.0} for name in questions},
            0.0,
        ),
        seats=_seats(),
    )
    assert readers.flagged_on() == ("quantity", "spelling", "template")
    assert readers.bars == fbr.FAMILY_BREAK_BARS


def test_a_family_below_every_bar_is_not_flagged():
    verdict = fbr.judge_family_breaks(
        _record(),
        ask=lambda state, questions: (
            {name: {"noul": 0.0} for name in questions},
            0.0,
        ),
        seats=_seats(),
    )
    assert verdict.flagged() is False
    assert verdict.flagged_on() == ()


def test_only_the_dimension_that_clears_its_bar_is_flagged():
    def ask(state, questions):
        return (
            {
                name: {"noul": 0.9 if name.startswith("template::") else 0.0}
                for name in questions
            },
            0.0,
        )

    verdict = fbr.judge_family_breaks(_record(), ask=ask, seats=_seats())
    assert verdict.flagged_on() == ("template",)


def test_a_verdict_refuses_a_state_level_the_bars_were_not_fitted_at():
    with pytest.raises(fbr.SeatCalibrationMismatch):
        fbr.judge_family_breaks(
            _record(),
            level="ids",
            ask=lambda state, questions: ({}, 0.0),
            seats=_seats(),
        )


def test_the_verdict_record_carries_the_question_digest_and_bars():
    verdict = fbr.judge_family_breaks(
        _record(),
        ask=lambda state, questions: (
            {name: {"noul": 0.0} for name in questions},
            0.0,
        ),
        seats=_seats(),
    )
    record = verdict.as_record()
    assert record["question_sha256"] == fbr.question_sha256()
    assert record["bars"] == fbr.FAMILY_BREAK_BARS
    assert record["level"] == "definition"
