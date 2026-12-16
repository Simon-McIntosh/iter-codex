"""Tests for the model reading of one name against its own definition.

Every test stubs the model call, so the suite proves the grounding and
fallback rules without reaching the local lane. The prompt itself is checked
against the rules file: its version, its seven rules and its open cases.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from iter_codex.settings import MODEL_SECTIONS, get_model, get_sn_name_reading_threshold
from iter_codex.standard_names.audits import (
    NAMING_RULES,
    NameRuleRead,
    NamingRuleFinding,
    build_rules_read,
)
from iter_codex.standard_names.name_reading import (
    ADOPTED_MODEL,
    ADOPTED_SEAT,
    ADOPTED_THRESHOLD,
    CHAT_SEAT,
    MODEL_SEAT,
    WHOLE_RULE_SEAT,
    AdoptedCatalogRead,
    ModelReadResult,
    NameModelAnswer,
    NameModelRead,
    RulesVersionBehindAdopted,
    SeatCalibration,
    SeatCalibrationMismatch,
    adopted_threshold,
    ask_model,
    build_adopted_read,
    build_model_read,
    chat_seat,
    mechanical_hints,
    model_messages,
    open_edge_case_names,
    read_adopted,
    read_name_with_model,
    reading_rules_text,
    repair_set,
    rules_config,
    rules_version,
    validate_answer,
    whole_rule_question,
    whole_rule_seat,
)

_REPO = Path(__file__).resolve().parents[2]
_EVIDENCE = _REPO / "docs/evidence/fragments/decision-reading-lifts-sn-quality"
_HOLDOUT = _EVIDENCE / "final-holdout/final-holdout-score.json"
_FRESH = _EVIDENCE / "fresh-holdout/score.json"
_ADOPTED_SCORE = (
    _REPO / "docs/evidence/fragments/names-follow-the-rules/adopted-reader-score.json"
)
_ADOPTED_RESCORE = (
    _REPO / "docs/evidence/fragments/names-follow-the-rules/adopted-reader-rescore.json"
)
_BOTH_READERS = _EVIDENCE / "both-readers-calibrated.json"
_CHAT_SEAT = _EVIDENCE / "chat-seat-moved.json"
_WHOLE_RULE_FIT = (
    _REPO / "docs/evidence/fragments/names-follow-the-rules/whole-rule-fit-results.json"
)

_BOTH_READERS_QUESTION = ("design", "rules")
_BOTH_READERS_THRESHOLD = ("design", "threshold", "arms", ADOPTED_MODEL, "threshold")

#: Every reading that scored the adopted reader: the record, where inside it the
#: question's digest and the rules version it was read at sit, and where the
#: adopted reader's threshold sits. A test looks the live rules version up among
#: them, so the configured question and bar are checked against the reading of
#: that version rather than against an older one.
_SCORED_READINGS = (
    (_WHOLE_RULE_FIT, ("forward",), ("forward", "threshold")),
    (
        _HOLDOUT,
        ("design", "rules"),
        ("design", "threshold", "arms", ADOPTED_MODEL, "threshold"),
    ),
    (_FRESH, ("forward",), ("forward", "threshold")),
    (_ADOPTED_SCORE, ("forward",), ("forward", "threshold")),
    (_ADOPTED_RESCORE, ("forward",), ("forward", "threshold")),
    (_BOTH_READERS, _BOTH_READERS_QUESTION, _BOTH_READERS_THRESHOLD),
)


def test_fitting_excludes_only_isolation_refusals_and_preserves_labels():
    from iter_codex.standard_names.seat_fitting import isolate_population

    rows = [
        {"name": "radius", "label": 1},
        {"name": "radius", "label": 1},
        {"name": "plasma_current", "label": 0},
    ]
    retained, record = isolate_population(rows, "name", "The radius is measured.", 1)

    assert retained == [rows[2]]
    assert record["rows_before"] == 3
    assert record["rows_after"] == 1
    assert record["identities_before"] == 2
    assert record["identities_after"] == 1
    assert record["excluded"][0]["name"] == "radius"
    assert record["excluded"][0]["rules_sentence"] == "The radius is measured."


def test_fitting_refuses_more_exclusions_than_authorized():
    from iter_codex.standard_names.seat_fitting import isolate_population

    with pytest.raises(ValueError, match="1 isolation exclusions exceed 0"):
        isolate_population(
            [{"name": "radius"}, {"name": "plasma_current"}],
            "name",
            "The radius is measured.",
            0,
        )


def holdout_record() -> dict:
    return json.loads(_HOLDOUT.read_text(encoding="utf-8"))


def scored_reading(version: str) -> dict:
    """What the reading of ``version`` recorded for the adopted reader."""
    for path, question_keys, threshold_keys in _SCORED_READINGS:
        record = json.loads(path.read_text(encoding="utf-8"))
        block = record
        for key in question_keys:
            block = block[key]
        if (block.get("rules_version") or block.get("version")) != version:
            continue
        threshold = record
        for key in threshold_keys:
            threshold = threshold[key]
        return {"question_sha256": block["question_sha256"], "threshold": threshold}
    raise AssertionError(
        f"no reading scored the adopted reader at rules version {version}"
    )


def question_instructions(question: dict) -> str:
    return question["breaks"]["instructions"]


def pyproject_section(name: str) -> dict:
    data = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["iter-codex"][name]


def row(
    name: str,
    *,
    description: str = "",
    documentation: str = "",
    unit: str | None = None,
    source_descriptions: list[str] | None = None,
    physics_domain: str = "",
) -> dict:
    return {
        "sn_id": name,
        "description": description,
        "documentation": documentation,
        "unit": unit,
        "source_descriptions": source_descriptions or [],
        "physics_domain": physics_domain,
    }


def answer(**kwargs) -> NameModelAnswer:
    # Production's prompt always asks for the answer's own probability, and the
    # seat refuses a break without a readable one, so a helper answer that means
    # "grounded and confident" carries a probability above the bar unless the
    # test sets it.
    kwargs.setdefault("probability_of_break", 0.99)
    return NameModelAnswer(**kwargs)


# ---------------------------------------------------------------------------
# The prompt is rendered from the rules file
# ---------------------------------------------------------------------------


class TestTheRulesText:
    def test_the_version_is_the_files_version(self):
        from iter_codex.llm.prompt_loader import composition_rules_version

        version = composition_rules_version()
        assert rules_version() == version
        assert f"Rules version: {version}" in reading_rules_text()

    def test_every_rule_is_rendered(self):
        text = reading_rules_text()
        for number in range(1, 8):
            assert f"## NR-{number}" in text

    def test_the_lead_rulings_are_rendered(self):
        text = reading_rules_text()
        assert "## Lead rulings on edge cases" in text
        assert "Species charge class" in text

    def test_the_ruled_cases_and_the_open_cases_do_not_overlap(self):
        text = reading_rules_text()
        assert "Fuel-mix species class" in text
        assert "half-opening of the pellet injector" in text
        ruled = {
            str(entry.get("example") or "").strip()
            for entry in rules_config().get("edge_case_rulings") or []
        }
        assert ruled
        open_cases = open_edge_case_names()
        assert not ruled.intersection(open_cases)
        assert ("Cases the rules leave open" in text) == bool(open_cases)

    def test_an_unruled_case_is_listed_and_never_decided(self):
        text = reading_rules_text()
        open_cases = open_edge_case_names()
        assert open_cases
        assert "Cases the rules leave open" in text
        for name in open_cases:
            assert name in text
        ruled = {
            str(entry.get("example") or "").strip()
            for entry in rules_config().get("edge_case_rulings") or []
        }
        assert not ruled.intersection(open_cases)

    def test_the_seat_is_registered_and_resolves_to_its_calibrated_model(self):
        assert MODEL_SEAT in MODEL_SECTIONS
        assert get_model(MODEL_SEAT) == chat_seat().model


# ---------------------------------------------------------------------------
# An answer is accepted only when it is grounded
# ---------------------------------------------------------------------------


class TestGroundedAnswers:
    def test_a_conforming_answer_needs_no_words(self):
        read = row("plasma_current", description="Total plasma current.")
        verdict, rule, words, reason = validate_answer(answer(verdict="conforms"), read)
        assert (verdict, rule, words, reason) == ("conforms", None, [], "")

    def test_a_breaking_answer_is_accepted_with_a_quote(self):
        read = row(
            "coil_width",
            description="Width of one rectangular conductor element of the coil.",
            unit="m",
        )
        verdict, rule, words, reason = validate_answer(
            answer(
                verdict="breaks_a_rule",
                rule="NR-1",
                words=["one rectangular conductor element"],
            ),
            read,
        )
        assert verdict == "breaks_a_rule"
        assert rule == "NR-1"
        assert words == ["one rectangular conductor element"]
        assert reason == ""

    def test_a_break_without_a_readable_probability_is_refused(self):
        read = row("x", description="width of one conductor element")
        unreadable = [
            answer(
                verdict="breaks_a_rule",
                rule="NR-1",
                words=["one conductor element"],
                probability_of_break=probability,
            )
            for probability in (None, 1.5, -0.1)
        ]
        # A non-numeric value never survives pydantic's own parsing, but the
        # field's guard is what decides when a provider returns one anyway.
        unreadable.append(
            NameModelAnswer.model_construct(
                verdict="breaks_a_rule",
                probability_of_break="high",
                rule="NR-1",
                words=["one conductor element"],
                quote="",
                reason="",
            )
        )
        for candidate in unreadable:
            verdict, _rule, _words, reason = validate_answer(candidate, read)
            assert verdict is None, candidate.probability_of_break
            assert reason == "probability_unreadable", candidate.probability_of_break

    def test_the_quote_is_matched_without_case_or_extra_spaces(self):
        read = row("x", description="Width of ONE  conductor element.")
        verdict, _rule, _words, _reason = validate_answer(
            answer(verdict="break", rule="nr-1", words=["one conductor element"]),
            read,
        )
        assert verdict == "breaks_a_rule"

    def test_an_unknown_rule_is_rejected(self):
        read = row("x", description="anything")
        verdict, _rule, _words, reason = validate_answer(
            answer(verdict="breaks_a_rule", rule="NR-9", words=["anything"]), read
        )
        assert verdict is None
        assert reason == "unknown_rule"

    def test_no_words_is_rejected(self):
        read = row("x", description="anything")
        verdict, _rule, _words, reason = validate_answer(
            answer(verdict="breaks_a_rule", rule="NR-1"), read
        )
        assert verdict is None
        assert reason == "no_words"

    def test_a_paraphrase_is_rejected(self):
        read = row("x", description="width of one conductor element")
        verdict, _rule, _words, reason = validate_answer(
            answer(
                verdict="breaks_a_rule",
                rule="NR-1",
                words=["a single conducting element"],
            ),
            read,
        )
        assert verdict is None
        assert reason == "words_not_in_text"

    def test_an_nr2_break_is_rejected(self):
        read = row("x", description="at the midplane")
        verdict, _rule, _words, reason = validate_answer(
            answer(verdict="breaks_a_rule", rule="NR-2", words=["at the midplane"]),
            read,
        )
        assert verdict is None
        assert reason == "specification_is_not_a_break"

    def test_an_edge_case_keeps_its_rule(self):
        read = row("x")
        verdict, rule, _words, _reason = validate_answer(
            answer(verdict="edge_case", rule="NR-1"), read
        )
        assert (verdict, rule) == ("edge_case", "NR-1")

    def test_an_unknown_verdict_is_rejected(self):
        read = row("x")
        verdict, _rule, _words, reason = validate_answer(answer(verdict="maybe"), read)
        assert verdict is None
        assert reason == "unknown_verdict"


# ---------------------------------------------------------------------------
# The model reads the record whole
# ---------------------------------------------------------------------------


class TestThePrompt:
    def test_the_record_is_in_the_user_message(self):
        read = row(
            "coil_width",
            description="Width of one rectangular conductor element.",
            documentation="A DD description.",
            unit="m",
            source_descriptions=["Source one."],
        )
        messages = model_messages(read)
        assert [message["role"] for message in messages] == ["system", "user"]
        user = messages[1]["content"]
        for text in (
            "coil_width",
            "Unit: m",
            "Width of one rectangular conductor element.",
            "A DD description.",
            "Source one.",
        ):
            assert text in user

    def test_the_prompt_does_not_cue_a_break_on_an_equivalent_term(self):
        """A gas flow rate IS a throughput in Pa.m^3.s^-1, per the unit metadata."""
        system = model_messages(row("gas_flow_of_valve", unit="Pa.m^3.s^-1"))[0][
            "content"
        ]
        assert "gas flow rate the pressure-volume throughput unit" in system
        assert '"pressure-volume throughput" where the name says flow' not in system

    def test_the_prompt_carries_a_sign_convention_the_name_already_states(self):
        system = model_messages(row("effective_turn_count_of_passive_loop"))[0][
            "content"
        ]
        assert 'Where the name carries "effective", "net" or "signed"' in system

    def test_the_string_findings_are_offered_as_hints(self):
        item = row(
            "beryllium_density",
            description="Density of beryllium ions in the plasma.",
        )
        prior = build_rules_read([item], rules_version()).state_for("beryllium_density")
        messages = model_messages(item, prior)
        assert "verify, do not trust" in messages[1]["content"]
        assert "NR-1" in messages[1]["content"]


# ---------------------------------------------------------------------------
# Each ruled category is cued from the record, not from a sample
# ---------------------------------------------------------------------------


class TestTheRuledCategories:
    def test_a_transfer_qualifier_is_cued_to_the_donor(self):
        item = row(
            "co_passing_fast_ion_power_density_due_to_collisions",
            description="Power density transferred to the thermal ions due to "
            "collisions with co-passing fast ions.",
        )
        hints = " ".join(mechanical_hints(item))
        assert "donor population" in hints

    def test_a_count_named_with_a_rate_unit_is_cued(self):
        item = row("neutron_count", description="Number of neutrons.", unit="s^-1")
        hints = " ".join(mechanical_hints(item))
        assert "count while the unit" in hints

    def test_a_bare_rate_head_is_cued_with_what_it_carries(self):
        item = row(
            "impurity_source",
            description="Source of energy density from neutral beam injection.",
            unit="m^-3.s^-1",
        )
        hints = " ".join(mechanical_hints(item))
        assert "head is 'source'" in hints
        assert "'energy'" in hints

    def test_a_power_image_the_record_does_not_use_is_cued(self):
        item = row(
            "absorbed_power",
            description="Launched power of the neutral beams.",
            unit="W",
        )
        hints = " ".join(mechanical_hints(item))
        assert "launched, deposited and absorbed" in hints

    def test_a_photon_radiance_named_bare_is_cued(self):
        item = row(
            "radiance_of_plasma",
            description="Photon radiance of the plasma.",
            unit="m^-2.s^-1.sr^-1",
        )
        hints = " ".join(mechanical_hints(item))
        assert "photon radiance" in hints

    def test_the_wrong_locus_owner_is_cued(self):
        item = row(
            "flux_surface_normal_of_control_surface",
            description="Normal component on a control surface.",
            unit="T",
        )
        hints = " ".join(mechanical_hints(item))
        assert "names the right owner" in hints

    def test_a_settled_sign_named_as_a_parity_is_cued(self):
        item = row(
            "toroidal_parity", description="Sign of the toroidal field.", unit="1"
        )
        hints = " ".join(mechanical_hints(item))
        assert "parity is that sign" in hints

    def test_an_averaging_context_is_not_cued_as_a_break(self):
        item = row(
            "electron_temperature",
            description="Volume-averaged electron temperature of the plasma.",
            unit="eV",
        )
        assert mechanical_hints(item) == []
        system = model_messages(item)[0]["content"]
        assert "an averaging, an integration or where and how" in system
        assert "an integration or averaging:" not in system

    def test_a_generic_parent_is_not_cued_as_a_break(self):
        item = row(
            "coefficient_of_flux_surface",
            description="Coefficient of a flux-surface quantity.",
            unit="1",
        )
        assert mechanical_hints(item) == []
        assert "generic parent name" in model_messages(item)[0]["content"]


# ---------------------------------------------------------------------------
# One verdict per name, with the string read as the pre-filter
# ---------------------------------------------------------------------------


class TestReadingOneName:
    def test_the_model_verdict_is_taken_when_grounded(self):
        item = row(
            "coil_width",
            description="Width of one rectangular conductor element of the coil.",
        )
        prior = build_rules_read([item], rules_version()).state_for("coil_width")
        read = read_name_with_model(
            item,
            prior,
            ask=lambda _messages: (
                answer(
                    verdict="breaks_a_rule",
                    rule="NR-1",
                    words=["one rectangular conductor element"],
                    reason="the definition measures one element",
                ),
                0.0,
            ),
        )
        assert isinstance(read, NameModelRead)
        assert read.result == "breaks_a_rule"
        assert read.rule == "NR-1"
        assert read.words == ("one rectangular conductor element",)
        assert read.evidence == "the definition measures one element"
        assert read.model_calls == 1

    def test_a_rejected_answer_falls_back_to_the_string_read(self):
        item = row("plasma_current", description="Total plasma current.", unit="A")
        prior = build_rules_read([item], rules_version()).state_for("plasma_current")
        read = read_name_with_model(
            item,
            prior,
            ask=lambda _messages: (answer(verdict="maybe"), 0.02),
        )
        assert read.result == prior.result
        assert read.model_rejected == ("unknown_verdict",)
        assert read.usd == 0.02
        assert read.model_verdict is None

    def test_a_string_nr1_break_survives_a_conforming_model(self):
        item = row(
            "beryllium_density",
            description="Density of beryllium ions in the plasma.",
        )
        prior = build_rules_read([item], rules_version()).state_for("beryllium_density")
        assert prior.result == "breaks_a_rule"
        read = read_name_with_model(
            item,
            prior,
            ask=lambda _messages: (answer(verdict="conforms"), 0.0),
        )
        assert read.result == "breaks_a_rule"
        assert read.string_result == "breaks_a_rule"
        assert read.model_verdict == "conforms"

    def test_a_rejected_answer_falls_back_with_the_string_words(self):
        prior = NameRuleRead(
            sn_id="beryllium_density",
            name_stage="reviewed",
            result="breaks_a_rule",
            findings=(
                NamingRuleFinding(
                    rule="NR-1",
                    verdict="breaks_a_rule",
                    words=("beryllium ions",),
                    evidence="the definition counts beryllium ions",
                ),
            ),
            rules_version=rules_version(),
        )
        item = row("beryllium_density", description="Density of beryllium ions.")
        read = read_name_with_model(
            item,
            prior,
            ask=lambda _messages: (
                answer(
                    verdict="breaks_a_rule",
                    rule="NR-2",
                    words=["beryllium ions"],
                ),
                0.0,
            ),
        )
        assert read.result == "breaks_a_rule"
        assert read.rule == "NR-1"
        assert list(read.words) == ["beryllium ions"]
        assert read.model_rejected

    def test_any_string_break_survives_a_conforming_model(self):
        item = row(
            "weight_of_interferometer_beam",
            description="Mass density of the interferometer beam.",
            unit="kg",
        )
        prior = NameRuleRead(
            sn_id="weight_of_interferometer_beam",
            name_stage="reviewed",
            result="breaks_a_rule",
            findings=(
                NamingRuleFinding(
                    rule="NR-5",
                    verdict="breaks_a_rule",
                    words=("weight",),
                    evidence="the name uses a conventional term the definition "
                    "does not measure",
                ),
            ),
            rules_version=rules_version(),
        )
        read = read_name_with_model(
            item,
            prior,
            ask=lambda _messages: (answer(verdict="conforms"), 0.0),
        )
        assert read.result == "breaks_a_rule"
        assert read.rule == "NR-5"
        assert read.model_verdict == "conforms"
        assert "The model read conforms." in read.evidence

    def test_a_ruled_case_goes_to_the_model_and_its_break_stands(self):
        item = row(
            "minor_angle_of_pellet_injector",
            description="Half-opening angle of the pellet injector's cone.",
        )
        prior = build_rules_read([item], rules_version()).state_for(
            "minor_angle_of_pellet_injector"
        )
        called: list = []

        def ask(messages):
            called.append(messages)
            return answer(
                verdict="breaks_a_rule",
                rule="NR-5",
                words=["minor_angle_of_pellet_injector"],
            ), 0.0

        read = read_name_with_model(item, prior, ask=ask)
        assert called
        assert read.result == "breaks_a_rule"
        assert read.rule == "NR-5"


class TestReadingThePopulation:
    def test_every_row_has_one_state_per_name(self):
        rows = [
            row("plasma_current", description="Total plasma current.", unit="A"),
            row(
                "coil_width",
                description="Width of one rectangular conductor element of the coil.",
                unit="m",
            ),
            row("beryllium_density", description="Density of beryllium ions."),
        ]

        def ask(messages):
            user = messages[1]["content"]
            if "coil_width" in user:
                return (
                    answer(
                        verdict="breaks_a_rule",
                        rule="NR-1",
                        words=["one rectangular conductor element"],
                    ),
                    0.5,
                )
            return answer(verdict="conforms"), 0.5

        result = build_model_read(rows, ask=ask)
        assert isinstance(result, ModelReadResult)
        assert result.live_names == 3
        assert result.model_calls == 3
        assert result.usd == 1.5
        assert {state.sn_id for state in result.states} == {
            "plasma_current",
            "coil_width",
            "beryllium_density",
        }
        coil = result.state_for("coil_width")
        assert coil is not None and coil.result == "breaks_a_rule"
        assert result.counts_by_result()["breaks_a_rule"] == 2
        assert result.counts_by_rule()["NR-1"]["breaking"] == 2


class TestTheReadCheckpoint:
    def test_a_resumed_read_does_not_call_the_model_again(self, tmp_path):
        rows = [row("plasma_current", description="Total plasma current.", unit="A")]
        path = tmp_path / "checkpoint.jsonl"
        first = build_model_read(
            rows,
            ask=lambda _messages: (answer(verdict="conforms"), 0.0),
            checkpoint=path,
        )
        called: list = []

        def ask(messages):
            called.append(messages)
            return answer(verdict="conforms"), 0.0

        second = build_model_read(rows, ask=ask, checkpoint=path)
        assert called == []
        assert second.states[0].result == first.states[0].result
        assert second.model_calls == first.states[0].model_calls

    def test_a_checkpoint_at_another_version_is_read_again(self, tmp_path):
        rows = [row("plasma_current", description="Total plasma current.", unit="A")]
        path = tmp_path / "checkpoint.jsonl"
        build_model_read(
            rows,
            ask=lambda _messages: (answer(verdict="conforms"), 0.0),
            rules_version_value="0.0",
            checkpoint=path,
        )
        called: list = []

        def ask(messages):
            called.append(messages)
            return answer(verdict="conforms"), 0.0

        build_model_read(rows, ask=ask, checkpoint=path)
        assert called


class TestATransientFailure:
    def test_a_timed_out_call_is_retried_and_the_read_completes(self, monkeypatch):
        import iter_codex.standard_names.name_reading as reading

        monkeypatch.setattr(reading, "_READ_RETRY_SECONDS", 0.0)
        rows = [row("plasma_current", description="Total plasma current.", unit="A")]
        calls: list[int] = []

        def ask(messages):
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError("Request timed out.")
            return answer(verdict="conforms"), 0.0

        result = build_model_read(rows, ask=ask)
        assert result.live_names == 1
        assert len(calls) == 2

    def test_a_reader_defect_is_not_retried(self):
        rows = [row("plasma_current", description="Total plasma current.", unit="A")]
        calls: list[int] = []

        def ask(messages):
            calls.append(1)
            raise ValueError("a defect in the reader")

        try:
            build_model_read(rows, ask=ask)
        except ValueError:
            pass
        else:  # pragma: no cover - the raise above is the expected path
            raise AssertionError("a reader defect was swallowed")
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# The adopted reader: one whole-rule question at the measured threshold
# ---------------------------------------------------------------------------


def _string_read(name: str, *, result: str = "conforms", findings=()):
    return NameRuleRead(
        sn_id=name,
        name_stage="accepted",
        result=result,
        findings=tuple(findings),
        rules_version=rules_version(),
    )


class TestTheAdoptedReaderIsTheMeasuredOne:
    def test_the_seat_carries_the_measured_model(self):
        assert get_model(ADOPTED_SEAT) == ADOPTED_MODEL
        section = pyproject_section("sn-name-reading-whole-rule")
        assert section["model"] == ADOPTED_MODEL
        assert section["threshold"] == ADOPTED_THRESHOLD

    def test_the_threshold_is_the_one_the_holdout_scored(self):
        scored = scored_reading(rules_version())
        assert adopted_threshold() == scored["threshold"] == ADOPTED_THRESHOLD, (
            f"the configured threshold {adopted_threshold()!r} is not the "
            f"{scored['threshold']!r} recorded by the reading of rules "
            f"{rules_version()}"
        )
        assert get_sn_name_reading_threshold() == scored["threshold"]

    def test_the_question_is_the_one_the_holdout_scored(self):
        scored = scored_reading(rules_version())
        sha = hashlib.sha256(
            question_instructions(whole_rule_question()).encode("utf-8")
        ).hexdigest()
        assert sha == scored["question_sha256"]

    def test_a_probability_at_the_threshold_breaks(self):
        read = read_adopted(
            {"sn_id": "plasma_current", "physics_domain": "equilibrium"},
            adopted_threshold(),
            _string_read("plasma_current"),
        )
        assert read.result == "breaks_a_rule"

    def test_a_probability_below_the_threshold_conforms(self):
        read = read_adopted(
            {"sn_id": "plasma_current", "physics_domain": "equilibrium"},
            ADOPTED_THRESHOLD - 1e-9,
            _string_read("plasma_current"),
        )
        assert read.result == "conforms"

    def test_a_rules_reader_break_stands_when_the_model_conforms(self):
        finding = NamingRuleFinding(
            rule="NR-5",
            verdict="breaks_a_rule",
            words=("magnetic axis",),
            evidence="the name carries a location the definition does not need",
        )
        read = read_adopted(
            {"sn_id": "electron_temperature_at_magnetic_axis"},
            0.01,
            _string_read(
                "electron_temperature_at_magnetic_axis",
                result="breaks_a_rule",
                findings=(finding,),
            ),
        )
        assert read.result == "breaks_a_rule"
        assert read.rule == "NR-5"
        assert read.words == ("magnetic axis",)


class TestTheChatSeatCarriesItsOwnBar:
    def test_pyproject_holds_the_measured_pairing(self):
        from iter_codex import settings

        seat = chat_seat()
        section = settings._get_section("sn-name-reading")
        assert section["model"] == seat.model
        assert float(section["threshold"]) == seat.threshold
        assert settings._MODEL_DEFAULTS["sn-name-reading"] == seat.model

    def test_a_model_the_environment_names_is_refused(self, monkeypatch):
        monkeypatch.setenv(
            "ITER_CODEX_SN_NAME_READING_MODEL",
            "openrouter/anthropic/claude-sonnet-5.5",
        )
        with pytest.raises(SeatCalibrationMismatch):
            chat_seat()

    def test_the_bar_is_the_one_the_holdout_scored_at_the_live_version(self):
        record = json.loads(_CHAT_SEAT.read_text())
        assert record["rules_version"] == rules_version()
        assert chat_seat().threshold == record["fitted_bar"]
        assert chat_seat().question_sha256 == record["question_sha256"]
        assert record["spend"]["usd"] <= record["spend"]["ceiling_usd"]

    def test_every_consumer_asks_the_seat_for_its_model(self, monkeypatch):
        from iter_codex import settings
        from iter_codex.discovery.base import llm
        from iter_codex.standard_names import name_reading

        seen: dict[str, str] = {}

        def fake(model, messages, response_model, **kwargs):
            seen["model"] = model
            return NameModelAnswer(verdict="conforms"), 0.0, {}

        # The seat and the configured default are deliberately different here,
        # so a reader that reaches around the seat for the configured model
        # reports the wrong one instead of passing on equal strings.
        crafted = SeatCalibration(
            model="crafted/seat-model",
            threshold=0.35,
            rules_version=rules_version(),
            question_sha256=chat_seat().question_sha256,
        )
        monkeypatch.setattr(settings, "get_model", lambda seat: "crafted/default-only")
        monkeypatch.setattr(name_reading, "chat_seat", lambda model=None: crafted)
        monkeypatch.setattr(llm, "call_llm_structured", fake)
        ask_model([{"role": "user", "content": "Name: plasma_current"}])
        assert seen["model"] == "crafted/seat-model"

    def test_the_seat_applies_its_bar_to_the_answers_probability(self):
        from iter_codex.standard_names.name_reading import (
            RESULT_BREAKS,
            RESULT_CONFORMS,
            validate_answer,
        )

        row = {
            "sn_id": "plasma_current",
            "unit": "A",
            "description": "Current flowing in the plasma.",
        }
        answer = NameModelAnswer(
            verdict="breaks_a_rule",
            probability_of_break=chat_seat().threshold - 0.01,
            rule="NR-1",
            words=["plasma"],
        )
        assert validate_answer(answer, row)[0] is None
        above = answer.model_copy(
            update={"probability_of_break": chat_seat().threshold}
        )
        assert validate_answer(above, row)[0] == RESULT_BREAKS
        conforming = answer.model_copy(
            update={"verdict": "conforms", "probability_of_break": 0.99}
        )
        assert validate_answer(conforming, row)[0] == RESULT_CONFORMS

    def test_the_previous_local_seats_bar_is_refused_with_the_new_model(self):
        prior = json.loads(_BOTH_READERS.read_text())
        previous_model = prior["design"]["threshold"]["arms"][MODEL_SEAT]["model"]
        previous_bar = prior["sample"]["thresholds"]["chat_calibrated"]
        assert previous_model != chat_seat().model
        previous = SeatCalibration(
            model=previous_model,
            threshold=previous_bar,
            rules_version=rules_version(),
            question_sha256=prior["sample"]["question_sha256"],
        )
        with pytest.raises(SeatCalibrationMismatch):
            previous.for_model(chat_seat().model)
        with pytest.raises(SeatCalibrationMismatch):
            chat_seat(previous_model)


class TestTheWholeRuleSeatCarriesItsBarAndMinimum:
    def test_pyproject_holds_the_measured_trio(self):
        from iter_codex import settings

        seat = whole_rule_seat()
        section = settings._get_section("sn-name-reading-whole-rule")
        assert section["model"] == seat.model == ADOPTED_MODEL
        assert float(section["threshold"]) == seat.threshold == ADOPTED_THRESHOLD
        assert float(section["min-score"]) == seat.min_score
        assert settings._MODEL_DEFAULTS["sn-name-reading-whole-rule"] == seat.model

    def test_an_environment_model_is_refused(self, monkeypatch):
        monkeypatch.setenv(
            "ITER_CODEX_SN_NAME_READING_WHOLE_RULE_MODEL",
            "openrouter/anthropic/claude-sonnet-5.5",
        )
        with pytest.raises(SeatCalibrationMismatch):
            whole_rule_seat()

    def test_an_environment_bar_is_refused(self, monkeypatch):
        monkeypatch.setenv("ITER_CODEX_SN_NAME_READING_THRESHOLD", "0.30")
        with pytest.raises(SeatCalibrationMismatch):
            whole_rule_seat()

    def test_an_environment_minimum_is_refused(self, monkeypatch):
        monkeypatch.setenv("ITER_CODEX_SN_NAME_READING_ACCEPTANCE_MIN_SCORE", "0.80")
        with pytest.raises(SeatCalibrationMismatch):
            whole_rule_seat()

    def test_a_configuration_minimum_is_refused(self, monkeypatch):
        from iter_codex import settings

        original = settings._get_section

        def moved(section):
            found = dict(original(section))
            if section == "sn-name-reading-whole-rule":
                found["min-score"] = 0.80
            return found

        monkeypatch.setattr(settings, "_get_section", moved)
        with pytest.raises(SeatCalibrationMismatch, match="acceptance"):
            whole_rule_seat()

    def test_a_settings_default_model_is_refused(self, monkeypatch):
        from iter_codex import settings

        monkeypatch.setattr(settings, "_get_section", lambda section: {})
        defaults = dict(settings._MODEL_DEFAULTS)
        defaults["sn-name-reading-whole-rule"] = "openrouter/anthropic/claude-haiku-5.5"
        monkeypatch.setattr(settings, "_MODEL_DEFAULTS", defaults)
        with pytest.raises(SeatCalibrationMismatch):
            whole_rule_seat()

    def test_the_measurement_is_the_live_rules_version(self):
        measured = json.loads(_WHOLE_RULE_FIT.read_text())
        assert WHOLE_RULE_SEAT.rules_version == measured["rules_version"]
        assert WHOLE_RULE_SEAT.rules_version == rules_version()
        assert WHOLE_RULE_SEAT.question_sha256 == measured["question_sha256"]
        assert WHOLE_RULE_SEAT.threshold == measured["threshold"]
        assert measured["calibration_count"] == 291
        assert measured["isolation"]["rows_before"] == 292
        assert [row["name"] for row in measured["isolation"]["excluded"]] == ["radius"]
        assert measured["floor"]["floor_met"]


class TestTheCatalogRecord:
    def _read(self, delta: float):
        states = tuple(
            read_adopted(
                {"sn_id": f"name_{index}", "physics_domain": domain},
                delta,
                _string_read(f"name_{index}"),
            )
            for index, domain in enumerate(("equilibrium", "equilibrium", "transport"))
        )
        return AdoptedCatalogRead(
            live_names=len(states),
            rules_version=rules_version(),
            model=ADOPTED_MODEL,
            threshold=ADOPTED_THRESHOLD,
            states=states,
            model_calls=len(states),
            usd=0.25,
        )

    def test_counts_by_result_and_domain(self):
        reading = self._read(ADOPTED_THRESHOLD + 0.1)
        assert reading.counts_by_result()["breaks_a_rule"] == 3
        domains = reading.counts_by_domain()
        assert domains["equilibrium"] == {
            "live": 2,
            "breaking": 2,
            "edge_case": 0,
            "refused": 0,
        }
        assert domains["transport"]["live"] == 1

    def test_counts_by_rule_carry_an_unattributed_bucket(self):
        reading = self._read(ADOPTED_THRESHOLD + 0.1)
        counts = reading.counts_by_rule()
        assert counts["unattributed"] == 3
        assert set(counts) == set(NAMING_RULES) | {"unattributed"}

    def test_the_record_carries_every_break_and_the_spend(self):
        record = self._read(ADOPTED_THRESHOLD + 0.1).to_record(ceiling_usd=5.0)
        assert len(record["breaks"]) == 3
        assert all(break_["evidence"] for break_ in record["breaks"])
        assert record["spend"]["usd"] == 0.25
        assert record["spend"]["within_ceiling"] is True
        assert record["design"]["question_sha256"]

    def test_a_refusal_is_kept_in_the_record(self):
        read = read_adopted(
            {"sn_id": "plasma_current", "physics_domain": "equilibrium"},
            None,
            _string_read("plasma_current"),
        )
        assert read.result == "refused"
        reading = AdoptedCatalogRead(
            live_names=1,
            rules_version=rules_version(),
            model=ADOPTED_MODEL,
            threshold=ADOPTED_THRESHOLD,
            states=(read,),
            model_calls=0,
            usd=0.0,
        )
        assert reading.to_record()["refusals"] == [
            {"name": "plasma_current", "reason": "no_probability"}
        ]


class TestEveryNameIsReadOnce:
    def test_one_call_per_name_and_a_repair_set_from_the_same_reading(self):
        rows = [
            row(
                "plasma_current",
                description="Total plasma current.",
                unit="A",
                physics_domain="equilibrium",
            ),
            row(
                "electron_temperature",
                description="Electron temperature.",
                unit="eV",
                physics_domain="transport",
            ),
        ]
        calls: list[str] = []

        def ask(item):
            calls.append(item["sn_id"])
            return ADOPTED_THRESHOLD + 0.1, 0.01

        reading = build_adopted_read(rows, ask=ask)
        assert sorted(calls) == sorted(item["sn_id"] for item in rows)
        assert reading.model_calls == 2
        assert len(reading.breaks) == 2
        repair = repair_set(reading)
        assert len(repair) == 2
        assert all(entry["rules_version"] == rules_version() for entry in repair)

    def test_a_resumed_read_does_not_call_the_model_again(self, tmp_path):
        rows = [
            row(
                "plasma_current",
                description="Total plasma current.",
                unit="A",
                physics_domain="equilibrium",
            )
        ]
        path = tmp_path / "checkpoint.jsonl"
        build_adopted_read(rows, ask=lambda _item: (0.1, 0.0), checkpoint=path)
        calls: list = []
        second = build_adopted_read(
            rows, ask=lambda item: calls.append(item) or (0.1, 0.0), checkpoint=path
        )
        assert calls == []
        assert second.live_names == 1


class TestAnOlderRulesVersionIsRefused:
    def test_a_reading_at_a_rules_version_older_than_the_adopted_one_is_refused(self):
        rows = [
            row(
                "plasma_current",
                description="Total plasma current.",
                unit="A",
                physics_domain="equilibrium",
            )
        ]
        calls: list = []
        try:
            build_adopted_read(
                rows,
                ask=lambda item: calls.append(item) or (0.1, 0.1),
                rules_version_value="3.5",
            )
        except RulesVersionBehindAdopted as exc:
            assert "3.5" in str(exc)
        else:  # pragma: no cover - the refusal above is the expected path
            raise AssertionError("an older rules version was read anyway")
        assert calls == []

    def test_one_name_read_at_an_older_version_is_refused(self):
        with pytest.raises(RulesVersionBehindAdopted):
            read_adopted(
                {"sn_id": "plasma_current", "physics_domain": "equilibrium"},
                0.1,
                _string_read("plasma_current"),
                rules_version_value="3.4",
            )
