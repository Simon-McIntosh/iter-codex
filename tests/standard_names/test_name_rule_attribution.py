"""The per-rule reader that names the rules a refusal breaks."""

import pytest

from iter_codex.standard_names import name_rule_attribution as attribution
from iter_codex.standard_names.audits import NAMING_RULES
from iter_codex.standard_names.name_reading import rules_config, rules_version

ROW = {
    "sn_id": "electron_temperature_projection_count",
    "unit": "1",
    "definition": "The number of projections of the electron temperature.",
    "documentation": "The number of projections of the electron temperature.",
    "source_descriptions": [],
}


def _live_rule_ids() -> list[str]:
    return [str(rule["id"]) for rule in rules_config()["composition_rules"]]


def test_every_live_rule_is_asked_one_question_of_its_own():
    questions = attribution.rule_questions()

    assert list(questions) == _live_rule_ids()
    assert len(questions) >= 40
    rendered = attribution.rendered_rules()
    for rule_id, question in questions.items():
        assert question["type"] == "noul"
        assert rendered[rule_id]["title"] in question["instructions"]
        assert rules_version() in question["instructions"]


def test_a_question_carries_its_rule_text_forms_and_rulings():
    rendered = attribution.rendered_rules()
    config = rules_config()
    rules = {str(rule["id"]): rule for rule in config["composition_rules"]}
    rulings: dict[str, list[str]] = {}
    for entry in config.get("edge_case_rulings") or []:
        rulings.setdefault(str(entry.get("rule") or ""), []).append(
            str(entry.get("ruling") or "").strip()
        )

    for rule_id, body in rendered.items():
        assert body["title"] == str(rules[rule_id].get("title") or rule_id)
        assert str(rules[rule_id].get("rule") or "").strip() in body["text"]
        for example in rules[rule_id].get("examples_good") or ():
            assert example in body["text"]
        for example in rules[rule_id].get("examples_bad") or ():
            assert example in body["text"]
        for ruling in rulings.get(rule_id, ()):
            assert ruling in body["text"]


def test_an_example_equal_to_the_scored_name_is_omitted():
    rules = {str(rule["id"]): rule for rule in rules_config()["composition_rules"]}
    rendered = attribution.rendered_rules()
    rule_id, example = next(
        (rule_id, str(items[0]))
        for rule_id, rule in rules.items()
        if (
            items := list(rule.get("examples_good") or ())
            + list(rule.get("examples_bad") or ())
        )
    )

    assert example in rendered[rule_id]["text"]
    omitted = attribution.rendered_rules(omit_examples=[example])
    assert example not in omitted[rule_id]["text"]


def test_reading_keeps_only_the_rules_that_were_asked():
    def ask(row, questions):
        answered = dict.fromkeys(questions, 0.05)
        answered.pop(next(iter(questions)))
        answered["not_a_rule"] = 0.99
        return answered, 0.0004

    read = attribution.read_rule_probabilities(ROW, ask=ask)

    assert read.rules_version == rules_version()
    assert "not_a_rule" not in read.probabilities
    assert len(read.probabilities) == len(_live_rule_ids()) - 1
    assert read.cost_usd == pytest.approx(0.0004)
    assert len(read.refusals) == 1


def test_a_rule_at_the_threshold_is_named_and_below_it_is_not():
    first, second = _live_rule_ids()[:2]
    read = attribution.RuleAttribution(
        rules_version=rules_version(),
        probabilities={first: attribution.RULE_BREAK_THRESHOLD, second: 0.01},
        cost_usd=0.0,
    )

    failing = read.failing()

    assert [item.rule for item in failing] == [first]
    documents = attribution.refusal_documents(read)
    assert [document["id"] for document in documents] == [f"rule:{first}"]
    document = documents[0]
    assert document["veto"] is True
    assert document["probability"] == pytest.approx(attribution.RULE_BREAK_THRESHOLD)
    assert document["rules_version"] == rules_version()
    assert attribution.rendered_rules()[first]["title"] in document["criterion"]


def test_a_conforming_name_draws_no_rule():
    read = attribution.RuleAttribution(
        rules_version=rules_version(),
        probabilities=dict.fromkeys(_live_rule_ids(), 0.0),
        cost_usd=0.0,
    )

    assert read.failing() == ()
    assert attribution.refusal_documents(read) == []


def test_the_named_rules_are_ordered_by_probability():
    ids = _live_rule_ids()[:3]
    read = attribution.RuleAttribution(
        rules_version=rules_version(),
        probabilities={ids[0]: 0.5, ids[1]: 0.9, ids[2]: 0.7},
        cost_usd=0.0,
    )

    assert [item.rule for item in read.failing()] == [ids[1], ids[2], ids[0]]


def test_rule_identities_are_distinct_keys():
    ids = _live_rule_ids()
    slugs = [attribution.rule_slug(rule_id) for rule_id in ids]

    assert len(set(slugs)) == len(ids)


def test_the_rules_a_refusal_names_render_in_the_refine_prompt():
    from iter_codex.llm.prompt_loader import render_prompt

    read = attribution.RuleAttribution(
        rules_version=rules_version(),
        probabilities={_live_rule_ids()[0]: 0.87},
        cost_usd=0.0,
    )
    documents = attribution.refusal_documents(read)
    checks = [
        {
            **document,
            "segment": ROW["sn_id"],
            "sentence": "",
            "evidence": (
                f"name `{ROW['sn_id']}` with its record `{ROW['definition']}` gives "
                f"{document['id']} a break probability 0.8700 at or above 0.3000 "
                f"(rules {rules_version()})"
            ),
        }
        for document in documents
    ]
    text = render_prompt(
        "sn/refine_name_user",
        {
            "item": {
                "path": "x/y",
                "id": ROW["sn_id"],
                "description": ROW["definition"],
                "dd_description": ROW["definition"],
            },
            "chain_length": 1,
            "failed_checks": checks,
            "hybrid_neighbours": [],
            "grammar": {},
        },
    )

    assert checks[0]["id"] in text
    assert "Probability: 0.8700" in text
    assert checks[0]["criterion"] in text
    assert "break probability 0.8700" in text


def test_the_whole_rules_document_and_a_rule_question_share_one_builder(
    monkeypatch,
):
    from iter_codex.standard_names import name_reading

    seen: list[str] = []
    original = name_reading.rule_block

    def recording(rule, rulings=(), **kwargs):
        seen.append(str(rule.get("id")))
        return original(rule, rulings, **kwargs)

    monkeypatch.setattr(name_reading, "rule_block", recording)
    name_reading.reading_rules_text.cache_clear()
    try:
        name_reading.reading_rules_text()
        whole_document = list(seen)
        seen.clear()
        attribution.rendered_rules()
        per_rule = list(seen)
    finally:
        name_reading.reading_rules_text.cache_clear()

    assert whole_document == [
        rule_id for rule_id in _live_rule_ids() if rule_id in NAMING_RULES
    ]
    assert per_rule == _live_rule_ids()


def test_a_scored_name_is_dropped_from_the_forms_it_would_appear_in():
    rule = next(
        rule
        for rule in rules_config()["composition_rules"]
        if rule.get("examples_bad")
    )
    rule_id = str(rule["id"])
    scored = str(rule["examples_bad"][0])

    assert scored in attribution.rendered_rules()[rule_id]["text"]
    without = attribution.rendered_rules(omit_examples=[scored])[rule_id]["text"]
    assert scored not in without
    assert str(rule["rule"]).strip() in without
