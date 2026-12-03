"""One versioned house-style file serves the docs stage and the reader."""

from __future__ import annotations

import pytest

from iter_codex.standard_names import prose_adjudicator, prose_policy
from iter_codex.standard_names.review.audits import run_style_policy_checks

_CONFORMING = "Number density of argon ions on the last closed flux surface."
_META_OPENING = "This quantity represents the number density of argon ions."


def test_one_versioned_file_is_the_only_style_policy() -> None:
    """The docs stage and the reader read the same file and version."""
    config = prose_policy.house_style_config()
    version = prose_policy.house_style_version()
    assert version and version != "unknown"
    assert version == str(config["version"])

    # The banned-prose vocabulary is the file's, not a second copy in code.
    assert set(prose_policy.BANNED_PROSE_PATTERNS) == set(config["banned_prose"])
    assert prose_policy.META_LANGUAGE_PATTERNS

    # The rule text the reader asks against is rendered from that file.
    rules_text = prose_policy.house_style_rules_text()
    for rule in config["rules"]:
        assert f"## {rule['id']} " in rules_text
        assert str(rule["statement"]).strip().splitlines()[0] in rules_text

    # The adjudicator's prompt carries the same rendered rules, so a rule
    # cannot reach one consumer and miss the other.
    system = prose_policy.house_style_system_prompt()
    assert rules_text in system

    messages = prose_adjudicator.style_messages("argon_density", _CONFORMING)
    assert messages[0]["content"] == system


def test_meta_language_opening_is_flagged() -> None:
    """HS-1 is the opening rule; a self-referential opening breaks it."""
    findings = prose_policy.style_policy_findings(_META_OPENING)
    assert [finding.rule for finding in findings] == ["HS-1"]
    assert (
        "this quantity represents"
        in prose_policy.meta_language_matches(_META_OPENING)[0].lower()
    )


def test_canonical_opening_is_not_flagged() -> None:
    """A description that states the quantity is not reported."""
    assert prose_policy.style_policy_findings(_CONFORMING) == []
    assert prose_policy.meta_language_matches(_CONFORMING) == []


def test_negative_control_meta_language_rewrite_is_flagged() -> None:
    """A conforming description rewritten to talk about itself is caught.

    The mutation is the control the section declares: the canonical opening is
    replaced by the meta-language form and the detector must change verdict.
    """
    canonical = _CONFORMING
    rewritten = canonical.replace(
        "Number density of argon ions",
        "This quantity represents the number density of argon ions",
    )
    assert rewritten != canonical
    assert prose_policy.style_policy_findings(canonical) == []
    assert "HS-1" in {
        finding.rule for finding in prose_policy.style_policy_findings(rewritten)
    }


def test_docs_stage_reports_style_findings_by_rule() -> None:
    """The audit stage emits the same finding the reader asks about."""
    findings = run_style_policy_checks(
        [{"id": "argon_density", "description": _META_OPENING, "documentation": ""}]
    )
    assert [finding.finding_type for finding in findings] == ["house_style"]
    assert findings[0].detail.startswith("HS-1:")

    clean = run_style_policy_checks(
        [{"id": "argon_density", "description": _CONFORMING, "documentation": ""}]
    )
    assert clean == []


def test_banned_prose_is_counted_under_the_style_rule() -> None:
    """HS-4 carries the existing banned-prose vocabulary, unchanged."""
    counts = prose_policy.style_policy_counts(
        "The magnetic field is typically 5 T and is obtained from a fit."
    )
    assert counts["HS-4"] == 2
    assert prose_policy.banned_prose_findings(
        "The magnetic field is typically 5 T and is obtained from a fit."
    ) == {"typical_values": 1, "estimator_recipe": 1, "procedural_padding": 0}


@pytest.mark.parametrize(
    ("answer", "grounded"),
    [
        (prose_adjudicator.StyleVerdict(verdict="conforms"), True),
        (
            prose_adjudicator.StyleVerdict(
                verdict="breaks", rule="HS-1", quote="This quantity represents"
            ),
            True,
        ),
        (
            prose_adjudicator.StyleVerdict(
                verdict="breaks", rule="HS-1", quote="not in the text"
            ),
            False,
        ),
        (
            prose_adjudicator.StyleVerdict(verdict="breaks", rule="HS-9", quote="x"),
            False,
        ),
        (prose_adjudicator.StyleVerdict(verdict="maybe"), False),
    ],
)
def test_a_break_is_taken_only_when_grounded(
    answer: prose_adjudicator.StyleVerdict, grounded: bool
) -> None:
    """A flag rests on a rule id and a quote copied from the text."""
    ok, _why = prose_adjudicator.validate_style_answer(answer, _META_OPENING)
    assert ok is grounded


def test_confidence_is_the_probability_the_verdict_is_correct() -> None:
    """A breaking verdict uses confidence; a conforming one uses its complement."""
    breaks = prose_adjudicator.StyleVerdict(verdict="breaks", confidence=0.8)
    conforms = prose_adjudicator.StyleVerdict(verdict="conforms", confidence=0.8)
    assert prose_adjudicator.style_probability(breaks, grounded=True) == 0.8
    assert prose_adjudicator.style_probability(
        conforms, grounded=True
    ) == pytest.approx(0.2)
    assert prose_adjudicator.style_probability(breaks, grounded=False) == 0.5


def test_measurement_refuses_a_quoted_description() -> None:
    """Description leakage is refused even when the name is absent."""
    from iter_codex.standard_names.reader_measurement import (
        ArmScores,
        LabelSet,
        Population,
        QuestionForm,
        QuestionQuotesScoredText,
        measure,
    )

    description = "Heat stored in a constructed quartz pellet."
    population = Population(
        names=("constructed_pellet_heat", "constructed_crystal_force"),
        seeds=(0, 1),
        texts=(description, "Force applied to a constructed test crystal."),
    )
    kwargs = {
        "population": population,
        "labels": LabelSet(labels=(0, 1), provenance="independent hand reading"),
        "arms": (ArmScores(name="constructed-reader", probabilities=(0.1, 0.9)),),
        "negative_control": LabelSet(labels=(0, 1), provenance="constructed-reader"),
        "replicates": 2,
        "pair_replicates": 2,
    }
    clean = measure(
        question=QuestionForm(kind="probe", text="Judge agreement."), **kwargs
    )
    assert clean["status"] == "complete"
    with pytest.raises(QuestionQuotesScoredText, match="quotes scored descriptions"):
        measure(
            question=QuestionForm(kind="probe", text="Judge agreement. " + description),
            **kwargs,
        )
    # Whitespace and case cannot disguise a copied description.
    with pytest.raises(QuestionQuotesScoredText):
        measure(
            question=QuestionForm(
                kind="probe", text=description.upper().replace(" ", "\n")
            ),
            **kwargs,
        )


def test_scored_texts_must_align_with_population() -> None:
    from iter_codex.standard_names.reader_measurement import Population

    with pytest.raises(ValueError, match="align"):
        Population(names=("a", "b"), seeds=(0, 1), texts=("one",))


def test_docs_stage_and_description_reader_render_one_version(monkeypatch) -> None:
    from iter_codex.llm import prompt_loader

    monkeypatch.setattr(
        prompt_loader, "render_prompt", lambda name, context: "Docs prompt"
    )
    rules = prose_policy.description_rules_text()
    assert f"Description rules version: {prose_policy.house_style_version()}" in rules
    assert prose_policy.documentation_system_prompt({}).endswith(rules)
    for rule in prose_policy.house_style_config()["description_rules"]:
        assert rule["id"] in rules
        assert "Constructed" in rule["counterexample"]
        assert "Constructed" in rule["conforming"]
        assert rule["counterexample"] in rules
        assert rule["conforming"] in rules


def test_description_rules_do_not_quote_scored_or_held_out_items() -> None:
    import json
    from pathlib import Path

    from iter_codex.standard_names.reader_measurement import (
        Population,
        QuestionForm,
        validate_question,
    )

    fragments = Path(__file__).resolve().parents[2] / "docs/evidence/fragments"
    paths = [
        fragments / "decision-reading-lifts-sn-quality/description-reading-labels.json",
        fragments / "names-follow-the-rules/decision-model-bakeoff.json",
        fragments / "names-follow-the-rules/round-three/holdout-packet.json",
        fragments
        / "decision-reading-lifts-sn-quality/coordinator-holdout-reading.json",
        fragments
        / "decision-reading-lifts-sn-quality/final-holdout/holdout-packet.json",
    ]
    records: dict[str, str] = {}

    def collect(value):
        if isinstance(value, dict):
            name = value.get("name") or value.get("sn_id")
            if isinstance(name, str):
                records[name] = value.get("description") or ""
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    for path in paths:
        assert path.is_file(), path
        data = json.loads(path.read_text())
        collect(data)
        # A description label points to the exact committed sheet it judged.
        if isinstance(data, list):
            sheets = {row.get("provenance", {}).get("sheet") for row in data}
            for sheet in sheets - {None}:
                collect(json.loads((fragments.parents[2] / sheet).read_text()))
    assert len(records) >= 995
    validate_question(
        Population(
            names=tuple(records),
            seeds=(0,) * len(records),
            texts=tuple(records.values()),
        ),
        QuestionForm(
            kind="description-rules", text=prose_policy.description_rules_text()
        ),
    )


def test_description_measurement_excludes_changed_documentation(
    tmp_path, monkeypatch
) -> None:
    import importlib.util
    import json
    from pathlib import Path
    from types import SimpleNamespace

    path = (
        Path(__file__).resolve().parents[2]
        / "docs/evidence/fragments/decision-reading-lifts-sn-quality/description-reading-round-two.py"
    )
    spec = importlib.util.spec_from_file_location("description_measurement", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = {
        "same": {
            "description": "A constructed definition.",
            "documentation": "Its identifying scope.",
        },
        "changed": {
            "description": "Another constructed definition.",
            "documentation": "Its labelled scope.",
        },
    }
    live = {k: dict(v) for k, v in rows.items()}
    live["same"]["documentation"] = "Its  identifying\n scope."
    live["changed"]["documentation"] = "A different scope."
    previous = SimpleNamespace(
        load_sheets=lambda: (rows, {}),
        load_live=lambda: live,
        _row_text=lambda row: str(row),
    )
    monkeypatch.setattr(module, "load_previous", lambda: previous)
    monkeypatch.setattr(module, "HERE", tmp_path)
    (tmp_path / "description-reading-labels.json").write_text(
        json.dumps([{"name": k, "label": 0} for k in rows])
    )
    _, items, _ = module.inputs()
    assert items[0]["unchanged"] is True
    assert items[1]["unchanged_description"] is True
    assert items[1]["unchanged"] is False
