"""The seven naming rules live in one versioned file and reach the prompts.

Each adopted naming rule states what a name must carry, carries at least one
worked example outside the scored population, and reaches the generation,
refinement and review prompts through the same file.
Removing a rule from the file therefore removes it from every rendered prompt,
which is what these tests detect.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RULE_IDS = tuple(f"NR-{n}" for n in range(1, 8))


def _rules_config() -> dict:
    from iter_codex.llm.prompt_loader import load_prompt_config

    return load_prompt_config("sn_composition_rules")


def _rules_by_id() -> dict[str, dict]:
    return {rule["id"]: rule for rule in _rules_config()["composition_rules"]}


def _scored_names() -> set[str]:
    fragments = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"
    scored = json.loads((fragments / "name-reading-round-two.json").read_text())
    return {row["name"] for row in scored["samples"]}


def _protected_holdout_names() -> set[str]:
    fragments = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"
    packet_rows = json.loads(
        (fragments / "round-three/holdout-packet.json").read_text()
    )
    return {row["name"] for row in packet_rows}


def _assert_examples_exclude_scored_names(names: set[str]) -> None:
    overlap = names & _scored_names()
    assert not overlap, f"examples quote scored names: {sorted(overlap)}"


def _assert_no_protected_holdout_names(names: set[str]) -> None:
    overlap = names & _protected_holdout_names()
    assert not overlap, f"rules quote protected holdout names: {sorted(overlap)}"


def _all_rule_and_ruling_examples(config: dict) -> set[str]:
    names = set(re.findall(r"`([a-z][a-z0-9_]*)`", json.dumps(config)))
    for rule in config["composition_rules"]:
        names.update(rule.get("examples_good") or [])
        names.update(rule.get("examples_bad") or [])
    names.update(row["example"] for row in config["edge_case_rulings"])
    names.update(
        row["example"]
        for row in config.get("open_edge_cases", [])
        if row.get("example")
    )
    return names


@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_rule_is_present_and_states_a_rule(rule_id: str) -> None:
    rule = _rules_by_id().get(rule_id)
    assert rule is not None, f"{rule_id} is missing from sn_composition_rules.yaml"
    assert rule.get("title"), f"{rule_id} has no title"
    assert str(rule.get("rule", "")).strip(), f"{rule_id} has no rule text"


@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_rule_carries_an_unscored_worked_example(rule_id: str) -> None:
    rule = _rules_by_id()[rule_id]
    examples = list(rule.get("examples_good") or []) + list(
        rule.get("examples_bad") or []
    )
    assert examples, f"{rule_id} carries no worked example"
    _assert_examples_exclude_scored_names(set(examples))


def test_protected_name_guard_refuses_a_planted_holdout_name() -> None:
    packet_path = (
        REPO_ROOT
        / "docs/evidence/fragments/names-follow-the-rules/round-three/holdout-packet.json"
    )
    packet_rows = json.loads(packet_path.read_text())
    assert len(packet_rows) == 100
    planted_name = packet_rows[0]["name"]
    with pytest.raises(AssertionError, match="rules quote protected holdout names"):
        _assert_no_protected_holdout_names({planted_name})


def test_version_is_declared() -> None:
    from iter_codex.llm.prompt_loader import composition_rules_version

    cfg = _rules_config()
    assert cfg.get("version"), "sn_composition_rules.yaml declares no version"
    assert str(cfg["version"]) == "3.14"
    assert composition_rules_version() == str(cfg["version"])


def test_nc8_states_the_test_that_separates_a_quantity_word_from_a_container() -> None:
    """NC-8 names the test, so two readers resolve a bare noun the same way.

    The rule used to forbid a bare generic noun without saying what
    distinguished it from a bare noun that is the vocabulary's own word for one
    quantity, which is why the same short names split between readers. The
    clarified wording carries that test and both sides of it.
    """
    rule = _rules_by_id()["NC-8"]
    text = " ".join(str(rule["rule"]).split())
    assert "Test the name by asking what quantity the word alone names" in text
    assert "container the quantity is stored in" in text
    assert (
        "the word alone names the quantity and the definition supplies the measure"
        in text
    )
    assert "Never emit a bare generic noun" not in text, (
        "NC-8 still carries the wording that names no test"
    )
    assert rule["examples_bad"] == ["geometry", "data", "value"]
    assert rule["examples_good"] == ["hard_xray_emissivity", "safety_factor"]


@pytest.mark.parametrize(
    ("ruling", "rendered_text"),
    (
        (
            "part ownership",
            "A quantity of one part of an object names that part.",
        ),
        (
            "transported quantity",
            "A transport coefficient names the quantity it transports.",
        ),
        (
            "transfer donor",
            "When the definition identifies one specific donor",
        ),
        (
            "name-reading scope",
            "A name that agrees with its own definition conforms",
        ),
        (
            "extent",
            "An extent names the full measure between its two sides.",
        ),
        (
            "allowable bound",
            "An allowable bound names the bound, not the quantity it bounds.",
        ),
        (
            "path distance",
            "A distance measured along a path is a coordinate accumulated from the",
        ),
    ),
)
def test_each_new_ruling_reaches_every_naming_prompt(
    ruling: str, rendered_text: str, compose_context
) -> None:
    from iter_codex.llm.prompt_loader import render_prompt

    for prompt_name in (
        "sn/generate_name_system",
        "sn/refine_name_system",
        "sn/review_names_system",
    ):
        rendered = render_prompt(prompt_name, dict(compose_context))
        assert rendered_text in rendered, (
            f"{ruling} is absent from {prompt_name}'s rendered rules"
        )


def test_rulings_are_logged_with_a_date_and_an_example() -> None:
    """`edge_case_rulings` is the lead's ruling log.

    Every ruling carries an ISO date, the rule it settles, an unscored
    example, and the disposition text. A case the coordinating session has a
    disposition for but the lead has not ruled on belongs in
    `open_edge_cases`, each dated, named by an incumbent example, and marked
    as awaiting a ruling.
    """
    cfg = _rules_config()
    assert cfg.get("edge_case_rulings"), (
        "edge_case_rulings is the lead's ruling log; a ruled case belongs here "
        "and an unruled one in open_edge_cases"
    )
    for ruling in cfg.get("edge_case_rulings"):
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ruling.get("date", ""))), (
            f"edge-case ruling has no ISO date: {ruling!r}"
        )
        assert ruling.get("example"), f"edge-case ruling names no example: {ruling!r}"
        assert ruling.get("rule"), f"edge-case ruling names no rule: {ruling!r}"
        assert str(ruling.get("ruling", "")).strip(), (
            f"edge-case ruling carries no disposition: {ruling!r}"
        )

    cases = cfg.get("open_edge_cases") or []
    for case in cases:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(case.get("date", ""))), (
            f"open edge case has no ISO date: {case!r}"
        )
        assert case.get("example"), f"open edge case names no example: {case!r}"
        assert case.get("proposed_disposition"), (
            f"open edge case has no proposed disposition: {case!r}"
        )
        assert case.get("status") == "awaiting lead ruling", (
            f"open edge case is not awaiting a ruling: {case!r}"
        )


def test_ruling_examples_are_marked_as_counterexamples() -> None:
    import yaml

    rules_path = Path(
        os.environ.get(
            "SN_COMPOSITION_RULES_FILE",
            str(REPO_ROOT / "iter_codex/llm/config/sn_composition_rules.yaml"),
        )
    )
    config = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    rulings = [row["ruling"] for row in config["edge_case_rulings"]]
    quantity_units = next(text for text in rulings if text.startswith("Quantity, unit"))
    power_kind = next(text for text in rulings if text.startswith("Kind of power"))

    assert "are counterexamples" in quantity_units
    assert "is a counterexample" in quantity_units
    assert "as in `pressure_bessel_1`" not in quantity_units
    assert "as in `neutral_particle_flux_at_wall_due_to_pumping`" not in quantity_units
    assert (
        "as in `total_particle_source_rate_due_to_neutral_beam_shinethrough`"
        not in quantity_units
    )
    assert "is a counterexample" in power_kind
    assert "as in `thermal_ion_power_at_inside_flux_surface`" not in power_kind


def test_all_rule_and_ruling_examples_exclude_scored_names() -> None:
    config = _rules_config()
    _assert_examples_exclude_scored_names(_all_rule_and_ruling_examples(config))


def test_all_rule_and_ruling_examples_exclude_protected_holdout_names() -> None:
    config = _rules_config()
    _assert_no_protected_holdout_names(_all_rule_and_ruling_examples(config))


def test_population_rulings_and_parent_examples_are_explicit() -> None:
    config = _rules_config()
    rulings = "\n".join(row["ruling"] for row in config["edge_case_rulings"])
    for phrase in (
        "names the receiving population",
        "appears only in the `due_to` clause",
        "never a bare quantity",
        "A bare `state` is not a settled term",
        "`charge_state`",
        "`internal_state`",
    ):
        assert phrase in rulings
    parent = _rules_by_id()["NR-4"]
    assert "absorbed_wave_power" in parent["examples_good"]
    assert "generic parent" in parent["rule"]


@pytest.fixture(scope="module")
def compose_context() -> dict:
    from iter_codex.standard_names.context import (
        build_compose_context,
        clear_context_cache,
    )

    clear_context_cache()
    return build_compose_context()


@pytest.mark.parametrize(
    "prompt_name",
    (
        "sn/generate_name_system",
        "sn/refine_name_system",
        "sn/review_names_system",
    ),
)
@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_rule_renders_in_prompt(
    prompt_name: str, rule_id: str, compose_context
) -> None:
    from iter_codex.llm.prompt_loader import render_prompt

    rule = _rules_by_id()[rule_id]
    rendered = render_prompt(prompt_name, dict(compose_context))
    assert f"{rule_id} {rule['title']}" in rendered, (
        f"{rule_id} did not render into {prompt_name}: the rule is not reaching "
        "the prompt from sn_composition_rules.yaml"
    )


@pytest.mark.parametrize(
    "prompt_name",
    (
        "sn/generate_name_system",
        "sn/refine_name_system",
        "sn/review_names_system",
    ),
)
def test_the_prompt_states_the_rules_version(prompt_name: str, compose_context) -> None:
    """A rendered prompt says which version of the rules it carries."""
    from iter_codex.llm.prompt_loader import composition_rules_version, render_prompt

    version = composition_rules_version()
    assert version, "sn_composition_rules.yaml declares no version"
    rendered = render_prompt(prompt_name, dict(compose_context))
    assert f"Rules version: {version}" in rendered, (
        f"{prompt_name} renders no rules version: a reader cannot tell which "
        "version of the rules the prompt carries"
    )
    for phrase in (
        "the receiving population",
        "never a bare quantity",
        "A bare `state` is not a settled term",
        "`charge_state`",
        "`internal_state`",
    ):
        assert phrase in rendered
