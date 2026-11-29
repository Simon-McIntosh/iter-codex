"""The seven naming rules live in one versioned file and reach the prompts.

Each adopted naming rule states what a name must carry, carries at least one
worked example drawn from the held-out incumbents, and is rendered into the
name-generation, refinement and name-review prompts by loading that same file.
Removing a rule from the file therefore removes it from every rendered prompt,
which is what these tests detect.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = (
    REPO_ROOT
    / "docs"
    / "evidence"
    / "fragments"
    / "sn-case-file-generation"
    / "incumbent-failures-under-codified-rules.json"
)

RULE_IDS = tuple(f"NR-{n}" for n in range(1, 8))


def _rules_config() -> dict:
    from iter_codex.llm.prompt_loader import load_prompt_config

    return load_prompt_config("sn_composition_rules")


def _rules_by_id() -> dict[str, dict]:
    return {rule["id"]: rule for rule in _rules_config()["composition_rules"]}


def _incumbent_members() -> set[str]:
    data = json.loads(CASE_FILE.read_text(encoding="utf-8"))
    members: set[str] = set()
    for section in (
        "real_defects",
        "borderline",
        "not_defects_under_the_rules",
    ):
        for row in data.get(section, []):
            if row.get("member"):
                members.add(row["member"])
    return members


@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_rule_is_present_and_states_a_rule(rule_id: str) -> None:
    rule = _rules_by_id().get(rule_id)
    assert rule is not None, f"{rule_id} is missing from sn_composition_rules.yaml"
    assert rule.get("title"), f"{rule_id} has no title"
    assert str(rule.get("rule", "")).strip(), f"{rule_id} has no rule text"


@pytest.mark.parametrize("rule_id", RULE_IDS)
def test_rule_carries_a_worked_example_from_the_incumbents(rule_id: str) -> None:
    rule = _rules_by_id()[rule_id]
    examples = list(rule.get("examples_good") or []) + list(
        rule.get("examples_bad") or []
    )
    assert examples, f"{rule_id} carries no worked example"
    incumbents = _incumbent_members()
    drawn = [example for example in examples if example in incumbents]
    assert drawn, (
        f"{rule_id} carries examples {examples!r} but none of them is one of "
        "the 33 incumbents"
    )


def test_version_is_declared() -> None:
    from iter_codex.llm.prompt_loader import composition_rules_version

    cfg = _rules_config()
    assert cfg.get("version"), "sn_composition_rules.yaml declares no version"
    assert composition_rules_version() == str(cfg["version"])


def test_rulings_list_starts_empty_and_cases_await_a_ruling() -> None:
    """`edge_case_rulings` holds the lead's rulings; it begins with none.

    Cases the coordinating session has a disposition for but the lead has not
    ruled on belong in `open_edge_cases`, each dated, named by an incumbent
    example, and marked as awaiting a ruling.
    """
    cfg = _rules_config()
    assert cfg.get("edge_case_rulings") == [], (
        "edge_case_rulings is the lead's ruling log and starts empty; an "
        "unruled case belongs in open_edge_cases"
    )
    for ruling in cfg.get("edge_case_rulings") or []:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ruling.get("date", ""))), (
            f"edge-case ruling has no ISO date: {ruling!r}"
        )
        assert ruling.get("example"), f"edge-case ruling names no example: {ruling!r}"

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
