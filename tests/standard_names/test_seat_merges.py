"""Guards for review controls closed by reusing a route's own answer.

Each control here decides something without a fitted bar of its own. They were
closed by merging them under the seat that owns the question: a carried cutoff
lives in the review calibration artifact, a name-definition answer is one check
of the documentation route, a quorum spread decides a review cycle rather than
an acceptance, and a banned-prose verdict is evidence to the convergence gate.
Every guard fails if one of those controls starts deciding on a private value
instead of the owner's.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from iter_codex.standard_names.review import cascade, jev_review

pytestmark = pytest.mark.usefixtures("_decisions_key")

_THRESHOLDS = {
    "accept_threshold": 0.4,
    "score_kind": "logistic",
    "rubric": {},
}


@pytest.fixture
def planted(monkeypatch):
    """Score every dimension from one planted quality, so a route can be read."""
    from iter_codex.standard_names.review.checks import (
        DOCS_DIMENSIONS,
        NAME_DIMENSIONS,
    )

    monkeypatch.setattr(
        cascade,
        "rubric_scores",
        lambda axis, judgment, fit: {
            dimension: float(judgment.get("quality", 0.9)) * 20
            for dimension in (NAME_DIMENSIONS if axis == "name" else DOCS_DIMENSIONS)
        },
    )
    return _THRESHOLDS


@pytest.fixture
def carried(monkeypatch):
    """Serve a moved cutoffs block, so a value read from elsewhere shows."""
    values = {"check_fail_probability": 0.5, "contradiction_veto_probability": 0.3}

    def _plant(**moved: float) -> dict[str, dict[str, Any]]:
        block = {
            key: {"value": moved.get(key, value), "provenance": "planted"}
            for key, value in values.items()
        }
        monkeypatch.setattr(cascade, "_carried_cutoffs", lambda: block)
        return block

    return _plant


def _judgment(**checks: Any) -> dict[str, Any]:
    return {"quality": 0.9, "checks": checks}


def test_a_check_failure_cutoff_is_read_from_the_artifact(carried, planted):
    """A moved artifact cutoff moves the check decision, at the artifact's value."""
    record = {"answered": True, "failure_probability": 0.6}
    carried()
    route = cascade._route(
        "name", _judgment(units_in_prose=record), 0.9, thresholds=planted
    )
    assert route.check_details["units_in_prose"]["cutoff"] == 0.5

    carried(check_fail_probability=0.7)
    route = cascade._route(
        "name", _judgment(units_in_prose=record), 0.9, thresholds=planted
    )
    assert "units_in_prose" not in route.check_details

    carried(check_fail_probability=0.55)
    route = cascade._route(
        "name", _judgment(units_in_prose=record), 0.9, thresholds=planted
    )
    assert route.check_details["units_in_prose"]["cutoff"] == 0.55


def test_the_route_and_the_reader_agree_on_one_check_cutoff(carried, planted):
    """The ceiling a route reports is the ceiling the check reader compares to."""
    carried(check_fail_probability=0.4)
    assert jev_review.check_fail_probability() == 0.4
    record = {"answered": True, "failure_probability": 0.45}
    route = cascade._route(
        "name", _judgment(units_in_prose=record), 0.9, thresholds=planted
    )
    assert route.check_details["units_in_prose"]["cutoff"] == 0.4


def test_a_cutoff_the_artifact_does_not_carry_is_refused(monkeypatch):
    """An unrecorded cutoff cannot reach a decision through a silent default."""
    monkeypatch.setattr(cascade, "_carried_cutoffs", lambda: {})
    with pytest.raises(ValueError, match="carries no cutoff"):
        cascade.policy_value("check_fail_probability")
    with pytest.raises(ValueError, match="carries no cutoff"):
        jev_review.contradiction_veto_probability()


def test_a_docs_contradiction_veto_reads_the_artifact_cutoff(carried, planted):
    """One veto value serves the claim reader and the route's capped score."""
    carried(contradiction_veto_probability=0.3)
    judgment = {
        "quality": 0.95,
        "checks": {},
        "contradiction_veto": True,
        "raw_claim_answers": [
            {"probabilities": {"contradicts": 0.35, "says nothing": 0.1}}
        ],
        "contradiction_reason": "unit conflicts with the source",
    }
    route = cascade._route("docs", judgment, 0.95, thresholds=planted)
    assert route.route == "refine"
    assert route.check_details["claim_contradicts_source"]["cutoff"] == 0.3
    assert route.decision_score < cascade.DEFAULT_MIN_SCORE
    assert [hold["kind"] for hold in route.holds] == ["cascade_contradiction"]


def test_the_quorum_spread_decides_a_cycle_and_never_acceptance(monkeypatch, planted):
    """An acceptance route never reads the spread that requests a further cycle."""
    import iter_codex.settings as settings

    def _refuse() -> float:
        raise AssertionError("an acceptance route read the cycle spread")

    monkeypatch.setattr(settings, "get_sn_review_disagreement_threshold", _refuse)
    for axis in ("name", "docs"):
        route = cascade._route(axis, _judgment(), 0.9, thresholds=planted)
        assert route.route == "accept"


def test_the_name_definition_answer_is_one_documentation_check():
    """The definition reader's answer is a docs-axis check the route scores."""
    from iter_codex.standard_names.review.checks import load_review_checks
    from iter_codex.standard_names.review.name_definition_seat import (
        QUALIFIER_KINDS,
    )

    checks = {check.id: check for check in load_review_checks()[0]}
    check = checks["definition_qualifier_absent_from_name"]
    assert check.axis == "docs"
    assert check.dimension in cascade._rubric_check_dimensions("docs").values()
    assert tuple(check.question.options) == QUALIFIER_KINDS


def test_the_definition_reader_owns_the_only_class_list():
    """The taxonomy's options and the reader's classes cannot drift apart."""
    from iter_codex.standard_names.review.checks import load_review_checks
    from iter_codex.standard_names.review.name_definition_seat import (
        AGREEING_KIND,
        QUALIFIER_KINDS,
    )

    checks = {check.id: check for check in load_review_checks()[0]}
    options = tuple(checks["definition_qualifier_absent_from_name"].question.options)
    assert options == QUALIFIER_KINDS
    assert options.count(AGREEING_KIND) == 1


def test_a_banned_prose_verdict_carries_no_probability_to_compare(monkeypatch):
    """The gate reads the verdict alone, and a failed call keeps the grep flag."""
    from iter_codex.discovery.base import llm as call_layer
    from iter_codex.standard_names import prose_adjudicator

    def _answer(genuine: bool):
        async def _call(**_kwargs: Any):
            return (
                prose_adjudicator.ProseVerdict(
                    genuine_banned=genuine, reason="planted"
                ),
                0.0,
                None,
            )

        return _call

    def _adjudicate() -> bool:
        return asyncio.run(
            prose_adjudicator._adjudicate_one(
                "local/test",
                "temperature",
                "typical values are 5 keV",
                {"recipe": 1},
                reasoning_effort=None,
                service="standard-names",
            )
        )

    monkeypatch.setattr(call_layer, "acall_llm_structured", _answer(True))
    assert _adjudicate() is True
    monkeypatch.setattr(call_layer, "acall_llm_structured", _answer(False))
    assert _adjudicate() is False

    async def _fail(**_kwargs: Any):
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(call_layer, "acall_llm_structured", _fail)
    assert _adjudicate() is True


def test_the_prose_verdict_schema_has_no_confidence_channel():
    """A bar cannot be fitted to a channel the answer does not carry."""
    from iter_codex.standard_names.prose_adjudicator import ProseVerdict

    assert set(ProseVerdict.model_fields) == {"genuine_banned", "reason"}
