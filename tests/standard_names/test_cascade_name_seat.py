"""The name route's model and bar are one measured pair.

The bar decides whether a standard name is accepted, so a bar paired with a
model it was not fitted on would decide on an unmeasured question. The seat
refuses that pairing from every source it can arrive from, and the recorded fit
is checked against the measurement it was read from.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from iter_codex.standard_names.name_reading import SeatCalibrationMismatch
from iter_codex.standard_names.review import cascade

MEASUREMENT = (
    Path(cascade.__file__).parents[3]
    / "docs/evidence/fragments/sn-full-dd-continuation/cascade-name-fit-results.json"
)


def _clean(monkeypatch) -> dict:
    """A judgment whose read checks are supplied rather than answered."""
    monkeypatch.setattr(
        cascade, "rubric_scores", lambda axis, judgment, fit: {"readability": 20.0}
    )
    return {"contradiction_veto": False, "checks": {}, "quality": 1.0}


def test_the_section_holds_the_measured_pair():
    from iter_codex.settings import get_model, get_sn_cascade_name_threshold

    assert get_model("sn-cascade-name") == cascade.NAME_ROUTE_SEAT.model
    assert get_sn_cascade_name_threshold() == cascade.NAME_ROUTE_SEAT.threshold


def test_the_seat_resolves_the_measured_pair():
    seat = cascade.name_route_seat()

    assert seat.model == cascade.NAME_ROUTE_SEAT.model
    assert seat.threshold == cascade.NAME_ROUTE_SEAT.threshold
    assert seat.question_sha256 == cascade.checks_question_sha256()
    assert seat.rules_version == cascade.name_question_identity()


def test_the_recorded_bar_is_the_one_the_measurement_fitted():
    recorded = json.loads(MEASUREMENT.read_text())

    assert recorded["seat"] == cascade.NAME_ROUTE_SECTION
    assert recorded["question_sha256"] == cascade.NAME_ROUTE_SEAT.question_sha256
    assert recorded["model"] == cascade.NAME_ROUTE_SEAT.model
    assert recorded["fitted"]["bar"] == cascade.NAME_ROUTE_SEAT.threshold
    assert recorded["planted_floor"]["defect_arm_accepts"] == 0, (
        "every name planted with a contradicted description must be refused"
    )
    validation = recorded["fitted"]["validation"]["balanced_accuracy"]
    assert validation > recorded["floor_control"]["p95_balanced_accuracy"], (
        "the fitted bar must clear the label-shuffle floor on held-out names"
    )
    carried = recorded["carried_bar_at_this_question"]["validation"]
    assert validation > carried["balanced_accuracy"], (
        "the refit must beat the cutoff carried from the earlier population"
    )


def test_the_production_route_applies_the_seat_bar_not_the_earlier_cutoff(monkeypatch):
    """A score below the earlier cutoff but above this bar is now accepted."""
    earlier = cascade._calibration()["name"]["accept_threshold"]
    seat = cascade.NAME_ROUTE_SEAT.threshold
    assert seat < earlier
    between = (seat + earlier) / 2

    accepted = cascade.route_name(_clean(monkeypatch), probability=between)
    refused = cascade.route_name(_clean(monkeypatch), probability=seat / 2)

    assert accepted.route == "accept"
    assert refused.route == "refine"


def test_a_bar_moved_in_the_section_without_a_refit_is_refused(monkeypatch):
    """Moving the configured bar without refitting must not decide."""
    from iter_codex import settings

    original = settings._get_section

    def moved(name):
        section = original(name)
        if name == "sn-cascade-name":
            return {**section, "threshold": cascade.NAME_ROUTE_SEAT.threshold + 0.05}
        return section

    monkeypatch.setattr(settings, "_get_section", moved)
    with pytest.raises(SeatCalibrationMismatch):
        cascade.name_route_seat()
    with pytest.raises(SeatCalibrationMismatch):
        cascade.route_name(_clean(monkeypatch), probability=0.9)


def test_an_environment_bar_is_refused(monkeypatch):
    monkeypatch.setenv("ITER_CODEX_SN_CASCADE_NAME_THRESHOLD", "0.9")

    with pytest.raises(SeatCalibrationMismatch):
        cascade.name_route_seat()


def test_an_environment_model_is_refused(monkeypatch):
    monkeypatch.setenv(
        "ITER_CODEX_SN_CASCADE_NAME_MODEL", "openrouter/openai/gpt-6.1-sol"
    )

    with pytest.raises(SeatCalibrationMismatch):
        cascade.name_route_seat()


def test_a_judging_model_that_is_not_the_fitted_one_is_refused(monkeypatch):
    """The bar was fitted on the answers of the model the deciding pass calls."""
    from iter_codex import settings

    original = settings._get_section

    def moved(name):
        section = original(name)
        if name == "sn-judge":
            return {**section, "model": "typesafe/jev-1.15"}
        return section

    monkeypatch.setattr(settings, "_get_section", moved)
    with pytest.raises(SeatCalibrationMismatch):
        cascade.name_route_seat()


def test_a_changed_question_identity_is_refused(monkeypatch):
    """A bar survives only while the questions it was measured on do."""
    monkeypatch.setattr(cascade, "checks_question_sha256", lambda: "0" * 64)

    with pytest.raises(SeatCalibrationMismatch):
        cascade.name_route_seat()


def test_an_unreadable_answer_abstains(monkeypatch):
    """The name route decides on a Jev score, so a missing score must not decide."""
    with pytest.raises(ValueError):
        cascade.route_name(_clean(monkeypatch), probability=None)


def test_an_unmeasured_pairing_cannot_be_constructed():
    with pytest.raises(SeatCalibrationMismatch):
        cascade.NAME_ROUTE_SEAT.for_pairing(
            "openrouter/openai/gpt-6.1-sol", cascade.NAME_ROUTE_SEAT.threshold
        )
    with pytest.raises(SeatCalibrationMismatch):
        cascade.NAME_ROUTE_SEAT.for_pairing(cascade.NAME_ROUTE_SEAT.model, 0.5)


def test_the_dd_path_classifier_keeps_its_own_key():
    """The DD-path classifier is a separate judgment, still unmeasured."""
    from iter_codex.settings import get_model

    assert get_model("sn-domain-tree") == "typesafe/jev-1.14"
    assert cascade.NAME_ROUTE_SECTION != "sn-domain-tree"
    assert cascade.NAME_ROUTE_SECTION != cascade.DOCS_ROUTE_SECTION


@pytest.mark.asyncio
async def test_a_refit_observes_scores_while_a_stale_route_refuses(monkeypatch):
    from dataclasses import replace

    from iter_codex.standard_names.review import jev_review

    path = MEASUREMENT.with_name("cascade-name-fit-run.py")
    spec = importlib.util.spec_from_file_location("name_bar_fitter", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        cascade,
        "NAME_ROUTE_SEAT",
        replace(cascade.NAME_ROUTE_SEAT, rules_version="unmeasured"),
    )
    monkeypatch.setattr(
        jev_review,
        "review_names",
        AsyncMock(
            return_value=SimpleNamespace(
                items=[{"answered": True, "categories": {}, "checks": {}}], cost=0.25
            )
        ),
    )
    monkeypatch.setattr(cascade, "name_semantic_reader", lambda: "whole-rule")
    monkeypatch.setattr(
        cascade,
        "whole_rule_semantic",
        lambda item: (0.9, 0.125, {"threshold": 0.5}),
    )
    monkeypatch.setattr(cascade, "score_name_review", lambda judgment: 0.8)

    with pytest.raises(SeatCalibrationMismatch, match="question changed"):
        cascade.name_route_seat()
    score, failed, cost = await module.observe({"id": "plasma_current"}, "judge")
    assert score == 0.8
    assert failed == [cascade.READER_REFUSAL_CHECK]
    assert cost == 0.375


def test_fitting_spend_counts_every_receipt_for_a_repeated_identity(
    tmp_path, monkeypatch
):
    path = MEASUREMENT.with_name("cascade-name-fit-run.py")
    spec = importlib.util.spec_from_file_location("name_spend_fitter", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    receipts = tmp_path / "readings.jsonl"
    receipts.write_text(
        "\n".join(
            json.dumps({"key": "base:electron_temperature", "cost_usd": cost})
            for cost in (0.25, 0.5)
        )
        + "\n"
    )
    assert len(module._load(receipts)) == 1
    assert module._spend(receipts) == pytest.approx(0.75)
