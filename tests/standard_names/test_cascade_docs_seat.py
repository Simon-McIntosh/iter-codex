"""The documentation route's model and bar are one measured pair.

The bar decides whether a name's documentation is accepted, so a bar paired
with a model it was not fitted on would decide on an unmeasured question. The
seat refuses that pairing from every source it can arrive from, and the
recorded fit is checked against the measurement it was read from.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from iter_codex.standard_names.name_reading import SeatCalibrationMismatch
from iter_codex.standard_names.review import cascade

MEASUREMENT = (
    Path(cascade.__file__).parents[3]
    / "docs/evidence/fragments/sn-full-dd-continuation/cascade-docs-fit-results.json"
)


def _clean(monkeypatch, score: float = 0.95) -> dict:
    """A documentation judgment whose checks all passed at *score*."""
    from iter_codex.standard_names.review.checks import DOCS_DIMENSIONS

    monkeypatch.setattr(
        cascade,
        "rubric_scores",
        lambda axis, judgment, fit: dict.fromkeys(DOCS_DIMENSIONS, score * 20),
    )
    return {"contradiction_veto": False, "checks": {}, "quality": score}


def test_the_section_holds_the_measured_pair():
    from iter_codex.settings import get_model, get_sn_cascade_docs_threshold

    assert get_model("sn-cascade-docs") == cascade.DOCS_ROUTE_SEAT.model
    assert get_sn_cascade_docs_threshold() == cascade.DOCS_ROUTE_SEAT.threshold


def test_the_seat_resolves_the_measured_pair():
    seat = cascade.docs_route_seat()

    assert seat.model == cascade.DOCS_ROUTE_SEAT.model
    assert seat.threshold == cascade.DOCS_ROUTE_SEAT.threshold
    assert seat.question_sha256 == cascade.checks_question_sha256()


def test_the_recorded_bar_is_the_one_the_measurement_fitted():
    recorded = json.loads(MEASUREMENT.read_text())

    assert recorded["seat"] == cascade.DOCS_ROUTE_SECTION
    assert recorded["question_sha256"] == cascade.DOCS_ROUTE_SEAT.question_sha256
    assert recorded["fitted"]["bar"] == cascade.DOCS_ROUTE_SEAT.threshold
    control = recorded["negative_control"]
    assert control["route_refused"] == control["n"], (
        "every planted contradiction must route away from acceptance"
    )
    assert recorded["planted_floor"]["defect_arm_accepts"] == 0
    assert recorded["instrument_correction"]["what"]


def test_the_production_route_applies_the_seat_bar_not_the_earlier_cutoff(monkeypatch):
    """A score between the two cutoffs is refused, which only the seat does."""
    earlier = cascade._calibration()["docs"]["accept_threshold"]
    seat = cascade.DOCS_ROUTE_SEAT.threshold
    assert earlier < seat
    between = (seat + earlier) / 2

    accepted = cascade.route_docs(_clean(monkeypatch, (seat + 1) / 2), probability=0.9)
    refused = cascade.route_docs(_clean(monkeypatch, between), probability=0.9)

    assert accepted.route == "accept"
    assert refused.route == "refine"


def test_a_bar_moved_in_the_section_without_a_refit_is_refused(monkeypatch):
    """Moving the configured bar without refitting must not decide."""
    from iter_codex import settings

    original = settings._get_section

    def moved(name):
        section = original(name)
        if name == "sn-cascade-docs":
            return {**section, "threshold": cascade.DOCS_ROUTE_SEAT.threshold + 0.05}
        return section

    monkeypatch.setattr(settings, "_get_section", moved)
    with pytest.raises(SeatCalibrationMismatch):
        cascade.docs_route_seat()
    with pytest.raises(SeatCalibrationMismatch):
        cascade.route_docs(_clean(monkeypatch), probability=0.9)


def test_an_environment_bar_is_refused(monkeypatch):
    monkeypatch.setenv("ITER_CODEX_SN_CASCADE_DOCS_THRESHOLD", "0.9")

    with pytest.raises(SeatCalibrationMismatch):
        cascade.docs_route_seat()


def test_an_environment_model_is_refused(monkeypatch):
    monkeypatch.setenv(
        "ITER_CODEX_SN_CASCADE_DOCS_MODEL", "openrouter/openai/gpt-6.1-sol"
    )

    with pytest.raises(SeatCalibrationMismatch):
        cascade.docs_route_seat()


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
        cascade.docs_route_seat()


def test_a_changed_question_identity_is_refused(monkeypatch):
    """A bar survives only while the questions it was measured on do."""
    monkeypatch.setattr(cascade, "checks_question_sha256", lambda: "0" * 64)

    with pytest.raises(SeatCalibrationMismatch):
        cascade.docs_route_seat()


def test_an_unreadable_answer_abstains(monkeypatch):
    """A route whose decided quantity cannot be read refuses to decide.

    The docs route decides on the rubric total, so an unreadable rubric answer
    is the abstention: the route raises rather than routing on a missing score,
    and the deciding pass records the item as unjudged.
    """

    def unreadable(axis, judgment, fit):
        raise ValueError("incomplete rubric answers for completeness")

    monkeypatch.setattr(cascade, "rubric_scores", unreadable)
    with pytest.raises(ValueError):
        cascade.route_docs({"contradiction_veto": False, "checks": {}}, probability=0.9)


def test_an_unmeasured_pairing_cannot_be_constructed():
    with pytest.raises(SeatCalibrationMismatch):
        cascade.DOCS_ROUTE_SEAT.for_pairing(
            "openrouter/openai/gpt-6.1-sol", cascade.DOCS_ROUTE_SEAT.threshold
        )
    with pytest.raises(SeatCalibrationMismatch):
        cascade.DOCS_ROUTE_SEAT.for_pairing(cascade.DOCS_ROUTE_SEAT.model, 0.5)


def test_the_docs_path_sits_below_its_own_seat():
    """The DD-path classifier keeps its own key and is not this seat."""
    from iter_codex.settings import get_model

    assert get_model("sn-domain-tree") == "typesafe/jev-1.14"
    assert cascade.DOCS_ROUTE_SECTION != "sn-domain-tree"
