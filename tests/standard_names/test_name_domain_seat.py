"""The name-domain seat runs only the model and bar somebody measured."""

from __future__ import annotations

import asyncio
import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from iter_codex import settings
from iter_codex.definitions.physics import DOMAINS_SCHEMA
from iter_codex.standard_names import domain_decision as dd
from iter_codex.standard_names.name_reading import SeatCalibrationMismatch

_REPO = Path(__file__).resolve().parents[2]
_IDS_MAP: dict[str, str] = {"equilibrium": "equilibrium", "transport": "transport"}


def _section(name: str) -> dict:
    data = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["iter-codex"][name]


def test_the_section_holds_the_measured_model_and_bar():
    section = _section("sn-name-domain")
    assert section["model"] == dd.NAME_DOMAIN_SEAT.model
    assert section["threshold"] == pytest.approx(dd.NAME_DOMAIN_SEAT.threshold)


def test_the_measured_bar_is_the_one_the_section_configured():
    assert dd.name_domain_seat().threshold == pytest.approx(
        dd.NAME_DOMAIN_SEAT.threshold
    )


def test_an_environment_model_override_is_refused(monkeypatch):
    monkeypatch.setenv(
        "ITER_CODEX_SN_NAME_DOMAIN_MODEL", "openrouter/openai/gpt-6-luna"
    )
    with pytest.raises(SeatCalibrationMismatch, match="cannot be paired"):
        dd.name_domain_seat()


def test_an_environment_bar_override_is_refused(monkeypatch):
    monkeypatch.setenv("ITER_CODEX_SN_NAME_DOMAIN_THRESHOLD", "0.55")
    with pytest.raises(SeatCalibrationMismatch, match="no measurement pairs"):
        dd.name_domain_seat()


def test_a_bar_moved_in_the_section_without_a_refit_is_refused(monkeypatch):
    """The negative control: an edited bar alone must not reach the decision."""
    monkeypatch.delenv("ITER_CODEX_SN_NAME_DOMAIN_THRESHOLD", raising=False)
    monkeypatch.setattr(
        settings,
        "_get_section",
        lambda name: {"threshold": 0.71, "model": dd.NAME_DOMAIN_SEAT.model},
    )
    with pytest.raises(SeatCalibrationMismatch, match="no measurement pairs"):
        dd.name_domain_seat()


def test_the_recorded_bar_is_the_one_the_measurement_fitted():
    results = (
        _REPO
        / "docs/evidence/fragments/sn-full-dd-continuation/name-domain-fit-results.json"
    )
    assert results.exists(), "the fit this bar came from is committed beside it"
    payload = json.loads(results.read_text(encoding="utf-8"))
    assert payload["question_sha256"] == dd.NAME_DOMAIN_SEAT.question_sha256
    assert payload["fitted"]["bar"] == pytest.approx(dd.NAME_DOMAIN_SEAT.threshold)


def test_the_settings_default_agrees_with_the_measurement():
    """The pyproject section is not configured, the fallback must not drift either."""
    assert settings._MODEL_DEFAULTS["sn-name-domain"] == dd.NAME_DOMAIN_SEAT.model
    with pytest.raises(SeatCalibrationMismatch, match="cannot be paired"):
        dd.NAME_DOMAIN_SEAT.for_pairing(
            "openrouter/anthropic/claude-haiku-5.5", dd.NAME_DOMAIN_SEAT.threshold
        )


def test_the_question_digest_covers_the_guidance_text():
    assert (
        dd.guidance_sha256() == hashlib.sha256(DOMAINS_SCHEMA.read_bytes()).hexdigest()
    )
    body = f"{dd.QUESTION}\n{dd.INSTRUCTIONS}\n{dd.guidance_sha256()}"
    assert dd.question_sha256() == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert dd.NAME_DOMAIN_SEAT.question_sha256 == dd.question_sha256()
    assert dd.NAME_DOMAIN_SEAT.rules_version.endswith(dd.question_sha256()[:12])


def test_the_dd_path_classifier_keeps_its_own_seat_and_bar():
    """A different question of a different model, so a different section."""
    section = _section("sn-domain-tree")
    assert section["threshold"] == pytest.approx(0.8)
    assert dd.SEAT != "sn-domain-tree"
    assert section["model"] == dd.NAME_DOMAIN_SEAT.model


def _answer(choice: str, probability: float) -> dict:
    return {dd.QUESTION: {"choice": choice, "probabilities": {choice: probability}}}


def _batch(answer: dict | None):
    async def run(states, question, **_kwargs):  # noqa: ANN001, ANN002
        return [[answer] for _ in states], 0.0

    return run


def test_a_probability_at_the_bar_is_decided(monkeypatch):
    bar = dd.NAME_DOMAIN_SEAT.threshold
    sources = {
        "dd:equilibrium/time_slice/profiles_1d/psi": "equilibrium",
        "dd:transport/model/profiles_1d/psi": "transport",
    }
    monkeypatch.setattr(dd, "decide_batch", _batch(_answer("equilibrium", bar)))
    decision = asyncio.run(
        dd.decide_domain("n", "", sources, _IDS_MAP, model=dd.NAME_DOMAIN_SEAT.model)
    )
    assert decision.decided and decision.choice == "equilibrium"


def test_a_probability_just_below_the_bar_is_undecided(monkeypatch):
    bar = dd.NAME_DOMAIN_SEAT.threshold
    sources = {
        "dd:equilibrium/time_slice/profiles_1d/psi": "equilibrium",
        "dd:transport/model/profiles_1d/psi": "transport",
    }
    monkeypatch.setattr(dd, "decide_batch", _batch(_answer("equilibrium", bar - 1e-9)))
    decision = asyncio.run(
        dd.decide_domain("n", "", sources, _IDS_MAP, model=dd.NAME_DOMAIN_SEAT.model)
    )
    assert not decision.decided
    assert "below the bar" in (decision.undecided_reason or "")
