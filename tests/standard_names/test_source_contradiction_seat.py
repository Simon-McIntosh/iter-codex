"""The source-text seat runs only the model and bar somebody measured.

A source is refused before composition when its own text contradicts itself.
The seat that reads the text carries a model and a bar fitted together on
labelled contradictory and sound sources, and the guard here holds the three
places that bar can be set — the seat record, the pyproject section and the
settings fallback — to the one measurement, so an edited bar or a substitute
model is refused rather than run.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import tomllib
from pathlib import Path

import pytest

from iter_codex import settings
from iter_codex.standard_names import source_contradiction as sc
from iter_codex.standard_names.name_reading import SeatCalibrationMismatch
from iter_codex.standard_names.worker_tasks import (
    worker_extraction_and_enrichment as we,
)

_REPO = Path(__file__).resolve().parents[2]
_FIT = (
    _REPO
    / "docs/evidence/fragments/sn-full-dd-continuation/contradiction-fit-results.json"
)


def _section(name: str) -> dict:
    data = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["iter-codex"][name]


def test_the_section_holds_the_measured_model_and_bar():
    section = _section("sn-source-contradiction")
    assert section["model"] == sc.SOURCE_CONTRADICTION_SEAT.model
    assert section["threshold"] == pytest.approx(sc.SOURCE_CONTRADICTION_SEAT.threshold)


def test_the_measured_bar_is_the_one_the_section_configured():
    assert sc.source_contradiction_seat().threshold == pytest.approx(
        sc.SOURCE_CONTRADICTION_SEAT.threshold
    )


def test_an_environment_model_override_is_refused(monkeypatch):
    monkeypatch.setenv(
        "ITER_CODEX_SN_SOURCE_CONTRADICTION_MODEL", "openrouter/openai/gpt-6-luna"
    )
    with pytest.raises(SeatCalibrationMismatch, match="cannot be paired"):
        sc.source_contradiction_seat()


def test_an_environment_bar_override_is_refused(monkeypatch):
    monkeypatch.setenv(
        "ITER_CODEX_SN_SOURCE_CONTRADICTION_THRESHOLD",
        str(sc.SOURCE_CONTRADICTION_SEAT.threshold + 0.1),
    )
    with pytest.raises(SeatCalibrationMismatch, match="no measurement pairs"):
        sc.source_contradiction_seat()


def test_a_bar_moved_in_the_section_without_a_refit_is_refused(monkeypatch):
    """The negative control: an edited bar alone must not reach the decision."""
    monkeypatch.delenv("ITER_CODEX_SN_SOURCE_CONTRADICTION_THRESHOLD", raising=False)
    monkeypatch.setattr(
        settings,
        "_get_section",
        lambda name: {"threshold": 0.71, "model": sc.SOURCE_CONTRADICTION_SEAT.model},
    )
    with pytest.raises(SeatCalibrationMismatch, match="no measurement pairs"):
        sc.source_contradiction_seat()


def test_the_recorded_bar_is_the_one_the_measurement_fitted():
    assert _FIT.exists(), "the fit this bar came from is committed beside it"
    payload = json.loads(_FIT.read_text(encoding="utf-8"))
    assert payload["question_sha256"] == sc.SOURCE_CONTRADICTION_SEAT.question_sha256
    assert payload["fitted"]["bar"] == pytest.approx(
        sc.SOURCE_CONTRADICTION_SEAT.threshold
    )


def test_the_settings_fallback_does_not_drift_from_the_measurement(monkeypatch):
    monkeypatch.delenv("ITER_CODEX_SN_SOURCE_CONTRADICTION_THRESHOLD", raising=False)
    monkeypatch.setattr(settings, "_get_section", lambda name: {})
    assert settings.get_sn_source_contradiction_threshold() == pytest.approx(
        sc.SOURCE_CONTRADICTION_SEAT.threshold
    )
    assert settings._MODEL_DEFAULTS["sn-source-contradiction"] == (
        sc.SOURCE_CONTRADICTION_SEAT.model
    )


def test_the_question_digest_covers_the_instructions():
    body = f"{sc.QUESTION}\n{sc.INSTRUCTIONS}"
    assert sc.question_sha256() == hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert sc.SOURCE_CONTRADICTION_SEAT.question_sha256 == sc.question_sha256()
    assert sc.SOURCE_CONTRADICTION_SEAT.rules_version.endswith(
        sc.question_sha256()[:12]
    )


def test_an_edited_question_is_a_different_seat(monkeypatch):
    """The bar was fitted at this text: changing it must not keep the bar."""
    monkeypatch.setattr(sc, "INSTRUCTIONS", sc.INSTRUCTIONS + " Read the number.")
    sc.question_sha256.cache_clear()
    try:
        assert sc.question_sha256() != sc.SOURCE_CONTRADICTION_SEAT.question_sha256
    finally:
        sc.question_sha256.cache_clear()


def test_the_measurement_holds_the_negative_control():
    """A sound source that restates its unit twice is never refused."""
    payload = json.loads(_FIT.read_text(encoding="utf-8"))
    bar = payload["bar"]
    controls = [
        row for row in payload["rows"] if "negative control" in str(row["kind"])
    ]
    assert controls, "the labelled set carries unit-restating sound sources"
    for row in controls:
        assert row["probability"] < bar, row["id"]


def test_a_text_that_names_no_unit_is_not_sent_to_the_seat():
    assert not sc.screen("Electron density on the flux surface.", "", "1")
    assert not sc.screen("Poloidal magnetic flux.", "")
    # "lux" inside "flux" is not a unit: the screen matches whole words.
    assert not sc.names_a_unit("The flux through the barrier.")
    assert not sc.names_a_unit("The magnetic axis lies at the plasma centre.")


def test_a_unit_word_is_read_with_its_prefix_and_plural():
    assert sc.names_a_unit("The interval is given in milliseconds.")
    assert sc.names_a_unit("Both voltages are in kilovolts.")
    assert sc.names_a_unit("The density is in particles per cubic metre.")


def test_a_text_that_states_a_unit_is_sent_to_the_seat():
    assert sc.screen("Electron density in m^-3.", "")
    assert sc.screen("Energy expressed in electron volts.", "")
    # The text names the unit it declares, in the compact form.
    assert sc.screen("Flux density in T.", "", "T")
    assert not sc.screen("Density on the axis.", "", "1")


class _Batch:
    def __init__(self, items):
        self.items = list(items)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, message, *args):
        self.lines.append(message % args if args else message)


def _item(path, description, unit):
    return {"path": path, "description": description, "unit": unit}


def _fake_read(contradictory_descriptions: set[str]):
    async def read(states):
        decisions = [
            sc.SourceTextDecision(
                source_id=state["path"],
                probability=0.9
                if state["description"] in contradictory_descriptions
                else 0.01,
                contradictory=state["description"] in contradictory_descriptions,
                model=sc.SOURCE_CONTRADICTION_SEAT.model,
                decided_at="2026-12-16T00:00:00Z",
            )
            for state in states
        ]
        return decisions, 0.0

    return read


def test_a_contradicted_source_leaves_its_batch_with_a_typed_reason(monkeypatch):
    bad = "Time of the sample in milliseconds."
    good = "Time of the sample in seconds."
    monkeypatch.setattr(sc, "decide_source_texts", _fake_read({bad}))
    batches = [
        _Batch(
            [
                _item("test/position/time", bad, "s"),
                _item("test/position/time_ok", good, "s"),
            ]
        )
    ]
    kept = asyncio.run(
        we._refuse_contradicted_sources(batches, write_side_effects=False, wlog=_Log())
    )
    assert [item["path"] for batch in kept for item in batch.items] == [
        "test/position/time_ok"
    ]


def test_the_refusal_is_reported_before_anything_is_written(monkeypatch):
    """A dry run keeps the typed reason in the log and writes no skip record."""
    bad = "Time of the sample in milliseconds."
    monkeypatch.setattr(sc, "decide_source_texts", _fake_read({bad}))
    calls = []

    def refuse_to_write(records, services=None):
        calls.append(records)
        return len(records)

    monkeypatch.setattr(
        "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment.write_skipped_sources",
        refuse_to_write,
        raising=False,
    )
    log = _Log()
    asyncio.run(
        we._refuse_contradicted_sources(
            [_Batch([_item("test/position/time", bad, "s")])],
            write_side_effects=False,
            wlog=log,
        )
    )
    assert calls == []
    assert any("not written: dry run" in line for line in log.lines)
    assert we.CONTRADICTION_SKIP_REASON == "source_text_contradicts_itself"
