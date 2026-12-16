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
from iter_codex.standard_names.worker_tasks import worker_compose_batches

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
    assert payload["fitted_on_calibration"]["bar"] == pytest.approx(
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


def test_the_question_digest_covers_the_instructions_and_criteria():
    body = f"{sc.QUESTION}\n{sc.INSTRUCTIONS}\n" + json.dumps(
        sc.CRITERIA, sort_keys=True, ensure_ascii=False
    )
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


def test_an_edited_criterion_is_a_different_seat(monkeypatch):
    """The criteria are asked of the seat, so editing one changes the question."""
    monkeypatch.setitem(
        sc.CRITERIA, sc.SOUND, sc.CRITERIA[sc.SOUND] + " Read the number."
    )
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


def test_a_text_with_no_prose_is_not_sent_to_the_seat():
    assert not sc.screen("", "")
    assert not sc.screen("   ", None)


def test_a_text_that_names_no_unit_is_still_sent_to_the_seat():
    """A contradiction may be one clause denying another, with no unit in it."""
    assert sc.screen("Electron density on the flux surface.", "", "1")
    assert sc.screen("Poloidal magnetic flux.", "")
    assert sc.screen(
        "Total plasma pressure.",
        "The sum of the partial pressures. The quantity is their difference.",
        "Pa",
    )


def _dd_text(path, description, documentation, unit):
    return {
        "path": path,
        "description": description,
        "documentation": documentation,
        "unit": unit,
    }


def _claim(path, description, source_type="dd", claim_token="tok"):
    return {
        "id": f"{source_type}:{path}",
        "source_id": path,
        "source_type": source_type,
        "description": description,
        "claim_token": claim_token,
    }


def _fake_read(contradictory_descriptions: set[str], calls: list | None = None):
    async def read(states):
        if calls is not None:
            calls.extend(states)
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


def _generate_name_spec():
    """The spec the pool orchestrator builds for generate_name, unmodified."""
    from iter_codex.standard_names import loop

    specs = loop._build_pool_specs(object(), asyncio.Event())
    return next(spec for spec in specs if spec.name == "generate_name")


@pytest.fixture
def _gate_boundaries(monkeypatch):
    """Stand in for the three things outside this process: graph, seat, composer."""
    from iter_codex.standard_names.graph_store import (
        graph_foundation,
        graph_source_bindings,
    )
    from iter_codex.standard_names.worker_tasks import worker_compose_batches

    record = {"texts": {}, "skipped": [], "composed": None, "read": []}
    bad = "Time of the sample in milliseconds."

    monkeypatch.setattr(graph_foundation, "get_services", lambda **_: object())
    monkeypatch.setattr(
        graph_source_bindings,
        "read_dd_source_texts",
        lambda paths, *, services: {
            path: record["texts"][path] for path in paths if path in record["texts"]
        },
    )

    def _write_skipped(records, *, services):
        record["skipped"].extend(records)
        return len(records)

    monkeypatch.setattr(graph_source_bindings, "write_skipped_sources", _write_skipped)
    monkeypatch.setattr(sc, "decide_source_texts", _fake_read({bad}, record["read"]))

    async def _compose(items, *args, **kwargs):
        record["composed"] = [item["source_id"] for item in items]
        return len(items)

    monkeypatch.setattr(worker_compose_batches, "compose_batch", _compose)
    return record


def test_the_generate_name_pool_refuses_a_contradicted_source_before_composing(
    monkeypatch, _gate_boundaries
):
    """Driven through the pool's own processor, as the orchestrator drives it.

    Without the gate the contradicted source reaches the composer, so this
    fails on the composer's input rather than on a helper's return value.
    """
    record = _gate_boundaries
    bad = "Time of the sample in milliseconds."
    good = "Time of the sample in seconds."
    record["texts"] = {
        "test/position/time": _dd_text(
            "test/position/time", bad, "Entered by the operator.", "s"
        ),
        "test/position/time_ok": _dd_text(
            "test/position/time_ok", good, "Entered by the operator.", "s"
        ),
    }

    spec = _generate_name_spec()
    count = asyncio.run(
        spec.process(
            {
                "items": [
                    _claim("test/position/time", bad),
                    _claim("test/position/time_ok", good),
                ]
            }
        )
    )

    assert record["composed"] == ["test/position/time_ok"]
    assert count == 1
    assert [r["source_id"] for r in record["skipped"]] == ["test/position/time"]
    skipped = record["skipped"][0]
    assert skipped["skip_reason"] == worker_compose_batches.CONTRADICTION_SKIP_REASON
    assert skipped["status"] == "skipped"
    assert "contradicts itself" in skipped["skip_reason_detail"]


def test_a_claim_with_nothing_to_read_reaches_the_composer_without_a_seat_call(
    monkeypatch, _gate_boundaries
):
    """The cost bound: no prose and no DD source-type never reaches the seat."""
    record = _gate_boundaries
    record["texts"] = {
        "test/position/blank": _dd_text("test/position/blank", "", "  ", "")
    }

    spec = _generate_name_spec()
    count = asyncio.run(
        spec.process(
            {
                "items": [
                    _claim("test/position/blank", ""),
                    _claim("some/signal", "A stated quantity.", source_type="signals"),
                ]
            }
        )
    )

    assert record["read"] == []
    assert record["composed"] == ["test/position/blank", "some/signal"]
    assert record["skipped"] == []
    assert count == 2
