"""Independent compose passes select the lowest whole-rule probability."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from iter_codex.discovery.base.llm import LLMResult
from iter_codex.standard_names import name_reading
from iter_codex.standard_names.worker_tasks.worker_compose_and_validate import (
    compose_candidate_selection,
)


class Candidate:
    def __init__(self, path, probability):
        self.source_id = path
        self.description = "Electric current."
        self.probability = probability

    def compose_name(self):
        return "electric_current"


class Batch(SimpleNamespace):
    def model_copy(self, *, update):
        return Batch(**{**vars(self), **update})


@pytest.mark.asyncio
@pytest.mark.parametrize("mode, calls", [("reader", 4), ("single", 1)])
async def test_twenty_paths_select_lowest(monkeypatch, mode, calls):
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", mode)
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "4")
    paths = [f"magnetics/current/{i}" for i in range(20)]
    probabilities = [0.8, 0.1, 0.4, 0.1]
    batches = [
        Batch(candidates=[Candidate(p, probability) for p in paths])
        for probability in probabilities
    ]
    reader_calls = []

    def read(row):
        reader_calls.append(row)
        return probabilities[(len(reader_calls) - 1) % 4], 0.001

    monkeypatch.setattr(name_reading, "ask_adopted", read)
    call = AsyncMock(side_effect=[LLMResult(b, 0.01, 10) for b in batches])
    result = await compose_candidate_selection(
        call,
        [{"path": p, "unit": "A", "description": "Current source."} for p in paths],
    )
    assert call.await_count == calls
    assert len(result.parsed.candidates) == 20
    for candidate in result.parsed.candidates:
        stamp = candidate._composition_selection
        assert stamp["candidate_count"] == calls
        assert stamp["candidate_order"] == (1 if mode == "reader" else 0)
        assert candidate.probability == (0.1 if mode == "reader" else 0.8)
        assert stamp["probability"] == (0.1 if mode == "reader" else None)
    assert len(reader_calls) == (80 if mode == "reader" else 0)
    assert result.cost == pytest.approx(0.12 if mode == "reader" else 0.01)


@pytest.mark.asyncio
async def test_reader_refusal_stops_selection(monkeypatch):
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "1")
    monkeypatch.setattr(name_reading, "ask_adopted", lambda row: (None, 0.0))
    call = AsyncMock(
        return_value=LLMResult(Batch(candidates=[Candidate("a", 0.1)]), 0, 0)
    )
    with pytest.raises(ValueError, match="no probability"):
        await compose_candidate_selection(call, [{"path": "a"}])


def test_invalid_settings_refuse(monkeypatch):
    from iter_codex.settings import (
        get_sn_compose_candidate_count,
        get_sn_compose_selection,
    )

    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "0")
    with pytest.raises(ValueError, match="positive"):
        get_sn_compose_candidate_count()
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "arbitrary")
    with pytest.raises(ValueError, match="Unknown"):
        get_sn_compose_selection()
