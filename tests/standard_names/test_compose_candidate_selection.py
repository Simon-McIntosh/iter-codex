"""Independent compose passes select the lowest whole-rule probability."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from iter_codex.discovery.base.llm import LLMResult
from iter_codex.standard_names import name_reading
from iter_codex.standard_names.compose_selection import (
    compose_candidate_selection,
    composition_selection_record,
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
        stamp = json.loads(composition_selection_record(result, candidate.source_id))
        assert stamp["candidate_count"] == calls
        assert stamp["candidate_order"] == (1 if mode == "reader" else 0)
        assert candidate.probability == (0.1 if mode == "reader" else 0.8)
        assert stamp["probability"] == (0.1 if mode == "reader" else None)
    assert len(reader_calls) == (80 if mode == "reader" else 0)
    assert result.cost == pytest.approx(0.12 if mode == "reader" else 0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("probabilities", [[0.9, 0.5], ["bar", "bar"]])
async def test_no_candidate_below_the_bar_is_not_selected(monkeypatch, probabilities):
    """The reader's verdict decides the source, not the closest candidate.

    The lowest probability is the closest candidate, and if it is still at or
    above the bar every candidate is, so persisting the least bad would hand
    name review a name the same reader refuses there.
    """
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "2")
    bar = name_reading.adopted_threshold()
    scores = [bar if p == "bar" else p for p in probabilities]
    batches = [Batch(candidates=[Candidate("a", score)]) for score in scores]
    reads = iter(scores)

    def read(row):
        return next(reads), 0.0

    monkeypatch.setattr(name_reading, "ask_adopted", read)
    call = AsyncMock(side_effect=[LLMResult(b, 0.0, 0) for b in batches])
    result = await compose_candidate_selection(call, [{"path": "a"}])

    assert result.parsed.candidates == []
    stamp = json.loads(composition_selection_record(result, "a"))
    assert stamp["outcome"] == "refused_at_reader_bar"
    assert stamp["probability"] == pytest.approx(min(scores))
    assert stamp["threshold"] == bar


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


@pytest.mark.asyncio
async def test_completed_pass_is_charged_when_next_call_fails(monkeypatch):
    from iter_codex.standard_names.budget import BudgetManager

    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "4")
    manager = BudgetManager(1.0)
    lease = manager.reserve(0.5, phase="generate_name")
    completed = LLMResult(
        Batch(candidates=[Candidate("a", 0.1)]),
        0.07,
        30,
        input_tokens=20,
        output_tokens=10,
    )
    failure = RuntimeError("provider failed on second pass")
    call = AsyncMock(side_effect=[completed, failure])
    with pytest.raises(RuntimeError, match="second pass"):
        await compose_candidate_selection(
            call, [{"path": "a"}], lease=lease, model="compose-model"
        )
    assert call.await_count == 2
    assert lease.charged == pytest.approx(0.07)
    assert manager.spent == pytest.approx(0.07)
    lease.release_unused()


@pytest.mark.asyncio
async def test_successful_selection_leaves_aggregate_charge_to_caller(monkeypatch):
    from iter_codex.standard_names.budget import BudgetManager

    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "single")
    manager = BudgetManager(1.0)
    lease = manager.reserve(0.5)
    call = AsyncMock(return_value=LLMResult(Batch(candidates=[]), 0.07, 30))
    result = await compose_candidate_selection(
        call, [], lease=lease, model="compose-model"
    )
    assert result.cost == pytest.approx(0.07)
    assert lease.charged == 0
    lease.release_unused()


@pytest.mark.asyncio
async def test_invalid_candidate_does_not_discard_valid_alternatives(monkeypatch):
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "4")
    invalid = Candidate("a", 0.0)

    def refuse():
        raise ValueError("operator chain changes semantic IR")

    invalid.compose_name = refuse
    candidates = [
        invalid,
        Candidate("a", 0.07),
        Candidate("a", 0.02),
        Candidate("a", 0.05),
    ]
    monkeypatch.setattr(
        name_reading, "ask_adopted", lambda row: (next(probabilities), 0)
    )
    probabilities = iter([0.07, 0.02, 0.05])
    call = AsyncMock(
        side_effect=[LLMResult(Batch(candidates=[c]), 0, 0) for c in candidates]
    )
    output = await compose_candidate_selection(call, [{"path": "a"}])
    assert output.parsed.candidates == [candidates[2]]
    assert output.selections["a"]["candidate_probabilities"] == [None, 0.07, 0.02, 0.05]


def test_production_defaults_are_reader_and_four(monkeypatch):
    from iter_codex import settings

    monkeypatch.delenv("ITER_CODEX_SN_COMPOSE_SELECTION", raising=False)
    monkeypatch.delenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", raising=False)
    monkeypatch.setattr(settings, "_get_section", lambda section: {})
    assert settings.get_sn_compose_selection() == "reader"
    assert settings.get_sn_compose_candidate_count() == 4


@pytest.mark.asyncio
async def test_gap_and_skip_passes_do_not_count_as_candidates(monkeypatch):
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "4")
    gap = SimpleNamespace(source_id="a", token="grid")
    batches = [
        Batch(candidates=[], vocab_gaps=[gap], skipped=[]),
        Batch(candidates=[], vocab_gaps=[], skipped=["a"]),
        Batch(candidates=[Candidate("a", 0.06)], vocab_gaps=[], skipped=[]),
        Batch(candidates=[Candidate("a", 0.02)], vocab_gaps=[], skipped=[]),
    ]
    probabilities = iter([0.06, 0.02])
    monkeypatch.setattr(
        name_reading, "ask_adopted", lambda row: (next(probabilities), 0)
    )
    call = AsyncMock(side_effect=[LLMResult(b, 0, 0) for b in batches])
    result = await compose_candidate_selection(call, [{"path": "a"}])
    stamp = json.loads(composition_selection_record(result, "a"))
    assert call.await_count == 4
    assert stamp["passes_made"] == 4
    assert stamp["candidates_produced"] == stamp["candidate_count"] == 2
    assert stamp["probability"] == 0.02
    assert result.parsed.candidates == [batches[3].candidates[0]]
    assert result.parsed.vocab_gaps == result.parsed.skipped == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["gap", "skip"])
async def test_empty_pool_preserves_single_form_disposition(monkeypatch, outcome):
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "4")
    gap = SimpleNamespace(source_id="a", token="grid")
    first = Batch(
        candidates=[],
        vocab_gaps=[gap] if outcome == "gap" else [],
        skipped=["a"] if outcome == "skip" else [],
    )
    later = Batch(candidates=[], vocab_gaps=[], skipped=[])
    call = AsyncMock(
        side_effect=[LLMResult(b, 0, 0) for b in [first, later, later, later]]
    )
    reader = AsyncMock()
    monkeypatch.setattr(name_reading, "ask_adopted", reader)
    result = await compose_candidate_selection(call, [{"path": "a"}])
    assert result.parsed.candidates == []
    assert result.parsed.vocab_gaps == first.vocab_gaps
    assert result.parsed.skipped == first.skipped
    assert call.await_count == 4
    reader.assert_not_called()


def verify_live_selection_evidence(receipt):
    """Require twenty distinct paired paths backed by provider receipts."""
    choices = {row["group"]: row for row in receipt["chosen"]}
    outcomes = {row["group"]: row for row in receipt["outcomes"]}
    paired = []
    for key, outcome in outcomes.items():
        if not key.startswith("reader-") or not outcome["verified"]:
            continue
        single_key = key.replace("reader-", "single-", 1)
        single = outcomes.get(single_key)
        if single is None or not single["verified"] or key not in choices:
            continue
        assert single["path"] == outcome["path"]
        reader_calls = receipt["calls"][key]
        single_calls = receipt["calls"][single_key]
        assert len(reader_calls) == outcome["passes_made"] == 4
        assert len(single_calls) == single["passes_made"] == 1
        produced = [
            c
            for call in reader_calls
            for c in call["raw_response"]["candidates"]
            if c["source_id"] == outcome["path"]
        ]
        choice = choices[key]
        stamp = choice["selection"]
        assert stamp["passes_made"] == 4
        assert stamp["candidates_produced"] == stamp["candidate_count"] == len(produced)
        assert outcome["candidates_produced"] == len(produced)
        probabilities = stamp["candidate_probabilities"]
        readable = [
            probability for probability in probabilities if probability is not None
        ]
        assert len(probabilities) == len(produced) and readable
        assert stamp["probability"] == min(readable)
        assert stamp["candidate_order"] == probabilities.index(min(readable))
        assert (
            produced[stamp["candidate_order"]]["description"] == choice["description"]
        )
        all_candidates = [
            c for call in reader_calls for c in call["raw_response"]["candidates"]
        ]
        scores = []
        for row in receipt["reads"][key]:
            row_source = row.get("source_id")
            if row_source is None:
                context = row["row"]
                matching_sources = {
                    c["source_id"]
                    for c in all_candidates
                    if c["description"] == context["description"]
                }
                assert len(matching_sources) == 1, (
                    "reader row has ambiguous candidate provenance"
                )
                row_source = next(iter(matching_sources))
            if row_source == outcome["path"]:
                scores.append(row["probability"])
        assert scores == readable
        paired.append(
            {
                "path": outcome["path"],
                "name": choice["name"],
                "description": choice["description"],
                "selection": stamp,
            }
        )
    assert len({row["path"] for row in paired}) >= 20, (
        f"only {len(paired)} verified paired paths"
    )
    return {
        "measure_passed": True,
        "paired_paths": paired,
        "verified_paired_paths": len(paired),
        "attempted_paths": len(receipt["calls"]) // 2,
    }


def _live_receipt_fixture(count):
    receipt = {"calls": {}, "chosen": [], "outcomes": [], "reads": {}}
    for index in range(count):
        path = f"magnetics/current/{index}"
        reader_key, single_key = f"reader-{index}", f"single-{index}"
        candidate = {"source_id": path, "description": "Electric current."}
        call = {"raw_response": {"candidates": [candidate]}}
        receipt["calls"][reader_key] = [call] * 4
        receipt["calls"][single_key] = [call]
        probabilities = [0.8, 0.1, 0.4, 0.1]
        receipt["chosen"].append(
            {
                "group": reader_key,
                "name": "electric_current",
                "description": candidate["description"],
                "selection": {
                    "passes_made": 4,
                    "candidates_produced": 4,
                    "candidate_count": 4,
                    "candidate_probabilities": probabilities,
                    "probability": 0.1,
                    "candidate_order": 1,
                },
            }
        )
        receipt["reads"][reader_key] = [
            {"source_id": path, "probability": p} for p in probabilities
        ]
        for key, passes in ((reader_key, 4), (single_key, 1)):
            receipt["outcomes"].append(
                {
                    "group": key,
                    "path": path,
                    "verified": True,
                    "passes_made": passes,
                    "candidates_produced": passes,
                }
            )
    return receipt


def test_live_receipt_requires_twenty_paired_paths():
    assert (
        verify_live_selection_evidence(_live_receipt_fixture(20))[
            "verified_paired_paths"
        ]
        == 20
    )
    with pytest.raises(AssertionError, match="only 19"):
        verify_live_selection_evidence(_live_receipt_fixture(19))


def test_live_receipt_rejects_nonminimum_selection():
    receipt = _live_receipt_fixture(20)
    receipt["chosen"][0]["selection"]["probability"] = 0.8
    receipt["chosen"][0]["selection"]["candidate_order"] = 0
    with pytest.raises(AssertionError):
        verify_live_selection_evidence(receipt)


def test_live_receipt_ignores_unrelated_reader_rows():
    receipt = _live_receipt_fixture(20)
    receipt["reads"]["reader-0"].append(
        {"source_id": "unclaimed/path", "probability": 0.99}
    )
    assert verify_live_selection_evidence(receipt)["measure_passed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_outcome", ["candidate", "gap", "skip"])
async def test_unreadable_pool_takes_first_pass_outcome(monkeypatch, first_outcome):
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_SELECTION", "reader")
    monkeypatch.setenv("ITER_CODEX_SN_COMPOSE_CANDIDATE_COUNT", "4")
    invalid = Candidate("a", 0)

    def refuse():
        raise ValueError("quantity and geometry are incompatible")

    invalid.compose_name = refuse
    gap = SimpleNamespace(source_id="a", token="grid_cell")
    first = Batch(
        candidates=[invalid] if first_outcome == "candidate" else [],
        vocab_gaps=[gap] if first_outcome == "gap" else [],
        skipped=["a"] if first_outcome == "skip" else [],
    )
    later = Batch(candidates=[invalid], vocab_gaps=[], skipped=[])
    call = AsyncMock(
        side_effect=[LLMResult(b, 0, 0) for b in (first, later, later, later)]
    )
    reader = AsyncMock()
    monkeypatch.setattr(name_reading, "ask_adopted", reader)
    result = await compose_candidate_selection(call, [{"path": "a"}])
    assert result.parsed.candidates == first.candidates
    assert result.parsed.vocab_gaps == first.vocab_gaps
    assert result.parsed.skipped == first.skipped
    if first_outcome == "candidate":
        assert result.selections["a"]["outcome"] == "single_fallback"
        assert result.selections["a"]["probability"] is None
        with pytest.raises(ValueError, match="incompatible"):
            result.parsed.candidates[0].compose_name()
    reader.assert_not_called()
