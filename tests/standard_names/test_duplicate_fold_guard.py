"""A fold happens only past every bar; every other case is a refusal with no write."""

from __future__ import annotations

import asyncio

from iter_codex.standard_names import duplicate_fold
from iter_codex.standard_names.duplicate_detection import configuration_fingerprint
from iter_codex.standard_names.duplicate_fold import (
    FoldRequest,
    ReaderReading,
    fold_duplicate,
    refusal_reason,
)

OLD = {"name": "old_spelling", "unit": "eV", "description": "an energy"}
INTO = {"name": "kept_spelling", "unit": "eV", "description": "an energy"}


def _agreeing() -> list[ReaderReading]:
    return [
        ReaderReading(one_quantity=True, kept_conforms=0.92, retired_conforms=0.21),
        ReaderReading(one_quantity=True, kept_conforms=0.88, retired_conforms=0.30),
    ]


def _request(**overrides) -> FoldRequest:
    values = {
        "old": "old_spelling",
        "into": "kept_spelling",
        "detection_configuration": configuration_fingerprint(),
        "bars_met": True,
        "readers": _agreeing(),
    }
    values.update(overrides)
    return FoldRequest(**values)


def test_every_bar_met_allows_the_fold():
    assert refusal_reason(_request()) is None


def test_readers_disagreeing_about_the_spelling_refuse_the_fold():
    readers = [
        ReaderReading(one_quantity=True, kept_conforms=0.4, retired_conforms=0.7),
        ReaderReading(one_quantity=True, kept_conforms=0.8, retired_conforms=0.2),
    ]
    assert "kept spelling as the conforming one" in refusal_reason(
        _request(readers=readers)
    )


def test_readers_reading_the_kept_spelling_as_breaking_a_rule_refuse_the_fold():
    readers = [
        ReaderReading(one_quantity=True, kept_conforms=0.3, retired_conforms=0.2),
        ReaderReading(one_quantity=True, kept_conforms=0.35, retired_conforms=0.25),
    ]
    assert "breaking a naming rule" in refusal_reason(_request(readers=readers))


def test_a_pair_of_two_quantities_refuses_the_fold():
    readers = [
        ReaderReading(one_quantity=True, kept_conforms=0.9, retired_conforms=0.1),
        ReaderReading(one_quantity=False, kept_conforms=0.9, retired_conforms=0.1),
    ]
    assert "one quantity" in refusal_reason(_request(readers=readers))


def test_unmet_bars_refuse_the_fold():
    assert "unmet" in refusal_reason(_request(bars_met=False))


def test_a_foreign_configuration_refuses_the_fold():
    assert "delivered configuration" in refusal_reason(
        _request(detection_configuration="0" * 64)
    )


def test_fewer_than_two_readers_refuses_the_fold():
    assert "two independent readers" in refusal_reason(
        _request(readers=_agreeing()[:1])
    )


def test_a_refusal_never_reaches_the_graph(monkeypatch):
    def explode(*args, **kwargs):
        raise AssertionError("supersede_into must not be called on a refusal")

    monkeypatch.setattr(
        "iter_codex.standard_names.edit.supersede_into", explode, raising=True
    )
    result = asyncio.run(
        fold_duplicate(
            OLD,
            INTO,
            detection_configuration=configuration_fingerprint(),
            bars_met=False,
            readers=_agreeing(),
        )
    )
    assert result["ok"] is False
    assert "unmet" in result["reason"]


def test_a_fold_past_every_bar_calls_the_sanctioned_path(monkeypatch):
    calls = []

    def fake_supersede(old, into, *, dry_run=False):
        calls.append((old, into, dry_run))
        return {"ok": True, "reason": "folded"}

    monkeypatch.setattr("iter_codex.standard_names.edit.supersede_into", fake_supersede)
    result = asyncio.run(
        fold_duplicate(
            OLD,
            INTO,
            detection_configuration=configuration_fingerprint(),
            bars_met=True,
            readers=_agreeing(),
            dry_run=True,
        )
    )
    assert result["ok"] is True
    assert calls == [("old_spelling", "kept_spelling", True)]
    assert len(result["readers"]) == 2


def test_read_pair_asks_the_three_questions(monkeypatch):
    seen = {}

    async def stub(states, questions, *, model, service, concurrency=12):
        seen["questions"] = set(questions)
        return [
            (
                {
                    "one_quantity": {"type": "noul", "noul": 0.9},
                    "kept_conforms": {"type": "noul", "noul": 0.8},
                    "retired_conforms": {"type": "noul", "noul": 0.2},
                },
                0.0,
            )
        ], 0.0

    monkeypatch.setattr("iter_codex.discovery.base.judgment.decide_batch", stub)
    readings, _cost = asyncio.run(duplicate_fold.read_pair(OLD, INTO, model="seat"))
    assert seen["questions"] == {
        "one_quantity",
        "kept_conforms",
        "retired_conforms",
    }
    assert readings[0].one_quantity is True
    assert readings[0].prefers_kept is True
    assert readings[0].reads_kept_as_conforming is True
