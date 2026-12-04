"""Skip response normalization preserves independent composition outcomes."""

import logging

import pytest
from pydantic import ValidationError

from iter_codex.standard_names.models import StandardNameComposeBatch


def test_object_skip_preserves_batch_outcomes(caplog):
    payload = {
        "candidates": [
            {
                "source_id": "dd/temperature",
                "segments": {"base_token": "temperature", "base_kind": "quantity"},
                "description": "Electron temperature",
                "reason": "A temperature",
            }
        ],
        "attachments": [
            {
                "source_id": "dd/density",
                "standard_name": "density",
                "reason": "Same quantity",
            }
        ],
        "vocab_gaps": [
            {
                "source_id": "dd/novel",
                "segment": "physical_base",
                "token": "unknown_quantity",
                "reason": "Missing token",
            }
        ],
        "dd_gaps": [
            {
                "path": "dd/unit",
                "kind": "unit_defect",
                "reason": "Declared unit contradicts quantity",
            }
        ],
        "skipped": [{"source_id": "dd/comment", "reason": "Descriptive metadata"}],
    }
    with caplog.at_level(logging.INFO):
        batch = StandardNameComposeBatch.model_validate(payload)
    assert [item.source_id for item in batch.candidates] == ["dd/temperature"]
    assert [item.source_id for item in batch.attachments] == ["dd/density"]
    assert [item.source_id for item in batch.vocab_gaps] == ["dd/novel"]
    assert [item.path for item in batch.dd_gaps] == ["dd/unit"]
    assert batch.skipped == ["dd/comment"]
    assert "dd/comment" in caplog.text
    assert "Descriptive metadata" in caplog.text
    assert payload["skipped"] == [
        {"source_id": "dd/comment", "reason": "Descriptive metadata"}
    ]


def test_mixed_skip_forms_and_round_trip():
    batch = StandardNameComposeBatch.model_validate(
        {"candidates": [], "skipped": ["dd/plain", {"source_id": "dd/object"}]}
    )
    assert batch.skipped == ["dd/plain", "dd/object"]
    assert (
        StandardNameComposeBatch.model_validate_json(batch.model_dump_json()) == batch
    )


@pytest.mark.parametrize(
    "entry",
    [
        {"name": "unbound", "reason": "No identity"},
        {"source_id": ""},
        {"source_id": "   "},
        {"source_id": None},
        {"source_id": 12},
    ],
)
def test_unidentified_skip_is_dropped_and_logged(entry, caplog):
    with caplog.at_level(logging.WARNING):
        batch = StandardNameComposeBatch.model_validate(
            {"candidates": [], "skipped": [entry, "dd/kept"]}
        )
    assert batch.skipped == ["dd/kept"]
    assert "Dropping skipped entry without source_id" in caplog.text
    assert repr(entry) in caplog.text


def test_invalid_non_object_skip_still_refuses():
    with pytest.raises(ValidationError):
        StandardNameComposeBatch.model_validate({"candidates": [], "skipped": [12]})
