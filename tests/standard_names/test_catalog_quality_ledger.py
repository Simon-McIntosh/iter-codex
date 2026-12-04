"""The catalog-quality ledger accepts its readings and refuses an unknown rules version."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FRAGMENTS = REPO / "docs/evidence/fragments/decision-reading-lifts-sn-quality"
LEDGER = FRAGMENTS / "decision-reading-lifts-sn-quality-s5-ledger.json"
SCRIPT = FRAGMENTS / "decision-reading-lifts-sn-quality-s5.py"


@pytest.fixture(scope="module")
def ledger_module():
    spec = importlib.util.spec_from_file_location("catalog_quality_ledger", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_ledger_passes(ledger_module, capsys):
    assert ledger_module.check(LEDGER) == 0
    assert "0 failed" in capsys.readouterr().out


def test_row_with_a_rules_version_the_file_never_had_is_refused(
    ledger_module, tmp_path, capsys
):
    history = ledger_module.load_ledger(ledger_module.HISTORY)["versions"]
    assert "9.9" not in history

    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    planted = json.loads(json.dumps(ledger["rows"][-1]))
    planted["reading_id"] = "names-2026-12-05-9.9"
    planted["date"] = "2026-12-05"
    planted["rules_version"] = "9.9"
    planted["source_record"] = "planted by the test"
    ledger["rows"].append(planted)
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")

    assert ledger_module.check(path) != 0
    assert "rules_version_in_history" in capsys.readouterr().err
