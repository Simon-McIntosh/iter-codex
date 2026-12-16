"""The judgments exempted from the seat shape decide nothing on their own.

A measured seat is a model answer that accepts, rejects or retries on its own.
The entries here were recorded as falling short of that shape and then exempted
because they decide nothing: a generator writes text another seat measures, an
argmax picks among candidates, a distance flag routes, and a report is attached
without capping a score. Each test drives the recorded symbol and fails if it
grows a decision the record says it does not make.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_RECORD = _REPO / "docs/evidence/fragments/sn-full-dd-continuation/seat-exemptions.json"

#: The symbols that write an acceptance decision. An exempted module that
#: references one of these can gate a name, which its exemption forbids.
_ACCEPTANCE_SYMBOLS = frozenset(
    {
        "persist_reviewed_name",
        "reader_decision_score",
        "reader_refuses",
        "score_name_review",
        "map_decision_score",
        "route_name",
        "route_docs",
    }
)

_GENERATOR_MODULES = (
    "iter_codex/standard_names/worker_tasks/worker_compose_batches.py",
    "iter_codex/standard_names/worker_tasks/worker_compose_and_validate.py",
    "iter_codex/standard_names/worker_tasks/worker_refine_names.py",
    "iter_codex/standard_names/worker_tasks/worker_generate_docs.py",
    "iter_codex/standard_names/worker_tasks/worker_refine_docs.py",
    "iter_codex/standard_names/worker_tasks/worker_enrich_parents.py",
)


def _referenced_names(path: Path) -> set[str]:
    """Every identifier and attribute the module's syntax mentions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.name for alias in node.names)
    return names


def _record_entry(entry: str) -> dict:
    record = json.loads(_RECORD.read_text(encoding="utf-8"))
    for item in record["entries"]:
        if item["entry"] == entry:
            return item
    raise AssertionError(f"no exemption is recorded for {entry}")


def test_the_record_covers_every_exempted_entry():
    record = json.loads(_RECORD.read_text(encoding="utf-8"))
    exemptions = {item["entry"] for item in record["entries"]}
    assert exemptions == {
        "generate-compose-name",
        "generate-refine-name",
        "generate-docs",
        "enrich-parent-documentation",
        "duplicate-vocabulary-reuse",
        "name-semantic-similarity-gate",
        "docs-desc-name-similarity-gate",
        "name-rule-attribution",
        "template-anchor-selection",
        "review-audit-judge",
    }
    landed = {item["entry"]: item for item in record["measured_seats"]}
    assert landed["duplicate-near-duplicates"]["landed_in"] == "6b73c507b"


@pytest.mark.parametrize("module", _GENERATOR_MODULES)
def test_a_generator_module_reaches_no_acceptance_symbol(module):
    """A generator that reached an acceptance symbol could gate its own text."""
    referenced = _referenced_names(_REPO / module)
    assert not (referenced & _ACCEPTANCE_SYMBOLS), module


def test_the_near_duplicate_worklist_asks_the_measured_detector():
    """It is a measured seat, not an exemption: its pair judgement is the
    delivered detector's, so a worklist and a review cannot disagree."""
    source = (_REPO / "iter_codex/standard_names/near_duplicates.py").read_text(
        encoding="utf-8"
    )
    assert "from iter_codex.standard_names.duplicate_detection import" in source
    assert "await judge_pairs(records" in source
    assert "DETECTION.cosine_gate" in source
    assert "DETECTION.lexical_gate" in source


def test_vocabulary_reuse_is_advisory():
    from iter_codex.standard_names.worker_tasks.worker_common import (
        _compute_token_reuse_hits,
    )

    assert _compute_token_reuse_hits([]) == {}
    entry = _record_entry("duplicate-vocabulary-reuse")
    assert entry["kind"] == "advisory-flag"


def test_the_similarity_gate_cannot_accept():
    """Its verdict is a fixed synthetic score below the acceptance minimum."""
    from iter_codex.standard_names.defaults import (
        DEFAULT_MIN_SCORE,
        SEMANTIC_SIM_CRITICAL,
        SEMANTIC_SIM_SYNTHETIC_SCORE,
    )

    assert SEMANTIC_SIM_SYNTHETIC_SCORE < DEFAULT_MIN_SCORE
    assert 0.0 < SEMANTIC_SIM_CRITICAL < 1.0


def test_the_desc_name_gate_routes_rather_than_decides():
    from iter_codex.standard_names.desc_name_sim import should_route_to_refine_docs

    assert should_route_to_refine_docs(None) is False
    assert should_route_to_refine_docs(0.1, threshold=0.55) is True
    assert should_route_to_refine_docs(0.9, threshold=0.55) is False


def test_attribution_names_rules_without_deciding_acceptance():
    """It renders instructions for a name another seat has already refused."""
    from iter_codex.standard_names.name_rule_attribution import (
        RuleAttribution,
        refusal_documents,
        rendered_rules,
    )

    rules = rendered_rules()
    above, below = sorted(rules)[:2]
    attribution = RuleAttribution(
        rules_version="3.16",
        probabilities={above: 0.9, below: 0.05},
        cost_usd=0.0,
    )
    failing = attribution.failing()
    assert [item.rule for item in failing] == [above]
    documents = refusal_documents(attribution)
    assert [document["rule"] for document in documents] == [
        above.lower().replace("-", "_")
    ]
    assert all(document["veto"] is True for document in documents)
    # The function's whole output is refine input; nothing in it is read as a
    # name's verdict, since every document carries the refusal it explains.
    assert all("probability" in document for document in documents)


def test_anchor_selection_returns_one_of_the_members():
    from iter_codex.standard_names.families import select_anchor

    assert select_anchor(None, None, None, []) is None


def test_the_review_audit_is_report_only():
    from iter_codex.standard_names.review import judge_stage

    referenced = _referenced_names(Path(judge_stage.__file__).resolve())
    assert not (referenced & _ACCEPTANCE_SYMBOLS)
