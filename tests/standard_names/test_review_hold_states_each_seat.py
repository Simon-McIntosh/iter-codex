"""A review the escalator does not resolve names what each seat returned.

The recorded reason used to say only which method ended the disagreement, so a
reader could not tell a seat that answered with a low score from one that never
answered. The recovery differs, so the reason has to carry the returns.
"""

from __future__ import annotations

from iter_codex.standard_names.graph_store.graph_review_persistence import (
    _quorum_admits_acceptance,
)
from iter_codex.standard_names.pools import (
    classify_identity_state_groups,
    standard_name_pool_predicates,
)


def _seat(role: str, model: str, score: float | None) -> dict[str, object]:
    return {"resolution_role": role, "model": model, "score": score}


def test_an_unresolved_escalation_states_every_seat():
    reason = _quorum_admits_acceptance(
        "max_cycles_reached",
        3,
        [
            _seat("primary", "model/a", 0.42),
            _seat("secondary", "model/b", 0.81),
            _seat("escalator", "model/c", 0.55),
        ],
    )
    assert reason is not None
    assert "escalator seat did not resolve" in reason
    assert "primary model/a scored 0.420" in reason
    assert "secondary model/b scored 0.810" in reason
    assert "escalator model/c scored 0.550" in reason


def test_a_seat_that_answered_nothing_says_so():
    reason = _quorum_admits_acceptance(
        "seat_unavailable",
        2,
        [_seat("primary", "model/a", 0.7), _seat("secondary", "model/b", None)],
    )
    assert reason is not None
    assert "secondary model/b returned no score" in reason


def test_the_last_return_of_each_seat_is_the_one_stated():
    reason = _quorum_admits_acceptance(
        "max_cycles_reached",
        3,
        [
            _seat("primary", "model/a", 0.10),
            _seat("primary", "model/a", 0.66),
            _seat("escalator", "model/c", 0.51),
        ],
    )
    assert reason is not None
    assert "scored 0.660" in reason
    assert "scored 0.100" not in reason


def test_a_quorate_review_needs_no_reason():
    assert _quorum_admits_acceptance("quorum_consensus", 2, None) is None


def test_the_census_counts_the_identities_under_the_typed_reason():
    reason = _quorum_admits_acceptance(
        "max_cycles_reached",
        3,
        [
            _seat("primary", "model/a", 0.42),
            _seat("secondary", "model/b", 0.81),
            _seat("escalator", "model/c", 0.55),
        ],
    )
    groups = [
        {
            "name_stage": "reviewed",
            "review_quorum_shortfall": True,
            "name_hold_reason": reason,
            "identities": ["held_one", "held_two"],
            "count": 2,
        }
    ]
    result = classify_identity_state_groups(groups, standard_name_pool_predicates())
    assert result["terminal_for_run_by_reason"] == {"name_review_quorum_shortfall": 2}
    assert result["terminal_for_run_detail_by_reason"] == {reason: 2}
    assert set(result["terminal_for_run_reasons"].values()) == {reason}
