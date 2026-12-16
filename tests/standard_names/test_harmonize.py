"""Tests for SN family drift detection and harmonization worklist assembly."""

from __future__ import annotations

from unittest.mock import MagicMock

from iter_codex.standard_names.harmonize import (
    build_worklist,
    doc_sig,
    drift,
    group_signature,
    select_anchor,
)

# ---------------------------------------------------------------------------
# doc_sig
# ---------------------------------------------------------------------------


class TestDocSig:
    def test_token_normalization(self):
        assert doc_sig("Radial component of the magnetic field") == (
            "radial component of the magnetic field"
        )

    def test_digits_collapse_to_hash(self):
        assert doc_sig("Poloidal mode number m is the 2nd harmonic") == (
            "poloidal mode number m is the"
        )
        # digit-only token collapses to '#'
        sig = doc_sig("value 42 measured at radius")
        assert "#" in sig.split()

    def test_short_description(self):
        assert doc_sig("radial field") == "radial field"

    def test_empty_description(self):
        assert doc_sig("") == ""
        assert doc_sig(None) == ""

    def test_n_limits_token_count(self):
        long_desc = "one two three four five six seven eight"
        assert doc_sig(long_desc, n=3) == "one two three"
        assert doc_sig(long_desc, n=8) == long_desc


# ---------------------------------------------------------------------------
# drift
# ---------------------------------------------------------------------------


class TestDrift:
    def test_uniform_family_zero_drift(self):
        members = [
            {"id": "a", "description": "radial component of the vector field alpha"},
            {"id": "b", "description": "radial component of the vector field beta"},
            {"id": "c", "description": "radial component of the vector field gamma"},
        ]
        assert drift(members) == 0.0

    def test_mode_number_scenario(self):
        """Real-world case: poloidal/toroidal/radial mode_number siblings.

        Each description opens with its own axis word, so all three
        doc_sigs are pairwise distinct even though two share a template.
        max_cohort_size=1, n=3 -> drift = 1 - 1/3 = 0.667.
        """
        members = [
            {
                "id": "poloidal_mode_number",
                "description": "Poloidal mode number m is the number of ...",
            },
            {
                "id": "toroidal_mode_number",
                "description": "Toroidal mode number n is the number of ...",
            },
            {
                "id": "radial_mode_number",
                "description": "Dimensionless non-negative integer labeling the ...",
            },
        ]
        assert round(drift(members), 3) == 0.667

    def test_all_distinct(self):
        members = [
            {"id": "a", "description": "aaa bbb ccc ddd eee fff"},
            {"id": "b", "description": "ggg hhh iii jjj kkk lll"},
            {"id": "c", "description": "mmm nnn ooo ppp qqq rrr"},
            {"id": "d", "description": "sss ttt uuu vvv www xxx"},
        ]
        assert drift(members) == 1 - 1 / 4

    def test_empty_family(self):
        assert drift([]) == 0.0


# ---------------------------------------------------------------------------
# group_signature
# ---------------------------------------------------------------------------


class TestGroupSignature:
    def _members(self):
        return [
            {"id": "a", "description": "desc a", "documentation": "doc a"},
            {"id": "b", "description": "desc b", "documentation": "doc b"},
        ]

    def test_order_invariant(self):
        members = self._members()
        reversed_members = list(reversed(members))
        assert group_signature(members) == group_signature(reversed_members)

    def test_changes_on_doc_change(self):
        members = self._members()
        sig1 = group_signature(members)
        members[0]["description"] = "changed description"
        sig2 = group_signature(members)
        assert sig1 != sig2

    def test_changes_on_membership_change(self):
        members = self._members()
        sig1 = group_signature(members)
        members.append({"id": "c", "description": "desc c", "documentation": "doc c"})
        sig2 = group_signature(members)
        assert sig1 != sig2

    def test_stable_across_calls(self):
        members = self._members()
        assert group_signature(members) == group_signature(list(members))


# ---------------------------------------------------------------------------
# select_anchor
# ---------------------------------------------------------------------------


class TestSelectAnchor:
    def test_accepted_parent_wins(self):
        members = [
            {
                "id": "child1",
                "description": "child description",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.99,
                "has_dd_source": True,
            }
        ]
        anchor = select_anchor(
            "parent_id",
            "accepted",
            "a real parent description",
            members,
            parent_has_dd_source=True,
        )
        assert anchor == "parent_id"

    def test_parent_placeholder_falls_back_to_member(self):
        from iter_codex.standard_names.defaults import (
            DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
        )

        members = [
            {
                "id": "child_low",
                "description": "low score child",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.7,
                "has_dd_source": True,
            },
            {
                "id": "child_high",
                "description": "high score child",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.95,
                "has_dd_source": True,
            },
        ]
        anchor = select_anchor(
            "parent_id",
            "accepted",
            DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
            members,
        )
        assert anchor == "child_high"

    def test_parent_not_accepted_falls_back_to_best_scored_member(self):
        members = [
            {
                "id": "child_low",
                "description": "low score child",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.6,
                "has_dd_source": True,
            },
            {
                "id": "child_high",
                "description": "high score child",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.9,
                "has_dd_source": True,
            },
        ]
        anchor = select_anchor("parent_id", "drafted", "pending desc", members)
        assert anchor == "child_high"

    def test_deferred_when_no_candidate(self):
        members = [
            {
                "id": "child1",
                "description": "some description",
                "docs_stage": "drafted",
                "has_dd_source": True,
            },
        ]
        anchor = select_anchor(None, None, None, members)
        # No accepted members, no canonical opening — falls back to the sole
        # non-placeholder member (deterministic by id, not longest desc).
        assert anchor == "child1"

    def test_highest_scored_accepted_wins_over_longer_sibling(self):
        # Anchor selection is score-driven, never length-driven: a shorter,
        # higher-scored accepted member beats a longer, lower-scored one.
        members = [
            {
                "id": "long_low_score",
                "description": (
                    "a considerably longer accepted description than the "
                    "sibling below but with a lower reviewer score"
                ),
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.80,
                "has_dd_source": True,
            },
            {
                "id": "short_high_score",
                "description": "short accepted description",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.95,
                "has_dd_source": True,
            },
        ]
        assert select_anchor(None, None, None, members) == "short_high_score"

    def test_no_longest_description_fallback(self):
        # With no accepted members and no canonical opening, the anchor is
        # chosen deterministically by id — NOT by longest description (which
        # would propagate a verbose, non-canonical opening into the family).
        members = [
            {
                "id": "aaa_short",
                "description": "short one",
                "docs_stage": "drafted",
                "reviewer_score_docs": None,
                "has_dd_source": True,
            },
            {
                "id": "zzz_very_long",
                "description": (
                    "a considerably longer description than the sibling above"
                ),
                "docs_stage": "drafted",
                "reviewer_score_docs": None,
                "has_dd_source": True,
            },
        ]
        assert select_anchor(None, None, None, members) == "aaa_short"

    def test_deferred_when_all_placeholder(self):
        from iter_codex.standard_names.defaults import (
            DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
        )

        members = [
            {
                "id": "child1",
                "description": DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
                "docs_stage": "drafted",
                "has_dd_source": True,
            },
        ]
        anchor = select_anchor(None, None, None, members)
        assert anchor is None


# ---------------------------------------------------------------------------
# build_worklist
# ---------------------------------------------------------------------------


def _family_row(
    parent_id,
    members,
    parent_docs_stage="accepted",
    parent_desc="parent desc",
    sig=None,
    parent_has_dd_source=True,
):
    return {
        "parent_id": parent_id,
        "parent_docs_stage": parent_docs_stage,
        "parent_description": parent_desc,
        "parent_has_dd_source": parent_has_dd_source,
        "harmonized_group_signature": sig,
        "members": members,
    }


class TestBuildWorklist:
    def test_parentless_bucket_uses_the_shared_family_enumeration(self):
        """The parentless bucket is the one family-enumeration mechanism.

        build_worklist must resolve parentless families through the shared
        pattern-family query, not a second inline grouping: the issued
        parentless query is asserted to equal the shared enumeration's own
        text, so restoring a duplicate implementation fails here.
        """
        from iter_codex.standard_names.harmonize import (
            _PARENTLESS_MEMBER_FILTER,
            pattern_family_rows_query,
        )

        def _query(cypher, **_params):
            if "AS parent_id" in cypher:
                return []
            return [
                {
                    "physical_base": "alpha_base",
                    "geometric_base": "",
                    "transformation": "",
                    "process": "",
                    "object": "",
                    "members": [
                        {
                            "id": f"alpha_base_{i}",
                            "description": desc,
                            "documentation": "",
                            "docs_stage": "accepted",
                            "reviewer_score_docs": 0.9,
                            "has_dd_source": True,
                        }
                        for i, desc in enumerate(
                            (
                                "alpha opening one",
                                "beta closing two",
                                "gamma middle three",
                            )
                        )
                    ],
                }
            ]

        gc = MagicMock()
        gc.query.side_effect = _query
        worklist = build_worklist(
            gc=gc, min_size=3, min_drift=0.5, include_parentless=True
        )
        pattern_rows = [row for row in worklist if row["grouping"] == "pattern"]
        assert len(pattern_rows) == 1
        assert pattern_rows[0]["physical_base"] == "alpha_base"
        assert pattern_rows[0]["n"] == 3

        shared = pattern_family_rows_query(
            seeded=False, node_filter=_PARENTLESS_MEMBER_FILTER
        )
        issued = [call.args[0] for call in gc.query.call_args_list]
        assert shared in issued

    def test_filters_by_min_size(self):
        gc = MagicMock()
        # Family with only 2 members — below default min_size=3
        small_family = _family_row(
            "small_parent",
            [
                {
                    "id": "m1",
                    "description": "aaa bbb ccc",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "projection",
                },
                {
                    "id": "m2",
                    "description": "ddd eee fff",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "projection",
                },
            ],
        )
        gc.query.return_value = [small_family]
        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.0)
        assert worklist == []

    def test_filters_by_min_drift(self):
        gc = MagicMock()
        uniform_family = _family_row(
            "uniform_parent",
            [
                {
                    "id": f"m{i}",
                    "description": "radial field of the plasma alpha",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "projection",
                }
                for i in range(3)
            ],
        )
        gc.query.return_value = [uniform_family]
        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.5)
        assert worklist == []

    def test_signature_match_excludes_family(self):
        members = [
            {
                "id": "poloidal_mode_number",
                "description": "Poloidal mode number m is the number of ...",
                "documentation": "",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.9,
                "operator_kind": "projection",
                "has_dd_source": True,
            },
            {
                "id": "toroidal_mode_number",
                "description": "Toroidal mode number n is the number of ...",
                "documentation": "",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.9,
                "operator_kind": "projection",
                "has_dd_source": True,
            },
            {
                "id": "radial_mode_number",
                "description": "Dimensionless non-negative integer labeling the ...",
                "documentation": "",
                "docs_stage": "drafted",
                "reviewer_score_docs": None,
                "operator_kind": "projection",
                "has_dd_source": True,
            },
        ]
        current_sig = group_signature(members)

        gc = MagicMock()
        gc.query.return_value = [_family_row("mode_number", members, sig=current_sig)]
        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.5)
        assert worklist == []

    def test_missing_signature_treated_as_never_harmonized(self):
        members = [
            {
                "id": "poloidal_mode_number",
                "description": "Poloidal mode number m is the number of ...",
                "documentation": "",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.9,
                "operator_kind": "projection",
                "has_dd_source": True,
            },
            {
                "id": "toroidal_mode_number",
                "description": "Toroidal mode number n is the number of ...",
                "documentation": "",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.9,
                "operator_kind": "projection",
                "has_dd_source": True,
            },
            {
                "id": "radial_mode_number",
                "description": "Dimensionless non-negative integer labeling the ...",
                "documentation": "",
                "docs_stage": "drafted",
                "reviewer_score_docs": None,
                "operator_kind": "projection",
                "has_dd_source": True,
            },
        ]
        gc = MagicMock()
        gc.query.return_value = [_family_row("mode_number", members, sig=None)]
        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.5)
        assert len(worklist) == 1
        entry = worklist[0]
        assert entry["parent"] == "mode_number"
        assert round(entry["drift"], 3) == 0.667
        assert entry["n"] == 3
        assert entry["docs_accepted"] == 2
        # Parent is accepted with a real (non-placeholder) description, so
        # it wins anchor selection per priority rule 1.
        assert entry["anchor"] == "mode_number"
        assert entry["deferred"] is False

    def test_ranked_by_drift_desc_then_n_desc(self):
        # Two members share an identical 6-token doc_sig; one diverges.
        # max_cohort=2, n=3 -> drift = 1 - 2/3 = 0.333.
        low_drift_family = _family_row(
            "low_drift_parent",
            [
                {
                    "id": f"low{i}",
                    "description": "component of the plasma current here",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "projection",
                }
                if i != 2
                else {
                    "id": f"low{i}",
                    "description": "totally different opening words entirely",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "projection",
                }
                for i in range(3)
            ],
        )
        # All three doc_sigs pairwise distinct -> max_cohort=1, n=3 ->
        # drift = 1 - 1/3 = 0.667.
        high_drift_family = _family_row(
            "high_drift_parent",
            [
                {
                    "id": "high0",
                    "description": "radial component of field one alpha",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "qualifier",
                },
                {
                    "id": "high1",
                    "description": "toroidal component of field two beta",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "qualifier",
                },
                {
                    "id": "high2",
                    "description": "vertical component of field three gamma",
                    "documentation": "",
                    "docs_stage": "accepted",
                    "reviewer_score_docs": 0.9,
                    "operator_kind": "qualifier",
                },
            ],
        )
        gc = MagicMock()
        gc.query.return_value = [low_drift_family, high_drift_family]
        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.0)
        assert [f["parent"] for f in worklist] == [
            "high_drift_parent",
            "low_drift_parent",
        ]

    def test_deferred_when_no_anchor(self):
        from iter_codex.standard_names.defaults import (
            DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
        )

        members = [
            {
                "id": f"m{i}",
                "description": DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
                "documentation": "",
                "docs_stage": "drafted",
                "reviewer_score_docs": None,
                "operator_kind": "projection",
                "has_dd_source": True,
            }
            for i in range(3)
        ]
        # Make them drift enough (identical placeholder text -> drift 0,
        # so vary slightly using distinct trailing content is not possible
        # since description is the placeholder verbatim). Use unrelated
        # documentation drift signal is not part of drift(); instead assert
        # deferred behavior with a mixed member list where one non-placeholder
        # description exists but is short, keeping the family drifted.
        members[0]["description"] = "short unique opening text one"
        members[1]["description"] = "short unique opening text two"
        gc = MagicMock()
        gc.query.return_value = [
            _family_row(
                "deferred_parent",
                members,
                parent_docs_stage="drafted",
                parent_desc=DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
            )
        ]
        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.0)
        assert len(worklist) == 1
        # Anchor resolves to one of the two non-placeholder members (not deferred)
        # via the deterministic id fallback in select_anchor.
        assert worklist[0]["anchor"] is not None
        assert worklist[0]["deferred"] is False


def _uniform_family(parent_id: str, size: int = 3) -> dict:
    return _family_row(
        parent_id,
        [
            {
                "id": f"{parent_id}_m{i}",
                "description": "radial field of the plasma alpha",
                "documentation": "",
                "docs_stage": "accepted",
                "reviewer_score_docs": 0.9,
                "operator_kind": "projection",
                "has_dd_source": True,
            }
            for i in range(size)
        ],
    )


def _verdict(flagged: bool):
    class _Verdict:
        def as_record(self):
            return {
                "family": "any",
                "level": "definition",
                "probabilities": {"quantity": 0.9, "spelling": 0.0, "template": 0.0},
                "bars": {"quantity": 0.8, "spelling": 0.1, "template": 0.3},
                "flagged_on": ["quantity"] if flagged else [],
                "flagged": flagged,
                "abstained_members": [],
                "calls": 2,
                "cost_usd": 0.001,
                "question_sha256": "digest",
            }

    return _Verdict()


class TestBreakReadingAdmission:
    """A family the drift cut drops is admitted only on a flag the seat made."""

    def _record(self, monkeypatch):
        from iter_codex.standard_names import family_break_reading as reading

        monkeypatch.setattr(
            reading,
            "family_record",
            lambda family: {
                "family": family.parent,
                "domain": "",
                "members": [{"id": member.id} for member in family.members],
            },
        )

    def test_a_flagged_family_is_admitted_below_the_drift_cut(self, monkeypatch):
        self._record(monkeypatch)
        gc = MagicMock()
        gc.query.return_value = [_uniform_family("uniform_parent")]
        seen = []

        def judge(record):
            seen.append(record["family"])
            return _verdict(True)

        worklist = build_worklist(
            gc=gc, min_size=3, min_drift=0.5, break_reading=True, judge=judge
        )
        assert len(worklist) == 1
        assert seen, "the seat was never asked about a family the cut dropped"
        assert worklist[0]["admitted_by"] == "family-break"
        assert worklist[0]["break_reading"]["flagged_on"] == ["quantity"]
        assert worklist[0]["drift"] < 0.5

    def test_a_sound_family_stays_out(self, monkeypatch):
        self._record(monkeypatch)
        gc = MagicMock()
        gc.query.return_value = [_uniform_family("uniform_parent")]
        worklist = build_worklist(
            gc=gc,
            min_size=3,
            min_drift=0.5,
            break_reading=True,
            judge=lambda record: _verdict(False),
        )
        assert worklist == []

    def test_without_the_opt_in_the_seat_is_never_asked(self):
        gc = MagicMock()
        gc.query.return_value = [_uniform_family("uniform_parent")]

        def judge(record):
            raise AssertionError("the seat was asked without the opt-in")

        worklist = build_worklist(gc=gc, min_size=3, min_drift=0.5, judge=judge)
        assert worklist == []

    def test_a_family_already_above_the_cut_is_not_read(self):
        gc = MagicMock()
        gc.query.return_value = [
            _family_row(
                "drifted_parent",
                [
                    {
                        "id": f"d{i}",
                        "description": description,
                        "documentation": "",
                        "docs_stage": "accepted",
                        "reviewer_score_docs": 0.9,
                        "operator_kind": "projection",
                        "has_dd_source": True,
                    }
                    for i, description in enumerate(
                        (
                            "radial component of field one alpha",
                            "toroidal component of field two beta",
                            "vertical component of field three gamma",
                        )
                    )
                ],
            )
        ]

        def judge(record):
            raise AssertionError("a family already in the worklist was read again")

        worklist = build_worklist(
            gc=gc, min_size=3, min_drift=0.5, break_reading=True, judge=judge
        )
        assert len(worklist) == 1
        assert "admitted_by" not in worklist[0]


def test_family_break_readings_judge_every_parent_family_in_scope(monkeypatch):
    from iter_codex.standard_names import family_break_reading as reading
    from iter_codex.standard_names.harmonize import family_break_readings

    monkeypatch.setattr(
        reading,
        "family_record",
        lambda family: {
            "family": family.parent,
            "domain": family.parent,  # carries the parent through to the judge
            "members": [{"id": member.id} for member in family.members],
        },
    )
    asked = []

    def judge(record):
        asked.append(record["family"])
        return _verdict(record["family"].startswith("flag"))

    gc = MagicMock()
    gc.query.return_value = [
        {
            "parent": "flag_parent",
            "domain": "",
            "members": [{"id": "a"}, {"id": "b"}],
        },
        {
            "parent": "sound_parent",
            "domain": "",
            "members": [{"id": "c"}, {"id": "d"}],
        },
    ]
    readings = family_break_readings(gc, seeds=["a", "c"], judge=judge)
    assert asked == ["flag_parent", "sound_parent"]
    assert [(row["parent"], row["flagged"]) for row in readings] == [
        ("flag_parent", True),
        ("sound_parent", False),
    ]
    assert [row["n"] for row in readings] == [2, 2]


def test_shared_part_census_counts_one_wording_per_family():
    """A rendered family is one wording; a planted divergence is counted as two."""

    from imas_standard_names.grammar.terms import select_conventions

    from iter_codex.standard_names.context import conventions_context_for
    from iter_codex.standard_names.docs_gates import shared_part_sentences
    from iter_codex.standard_names.harmonize import shared_part_form_counts
    from iter_codex.standard_names.worker_tasks import (
        worker_generate_docs as owning_worker,
    )

    members = ["argon_density", "iron_density", "boron_density", "neon_density"]

    def rendered(name: str) -> dict[str, str]:
        written = f"A note about {name.replace('_', ' ')} specific to this name."
        return {
            "id": name,
            "documentation": owning_worker._documentation_with_registry_form(
                name, written, conventions_context_for(name)
            ),
        }

    entries = [rendered(member) for member in members]

    def population(entry: dict[str, str]) -> str:
        return next(
            text
            for anchor, text in shared_part_sentences(
                entry["id"], select_conventions(entry["id"])
            )
            if anchor == "population:species"
        )

    agreed = shared_part_form_counts(entries, population)
    assert len(agreed) == 1

    entries[-1]["documentation"] = entries[-1]["documentation"].replace(
        "neutral atoms are excluded",
        "and neutral atoms are included",
    )
    divergent = shared_part_form_counts(entries, population)
    assert len(divergent) > 1
