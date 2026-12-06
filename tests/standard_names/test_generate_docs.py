"""Tests for the generate_docs pipeline.

Covers:
- Claim eligibility (name_stage='accepted' + docs_stage='pending')
- Claim skips already-drafted docs
- Claim payload includes reviewer feedback fields
- Persist writes docs fields and transitions docs_stage → 'drafted'
- Persist does NOT modify name identity fields
- Persist token mismatch is a no-op
- Failed release clears claim_token, leaves docs_stage at 'pending'
- Worker renders chain history in prompt context
- Worker renders reviewer feedback in prompt context
- Worker uses get_model("sn-docs") not a reasoning model
- Worker streams per-item progress
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from iter_codex.standard_names.worker_tasks import (
    worker_common as _owning_worker_common,
)
from tests.standard_names.graph_transaction_doubles import transaction_double

# =============================================================================
# Path constants
# =============================================================================

_GC_PATH = "iter_codex.standard_names.graph_store.graph_foundation.GraphClient"
_CHAIN_HISTORY_PATH = "iter_codex.standard_names.chain_history.name_chain_history"
_TOKEN_A = "aaaaaaaa-0000-0000-0000-000000000001"
_TOKEN_B = "bbbbbbbb-0000-0000-0000-000000000002"

# =============================================================================
# Mock helpers
# =============================================================================


def _make_gc_tx(seed_rows=None, readback_rows=None):
    """Build a mock GraphClient whose session returns a controllable transaction.

    Used for ``_claim_sn_atomic``-based functions. With batch_size=1,
    expand_limit=0 so only seed + readback tx.run calls are made.
    Using cluster_id=None AND unit=None AND physics_domain=None ensures the
    expand step is always skipped (falls through all elif branches).
    """
    gc = MagicMock()
    gc.__enter__ = MagicMock(return_value=gc)
    gc.__exit__ = MagicMock(return_value=False)

    tx = MagicMock()
    tx.closed = False
    tx.commit = MagicMock()
    tx.close = MagicMock()

    # cluster_id=None, unit=None, physics_domain=None → expand step skipped
    _seed = (
        seed_rows
        if seed_rows is not None
        else [{"_cluster_id": None, "_unit": None, "_physics_domain": None}]
    )
    _readback = (
        readback_rows
        if readback_rows is not None
        else [
            {
                "id": "electron_temperature",
                "name": "electron_temperature",
                "unit": "eV",
                "kind": "scalar",
                "physics_domain": ["core_profiles"],
                "validation_status": "valid",
                "cluster_id": None,
                "claim_token": _TOKEN_A,
                "description": "Electron temperature",
                "reviewer_score_name": 0.85,
                "reviewer_comments_name": "Well formed name.",
                "chain_length": 0,
                "docs_stage": "pending",
                "name_stage": "accepted",
            }
        ]
    )
    # With expand skipped: 2 tx.run calls — [seed, readback]
    tx.run = MagicMock(side_effect=[iter(_seed), iter(_readback)])

    session = MagicMock()
    session.begin_transaction = MagicMock(return_value=tx)

    @contextmanager
    def _session_ctx():
        yield session

    gc.session = _session_ctx
    # claim_generate_docs_batch runs a post-claim race-resolution query
    # (_verify_docs_claim_winners) via gc.query(): echo back the claimed ids
    # so the mocked items survive verification.
    gc.query = MagicMock(return_value=[{"id": r["id"]} for r in _readback if "id" in r])
    return gc, tx


_RELEASE_STATEMENT = "AS released"
_PERSIST_STATEMENT = "RETURN sn.docs_stage AS docs_stage"


def _make_gc_query(return_value=None, *, statement: str = _RELEASE_STATEMENT):
    """Build the shared transaction double answering one statement by shape."""
    rows = [{"released": 1}] if return_value is None else return_value
    return transaction_double(by_statement={statement: rows})


def _persist_call(gc):
    """Return the docs persist statement among the double's recorded calls."""
    for call_obj in gc.query.call_args_list:
        if _PERSIST_STATEMENT in call_obj.args[0]:
            return call_obj
    raise AssertionError("the docs persist statement was never issued")


@contextmanager
def _patch_gc(gc):
    with patch(_GC_PATH, return_value=gc):
        yield gc


@contextmanager
def _patch_chain_history(return_value=None):
    with patch(_CHAIN_HISTORY_PATH, return_value=return_value or []):
        yield


def _make_docs_item(
    sn_id: str = "electron_temperature",
    name_stage: str = "accepted",
    docs_stage: str = "pending",
    reviewer_score: float = 0.85,
    reviewer_comments: str = "Well formed name.",
    chain_length: int = 0,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a claimed generate_docs item dict."""
    item: dict[str, Any] = {
        "id": sn_id,
        "name": sn_id,
        "description": "Electron kinetic temperature",
        "kind": "scalar",
        "unit": "eV",
        "physics_domain": ["core_profiles"],
        "cluster_id": None,
        "validation_status": "valid",
        "name_stage": name_stage,
        "docs_stage": docs_stage,
        "reviewer_score_name": reviewer_score,
        "reviewer_comments_name": reviewer_comments,
        "chain_length": chain_length,
        "chain_history": [],
        "claim_token": _TOKEN_A,
    }
    item.update(overrides)
    return item


# =============================================================================
# 1. test_claim_only_when_name_accepted
# =============================================================================


def test_claim_only_when_name_accepted():
    """SN with name_stage='reviewed' is NOT claimed; accepted+pending IS claimed."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        claim_generate_docs_batch,
    )

    # Simulate empty seed result (not eligible)
    gc_empty, tx_empty = _make_gc_tx(seed_rows=[])
    with _patch_gc(gc_empty):
        with _patch_chain_history():
            result = claim_generate_docs_batch()

    assert result == [], "SN with name_stage='reviewed' must NOT be claimed"

    # Verify the eligibility WHERE clause contains name_stage='accepted'
    cypher_calls = tx_empty.run.call_args_list
    assert cypher_calls, "At least one tx.run call expected"
    first_call_cypher = cypher_calls[0][0][0]
    assert "name_stage" in first_call_cypher
    assert "accepted" in first_call_cypher
    assert "docs_stage" in first_call_cypher
    assert "pending" in first_call_cypher


@pytest.mark.usefixtures("mock_admission_ledger")
def test_claim_eligible_accepted_pending():
    """SN with name_stage='accepted', docs_stage='pending' IS claimed."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        claim_generate_docs_batch,
    )

    gc, tx = _make_gc_tx()
    with _patch_gc(gc):
        with _patch_chain_history():
            items = claim_generate_docs_batch(batch_size=1)

    assert len(items) == 1
    assert items[0]["id"] == "electron_temperature"


# =============================================================================
# 2. test_claim_skips_already_drafted_docs
# =============================================================================


def test_claim_skips_already_drafted_docs():
    """SN with docs_stage='drafted' is NOT returned even if name_stage='accepted'."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        claim_generate_docs_batch,
    )

    # Simulate the seed query filtering out docs_stage='drafted' → empty
    gc_empty, tx_empty = _make_gc_tx(seed_rows=[])
    with _patch_gc(gc_empty):
        with _patch_chain_history():
            result = claim_generate_docs_batch()

    assert result == []

    # Verify the eligibility WHERE includes docs_stage='pending'
    first_cypher = tx_empty.run.call_args_list[0][0][0]
    assert "docs_stage" in first_cypher
    assert "pending" in first_cypher


# =============================================================================
# 3. test_claim_includes_reviewer_feedback
# =============================================================================


@pytest.mark.usefixtures("mock_admission_ledger")
def test_claim_includes_reviewer_feedback():
    """Claimed items include reviewer_score_name and reviewer_comments_name."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        claim_generate_docs_batch,
    )

    gc, tx = _make_gc_tx()
    with _patch_gc(gc):
        with _patch_chain_history():
            items = claim_generate_docs_batch(batch_size=1)

    assert len(items) == 1
    item = items[0]
    assert "reviewer_score_name" in item
    assert "reviewer_comments_name" in item
    assert item["reviewer_score_name"] == 0.85

    # Verify the RETURN clause in the expand query includes these fields
    # Check the readback query (3rd tx.run call) or via extra_return_fields
    cypher_args = [c[0][0] for c in tx.run.call_args_list]
    # At least one query should reference reviewer_score_name
    assert any("reviewer_score_name" in c for c in cypher_args)


# =============================================================================
# 4. test_persist_writes_docs_fields
# =============================================================================


def test_persist_writes_docs_fields():
    """persist_generated_docs writes description, documentation, docs_stage='drafted', etc."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        persist_generated_docs,
    )

    gc = _make_gc_query([{"docs_stage": "drafted"}], statement=_PERSIST_STATEMENT)
    with _patch_gc(gc):
        stage = persist_generated_docs(
            sn_id="electron_temperature",
            claim_token=_TOKEN_A,
            description="The electron kinetic temperature.",
            documentation="Full documentation text here.",
            model="test-model",
        )

    assert stage == "drafted"

    persist_call = _persist_call(gc)
    cypher: str = persist_call.args[0]
    assert "docs_stage" in cypher
    assert "'drafted'" in cypher
    assert "docs_chain_length" in cypher
    assert "docs_model" in cypher
    assert "docs_generated_at" in cypher
    assert "claim_token" in cypher
    assert "claimed_at" in cypher

    kwargs = persist_call.kwargs
    assert kwargs["description"] == "The electron kinetic temperature."
    assert kwargs["documentation"] == "Full documentation text here."
    assert kwargs["model"] == "test-model"


# =============================================================================
# 5. test_persist_does_not_change_name_fields
# =============================================================================


def test_persist_does_not_change_name_fields():
    """persist_generated_docs Cypher must NOT SET name, kind, unit, or name_stage."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        persist_generated_docs,
    )

    gc = _make_gc_query([{"docs_stage": "drafted"}], statement=_PERSIST_STATEMENT)
    with _patch_gc(gc):
        persist_generated_docs(
            sn_id="electron_temperature",
            claim_token=_TOKEN_A,
            description="Desc.",
            documentation="Docs.",
            model="test-model",
        )

    cypher: str = _persist_call(gc).args[0]
    # The SET clause must not include identity fields
    set_start = cypher.find("SET")
    set_block = cypher[set_start:] if set_start >= 0 else cypher

    for forbidden in ("sn.name", "sn.kind", "sn.unit", "sn.name_stage"):
        assert forbidden not in set_block, (
            f"persist_generated_docs must not SET {forbidden}"
        )


# =============================================================================
# 6. test_persist_token_mismatch_no_op
# =============================================================================


def test_persist_token_mismatch_no_op():
    """Wrong token → ValueError raised (no node matched)."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        persist_generated_docs,
    )

    # Simulate empty result from Cypher (token didn't match)
    gc = _make_gc_query(return_value=[])
    with _patch_gc(gc):
        with pytest.raises(ValueError, match="token mismatch"):
            persist_generated_docs(
                sn_id="electron_temperature",
                claim_token=_TOKEN_B,  # wrong token
                description="Desc.",
                documentation="Docs.",
                model="test-model",
            )


# =============================================================================
# 7. test_failed_release_clears_token
# =============================================================================


def test_failed_release_clears_token():
    """release_generate_docs_failed_claims clears claim_token; docs_stage stays 'pending'."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        release_generate_docs_failed_claims,
    )

    gc = _make_gc_query(return_value=[{"released": 1}])
    with _patch_gc(gc):
        count = release_generate_docs_failed_claims(
            sn_ids=["electron_temperature"],
            claim_token=_TOKEN_A,
        )

    assert count == 1

    cypher: str = gc.query.call_args.args[0]
    # Must clear claim fields
    assert "claim_token" in cypher
    assert "claimed_at" in cypher

    # Must NOT change docs_stage (no SET docs_stage in cypher)
    set_start = cypher.find("SET")
    set_block = cypher[set_start:] if set_start >= 0 else cypher
    assert "docs_stage" not in set_block, (
        "release_generate_docs_failed_claims must NOT change docs_stage"
    )


def test_failed_release_token_verification():
    """release_generate_docs_failed_claims only releases matching token."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        release_generate_docs_failed_claims,
    )

    gc = _make_gc_query(return_value=[{"released": 0}])
    with _patch_gc(gc):
        count = release_generate_docs_failed_claims(
            sn_ids=["electron_temperature"],
            claim_token=_TOKEN_B,  # different token
        )

    assert count == 0
    cypher: str = gc.query.call_args[0][0]
    assert "$token" in cypher


# =============================================================================
# 8. test_worker_renders_chain_history
# =============================================================================


def test_worker_renders_chain_history():
    """prompt context includes chain_history when chain is non-empty."""
    from iter_codex.llm.prompt_loader import render_prompt

    chain_history = [
        {
            "name": "old_electron_temp",
            "description": "Old description",
            "reviewer_score_name": 0.6,
            "reviewer_comments_per_dim_name": "Name too abbreviated",
        }
    ]
    item = _make_docs_item(chain_length=1, chain_history=chain_history)
    context = {"item": item, "chain_history": chain_history}

    rendered = render_prompt("sn/generate_docs_user", context)
    assert "old_electron_temp" in rendered
    assert "chain" in rendered.lower() or "predecessor" in rendered.lower()


# =============================================================================
# 9. test_worker_renders_reviewer_feedback
# =============================================================================


def test_worker_renders_reviewer_feedback():
    """prompt context includes reviewer feedback fields."""
    from iter_codex.llm.prompt_loader import render_prompt

    item = _make_docs_item(
        reviewer_score=0.91,
        reviewer_comments="Excellent name — very precise.",
    )
    context = {"item": item, "chain_history": []}

    rendered = render_prompt("sn/generate_docs_user", context)
    assert "0.91" in rendered


# =============================================================================
# 10. test_worker_uses_docs_model
# =============================================================================


@pytest.mark.asyncio
async def test_worker_uses_docs_model():
    """process_generate_docs_batch uses get_model('sn-docs'), not a reasoning model."""
    from iter_codex.standard_names.models import GeneratedDocs
    from iter_codex.standard_names.worker_tasks.worker_generate_docs import (
        process_generate_docs_batch,
    )

    mgr = MagicMock()
    mgr.reserve = MagicMock(return_value=MagicMock())

    language_model_used: list[str] = []
    reasoning_effort_used: list[str | None] = []

    async def _fake_acall(model, messages, response_model, service, **kwargs):
        language_model_used.append(model)
        reasoning_effort_used.append(kwargs.get("reasoning_effort"))
        return (
            GeneratedDocs(
                description="Electron kinetic temperature in the plasma.",
                documentation="The electron temperature $T_e$ is the thermal energy of electrons.",
            ),
            0.001,
            100,
        )

    item = _make_docs_item()
    stop = asyncio.Event()

    with (
        patch(
            "iter_codex.settings.get_model",
            return_value="test-language-model",
        ) as mock_get_model,
        patch(
            "iter_codex.discovery.base.llm.acall_llm_structured",
            side_effect=_fake_acall,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
        ),
        patch(
            "asyncio.to_thread",
            new=AsyncMock(return_value="drafted"),
        ),
    ):
        processed = await process_generate_docs_batch([item], mgr, stop)

    mock_get_model.assert_called_with("sn-docs")
    assert processed == 1
    # reasoning_effort must be threaded from [tool.iter-codex.sn-docs] ("high").
    assert reasoning_effort_used == ["high"]


# =============================================================================
# 11. test_worker_streams_per_item
# =============================================================================


@pytest.mark.asyncio
async def test_worker_streams_per_item():
    """process_generate_docs_batch logs per-item progress (name + desc preview)."""
    from iter_codex.standard_names.models import GeneratedDocs
    from iter_codex.standard_names.worker_tasks.worker_generate_docs import (
        process_generate_docs_batch,
    )

    expected_desc = "Electron kinetic temperature in the plasma."

    async def _fake_acall(model, messages, response_model, service, **kwargs):
        return (
            GeneratedDocs(
                description=expected_desc,
                documentation="Full documentation text for electron temperature.",
            ),
            0.001,
            100,
        )

    mgr = MagicMock()
    mgr.reserve = MagicMock(return_value=MagicMock())

    item = _make_docs_item()
    stop = asyncio.Event()

    log_messages: list[str] = []

    import logging

    class _Capture(logging.Handler):
        def emit(self, record):
            log_messages.append(record.getMessage())

    handler = _Capture()
    import iter_codex.standard_names.workers as _workers_mod

    _owning_worker_common.logger.addHandler(handler)
    _owning_worker_common.logger.setLevel(logging.DEBUG)

    try:
        with (
            patch(
                "iter_codex.settings.get_model",
                return_value="test-language-model",
            ),
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=_fake_acall,
            ),
            patch(
                "asyncio.to_thread",
                new=AsyncMock(return_value="drafted"),
            ),
        ):
            processed = await process_generate_docs_batch([item], mgr, stop)
    finally:
        _owning_worker_common.logger.removeHandler(handler)

    assert processed == 1
    # At least one log message should reference the item name and description preview
    all_messages = " ".join(log_messages)
    assert "electron_temperature" in all_messages
    assert expected_desc[:50] in all_messages or "generate_docs" in all_messages


# =============================================================================
# Extra: release_generate_docs_claims (normal path)
# =============================================================================


def test_release_generate_docs_claims_correct_token():
    """release_generate_docs_claims with correct token returns count."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        release_generate_docs_claims,
    )

    gc = _make_gc_query(return_value=[{"released": 2}])
    with _patch_gc(gc):
        count = release_generate_docs_claims(
            sn_ids=["sn1", "sn2"],
            claim_token=_TOKEN_A,
        )

    assert count == 2
    cypher: str = gc.query.call_args[0][0]
    assert "$token" in cypher
    assert "claim_token" in cypher


def test_release_generate_docs_claims_empty_ids():
    """release_generate_docs_claims with empty list returns 0 without querying."""
    from iter_codex.standard_names.graph_store.graph_docs_persistence import (
        release_generate_docs_claims,
    )

    gc = _make_gc_query()
    with _patch_gc(gc):
        count = release_generate_docs_claims(sn_ids=[], claim_token=_TOKEN_A)

    assert count == 0
    gc.query.assert_not_called()


# =============================================================================
# 12. test_generate_docs_prompt_includes_metadata_requirements
# =============================================================================


def test_generate_docs_prompt_includes_metadata_requirements():
    """generate_docs prompts contain all three structural metadata requirements."""
    from iter_codex.llm.prompt_loader import render_prompt

    system = render_prompt("sn/generate_docs_system", {})

    # 1. DD Path citation requirement (system prompt)
    assert "DD Path citation" in system or "imas dd path" in system.lower(), (
        "System prompt must instruct LLM to cite an IMAS DD path"
    )

    # 2. DD alias mention requirement (user prompt template — aliases are per-item)
    from iter_codex.llm.prompt_loader import PROMPTS_DIR

    user_template_text = (PROMPTS_DIR / "sn" / "generate_docs_user.md").read_text()
    assert "alias" in user_template_text.lower(), (
        "User prompt template must include DD alias injection block"
    )

    # 3. Cross-reference inline-link form requirement (system prompt)
    assert "name:" in system.lower(), (
        "System prompt must instruct LLM to use name: inline link form for cross-refs"
    )


# =============================================================================
# Shared definition parts
# =============================================================================


def _rendered_documentation(name: str) -> str:
    """Render one name's definition through the writer's own renderer."""

    from iter_codex.standard_names.context import conventions_context_for
    from iter_codex.standard_names.worker_tasks import (
        worker_generate_docs as owning_worker,
    )

    written = (
        f"A written note about {name.replace('_', ' ')} that the model supplies, "
        "specific to this node's name alone and written by the model."
    )
    return owning_worker._documentation_with_registry_form(
        name, written, conventions_context_for(name)
    )


@pytest.mark.parametrize(
    ("operator", "left", "right"),
    [
        (
            "flux_surface_averaged",
            "flux_surface_averaged_electron_density",
            "flux_surface_averaged_electron_temperature",
        ),
        (
            "volume_averaged",
            "volume_averaged_argon_density",
            "volume_averaged_electron_temperature",
        ),
        (
            "line_averaged",
            "line_averaged_argon_density",
            "line_averaged_electron_temperature",
        ),
        (
            "line_integrated",
            "line_integrated_electron_density",
            "line_integrated_radiance",
        ),
        (
            "time_derivative",
            "time_derivative_of_magnetic_field",
            "time_derivative_of_electron_density",
        ),
    ],
)
def test_two_quantities_carry_one_operator_sentence(operator, left, right):
    """One operator is stated in one wording whichever quantity it is applied to."""

    from imas_standard_names.grammar.terms import select_conventions

    from iter_codex.standard_names.docs_gates import shared_part_sentences

    left_sentences = shared_part_sentences(left, select_conventions(left))
    right_sentences = shared_part_sentences(right, select_conventions(right))
    left_operator = next(
        text for anchor, text in left_sentences if anchor == f"concept:{operator}"
    )
    right_operator = next(
        text for anchor, text in right_sentences if anchor == f"concept:{operator}"
    )

    assert left_operator == right_operator
    assert left_operator in _rendered_documentation(left)
    assert right_operator in _rendered_documentation(right)


def test_species_family_carries_one_population_statement():
    """Every member of a species family states the population identically."""

    from iter_codex.standard_names.docs_gates import SPECIES_POPULATION_SENTENCE

    members = ["argon_density", "iron_density", "boron_density", "neon_density"]
    for member in members:
        assert SPECIES_POPULATION_SENTENCE in _rendered_documentation(member)


def test_altered_shared_part_is_refused_before_it_is_stored():
    """A definition that restates the population is refused, not persisted."""

    from iter_codex.standard_names.context import conventions_context_for
    from iter_codex.standard_names.docs_gates import (
        HouseStyleFindingClass,
        conformance_findings,
    )
    from iter_codex.standard_names.worker_tasks import (
        worker_generate_docs as owning_worker,
    )

    altered = "The density covers the whole species population."
    documentation = f"{altered}\n\nA written note specific to this name alone."
    conventions = conventions_context_for("argon_density")

    findings = conformance_findings("argon_density", documentation=documentation)
    assert any(
        finding.finding_class is HouseStyleFindingClass.SHARED_PART_ALTERED
        for finding in findings
    )

    with pytest.raises(owning_worker.SharedPartAltered):
        owning_worker._refuse_altered_shared_parts(
            "argon_density", documentation, conventions
        )


ARGON_DENSITY_CONTRADICTION = (
    "The argon density is summed over all charge states, including neutral atoms "
    "and ions, from neutral argon at Z=0.\n\n"
    r"$$n_{Ar} = \sum_{Z=0}^{18} n_{Ar^{Z+}}$$"
)


def test_free_text_including_neutrals_is_refused_before_it_is_stored():
    """The observed contradiction is refused: text that counts neutrals under
    a stored population that excludes them."""

    from iter_codex.standard_names.context import conventions_context_for
    from iter_codex.standard_names.docs_gates import (
        HouseStyleFindingClass,
        conformance_findings,
    )
    from iter_codex.standard_names.worker_tasks import (
        worker_generate_docs as owning_worker,
    )

    findings = conformance_findings(
        "argon_density",
        description="Argon density summed over all charge states, including neutral atoms.",
        documentation=ARGON_DENSITY_CONTRADICTION,
    )
    contradictory = [
        finding
        for finding in findings
        if finding.finding_class is HouseStyleFindingClass.CONTRADICTED_SHARED_PART
    ]
    assert contradictory, "the neutral-inclusive text was not refused"
    assert "neutral" in contradictory[0].detail.lower()

    # Text the writer itself negates agrees with the stored population.
    from iter_codex.standard_names.docs_gates import population_contradiction

    assert (
        population_contradiction(
            "argon_density",
            "The sum runs over all ionic charge states, including every ion but "
            "excluding neutral atoms.",
        )
        is None
    )

    with pytest.raises(owning_worker.SharedPartAltered):
        owning_worker._refuse_altered_shared_parts(
            "argon_density",
            ARGON_DENSITY_CONTRADICTION,
            conventions_context_for("argon_density"),
            description="Argon density summed over all charge states, including neutral atoms.",
        )


def test_description_states_the_settled_population():
    """The one-line description carries the population the definition counts."""

    from iter_codex.standard_names.docs_gates import description_with_population

    written = description_with_population(
        "argon_ion_density", "Number density of argon in the plasma."
    )
    assert "neutral atoms are excluded" in written
    # A bare species density outside the stored families keeps the written description.
    assert (
        description_with_population(
            "methane_density", "Number density of methane ions, neutral atoms excluded."
        )
        == "Number density of methane ions, neutral atoms excluded."
    )
    # A quantity that is not a species density carries no species population.
    assert (
        description_with_population(
            "electron_temperature", "Temperature of the electrons in the plasma."
        )
        == "Temperature of the electrons in the plasma."
    )


def test_rendered_text_does_not_open_with_a_bare_fragment():
    """A fragment opening is completed by the first note, not left alone."""

    from iter_codex.standard_names.worker_tasks import (
        worker_generate_docs as owning_worker,
    )

    rendered = owning_worker._joined_opening(
        "Number density of argon",
        ["The density counts ions summed over all charge states."],
    )
    opening, _, rest = rendered.partition("\n\n")
    assert opening.endswith(".")
    assert "ions summed over all charge states" in opening
    assert rest.strip() == ""

    # A fragment the model itself wrote is completed the same way.
    from iter_codex.standard_names.docs_gates import open_without_fragment

    completed = open_without_fragment(
        "Number density of argon\n\nIts continuum definition is:\n\n$$n = N/V$$"
    )
    assert completed.startswith("Number density of argon. Its continuum definition is:")


# A restatement of the population whose wording overlaps the stored sentence
# enough to name the same part, but not enough for the renderer's exact-match
# removal. It sat for a while in neither band: kept beside the appended
# sentence, and never reported.
MID_BAND_PARAPHRASE = (
    "The density counts ions summed over all charge states and excludes neutral "
    "atoms from the tally."
)


def test_paraphrase_below_the_exact_match_band_is_removed():
    """A restatement in different words is dropped, not kept beside the wording."""

    from imas_standard_names.grammar.terms import select_conventions

    from iter_codex.standard_names.docs_gates import (
        SPECIES_POPULATION_SENTENCE,
        replace_altered_shared_parts,
        shared_part_sentences,
    )

    parts = shared_part_sentences("argon_density", select_conventions("argon_density"))
    rendered = replace_altered_shared_parts(
        f"Argon line emission is used for spectroscopy.\n\n{MID_BAND_PARAPHRASE}",
        parts,
    )

    assert MID_BAND_PARAPHRASE not in rendered
    assert rendered.count(SPECIES_POPULATION_SENTENCE) == 1


def test_paraphrase_left_beside_the_stored_wording_is_reported():
    """Text the renderer could not remove is a finding, not silently kept."""

    from iter_codex.standard_names.docs_gates import (
        SPECIES_POPULATION_SENTENCE,
        HouseStyleFindingClass,
        conformance_findings,
    )

    findings = conformance_findings(
        "argon_density",
        documentation=f"{SPECIES_POPULATION_SENTENCE}\n\n{MID_BAND_PARAPHRASE}",
    )

    assert any(
        finding.finding_class is HouseStyleFindingClass.SHARED_PART_ALTERED
        and finding.registry_entry == "population:species"
        for finding in findings
    ), findings


@pytest.mark.asyncio
async def test_pipeline_refuses_a_contradicting_definition_before_persist():
    """The refusal is reached on the pipeline path, and nothing is stored."""

    from iter_codex.standard_names.models import GeneratedDocs
    from iter_codex.standard_names.worker_tasks.worker_generate_docs import (
        process_generate_docs_batch,
    )

    async def _fake_acall(model, messages, response_model, service, **kwargs):
        return (
            GeneratedDocs(
                description=(
                    "Argon density summed over all charge states, including "
                    "neutral atoms and ions."
                ),
                documentation=ARGON_DENSITY_CONTRADICTION,
            ),
            0.001,
            100,
        )

    mgr = MagicMock()
    mgr.reserve = MagicMock(return_value=MagicMock())
    persist = MagicMock(return_value="drafted")

    with (
        patch(
            "iter_codex.settings.get_model",
            return_value="test-language-model",
        ),
        patch(
            "iter_codex.discovery.base.llm.acall_llm_structured",
            side_effect=_fake_acall,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_docs_persistence."
            "persist_generated_docs",
            persist,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_foundation.GraphClient",
        ),
        patch("asyncio.to_thread", new=AsyncMock(return_value="drafted")),
    ):
        processed = await process_generate_docs_batch(
            [_make_docs_item(sn_id="argon_density")], mgr, asyncio.Event()
        )

    assert processed == 0
    persist.assert_not_called()


@pytest.mark.asyncio
async def test_refine_refuses_a_contradicting_definition_before_persist():
    """A refinement is held to the settled population exactly as a first draft."""

    from iter_codex.standard_names.models import RefinedDocs
    from iter_codex.standard_names.worker_tasks.worker_refine_docs import (
        process_refine_docs_batch,
    )
    from tests.standard_names.test_refine_docs_chain import _make_refine_docs_item

    refined = RefinedDocs(
        description=(
            "Argon density summed over all charge states, including neutral atoms."
        ),
        documentation=ARGON_DENSITY_CONTRADICTION,
        links=[],
    )
    mock_mgr = MagicMock()
    mock_mgr.reserve = MagicMock(return_value=MagicMock())
    persist = MagicMock(return_value={"docs_chain_length": 1})

    with (
        patch(
            "iter_codex.discovery.base.llm.acall_llm_structured",
            return_value=(refined, 0.05, {"input_tokens": 10, "output_tokens": 5}),
        ),
        patch(
            "iter_codex.llm.prompt_loader.render_prompt",
            return_value="test prompt",
        ),
        patch("iter_codex.settings.get_model", return_value="model-x"),
        patch(
            "iter_codex.standard_names.graph_store.graph_docs_persistence."
            "persist_refined_docs",
            persist,
        ),
        patch(
            "iter_codex.standard_names.graph_store.graph_docs_persistence."
            "release_refine_docs_failed_claims",
            return_value=1,
        ),
        patch(
            "asyncio.to_thread",
            new=AsyncMock(side_effect=lambda fn, *a, **k: fn(*a, **k)),
        ),
    ):
        count = await process_refine_docs_batch(
            [_make_refine_docs_item(sn_id="argon_density")], mock_mgr, asyncio.Event()
        )

    assert count == 0
    persist.assert_not_called()
