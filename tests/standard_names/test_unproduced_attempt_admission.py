"""An attempt that produced nothing does not spend the name's ceiling.

The pool ceiling is charged when a name is claimed, before any processor
runs. A provider refusal, a transport failure or a run-level spending ceiling
therefore closed a name even though nothing came back to review. These tests
pin the return that keeps such an attempt off the ceiling, and the recorded
operation that re-admits the names already closed by it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json

import pytest

from iter_codex.graph.client import GraphClient
from iter_codex.standard_names.graph_store.graph_docs_persistence import (
    claim_generate_docs_batch,
)
from iter_codex.standard_names.pool_limits import admission_limit
from tests.recording_graph_client import RecordingGraphClient

pytestmark = [pytest.mark.graph, pytest.mark.timeout(180)]

SN = "ion_temperature"

#: What the charging claim stores in ``reviewer_comments_docs`` when it closes
#: a name, which is therefore the value the restore clears and the undo restores.
LOCKOUT_REASON = (
    "generate_docs admission limit: unchanged text 3/3; identity admissions 3/18"
)
TEXT = ("Ion temperature.", "Temperature of the ions.")
RUN = "bounded-test"

#: The three endings an attempt can have with nothing to show for it. Spelled
#: here rather than imported so the requirement is stated by the test that
#: holds the implementation to it.
ENDINGS = ("provider_refusal", "transport_failure", "spending_ceiling")


def _fingerprint(description: str, documentation: str) -> str:
    return hashlib.sha256(
        json.dumps([SN, description, documentation], ensure_ascii=False).encode()
    ).hexdigest()


def _plant(graph, *, docs_stage="pending", **extra):
    properties = {
        "id": SN,
        "description": TEXT[0],
        "documentation": TEXT[1],
        "validation_status": "valid",
        "name_stage": "accepted",
        "docs_stage": docs_stage,
        "status": "draft",
        "reviewer_score_name": 0.95,
        "reviewer_score_docs": 0.5,
        "docs_chain_length": 0,
        "generate_docs_count": 0,
        "refine_docs_count": 0,
        "run_id": RUN,
    }
    properties.update(extra)
    graph.query(
        "CREATE (sn:StandardName) SET sn = $properties RETURN sn.id AS id",
        properties=properties,
    )
    return properties


def _plant_admission(graph, *, seq: int, pool: str, fingerprint: str, at: int = 0):
    graph.query(
        "MATCH (sn:StandardName {id:$id}) "
        "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
        "  id: $event_id, operation:'pool_admission', from_name:$fingerprint,"
        "  to_name:$id, origin:$pool, reason:'planted', run_id:$run_id,"
        "  changed_at: datetime() + duration({milliseconds:$at}),"
        "  internal:true})",
        id=SN,
        event_id=f"pool-admission:{SN}:{seq}",
        pool=pool,
        fingerprint=fingerprint,
        run_id=RUN,
        at=at,
    )


def _plant_provider(graph, *, seq: int, at: int, ending: str):
    """The provider record one attempt leaves behind.

    An attempt writes its attempt event before the call and either a receipt
    once the provider answers or a refusal when the provider declines, so those
    two events are the record of what came back. *ending* is one of
    ``"receipt"``, ``"refusal"`` or ``"transport"``: the last leaves the
    attempt event with neither a receipt nor a refusal, which is how a call
    that never reached an answer is recorded.
    """
    attempt = f"provider-attempt:{seq}"
    graph.query(
        "MATCH (sn:StandardName {id:$id}) "
        "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
        "  id:$attempt, operation:'provider_attempt', from_name:'', to_name:$id,"
        "  origin:'generate_docs', reason:'planted', run_id:$run_id,"
        "  changed_at: datetime() + duration({milliseconds:$at})})",
        id=SN,
        attempt=attempt,
        run_id=RUN,
        at=at,
    )
    if ending == "receipt":
        graph.query(
            "MATCH (sn:StandardName {id:$id}) "
            "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
            "  id:$receipt_id, operation:'provider_receipt', from_name:'',"
            "  to_name:$id, origin:'generate_docs', reason:$attempt,"
            "  run_id:$run_id,"
            "  changed_at: datetime() + duration({milliseconds:$at + 5})})",
            id=SN,
            receipt_id=attempt + ":receipt",
            attempt=attempt,
            run_id=RUN,
            at=at,
        )
    elif ending == "refusal":
        # The provider's own budget check writes this before the call is made.
        graph.query(
            "MATCH (sn:StandardName {id:$id}) "
            "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
            "  id:$refusal_id, operation:'provider_refusal', from_name:'',"
            "  to_name:$id, origin:'generate_docs', reason:$attempt,"
            "  run_id:$run_id,"
            "  changed_at: datetime() + duration({milliseconds:$at + 5})})",
            id=SN,
            refusal_id=attempt + ":refusal",
            attempt=attempt,
            run_id=RUN,
            at=at,
        )


def _release(graph, *, docs_stage):
    graph.query(
        "MATCH (sn:StandardName {id:$id}) SET sn.claim_token=null, "
        "sn.claimed_at=null, sn.docs_stage=$docs_stage",
        id=SN,
        docs_stage=docs_stage,
    )


def _claim():
    return claim_generate_docs_batch(batch_size=1, scope_run_id=RUN)


def _stage(graph):
    return graph.query(
        "MATCH (sn:StandardName {id:$id}) RETURN sn.docs_stage AS stage, "
        "sn.description AS description, sn.documentation AS documentation, "
        "sn.reviewer_comments_docs AS reviewer_comments_docs, "
        "sn.edit_status AS edit_status",
        id=SN,
    )[0]


@pytest.mark.parametrize("ending", ENDINGS)
def test_unproduced_ending_spends_no_attempt(disposable_neo4j_empty, ending):
    """Three endings, each leaving more attempts than the ceiling allows."""
    from iter_codex.standard_names.pool_limits import (
        return_unproduced_admission,
    )

    with GraphClient() as graph:
        _plant(graph)
        admitted = 0
        for _ in range(admission_limit() + 2):
            items = _claim()
            assert items, f"attempt {admitted + 1} was refused a claim"
            admitted += 1
            assert return_unproduced_admission(
                sn_id=SN, pool="generate_docs", ending=ending, graph=graph
            )
            _release(graph, docs_stage="pending")
        assert admitted == admission_limit() + 2
        assert _stage(graph)["stage"] == "pending"


def test_attempt_that_returns_no_admission_still_exhausts(disposable_neo4j_empty):
    """The control: without a return, the same loop closes at the ceiling."""
    with GraphClient() as graph:
        _plant(graph)
        admitted = 0
        for _ in range(admission_limit() + 2):
            items = _claim()
            if not items:
                break
            admitted += 1
            _release(graph, docs_stage="pending")
        assert admitted == admission_limit()
        assert _stage(graph)["stage"] == "exhausted"


def test_returned_admission_buys_one_attempt_not_a_budget(
    disposable_neo4j_empty,
):
    """Each return buys back exactly the attempt it names."""
    from iter_codex.standard_names.pool_limits import (
        return_unproduced_admission,
    )

    with GraphClient() as graph:
        _plant(graph)
        for _ in range(admission_limit()):
            assert _claim()
            assert return_unproduced_admission(
                sn_id=SN, pool="generate_docs", ending="transport_failure", graph=graph
            )
            _release(graph, docs_stage="pending")
        # The returned attempts are spent again, this time as charged ones.
        for _ in range(admission_limit()):
            assert _claim(), "a returned attempt should be claimable again"
            _release(graph, docs_stage="pending")
        assert not _claim()
        assert _stage(graph)["stage"] == "exhausted"


def test_endings_are_classified_from_the_exception():
    """The three endings are recognised, and an answered call is not one."""
    from iter_codex.discovery.base.llm import (
        LLMStructuredCallError,
        ProviderBudgetExhausted,
    )
    from iter_codex.standard_names.budget import BudgetExceeded
    from iter_codex.standard_names.pool_limits import (
        PROVIDER_REFUSAL,
        SPENDING_CEILING,
        TRANSPORT_FAILURE,
        unproduced_attempt_ending,
    )

    assert (
        unproduced_attempt_ending(ProviderBudgetExhausted("no credit"))
        == PROVIDER_REFUSAL
    )
    assert unproduced_attempt_ending(BudgetExceeded("ceiling")) == SPENDING_CEILING
    assert (
        unproduced_attempt_ending(
            LLMStructuredCallError(
                "no response",
                cost=None,
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_creation_tokens=None,
                response_count=0,
            )
        )
        == TRANSPORT_FAILURE
    )
    assert (
        unproduced_attempt_ending(
            LLMStructuredCallError(
                "unparseable",
                cost=0.1,
                input_tokens=10,
                output_tokens=5,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                response_count=1,
            )
        )
        is None
    )
    assert unproduced_attempt_ending(ConnectionError("dropped")) == TRANSPORT_FAILURE
    assert unproduced_attempt_ending(ValueError("something else")) is None


def _plant_exhausted(graph, *, produced: int, ending: str = "transport"):
    """A name closed at the ceiling after *produced* candidates came back.

    A closed name carries the bound's worth of charged admissions and one
    further event that parks the stage. The charging claim is the next one:
    the guard counts admissions, not the exhausted marker. The first
    *produced* attempts left a provider receipt, which is the record that a
    candidate came back; the rest ended in *ending*.
    """
    bound = admission_limit()
    fingerprint = _fingerprint(TEXT[0], TEXT[1])
    _plant(
        graph,
        docs_stage="exhausted",
        reviewer_comments_docs=LOCKOUT_REASON,
        edit_status="exhausted",
    )
    for seq in range(1, bound + 1):
        _plant_admission(
            graph, seq=seq, pool="generate_docs", fingerprint=fingerprint, at=seq * 100
        )
        _plant_provider(
            graph,
            seq=seq,
            at=seq * 100 + 10,
            ending="receipt" if seq <= produced else ending,
        )
    graph.query(
        "MATCH (sn:StandardName {id:$id}) SET sn.generate_docs_count = $produced",
        id=SN,
        produced=produced,
    )
    graph.query(
        "MATCH (sn:StandardName {id:$id}) "
        "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
        "  id:'pool-admission:' + $id + ':' + toString($seq),"
        "  operation:'pool_exhausted', from_name:$fingerprint, to_name:$id,"
        "  origin:'generate_docs', reason:'ceiling', run_id:$run_id,"
        "  changed_at: datetime() + duration({milliseconds:$at})})",
        id=SN,
        seq=bound + 1,
        fingerprint=fingerprint,
        run_id=RUN,
        at=(bound + 1) * 100,
    )
    return fingerprint


def test_restore_readmits_the_attempts_that_produced_nothing(
    disposable_neo4j_empty,
):
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
        plan_sha256,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0)
        plan = plan_restore(graph)
        assert plan["refused"] is False
        assert plan["names_restored"] == 1
        assert plan["admissions_restored"] == admission_limit()
        assert plan["names_closed_with_produced_attempts"] == []
        assert plan["docs_pool_claimable_before"]["generate_docs"] == 0

        record = apply_restore(
            graph,
            plan,
            dry_run=False,
            manifest_sha256=plan_sha256(plan),
        )
        assert record["applied"] is True
        assert record["text_changed"] == []
        assert record["text_unchanged"] == 1
        assert (
            record["docs_pool_claimable_after"]["generate_docs"]
            > record["docs_pool_claimable_before"]["generate_docs"]
        )
        assert _stage(graph)["stage"] == "pending"
        assert _claim(), "the restored name is not admitted again"


def test_restore_is_a_dry_run_first(disposable_neo4j_empty):
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0)
        plan = plan_restore(graph)
        record = apply_restore(graph, plan, dry_run=True, manifest_sha256=None)
        assert record["dry_run"] is True
        assert record["applied"] is False
        # A dry run writes nothing, so it has only the before-read to report:
        # it must not claim the text came out unchanged.
        assert "text_unchanged" not in record
        assert "text_changed" not in record
        assert record["text_digests_read"] == 1
        assert _stage(graph)["stage"] == "exhausted"
        assert (
            graph.query(
                "MATCH (e:StandardNameChange {operation:'pool_admission_returned'}) "
                "RETURN count(e) AS n"
            )[0]["n"]
            == 0
        )


def test_restore_readmits_a_name_whose_attempts_the_provider_refused(
    disposable_neo4j_empty,
):
    """The refusal ending, read from a real refusal record the provider wrote.

    A refused call leaves ``provider_refusal`` beside its attempt, which is a
    different event from the attempt-without-a-receipt a transport failure
    leaves. Both are unproduced, and the plan must name each one for what it
    was rather than folding them together.
    """
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
        plan_sha256,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0, ending="refusal")
        plan = plan_restore(graph)
        assert plan["names_restored"] == 1
        endings = plan["names"][0]["pools"]["generate_docs"]["unproduced_endings"]
        assert endings == {
            "provider_refusal": admission_limit(),
            "transport_failure": 0,
            "spending_ceiling": 0,
        }
        record = apply_restore(
            graph, plan, dry_run=False, manifest_sha256=plan_sha256(plan)
        )
        assert record["admissions_restored"] == admission_limit()
        returned = graph.query(
            "MATCH (:StandardName)-[:HAS_INTERNAL_CHANGE]->(e:StandardNameChange) "
            "WHERE e.operation = 'pool_admission_returned' "
            "RETURN e.reason AS reason"
        )
        assert {row["reason"] for row in returned} == {
            "unproduced admission restored (provider_refusal)"
        }
        assert _stage(graph)["stage"] == "pending"


def test_restore_readmits_a_name_whose_attempts_the_transport_dropped(
    disposable_neo4j_empty,
):
    """The transport ending, kept distinct from the refusal above.

    A call that never reached an answer leaves its attempt event and no
    receipt, so the plan must classify it as a transport failure — not as a
    refusal, which would mean an event that is not there.
    """
    from iter_codex.standard_names.admission_restore import plan_restore

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0, ending="transport")
        plan = plan_restore(graph)
        endings = plan["names"][0]["pools"]["generate_docs"]["unproduced_endings"]
        assert endings == {
            "provider_refusal": 0,
            "transport_failure": admission_limit(),
            "spending_ceiling": 0,
        }


def test_restore_undo_restores_every_property_it_changed(
    disposable_neo4j_empty,
):
    """Apply then undo leaves the name exactly as it was before the apply.

    The reset clears the reviewer comments and the exhausted edit status as
    well as moving the stage, so the record must carry those values and the
    undo must put them back. Only ``updated_at`` is out of reach, because no
    record holds its prior value.
    """
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
        plan_sha256,
        undo_restore,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0)
        before = _stage(graph)
        assert before["stage"] == "exhausted"
        assert before["reviewer_comments_docs"] == LOCKOUT_REASON
        assert before["edit_status"] == "exhausted"

        plan = plan_restore(graph)
        record = apply_restore(
            graph, plan, dry_run=False, manifest_sha256=plan_sha256(plan)
        )
        (reset,) = record["stage_resets"]
        assert reset["prior_captured"] is True
        assert reset["reviewer_comments_docs_before"] == LOCKOUT_REASON
        assert reset["edit_status_before"] == "exhausted"

        during = _stage(graph)
        assert during["stage"] == "pending"
        assert during["reviewer_comments_docs"] is None
        assert during["edit_status"] is None

        undo_restore(graph, record)
        after = _stage(graph)
        assert after == before


def test_restore_keeps_a_name_whose_attempts_produced_candidates(
    disposable_neo4j_empty,
):
    from iter_codex.standard_names.admission_restore import plan_restore

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=admission_limit())
        plan = plan_restore(graph)
        assert plan["names_restored"] == 0
        assert plan["admissions_restored"] == 0
        assert [row["id"] for row in plan["names_closed_with_produced_attempts"]] == [
            SN
        ]
        assert _stage(graph)["stage"] == "exhausted"


def test_restore_refuses_while_another_writer_holds_a_claim(
    disposable_neo4j_empty,
):
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
        plan_sha256,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0)
        graph.query(
            "CREATE (:StandardName {id:'argon_temperature', claim_token:'live',"
            " claimed_at: datetime()})"
        )
        plan = plan_restore(graph)
        assert plan["refused"] is True
        assert plan["writer_check"]["active_identities"] == 1
        with pytest.raises(ValueError, match="active standard-name writer"):
            apply_restore(graph, plan, dry_run=False, manifest_sha256=plan_sha256(plan))


def test_restore_refuses_a_stale_manifest(disposable_neo4j_empty):
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0)
        plan = plan_restore(graph)
        with pytest.raises(ValueError, match="manifest"):
            apply_restore(graph, plan, dry_run=False, manifest_sha256="0" * 64)


def test_restore_is_reversible(disposable_neo4j_empty):
    from iter_codex.standard_names.admission_restore import (
        apply_restore,
        plan_restore,
        plan_sha256,
        undo_restore,
    )

    with GraphClient() as graph:
        _plant_exhausted(graph, produced=0)
        plan = plan_restore(graph)
        record = apply_restore(
            graph, plan, dry_run=False, manifest_sha256=plan_sha256(plan)
        )
        assert record["returned_event_ids"]
        receipt = undo_restore(graph, record)
        assert receipt["deleted_return_events"] == admission_limit()
        assert receipt["stages_restored"] == 1
        assert _stage(graph)["stage"] == "exhausted"
        assert (
            graph.query(
                "MATCH (e:StandardNameChange {operation:'pool_admission_returned'}) "
                "RETURN count(e) AS n"
            )[0]["n"]
            == 0
        )


class _ScriptedGraph:
    """A graph whose every query returns the rows it was given."""

    def __init__(self, rows: list):
        self.rows = rows

    def query(self, _statement: str, **_params):
        return list(self.rows)


def test_writer_check_fails_closed_when_its_read_returns_nothing():
    """An empty read is an unknown answer, and unknown refuses.

    Both statements behind the check aggregate, so a healthy read returns one
    row. A read that returns none means the question was not answered, and
    treating it as "no writers" is how a restore runs beside an unobserved
    one.
    """
    from iter_codex.standard_names.admission_restore import (
        active_standard_name_writers,
    )

    result = active_standard_name_writers(_ScriptedGraph([]))
    assert result["readable"] is False
    assert result["refused"] is True
    assert result["active_identities"] is None
    assert "unknown" in result["reason"]


def test_writer_check_fails_closed_when_a_count_is_missing():
    from iter_codex.standard_names.admission_restore import (
        active_standard_name_writers,
    )

    result = active_standard_name_writers(_ScriptedGraph([{"sample": []}]))
    assert result["readable"] is False
    assert result["refused"] is True


def test_writer_check_reads_a_clean_graph_as_open():
    from iter_codex.standard_names.admission_restore import (
        active_standard_name_writers,
    )

    result = active_standard_name_writers(
        _ScriptedGraph([{"identities": 0, "sources": 0, "sample": []}])
    )
    assert result == {
        "active_identities": 0,
        "active_sources": 0,
        "sample": [],
        "readable": True,
        "unreadable": [],
        "refused": False,
    }


# ---------------------------------------------------------------------------
# The production wiring. Each worker task that charges a generation attempt
# returns that admission when the attempt comes back empty, so an exception
# that names one of the three endings must leave the name where it started.
# Deleting a worker's return call reddens that worker's test here.
# ---------------------------------------------------------------------------

WORKER_CLAIM_SEQ = 7


def _plant_claim(graph, sn_id: str, *, token: str, pool: str, stage: str):
    fingerprint = _fingerprint(TEXT[0], TEXT[1])
    graph.query(
        "CREATE (sn:StandardName {id:$id, description:$description,"
        " documentation:$documentation, validation_status:'valid',"
        " name_stage:'accepted', docs_stage:$stage, status:'draft', run_id:$run_id,"
        " docs_chain_length:0, generate_docs_count:0, refine_docs_count:0})"
        " SET sn.claim_token=$token, sn.claim_seq=$seq, sn.claimed_at=datetime()",
        id=sn_id,
        description=TEXT[0],
        documentation=TEXT[1],
        stage=stage,
        run_id=RUN,
        token=token,
        seq=WORKER_CLAIM_SEQ,
    )
    graph.query(
        "MATCH (sn:StandardName {id:$id}) "
        "CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {"
        "  id:'pool-admission:' + $id + ':' + toString($seq),"
        "  operation:'pool_admission', from_name:$fingerprint, to_name:$id,"
        "  origin:$pool, reason:'planted', run_id:$run_id,"
        "  changed_at:datetime(), internal:true})",
        id=sn_id,
        fingerprint=fingerprint,
        pool=pool,
        run_id=RUN,
        seq=WORKER_CLAIM_SEQ,
    )


def _charged_attempts(graph, sn_id: str, pool: str) -> int:
    """Admissions of *pool* the name is still charged for.

    This is the counting rule the claim itself applies: a charged admission is
    spent unless a return names its attempt number.
    """
    rows = graph.query(
        "MATCH (sn:StandardName {id:$id})-[:HAS_INTERNAL_CHANGE]->"
        "      (e:StandardNameChange) "
        "WHERE e.operation IN ['pool_admission','pool_admission_returned'] "
        "  AND e.origin = $pool "
        "WITH [x IN collect(e) WHERE x.operation = 'pool_admission'] AS charged, "
        "     [x IN collect(e) WHERE x.operation = 'pool_admission_returned'] "
        "     AS returned "
        "RETURN size([c IN charged WHERE NOT any(r IN returned "
        "            WHERE last(split(r.id, ':')) = last(split(c.id, ':')))]) "
        "       AS remaining",
        id=sn_id,
        pool=pool,
    )
    return int(rows[0]["remaining"])


class _ClientContext(RecordingGraphClient):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _RecordingServices:
    """Services whose graph client answers with no rows and records calls."""

    def __init__(self) -> None:
        self.client = _ClientContext()

    @property
    def calls(self):
        return self.client.calls

    def GraphClient(self):  # noqa: N802 - mirrors the services attribute
        return self.client


def _passthrough(fn, *args, **kwargs):
    async def _run():
        return fn(*args, **kwargs)

    return _run()


def _returned_events(graph, sn_id: str) -> list[dict]:
    return graph.query(
        "MATCH (:StandardName {id:$id})-[:HAS_INTERNAL_CHANGE]->"
        "      (e:StandardNameChange) "
        "WHERE e.operation = 'pool_admission_returned' "
        "RETURN e.id AS id, e.origin AS origin, e.reason AS reason",
        id=sn_id,
    )


@pytest.mark.asyncio
async def test_generate_docs_worker_returns_the_admission_a_refusal_spent(
    disposable_neo4j_empty,
):
    """A provider refusal inside process_generate_docs_batch leaves no charge."""
    from contextlib import ExitStack
    from unittest.mock import MagicMock, patch

    from iter_codex.discovery.base.llm import ProviderBudgetExhausted
    from iter_codex.standard_names.worker_tasks.worker_generate_docs import (
        process_generate_docs_batch,
    )
    from tests.standard_names.test_generate_docs import _make_docs_item

    with GraphClient() as graph:
        _plant_claim(graph, SN, token="tok-gen", pool="generate_docs", stage="pending")
        assert _charged_attempts(graph, SN, "generate_docs") == 1

    item = _make_docs_item(sn_id=SN, claim_token="tok-gen", claim_seq=WORKER_CLAIM_SEQ)
    services = _RecordingServices()
    mgr = MagicMock()
    mgr.reserve = MagicMock(return_value=MagicMock())

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=ProviderBudgetExhausted("no credit"),
            )
        )
        stack.enter_context(
            patch("iter_codex.llm.prompt_loader.render_prompt", return_value="prompt")
        )
        stack.enter_context(
            patch("iter_codex.settings.get_model", return_value="model-x")
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_foundation.get_services",
                return_value=services,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_docs_persistence."
                "persist_generated_docs",
                MagicMock(return_value="drafted"),
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_docs_persistence."
                "release_generate_docs_failed_claims",
                MagicMock(return_value=1),
            )
        )
        stack.enter_context(patch("asyncio.to_thread", new=_passthrough))
        processed = await process_generate_docs_batch([item], mgr, asyncio.Event())

    assert processed == 0
    with GraphClient() as graph:
        assert _charged_attempts(graph, SN, "generate_docs") == 0, (
            "the refused attempt is still charged to the name"
        )
        (returned,) = _returned_events(graph, SN)
        assert returned["origin"] == "generate_docs"
        assert returned["reason"].endswith("unproduced attempt: provider_refusal")


@pytest.mark.asyncio
async def test_refine_docs_worker_returns_the_admission_a_refusal_spent(
    disposable_neo4j_empty,
):
    """The same, through process_refine_docs_batch."""
    from contextlib import ExitStack
    from unittest.mock import MagicMock, patch

    from iter_codex.discovery.base.llm import ProviderBudgetExhausted
    from iter_codex.standard_names.worker_tasks.worker_refine_docs import (
        process_refine_docs_batch,
    )
    from tests.standard_names.test_refine_docs_chain import _make_refine_docs_item

    with GraphClient() as graph:
        _plant_claim(graph, SN, token="tok-docs", pool="refine_docs", stage="refining")
        assert _charged_attempts(graph, SN, "refine_docs") == 1

    item = _make_refine_docs_item(sn_id=SN, claim_token="tok-docs")
    item["claim_seq"] = WORKER_CLAIM_SEQ
    services = _RecordingServices()
    mgr = MagicMock()
    mgr.reserve = MagicMock(return_value=MagicMock())

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=ProviderBudgetExhausted("no credit"),
            )
        )
        stack.enter_context(
            patch("iter_codex.llm.prompt_loader.render_prompt", return_value="prompt")
        )
        stack.enter_context(
            patch("iter_codex.settings.get_model", return_value="model-x")
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_foundation.get_services",
                return_value=services,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_docs_persistence."
                "persist_refined_docs",
                MagicMock(return_value="reviewed"),
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_docs_persistence."
                "release_refine_docs_failed_claims",
                MagicMock(return_value=1),
            )
        )
        stack.enter_context(patch("asyncio.to_thread", new=_passthrough))
        stack.enter_context(
            patch(
                "iter_codex.standard_names.dd_resolutions.resolve_dd_rows",
                side_effect=lambda rows, **_kwargs: rows,
            )
        )
        processed = await process_refine_docs_batch([item], mgr, asyncio.Event())

    assert processed == 0
    with GraphClient() as graph:
        assert _charged_attempts(graph, SN, "refine_docs") == 0, (
            "the refused attempt is still charged to the name"
        )
        (returned,) = _returned_events(graph, SN)
        assert returned["origin"] == "refine_docs"
        assert returned["reason"].endswith("unproduced attempt: provider_refusal")


@pytest.mark.asyncio
async def test_refine_names_worker_returns_the_admission_a_refusal_spent(
    disposable_neo4j_empty,
):
    """The same, through process_refine_name_batch."""
    from contextlib import ExitStack
    from unittest.mock import MagicMock, patch

    from iter_codex.discovery.base.llm import ProviderBudgetExhausted
    from iter_codex.standard_names.worker_tasks.worker_refine_names import (
        process_refine_name_batch,
    )
    from tests.standard_names.test_refine_name_chain import _make_refine_item

    with GraphClient() as graph:
        _plant_claim(graph, SN, token="tok-name", pool="refine_name", stage="pending")
        assert _charged_attempts(graph, SN, "refine_name") == 1

    item = _make_refine_item(sn_id=SN, claim_token="tok-name")
    item["claim_seq"] = WORKER_CLAIM_SEQ
    services = _RecordingServices()
    mgr = MagicMock()
    mgr.reserve = MagicMock(return_value=MagicMock())

    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "iter_codex.discovery.base.llm.acall_llm_structured",
                side_effect=ProviderBudgetExhausted("no credit"),
            )
        )
        stack.enter_context(
            patch("iter_codex.llm.prompt_loader.render_prompt", return_value="prompt")
        )
        stack.enter_context(
            patch("iter_codex.settings.get_model", return_value="model-x")
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment."
                "_hybrid_search_neighbours",
                return_value=[],
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_foundation.get_services",
                return_value=services,
            )
        )
        stack.enter_context(
            patch(
                "iter_codex.standard_names.graph_store.graph_claim_release."
                "stop_refine_name_attempt",
                MagicMock(return_value="exhausted"),
            )
        )
        # A provider refusal is not this name's failure to absorb: the batch
        # re-raises it so the pool stops, and the return still has to be
        # written before it leaves.
        with pytest.raises(ProviderBudgetExhausted):
            await process_refine_name_batch([item], mgr, asyncio.Event())

    with GraphClient() as graph:
        assert _charged_attempts(graph, SN, "refine_name") == 0, (
            "the refused attempt is still charged to the name"
        )
        (returned,) = _returned_events(graph, SN)
        assert returned["origin"] == "refine_name"
        assert returned["reason"].endswith("unproduced attempt: provider_refusal")
