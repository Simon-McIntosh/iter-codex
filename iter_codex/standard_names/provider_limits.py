"""Durable per-name ceilings on provider attempts and billed exposure.

Settled bills replace their reservations; attempts without a known bill retain
their reservation. The append-only name ledger survives worker restarts and
pool transitions.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import uuid
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from iter_codex.discovery.base.claims import retry_on_deadlock
from iter_codex.graph.client import GraphClient

NAME_CALL_LIMIT = 64
NAME_SPEND_LIMIT = 1.0
DEFAULT_RUN_SPEND_LIMIT = 10.0

_RUN_SPEND_QUERY = """MATCH (rr:SNRun {id:$run})
SET rr.provider_reserved_cost=coalesce(rr.provider_reserved_cost,0.0)
WITH rr
OPTIONAL MATCH (sn:StandardName)-[:HAS_INTERNAL_CHANGE]->(attempt:StandardNameChange)
WHERE attempt.operation='provider_attempt' AND attempt.origin=$run
OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(receipt:StandardNameChange)
WHERE receipt.operation='provider_receipt' AND receipt.reason=attempt.id
WITH rr, attempt, receipt
WITH rr, coalesce(sum(CASE
    WHEN attempt IS NULL THEN 0.0
    WHEN receipt IS NULL OR receipt.from_name IS NULL
         OR receipt.from_name='unknown'
         OR toFloat(receipt.from_name)>toFloat(attempt.from_name)
    THEN toFloat(attempt.from_name)
    ELSE toFloat(receipt.from_name)
END),0.0) AS spent
SET rr.provider_reserved_cost=spent
RETURN rr.provider_reserved_cost AS spent"""


def _has_media(value: Any) -> bool:
    if isinstance(value, dict):
        kind = value.get("type")
        return (
            isinstance(kind, str)
            and kind in {"image_url", "input_audio", "video_url", "file"}
        ) or any(_has_media(item) for item in value.values())
    return isinstance(value, list) and any(_has_media(item) for item in value)


class NameProviderLimit(ValueError):
    """A provider request was refused before it could spend money."""


class ProviderLimits:
    def __init__(self, run_id: str, cost_limit: float):
        if not math.isfinite(cost_limit) or cost_limit <= 0:
            raise ValueError("Provider cost limit must be finite and positive")
        self.run_id = run_id
        self.cost_limit = cost_limit
        self._prices: dict[str, tuple[float, str]] = {}
        self._price_lock = threading.Lock()

    def account(self, item: dict[str, Any], pool: str) -> NameAccount:
        return NameAccount(self, item, pool)

    def exposure(self, request: dict[str, Any], decisions: bool) -> tuple[float, str]:
        from iter_codex.core.provider_attempts import text_request_tokens
        from iter_codex.discovery.base.llm import _is_local_model

        model = request["model"]
        if _is_local_model(model):
            return 0.0, "local"
        if decisions:
            with self._price_lock:
                if model not in self._prices:
                    import httpx

                    url = (
                        "https://openrouter.ai/api/v1/models/"
                        + quote(model, safe="/")
                        + "/endpoints"
                    )
                    response = httpx.get(url, timeout=15)
                    response.raise_for_status()
                    payload = response.json()
                    data = payload["data"]
                    endpoints = data.get("endpoints", [])
                    if data.get("id") != model or not endpoints:
                        raise NameProviderLimit(
                            "Decision pricing has no matching endpoints"
                        )
                    rates = []
                    for endpoint in endpoints:
                        pricing = endpoint["pricing"]
                        rate = float(pricing["prompt"])
                        if not math.isfinite(rate) or rate <= 0:
                            raise NameProviderLimit(
                                "Decision prompt price is unavailable"
                            )
                        if any(
                            float(value or 0) != 0
                            for key, value in pricing.items()
                            if key != "prompt"
                        ):
                            raise NameProviderLimit(
                                "Decision price has unbounded billing dimensions"
                            )
                        rates.append(rate)
                    digest = hashlib.sha256(
                        json.dumps(payload, sort_keys=True).encode()
                    ).hexdigest()
                    self._prices[model] = (max(rates), url + " sha256=" + digest)
                rate, source = self._prices[model]
            request.setdefault("provider", {})["max_price"] = {
                "prompt": rate * 1_000_000,
                "completion": 0,
                "request": 0,
                "image": 0,
            }
            body = {key: request[key] for key in ("model", "state", "questions")}
            encoded = json.dumps(body, ensure_ascii=False)
            if _has_media(body):
                raise NameProviderLimit("Non-text decision has no token exposure bound")
            tokens = len(encoded.encode()) + 4096
            return tokens * max(1, len(request["questions"])) * rate, source
        ceiling = request.get("extra_body", {}).get("provider", {}).get("max_price")
        if not ceiling:
            raise NameProviderLimit(
                "Chat request lacks a provider-enforced price ceiling"
            )
        if request.get("tools") or request.get("extra_body", {}).get("plugins"):
            raise NameProviderLimit("Tool request has no bounded provider exposure")
        body = {
            key: request[key]
            for key in ("messages", "response_format", "tools")
            if key in request
        }
        if _has_media(body):
            raise NameProviderLimit("Non-text request has no token exposure bound")
        tokens = text_request_tokens(request)
        output = int(request.get("max_tokens") or 0)
        if output <= 0:
            raise NameProviderLimit("Chat request has no output-token ceiling")
        amount = (
            tokens * float(ceiling["prompt"]) + output * float(ceiling["completion"])
        ) / 1_000_000 + float(ceiling.get("request", 0))
        return amount, "request provider.max_price=" + json.dumps(
            ceiling, sort_keys=True
        )


@dataclass
class NameAccount:
    limits: ProviderLimits
    item: dict[str, Any]
    pool: str

    @property
    def axis(self) -> str:
        return (
            "docs"
            if self.pool in {"generate_docs", "review_docs", "refine_docs"}
            else "name"
        )

    def _stop(self, tx: Any, reason: str) -> None:
        """Release a refused claim without changing the name's stage.

        A provider or budget refusal says the account, not the name, reached a
        ceiling. The name has produced nothing and is unchanged, so it returns
        to the pool it came from: the claim is released and ``refining``
        reverts to ``reviewed``. The refusal is kept as a change node so the
        cause stays queryable. A terminal stage here would make a transient
        infrastructure refusal indistinguishable from a name that used up its
        own attempt budget, and no pool would claim it again.
        """
        stage = f"sn.{self.axis}_stage"
        rows = list(
            tx.run(
                f"""MATCH (sn:StandardName {{id:$id}})
            WHERE sn.claim_token=$token AND sn.claim_seq=$sequence
              AND NOT (coalesce(sn.name_stage,'') IN ['approved','contested'])
            SET {stage} = CASE WHEN {stage}='refining' THEN 'reviewed' ELSE {stage} END,
                sn.claim_token=null, sn.claimed_at=null, sn.updated_at=datetime()
            WITH sn
            CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {{
                id:$ticket, operation:'provider_refusal', from_name:$reason,
                to_name:sn.id, origin:$pool, run_id:sn.run_id, reason:$reason,
                changed_at:datetime(), internal:true}})
            RETURN sn.id AS id""",
                id=self.item["id"],
                token=self.item.get("claim_token"),
                sequence=self.item.get("claim_seq"),
                reason=reason,
                pool=self.pool,
                ticket=str(uuid.uuid4()),
            )
        )
        if not rows:
            raise NameProviderLimit(
                "Provider limit cannot settle an absent or foreign claim"
            )

    @retry_on_deadlock()
    def reserve(self, request: dict[str, Any], decisions: bool) -> str:
        try:
            amount, price_source = self.limits.exposure(request, decisions)
            if not math.isfinite(amount) or amount < 0:
                raise NameProviderLimit("Provider exposure is invalid")
        except Exception as exc:
            with (
                GraphClient() as graph,
                graph.session() as session,
                session.begin_transaction() as tx,
            ):
                self._stop(tx, "Provider pricing refused: " + str(exc))
                tx.commit()
            raise NameProviderLimit("Provider pricing refused: " + str(exc)) from exc
        ticket = str(uuid.uuid4())
        denial = None
        with (
            GraphClient() as graph,
            graph.session() as session,
            session.begin_transaction() as tx,
        ):
            runs = list(tx.run(_RUN_SPEND_QUERY, run=self.limits.run_id))
            if len(runs) != 1:
                raise NameProviderLimit("Provider reservation has no unique owning run")
            rows = list(
                tx.run(
                    """MATCH (sn:StandardName {id:$id})
                WHERE sn.claim_token=$token AND sn.claim_seq=$sequence
                  AND NOT (coalesce(sn.name_stage,'') IN ['approved','contested'])
                SET sn.claim_seq=sn.claim_seq
                WITH sn OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(attempt:StandardNameChange)
                WHERE attempt.operation='provider_attempt' AND coalesce(attempt.run_id,'')=coalesce(sn.run_id,'')
                OPTIONAL MATCH (sn)-[:HAS_INTERNAL_CHANGE]->(receipt:StandardNameChange)
                WHERE receipt.operation='provider_receipt' AND receipt.reason=attempt.id
                RETURN count(attempt) AS calls,
                       coalesce(sum(CASE
                           WHEN receipt.from_name IS NULL OR receipt.from_name='unknown'
                           THEN toFloat(attempt.from_name)
                           ELSE toFloat(receipt.from_name)
                       END), 0.0) AS spent""",
                    id=self.item["id"],
                    token=self.item.get("claim_token"),
                    sequence=self.item.get("claim_seq"),
                )
            )
            if len(rows) != 1:
                raise NameProviderLimit("Provider request lost its name claim")
            calls, spent = int(rows[0]["calls"]), float(rows[0]["spent"])
            bound = min(NAME_SPEND_LIMIT, self.limits.cost_limit)
            if (
                calls >= NAME_CALL_LIMIT
                or spent + amount > bound
                or float(runs[0]["spent"]) + amount > self.limits.cost_limit
            ):
                denial = f"Provider ceiling: calls {calls}/{NAME_CALL_LIMIT}; settled+in-flight USD {spent:.8f}/{bound:.8f}; next USD {amount:.8f}; run settled+in-flight USD {float(runs[0]['spent']):.8f}/{self.limits.cost_limit:.8f}"
                self._stop(tx, denial)
            else:
                written = list(
                    tx.run(
                        """MATCH (rr:SNRun {id:$run}), (sn:StandardName {id:$id})
                    WHERE sn.claim_token=$token AND sn.claim_seq=$sequence
                      AND NOT (coalesce(sn.name_stage,'') IN ['approved','contested'])
                    SET rr.provider_reserved_cost=rr.provider_reserved_cost+$amount
                    CREATE (sn)-[:HAS_INTERNAL_CHANGE]->(:StandardNameChange {
                        id:$ticket, operation:'provider_attempt', from_name:$amount_text,
                        to_name:sn.id, origin:$run, run_id:sn.run_id, reason:$reason,
                        changed_at:datetime(), internal:true}) RETURN sn.id AS id""",
                        run=self.limits.run_id,
                        id=self.item["id"],
                        token=self.item.get("claim_token"),
                        sequence=self.item.get("claim_seq"),
                        amount=amount,
                        amount_text=repr(amount),
                        ticket=ticket,
                        reason=json.dumps(
                            {
                                "pool": self.pool,
                                "model": request["model"],
                                "price_source": price_source,
                                "maximum_cost": amount,
                            }
                        ),
                    )
                )
                if len(written) != 1:
                    raise NameProviderLimit(
                        "Provider reservation did not write its receipt"
                    )
            tx.commit()
        if denial:
            raise NameProviderLimit(denial)
        return ticket

    @retry_on_deadlock()
    def receipt(self, ticket: str, cost: float | None) -> None:
        if cost is not None and (
            isinstance(cost, bool) or not math.isfinite(cost) or cost < 0
        ):
            cost = None
        violation = None
        with (
            GraphClient() as graph,
            graph.session() as session,
            session.begin_transaction() as tx,
        ):
            rows = list(
                tx.run(
                    """MATCH (rr:SNRun {id:$run})
                MATCH (sn:StandardName {id:$id})-[:HAS_INTERNAL_CHANGE]->(attempt:StandardNameChange {id:$ticket, operation:'provider_attempt', origin:$run})
                SET rr.provider_reserved_cost=coalesce(rr.provider_reserved_cost,0.0)
                MERGE (sn)-[:HAS_INTERNAL_CHANGE]->(receipt:StandardNameChange {id:$receipt})
                ON CREATE SET receipt.operation='provider_receipt', receipt.from_name=$cost,
                    receipt.to_name=sn.id, receipt.origin=$run, receipt.run_id=attempt.run_id,
                    receipt.reason=$ticket, receipt.changed_at=datetime(), receipt.internal=true
                RETURN toFloat(attempt.from_name) AS reserved, receipt.from_name AS cost""",
                    id=self.item["id"],
                    ticket=ticket,
                    run=self.limits.run_id,
                    receipt=ticket + ":receipt",
                    cost="unknown" if cost is None else repr(cost),
                )
            )
            if len(rows) != 1:
                raise NameProviderLimit("Provider response has no durable attempt")
            run_totals = list(tx.run(_RUN_SPEND_QUERY, run=self.limits.run_id))
            if len(run_totals) != 1:
                raise NameProviderLimit("Provider response has no unique owning run")
            if cost is None or cost > float(rows[0]["reserved"]):
                violation = "Provider bill missing or above reserved exposure; reservation retained"
                self._stop(tx, violation)
            tx.commit()
        if violation:
            raise NameProviderLimit(violation)
