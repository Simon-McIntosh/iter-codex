"""Stable identity shared by pending bills and their stored cost rows."""

import uuid
from datetime import datetime


def llm_cost_id(
    run_id: str,
    phase: str,
    batch_id: str | None,
    model: str,
    llm_at: datetime | str,
    cost: float,
    tokens_in: int,
    tokens_out: int,
) -> str:
    timestamp = llm_at.isoformat() if isinstance(llm_at, datetime) else llm_at
    seed = f"{run_id}|{phase}|{batch_id}|{model}|{timestamp}|{cost}|{tokens_in}|{tokens_out}"
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, seed))
