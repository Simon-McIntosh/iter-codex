"""Guards a fold: the sanctioned path may retire a name only past every bar.

A detection calls a pair one quantity; that is not enough to fold it. The
readers whose reading fixed the detection must also read the pair as one
quantity, read the kept spelling alike, and read that spelling as conforming.
And the detection's measured bars must be recorded as met. Any of those
failing is a refusal with no graph write, which is what keeps a mis-detection
from retiring a live name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from iter_codex.standard_names.duplicate_detection import (
    DETECTION,
    configuration_fingerprint,
)

_SPELLING_INSTRUCTIONS = (
    "One standard name is being kept and one retired. Read the spelling named "
    "by the question against the catalog's naming rules: lower_snake_case, "
    "naming the quantity its definition states, in the catalog grammar of base "
    "plus qualifiers, with no redundant or abbreviated word the grammar does "
    "not define, no singular-or-plural mismatch with the quantity, and no "
    "qualifier that states the opposite of the definition. Return the "
    "probability that this spelling conforms."
)

KEPT_CONFORMS_QUESTION = "Read the kept spelling.\n\n" + _SPELLING_INSTRUCTIONS
RETIRED_CONFORMS_QUESTION = "Read the retired spelling.\n\n" + _SPELLING_INSTRUCTIONS

CONFORMITY_THRESHOLD = 0.5
ONE_QUANTITY_THRESHOLD = 0.5


@dataclass(frozen=True)
class ReaderReading:
    """What one reader, blind to the detection, says about a candidate fold."""

    one_quantity: bool
    kept_conforms: float
    retired_conforms: float

    @property
    def prefers_kept(self) -> bool:
        return self.kept_conforms > self.retired_conforms

    @property
    def reads_kept_as_conforming(self) -> bool:
        return self.kept_conforms >= CONFORMITY_THRESHOLD


@dataclass(frozen=True)
class FoldRequest:
    """Everything a fold decision reads, so the decision is testable without a model."""

    old: str
    into: str
    detection_configuration: str
    bars_met: bool
    readers: Sequence[ReaderReading]


def refusal_reason(request: FoldRequest) -> str | None:
    """Why this fold must not happen, or ``None`` when it may."""
    if request.old == request.into:
        return "old and target are the same name"
    if request.detection_configuration != configuration_fingerprint():
        return "the detection that found this pair is not the delivered configuration"
    if not request.bars_met:
        return "the detection's bars are recorded as unmet, so nothing may be folded"
    if len(request.readers) < 2:
        return "fewer than two independent readers read this pair"
    if not all(reader.one_quantity for reader in request.readers):
        return "the readers do not both read the pair as one quantity"
    if not all(reader.prefers_kept for reader in request.readers):
        return "the readers do not both read the kept spelling as the conforming one"
    if not all(reader.reads_kept_as_conforming for reader in request.readers):
        return "a reader reads the kept spelling as breaking a naming rule"
    return None


async def read_pair(
    old: Mapping[str, Any],
    into: Mapping[str, Any],
    *,
    model: str,
    concurrency: int = 12,
) -> tuple[list[ReaderReading], float]:
    """Ask two independent readers for the fold's three readings."""
    from iter_codex.discovery.base.judgment import decide_batch

    state = {
        "kept": {"name": into.get("name"), "record": _record(into)},
        "retired": {"name": old.get("name"), "record": _record(old)},
    }
    questions = {
        "one_quantity": {"type": "noul", "instructions": DETECTION.record_instructions},
        "kept_conforms": {"type": "noul", "instructions": KEPT_CONFORMS_QUESTION},
        "retired_conforms": {
            "type": "noul",
            "instructions": RETIRED_CONFORMS_QUESTION,
        },
    }
    results, cost = await decide_batch(
        [state],
        questions,
        model=model,
        service="standard-names",
        concurrency=concurrency,
    )
    reading = results[0]
    if reading is None:
        return [], cost
    answers, _spent = reading
    return [
        ReaderReading(
            one_quantity=float(answers["one_quantity"]["noul"])
            >= ONE_QUANTITY_THRESHOLD,
            kept_conforms=float(answers["kept_conforms"]["noul"]),
            retired_conforms=float(answers["retired_conforms"]["noul"]),
        )
    ], cost


async def fold_duplicate(
    old: Mapping[str, Any],
    into: Mapping[str, Any],
    *,
    detection_configuration: str,
    bars_met: bool,
    readers: Sequence[ReaderReading] | None = None,
    reader_models: Sequence[str] = (),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fold through the sanctioned path only when every bar is met.

    Returns ``{"ok": bool, "reason": str, ...}``. A refusal never opens a graph
    session, so nothing is written.
    """
    if readers is None:
        collected: list[ReaderReading] = []
        for model in reader_models:
            readings, _cost = await read_pair(old, into, model=model)
            collected.extend(readings)
        readers = collected

    old_name = str(old.get("name") or old.get("id") or "")
    into_name = str(into.get("name") or into.get("id") or "")
    request = FoldRequest(
        old=old_name,
        into=into_name,
        detection_configuration=detection_configuration,
        bars_met=bars_met,
        readers=list(readers),
    )
    reason = refusal_reason(request)
    if reason is not None:
        return {"ok": False, "reason": reason, "old": old_name, "into": into_name}

    from iter_codex.standard_names.edit import supersede_into

    result = supersede_into(old_name, into_name, dry_run=dry_run)
    return {
        **result,
        "readers": [asdict(reader) for reader in request.readers],
    }


def _record(record: Mapping[str, Any]) -> str:
    from iter_codex.standard_names.duplicate_detection import record_text

    return record_text(record)
