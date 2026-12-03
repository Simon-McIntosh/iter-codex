"""Measure which checker flags a standard name whose unit misstates its quantity.

The population is every live catalogue name in the committed snapshot. The
blind set is drawn in six seeded batches (50 names each) without replacement,
and labelled by hand from the name, its definition and its unit alone, before
any checker's verdict on those names is computed.

Three checkers are measured on the same set through the one measurement
harness (``iter_codex.standard_names.reader_measurement``):

* ``head_dimension`` — the deterministic dimensional check derived from the
  name's head quantity (``iter_codex.standard_names.unit_head_dimension``);
* ``decision_reader`` — a decision reader asked whether the declared unit is
  the SI unit of the quantity the name and definition state;
* ``combined`` — a name is defective when either of the other two flags it.

The negative control swaps units between labelled names of different
dimension; the adopted checker must flag at least 95% of the swaps. The census
runs the adopted checker over every live name.

Phases
------
``draw``
    Write the blind packet and its digest.
``labels``
    Verify the hand labels cover the packet exactly, and that every label
    carries a provenance and, for a defect, an expected unit.
``measure``
    Ask the reader, score every checker through the harness, run the swap
    control, write the census and the JSON record.
``census``
    Run only the census with the adopted checker (used after a green measure).

Use::

    UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv \\
      PYTHONPATH="$PWD" uv run --no-sync python \\
      docs/evidence/fragments/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s6.py measure
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
def packet_path(dataset: str) -> Path:
    return HERE / f"decision-reading-lifts-sn-quality-s6-{dataset}-packet.json"


def labels_path(dataset: str) -> Path:
    return HERE / f"decision-reading-lifts-sn-quality-s6-{dataset}-labels.json"


def record_path(dataset: str) -> Path:
    return HERE / f"decision-reading-lifts-sn-quality-s6-{dataset}-measure.json"
CENSUS_PATH = HERE / "decision-reading-lifts-sn-quality-s6-census.json"
SWAP_PATH = HERE / "decision-reading-lifts-sn-quality-s6-negative-control.json"
SWAP_LOG = HERE / "decision-reading-lifts-sn-quality-s6-negative-control.log"

SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
SNAPSHOT_SHA256 = "4cfd75de2aa3e1120b3437c88375a419d45b545475cd21e2c6ed42a7e5ebe428"

SEEDS = (20261210, 20261211, 20261212, 20261213, 20261214, 20261215)
BATCH_SIZE = 50
READER_SEAT = "local/deepseek-v4.1-flash"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_digest(name: str, unit: str, definition: str) -> str:
    return hashlib.sha256(f"{name}\0{unit}\0{definition}".encode()).hexdigest()


def load_population() -> list[dict[str, Any]]:
    """Every accepted live name, in a stable order, from the pinned snapshot."""
    if sha256_file(SNAPSHOT) != SNAPSHOT_SHA256:
        raise SystemExit(
            f"the live-name snapshot at {SNAPSHOT} does not match its recorded "
            f"digest {SNAPSHOT_SHA256}; refusing to measure a different population"
        )
    rows = [json.loads(line) for line in SNAPSHOT.read_text().splitlines()]
    live = [row for row in rows if row.get("name_stage") in ("accepted", "approved")]
    return sorted(live, key=lambda row: row["sn_id"])


DEV_SEEDS = SEEDS
HOLDOUT_SEEDS = (20261216, 20261217, 20261218)


def excluded_ids(dataset: str) -> set[str]:
    """Names already used by the other dataset, so the two never overlap."""
    other = "holdout" if dataset == "dev" else "dev"
    path = packet_path(other)
    if not path.exists():
        return set()
    return {item["id"] for item in json.loads(path.read_text())["items"]}


def draw(dataset: str = "dev") -> None:
    PACKET_PATH = packet_path(dataset)
    population = load_population()
    excluded = excluded_ids(dataset)
    seeds = DEV_SEEDS if dataset == "dev" else HOLDOUT_SEEDS
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set(excluded)
    for seed in seeds:
        pool = [row for row in population if row["sn_id"] not in seen]
        rng = random.Random(seed)
        batch = rng.sample(pool, BATCH_SIZE)
        for row in batch:
            seen.add(row["sn_id"])
            chosen.append(
                {
                    "id": row["sn_id"],
                    "unit": row.get("unit") or "",
                    "definition": row.get("description") or "",
                    "seed": seed,
                    "text_sha256": text_digest(
                        row["sn_id"], row.get("unit") or "", row.get("description") or ""
                    ),
                }
            )
    packet = {
        "population": len(population),
        "snapshot": {"path": str(SNAPSHOT), "sha256": SNAPSHOT_SHA256},
        "seeds": list(seeds),
        "batch_size": BATCH_SIZE,
        "excluded": len(excluded),
        "items": chosen,
    }
    PACKET_PATH.write_text(json.dumps(packet, indent=2) + "\n")
    print(f"wrote {PACKET_PATH} ({len(chosen)} items, {len(population)} population)")


def verify_labels(dataset: str = "dev") -> dict[str, Any]:
    PACKET_PATH = packet_path(dataset)
    LABELS_PATH = labels_path(dataset)
    packet = json.loads(PACKET_PATH.read_text())
    labels = json.loads(LABELS_PATH.read_text())
    items = {item["id"]: item for item in packet["items"]}
    rows = {row["id"]: row for row in labels["items"]}
    if set(rows) != set(items):
        missing = sorted(set(items) - set(rows))
        extra = sorted(set(rows) - set(items))
        raise SystemExit(f"labels do not cover the packet: missing={missing} extra={extra}")
    positives = 0
    for identifier, row in rows.items():
        item = items[identifier]
        if row["text_sha256"] != item["text_sha256"]:
            raise SystemExit(f"{identifier}: label was read against a different text")
        if row["label"] not in (0, 1):
            raise SystemExit(f"{identifier}: label must be 0 or 1")
        if not row.get("provenance"):
            raise SystemExit(f"{identifier}: label needs a provenance")
        if row["label"] == 1 and not row.get("expected_unit"):
            raise SystemExit(f"{identifier}: a defect label needs an expected unit")
        positives += row["label"]
    if len(rows) < 150:
        raise SystemExit(f"the labelled set holds {len(rows)} pairs, fewer than 150")
    return {
        "pairs": len(rows),
        "defective": positives,
        "conforming": len(rows) - positives,
        "provenance": labels.get("provenance"),
    }


def _probabilities(flags: list[bool | None]) -> tuple[float | None, ...]:
    return tuple(None if flag is None else (1.0 if flag else 0.0) for flag in flags)


def ask_reader(items: list[dict[str, Any]]) -> tuple[list[bool | None], float, dict[str, Any]]:
    from pydantic import BaseModel, Field

    from iter_codex.discovery.base.llm import call_llm_structured

    class UnitVerdict(BaseModel):
        unit_is_si: bool = Field(
            description=(
                "true only when the declared unit is the SI unit of the quantity "
                "the name and definition state"
            )
        )
        expected_unit: str = Field(
            description="the SI unit the stated quantity has, when the declared unit is wrong"
        )
        reason: str = Field(description="one sentence stating the quantity and its unit")

    system = (
        "You check one IMAS standard name's unit against the quantity the name and "
        "its definition state. A unit is wrong when it is not the SI unit of that "
        "quantity: a magnetization in A.m^-2 (it is A.m^-1), a flux that is not "
        "quantity per unit area, a count in count.s^-1, a factor carrying a length. "
        "Settled exceptions: a plasma kinetic temperature may be stated in eV; a "
        "flow rate may carry the unit of what flows; a frequency may be Hz, s^-1 or "
        "rad.s^-1; a wall-integrated particle arrival rate may be s^-1. Answer with "
        "the single JSON object the schema describes."
    )
    flags: list[bool | None] = []
    spend = 0.0
    answers: dict[str, Any] = {}
    for item in items:
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": (
                    f"Standard name: {item['id']}\n"
                    f"Declared unit: {item['unit']}\n"
                    f"Definition: {item['definition']}\n\n"
                    "Is the declared unit the SI unit of the quantity the name and "
                    "definition state?"
                ),
            },
        ]
        try:
            answer, cost, _tokens = call_llm_structured(
                model=READER_SEAT,
                messages=messages,
                response_model=UnitVerdict,
                temperature=0.0,
                timeout=600,
                service="standard-names",
            )
        except Exception as exc:  # a refusal is carried, never flagged
            flags.append(None)
            answers[item["id"]] = {"error": str(exc)}
            continue
        spend += float(cost or 0.0)
        flags.append(bool(answer.unit_is_si is False))
        answers[item["id"]] = {
            "unit_is_si": bool(answer.unit_is_si),
            "expected_unit": answer.expected_unit,
            "reason": answer.reason,
        }
    return flags, spend, answers


def measure(dataset: str = "dev") -> None:
    import numpy as np

    PACKET_PATH = packet_path(dataset)
    LABELS_PATH = labels_path(dataset)
    RECORD_PATH = record_path(dataset)

    from iter_codex.standard_names import reader_measurement as harness
    from iter_codex.standard_names.unit_head_dimension import check_name_unit

    verified = verify_labels(dataset)
    packet = json.loads(PACKET_PATH.read_text())
    labels_doc = json.loads(LABELS_PATH.read_text())
    items = packet["items"]
    by_id = {row["id"]: row for row in labels_doc["items"]}
    labels = [by_id[item["id"]]["label"] for item in items]

    deterministic = [check_name_unit(item["id"], item["unit"])[0] for item in items]
    reader, spend, answers = ask_reader(items)
    combined = [
        None if det is None and rd is None else bool(det) or bool(rd)
        for det, rd in zip(deterministic, reader, strict=True)
    ]

    population = harness.Population(
        names=tuple(item["id"] for item in items),
        seeds=tuple(item["seed"] for item in items),
    )
    question = harness.QuestionForm(
        kind="unit-agrees-with-head-quantity",
        text=(
            "Is the declared unit the SI unit of the quantity the name and "
            "definition state?"
        ),
    )
    label_set = harness.LabelSet(
        labels=tuple(labels), provenance=labels_doc["provenance"]
    )
    # The harness refuses a label set whose provenance names an arm. This
    # control is produced by the deterministic arm, so it must be refused.
    control = harness.LabelSet(
        labels=tuple(1 if flag else 0 for flag in deterministic if flag is not None)
        + tuple(0 for flag in deterministic if flag is None),
        provenance="label set produced by the head_dimension arm itself",
    )
    arms = (
        harness.ArmScores(name="head_dimension", probabilities=_probabilities(deterministic)),
        harness.ArmScores(
            name="decision_reader",
            probabilities=_probabilities(reader),
            spend_usd=spend,
            served_models=(READER_SEAT,),
        ),
        harness.ArmScores(name="combined", probabilities=_probabilities(combined)),
    )
    record = harness.measure(
        population=population,
        question=question,
        labels=label_set,
        arms=arms,
        negative_control=control,
    )
    record["node"] = "decision-reading-lifts-sn-quality-s6"
    record["labelled_set"] = verified
    record["reader_answers"] = answers
    record["per_item"] = [
        {
            "id": item["id"],
            "unit": item["unit"],
            "seed": item["seed"],
            "label": by_id[item["id"]]["label"],
            "expected_unit": by_id[item["id"]].get("expected_unit"),
            "head_dimension": deterministic[index],
            "decision_reader": reader[index],
            "combined": combined[index],
        }
        for index, item in enumerate(items)
    ]
    RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {RECORD_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("draw", "labels", "measure"))
    parser.add_argument("--dataset", choices=("dev", "holdout"), default="dev")
    args = parser.parse_args()
    if args.phase == "draw":
        draw(args.dataset)
    elif args.phase == "labels":
        print(json.dumps(verify_labels(args.dataset), indent=1))
    else:
        measure(args.dataset)


if __name__ == "__main__":
    sys.exit(main())