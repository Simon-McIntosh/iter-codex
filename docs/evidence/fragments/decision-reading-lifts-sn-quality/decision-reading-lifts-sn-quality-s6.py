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
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def packet_path(dataset: str) -> Path:
    return HERE / f"decision-reading-lifts-sn-quality-s6-{dataset}-packet.json"


def labels_path(dataset: str) -> Path:
    return HERE / f"decision-reading-lifts-sn-quality-s6-{dataset}-labels.json"


def census_path() -> Path:
    return HERE / "decision-reading-lifts-sn-quality-s6-census.json"


def swap_path() -> Path:
    return HERE / "decision-reading-lifts-sn-quality-s6-negative-control.json"


def swap_log_path() -> Path:
    return HERE / "decision-reading-lifts-sn-quality-s6-negative-control.log"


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
VALIDATE_SEEDS = (20261219, 20261220, 20261221)


def excluded_ids(dataset: str) -> set[str]:
    """Names already used by the other dataset, so the two never overlap."""
    used: set[str] = set()
    for other in ("dev", "holdout", "validate"):
        path = packet_path(other)
        if other != dataset and path.exists():
            used.update(item["id"] for item in json.loads(path.read_text())["items"])
    return used


def draw(dataset: str = "dev") -> None:
    PACKET_PATH = packet_path(dataset)
    population = load_population()
    excluded = excluded_ids(dataset)
    seeds = {
        "dev": DEV_SEEDS,
        "holdout": HOLDOUT_SEEDS,
        "validate": VALIDATE_SEEDS,
    }[dataset]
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
                        row["sn_id"],
                        row.get("unit") or "",
                        row.get("description") or "",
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
        raise SystemExit(
            f"labels do not cover the packet: missing={missing} extra={extra}"
        )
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


def reader_cache_path(dataset: str) -> Path:
    return HERE / f"decision-reading-lifts-sn-quality-s6-{dataset}-reader.json"


def _reader_question(item: dict[str, Any]) -> list[dict[str, str]]:
    system = (
        "You check one IMAS standard name's unit against the quantity the name and "
        "its definition state. A unit is wrong when it is not the SI unit of that "
        "quantity: a magnetization in A.m^-2 (it is A.m^-1), a flux that is not "
        "quantity per unit area, a count in count.s^-1, a factor carrying a length. "
        "Settled exceptions: a plasma kinetic temperature may be stated in eV; a "
        "flow rate may carry the unit of what flows; a frequency may be Hz, s^-1 or "
        "rad.s^-1; a wall-integrated particle arrival rate may be s^-1.\n\n"
        "Report `unit_is_correct`: true only when the declared unit is the SI unit "
        "of the stated quantity. When it is not, report the quantity's SI unit in "
        "`expected_unit`."
    )
    user = (
        f"Standard name: {item['id']}\n"
        f"Declared unit: {item['unit']}\n"
        f"Definition: {item['definition']}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _verdict_from(parsed: Any) -> dict[str, Any]:
    """Read the boolean the reader reported, whichever alias it chose.

    The local seat answers the schema's question under a field name of its own
    choosing, so every boolean the reply carries is read and a reply holding
    two different booleans is treated as no answer at all.
    """
    data = parsed.model_dump()
    values = [value for value in data.values() if isinstance(value, bool)]
    if not values or len(set(values)) != 1:
        return {"error": "no single boolean in the reply", "raw": str(data)[:400]}
    expected = data.get("expected_unit") or ""
    return {
        "unit_is_correct": values[0],
        "expected_unit": str(expected),
        "reason": str(data.get("reason") or ""),
        "raw": str(data)[:400],
    }


def _ask_one(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    from pydantic import BaseModel, ConfigDict

    from iter_codex.discovery.base.llm import call_llm_structured

    class UnitVerdict(BaseModel):
        model_config = ConfigDict(extra="allow")

        unit_is_correct: bool | None = None
        answer: bool | None = None
        is_unit_correct: bool | None = None
        unit_is_si: bool | None = None
        expected_unit: str | None = None
        reason: str | None = None

    try:
        parsed, cost, _tokens = call_llm_structured(
            model=READER_SEAT,
            messages=_reader_question(item),
            response_model=UnitVerdict,
            temperature=0.0,
            timeout=120,
            max_retries=3,
            service="standard-names",
        )
    except Exception as exc:  # a refusal is carried, never flagged
        return item["id"], {"error": str(exc)}
    verdict = _verdict_from(parsed)
    verdict["cost_usd"] = float(cost or 0.0)
    return item["id"], verdict


def _reads_as_flag(record: dict[str, Any], unit: str) -> bool:
    """Whether a reader reply says the declared unit misstates the quantity.

    The reply is read whole. It sometimes calls the declared unit correct while
    naming an expected unit of a different dimension in the same answer; the
    expected unit is the reader's own statement of the quantity, so it settles
    the contradiction against the verdict word rather than being ignored.
    """
    from iter_codex.standard_names.unit_audit import unit_dimension

    if record.get("unit_is_correct") is False:
        return True
    expected = str(record.get("expected_unit") or "")
    if not expected:
        return False
    declared_dimension = unit_dimension(unit or "")
    expected_dimension = unit_dimension(expected)
    if declared_dimension is None or expected_dimension is None:
        return False
    return declared_dimension != expected_dimension


def ask_reader(
    items: list[dict[str, Any]], cache_path: Path
) -> tuple[list[bool | None], float, dict[str, Any]]:
    """Ask the reader every unanswered item, keeping each answer on disk.

    The answers are written as they arrive, so a run that stops part way keeps
    the work it did and a rerun asks only the remaining names.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache: dict[str, Any] = (
        json.loads(cache_path.read_text()) if cache_path.exists() else {}
    )
    pending = [item for item in items if item["id"] not in cache]
    print(f"reader: {len(items) - len(pending)} cached, {len(pending)} to ask")
    if pending:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for done, (identifier, record) in enumerate(
                pool.map(_ask_one, pending), start=1
            ):
                cache[identifier] = record
                if done % 10 == 0:
                    cache_path.write_text(json.dumps(cache, indent=1) + "\n")
                    print(f"reader: {done}/{len(pending)}")
        cache_path.write_text(json.dumps(cache, indent=1) + "\n")
    flags: list[bool | None] = []
    spend = 0.0
    answers: dict[str, Any] = {}
    for item in items:
        record = cache[item["id"]]
        if "error" in record:
            flags.append(None)
        else:
            flags.append(_reads_as_flag(record, item["unit"]))
            spend += float(record.get("cost_usd") or 0.0)
        answers[item["id"]] = record
    return flags, spend, answers


def measure(dataset: str = "dev") -> None:

    PACKET_PATH = packet_path(dataset)
    LABELS_PATH = labels_path(dataset)
    RECORD_PATH = record_path(dataset)

    from iter_codex.standard_names import reader_measurement as harness
    from iter_codex.standard_names.unit_head_dimension import check_name_unit, judgement

    verified = verify_labels(dataset)
    packet = json.loads(PACKET_PATH.read_text())
    labels_doc = json.loads(LABELS_PATH.read_text())
    items = packet["items"]
    by_id = {row["id"]: row for row in labels_doc["items"]}
    labels = [by_id[item["id"]]["label"] for item in items]

    deterministic = [check_name_unit(item["id"], item["unit"])[0] for item in items]
    settled = [judgement(item["id"], item["unit"]) for item in items]
    reader, spend, answers = ask_reader(items, reader_cache_path(dataset))
    combined = [
        None if det is None and rd is None else bool(det) or bool(rd)
        for det, rd in zip(deterministic, reader, strict=True)
    ]
    # A reader's flag stands unless the record already accepts the declared
    # unit for that head quantity, in which case the settled spelling is
    # authority and the reader is overruled.
    vetoed = [
        None if rd is None else (bool(rd) and state != "accept")
        for rd, state in zip(reader, settled, strict=True)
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
        harness.ArmScores(
            name="head_dimension", probabilities=_probabilities(deterministic)
        ),
        harness.ArmScores(
            name="decision_reader",
            probabilities=_probabilities(reader),
            spend_usd=spend,
            served_models=(READER_SEAT,),
        ),
        harness.ArmScores(name="combined", probabilities=_probabilities(combined)),
        harness.ArmScores(
            name="reader_settled_veto", probabilities=_probabilities(vetoed)
        ),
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
            "reader_settled_veto": vetoed[index],
            "deterministic_state": settled[index],
        }
        for index, item in enumerate(items)
    ]
    RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {RECORD_PATH}")


def _load_labelled(dataset: str) -> list[dict[str, Any]]:
    """Every labelled pair of one sample, joined to its packet text."""
    packet = json.loads(packet_path(dataset).read_text())
    labels = {
        row["id"]: row for row in json.loads(labels_path(dataset).read_text())["items"]
    }
    return [
        {**item, "label": labels[item["id"]]["label"], "sample": dataset}
        for item in packet["items"]
    ]


def census() -> None:
    """Check every live name and list each flagged unit with its expected unit."""
    from iter_codex.standard_names.unit_head_dimension import judgement

    population = load_population()
    items = [
        {
            "id": row["sn_id"],
            "unit": row.get("unit") or "",
            "definition": row.get("description") or "",
        }
        for row in population
    ]
    states = [judgement(item["id"], item["unit"]) for item in items]
    reader, spend, answers = ask_reader(items, reader_cache_path("census"))
    flagged: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        deterministic = states[index] == "flag"
        read = bool(reader[index])
        if not (deterministic or read):
            continue
        from iter_codex.standard_names.unit_head_dimension import expected_units

        expected = expected_units(item["id"]) or ()
        flagged.append(
            {
                "id": item["id"],
                "unit": item["unit"],
                "expected_unit": (expected[0] if expected else "")
                or str(answers[item["id"]].get("expected_unit") or ""),
                "flagged_by": [
                    name
                    for name, hit in (
                        ("head_dimension", deterministic),
                        ("decision_reader", read),
                    )
                    if hit
                ],
                "deterministic_state": states[index],
                # The adopted checker is the veto arm: a reader's flag stands
                # unless the committed record already accepts the declared
                # unit for that head quantity.
                "adopted": deterministic or (read and states[index] != "accept"),
                # A deterministic flag alone rests on reading the head word
                # as the quantity, which a homonym defeats: an effective
                # charge is a dimensionless ratio, not a charge. Those entries
                # are listed but need a hand check; reader corroboration is
                # what separates the two.
                "needs_review": deterministic and not read,
            }
        )
    adopted = [entry for entry in flagged if entry["adopted"]]
    census_record = {
        "checked": len(items),
        "flagged": len(flagged),
        "adopted_defects": len(adopted),
        "overruled_reader_flags": len(flagged) - len(adopted),
        "corroborated_by_both": sum(
            1 for entry in adopted if len(entry["flagged_by"]) == 2
        ),
        "needs_review": sum(1 for entry in adopted if entry["needs_review"]),
        "flagged_by": {
            "head_dimension": sum(state == "flag" for state in states),
            "decision_reader": sum(1 for flag in reader if flag),
            "both": sum(
                1
                for index in range(len(items))
                if states[index] == "flag" and bool(reader[index])
            ),
        },
        "unjudged_by_head_dimension": sum(state == "unknown" for state in states),
        "reader_errors": sum(
            1 for item in items if "error" in answers.get(item["id"], {})
        ),
        "spend_usd": spend,
        "reader_error_ids": [
            item["id"] for item in items if "error" in answers.get(item["id"], {})
        ],
        "defects": flagged,
    }
    census_path().write_text(json.dumps(census_record, indent=1) + "\n")
    print(
        f"checked {len(items)} names; {len(flagged)} candidates, "
        f"{len(adopted)} adopted ({census_record['flagged_by']})"
    )


def negative_control() -> None:
    """Swap units between correctly-united names of different dimension.

    Every pair used here was labelled conforming, so each name's own unit is
    the SI unit of its quantity. Handing a name another name's unit of a
    different dimension makes the pair defective by construction, and the
    adopted checker must flag it.
    """
    from iter_codex.standard_names.unit_audit import unit_dimension

    pool: list[dict[str, Any]] = []
    for dataset in ("dev", "holdout", "validate"):
        pool.extend(item for item in _load_labelled(dataset) if item["label"] == 0)
    rng = random.Random(20261222)
    rng.shuffle(pool)
    swaps: list[dict[str, Any]] = []
    used: set[str] = set()
    index = 0
    while len(swaps) < 150 and index + 1 < len(pool):
        first, second = pool[index], pool[index + 1]
        index += 2
        if first["id"] in used or second["id"] in used:
            continue
        left, right = unit_dimension(first["unit"]), unit_dimension(second["unit"])
        if left is None or right is None or left == right:
            continue
        used.update((first["id"], second["id"]))
        swaps.append(
            {
                "id": first["id"],
                "unit": second["unit"],
                "definition": first["definition"],
                "own_unit": first["unit"],
                "unit_taken_from": second["id"],
            }
        )
        swaps.append(
            {
                "id": second["id"],
                "unit": first["unit"],
                "definition": second["definition"],
                "own_unit": second["unit"],
                "unit_taken_from": first["id"],
            }
        )
    swaps = swaps[:150]
    reader, spend, answers = ask_reader(swaps, reader_cache_path("swaps"))
    from iter_codex.standard_names.benchmark import wilson_interval
    from iter_codex.standard_names.unit_head_dimension import judgement

    states = [judgement(swap["id"], swap["unit"]) for swap in swaps]
    adopted = [
        state == "flag" or (bool(flag) and state != "accept")
        for state, flag in zip(states, reader, strict=True)
    ]
    misses = [swap for swap, flag in zip(swaps, adopted, strict=True) if not flag]
    hit = len(swaps) - len(misses)
    reader_hit = sum(1 for flag in reader if flag)
    lower, upper = wilson_interval(hit, len(swaps))
    record = {
        "swapped_pairs": len(swaps),
        "adopted_checker": "reader_settled_veto",
        "flagged": hit,
        "recall": hit / len(swaps) if swaps else None,
        "wilson_95": [float(lower), float(upper)],
        "meets_five_percent_bar": hit / len(swaps) >= 0.95 if swaps else False,
        "reader_only": {
            "flagged": reader_hit,
            "recall": reader_hit / len(swaps) if swaps else None,
        },
        "spend_usd": spend,
        "misses": [
            {
                "id": swap["id"],
                "declared_unit": swap["unit"],
                "own_unit": swap["own_unit"],
                "unit_taken_from": swap["unit_taken_from"],
                "deterministic_state": states[index],
                "reader": answers[swap["id"]],
            }
            for index, swap in enumerate(swaps)
            if not adopted[index]
        ],
    }
    swap_path().write_text(json.dumps(record, indent=1) + "\n")
    lines = [
        "unit-swap negative control",
        f"adopted checker: {record['adopted_checker']}",
        f"swapped pairs: {record['swapped_pairs']}",
        f"flagged: {hit}",
        f"recall: {record['recall']:.4f} (wilson 95% {lower:.3f} {upper:.3f})",
        f"bar: recall >= 0.95 -> {record['meets_five_percent_bar']}",
        f"reader alone: {reader_hit}/{len(swaps)}",
        "",
        "misses:",
    ]
    for miss in record["misses"]:
        lines.append(
            f"  {miss['id']} | declared {miss['declared_unit']} | own {miss['own_unit']}"
        )
    swap_log_path().write_text("\n".join(lines) + "\n")
    print(
        f"negative control: {hit}/{len(swaps)} flagged by the adopted checker "
        f"({reader_hit} by the reader alone)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("draw", "labels", "measure", "census", "control"),
    )
    parser.add_argument(
        "--dataset", choices=("dev", "holdout", "validate"), default="dev"
    )
    args = parser.parse_args()
    if args.phase == "draw":
        draw(args.dataset)
    elif args.phase == "labels":
        print(json.dumps(verify_labels(args.dataset), indent=1))
    elif args.phase == "census":
        census()
    elif args.phase == "control":
        negative_control()
    else:
        measure(args.dataset)


if __name__ == "__main__":
    sys.exit(main())
