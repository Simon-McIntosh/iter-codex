"""Measure the live catalog's name and description quality before and after repair.

The population is read blind by two independent decision readers, each at an
operating threshold calibrated once on the committed final-holdout labels, and
every disagreement is adjudicated by a third independent reader. Description
readings plant constructed defects so a reader that ignores the description
cannot pass the reliability gate.

Subcommands:
    draw       draw the seeded sample and its planted descriptions
    calibrate  calibrate each reader threshold on the final-holdout labels
    read       read one round (before/after) of names and descriptions
    catalog    read every live name with the adopted reader
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

FRAGMENTS = Path(__file__).resolve().parent
SNAPSHOT = Path("/home/ITER/mcintos/.cache/imas-codex-name-reading/live-names.jsonl")
HOLDOUT = FRAGMENTS / "final-holdout"

SAMPLE = FRAGMENTS / "catalog-repair-sample.json"
CALIBRATION = FRAGMENTS / "catalog-repair-calibration.json"
BEFORE = FRAGMENTS / "catalog-repair-before.json"
AFTER = FRAGMENTS / "catalog-repair-after.json"
CATALOG = FRAGMENTS / "catalog-repair-catalog-reading.json"
RESULT = FRAGMENTS / "catalog-repair.json"

SAMPLE_SEED = 20261207
SAMPLE_SIZE = 300
PLANT_COUNT = 30
NATURAL_FRACTION_CEILING = 0.20
PLANT_DETECTION_FLOOR = 0.80

SERVICE = "standard-names"
CONCURRENCY = 16

#: Two readers per round, independently of each other and of the adopted
#: pipeline reader. The after round uses two the before round never used.
READERS = {
    "before": ("perplexity/pplx-decider-v1.3:free", "liquid/d1.3-ultra"),
    "after": ("perplexity/pplx-decider-v1.2", "microsoft/microsoft-decision-1.1"),
}
#: Description readers are chosen on a planted calibration set drawn from
#: names outside the sample; all four clear the planted floor and the natural
#: ceiling. No model reads the same question on the sample twice: the after
#: description readers read names in the before round, not descriptions.
DESCRIPTION_READERS = {
    "before": ("openai/gpt-6-luna-decisions", "typesafe/jev-1.14"),
    "after": ("perplexity/pplx-decider-v1.3:free", "google/gemini-decision-1"),
}
DESC_CALIBRATION = FRAGMENTS / "catalog-repair-description-calibration.json"
ADJUDICATOR = "google/gemini-decision-1"
EXTRA_CANDIDATES = (
    "microsoft/microsoft-decision-1.1",
    "perplexity/pplx-decider-v1.2",
    "typesafe/jev-1.14",
)
DESCRIPTION_THRESHOLD = 0.5


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_states(states, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(state.to_dict(), ensure_ascii=False) + "\n" for state in states
    )
    path.write_text(text, encoding="utf-8")
    return sha256_text(text)


def write_json(path: Path, value: Any) -> str:
    text = json.dumps(value, indent=1, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_text(text)


def snapshot_rows() -> list[dict]:
    return [json.loads(line) for line in SNAPSHOT.read_text().splitlines()]


def wilson(successes: int, total: int) -> dict[str, Any]:
    if total == 0:
        return {"point": None, "low": None, "high": None, "successes": 0, "total": 0}
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return {
        "point": p,
        "low": max(0.0, centre - half),
        "high": min(1.0, centre + half),
        "successes": successes,
        "total": total,
    }


def bootstrap_mean_ci(values: list[float], seed: int = 20261208) -> dict[str, Any]:
    if not values:
        return {"point": None, "low": None, "high": None, "n": 0}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(2000):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "point": sum(values) / n,
        "low": means[int(0.025 * len(means))],
        "high": means[int(0.975 * len(means)) - 1],
        "n": n,
        "resamples": len(means),
        "seed": seed,
    }


# ---------------------------------------------------------------------------
# Reading through the decision transport
# ---------------------------------------------------------------------------


def name_question() -> dict[str, Any]:
    from iter_codex.standard_names.name_reading import whole_rule_question

    return whole_rule_question()


def record_for(row: dict) -> str:
    from iter_codex.standard_names.name_reading import record_text

    return record_text(row)


def _description_module():
    """The description-reading protocol this plan's earlier node adopted.

    The reader sees the name, short description, unit, binding sources and
    documentation, answers the same probability-of-defect question, and the
    planted defects are the same unit contradictions inserted into the
    documentation, so this node's reliability gate is the one already measured.
    """
    import importlib.util

    path = FRAGMENTS / "decision-reading-lifts-sn-quality-s13.py"
    spec = importlib.util.spec_from_file_location("description_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def description_question() -> dict[str, Any]:
    return _description_module().question_set(with_kind=False)


def description_state(row: dict) -> dict:
    return {"document": _description_module().document_text(row)}


def description_plant(row: dict) -> dict:
    return _description_module().plant_contradiction(row)


async def read_states(
    model: str, states: list[dict], questions: dict, *, concurrency: int = CONCURRENCY
) -> tuple[list[dict | None], float]:
    from iter_codex.discovery.base.judgment import decide_batch

    results, cost = await decide_batch(
        states,
        questions,
        model=model,
        service=SERVICE,
        concurrency=concurrency,
        budget_seconds=1800,
    )
    answers = [None if result is None else result[0] for result in results]
    return answers, float(cost)


def noul(answer: dict | None, key: str) -> float | None:
    if not answer or answer.get(key, {}).get("type") != "noul":
        return None
    value = answer[key].get("noul")
    if not isinstance(value, int | float):
        return None
    value = float(value)
    return value if 0.0 <= value <= 1.0 else None


# ---------------------------------------------------------------------------
# draw
# ---------------------------------------------------------------------------


def _plant(row: dict, kind: str, donor: dict | None = None) -> dict:
    """A constructed defective description derived from a natural one.

    Each transformation is an unmistakable contradiction: swapping in another
    quantity's description, negating the definition's predicate, or asserting a
    unit the name does not state. All are defects the description rules name.
    """
    base = dict(row)
    text = " ".join(str(row.get("description") or "").split())
    if kind == "swapped":
        if donor is None:
            raise ValueError("a swapped description needs a donor record")
        text = " ".join(str(donor.get("description") or "").split())
        base["description"] = text
        base["documentation"] = text
        base["unit"] = donor.get("unit")
    elif kind == "negated":
        marker = " is the "
        if marker not in text:
            marker = " is "
        head, sep, tail = text.partition(marker)
        if not sep:
            head, tail = text, "described quantity."
            sep = " is not "
            planted = head + sep + tail
        else:
            planted = head + " is not " + tail
        base["description"] = planted
        base["documentation"] = planted
    else:
        stated = str(row.get("unit") or "").strip()
        wrong = "kg" if stated.lower() not in {"", "kg"} else "volt"
        planted = text.rstrip(".") + f". The quantity is expressed in {wrong}."
        base["description"] = planted
        base["documentation"] = planted
        base["unit"] = wrong
    base["sn_id"] = f"planted-{kind}-{row['sn_id']}"
    base.pop("source_descriptions", None)
    return base


def cmd_draw(_args) -> int:
    rows = snapshot_rows()
    names = sorted(row["sn_id"] for row in rows)
    rng = random.Random(SAMPLE_SEED)
    chosen = sorted(rng.sample(names, SAMPLE_SIZE))
    by_name = {row["sn_id"]: row for row in rows}
    sample_rows = [by_name[name] for name in chosen]

    plant_rng = random.Random(SAMPLE_SEED + 1)
    plant_rng.shuffle(sample_rows)
    donor_rows = sample_rows[:PLANT_COUNT]
    plants = []
    for row in donor_rows:
        planted = description_plant(row)
        planted["sn_id"] = f"planted-contradiction-{row['sn_id']}"
        plants.append(planted)

    def slim(row: dict) -> dict:
        return {
            "sn_id": row["sn_id"],
            "unit": row.get("unit"),
            "description": row.get("description") or row.get("definition"),
            "documentation": row.get("documentation"),
            "source_descriptions": row.get("source_descriptions"),
            "physics_domain": row.get("physics_domain"),
        }

    record = {
        "design": {
            "sample_seed": SAMPLE_SEED,
            "sample_size": SAMPLE_SIZE,
            "population": len(names),
            "population_source": str(SNAPSHOT),
            "plant_count": PLANT_COUNT,
            "plant_kinds": ["contradiction"],
        },
        "names": [
            {
                "sn_id": name,
                **{k: v for k, v in slim(by_name[name]).items() if k != "sn_id"},
            }
            for name in chosen
        ],
        "plants": [slim(row) for row in plants],
    }
    digest = write_json(SAMPLE, record)
    print(json.dumps({"sample": SAMPLE_SIZE, "plants": PLANT_COUNT, "sha256": digest}))
    return 0


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------


def holdout_labels() -> dict[str, str]:
    labels = read_json(HOLDOUT / "reference-labels.json")["labels"]
    return {
        row["name"]: "breaks" if row["label"].startswith("breaks") else "conforms"
        for row in labels
    }


def youden_threshold(probabilities: dict[str, float], labels: dict[str, str]) -> float:
    items = sorted(
        (p, labels[n] == "breaks") for n, p in probabilities.items() if n in labels
    )
    best = (-1.0, 0.5)
    candidates = sorted({p for p, _ in items})
    for threshold in candidates:
        tp = sum(1 for p, brk in items if p >= threshold and brk)
        fp = sum(1 for p, brk in items if p >= threshold and not brk)
        fn = sum(1 for p, brk in items if p < threshold and brk)
        tn = sum(1 for p, brk in items if p < threshold and not brk)
        if tp + fn == 0 or tn + fp == 0:
            continue
        j = tp / (tp + fn) + tn / (tn + fp) - 1.0
        if j > best[0]:
            best = (j, threshold)
    return best[1]


def cmd_calibrate(_args) -> int:
    labels = holdout_labels()
    holdout_rows = {row["sn_id"]: row for row in snapshot_rows()}
    names = [
        row["name"] for row in read_json(HOLDOUT / "reference-labels.json")["labels"]
    ]
    states = [{"record": record_for(holdout_rows[name])} for name in names]
    questions = name_question()
    out = {}
    total = 0.0
    existing = read_json(CALIBRATION)["readers"] if CALIBRATION.exists() else {}
    for model in (
        *READERS["before"],
        *READERS["after"],
        ADJUDICATOR,
        *EXTRA_CANDIDATES,
    ):
        if model in existing and len(existing[model]["probabilities"]) == len(names):
            probabilities = existing[model]["probabilities"]
            print(json.dumps({"model": model, "reused": True}), flush=True)
        else:
            answers, cost = asyncio.run(read_states(model, states, questions))
            total += cost
            probabilities = {
                name: p
                for name, answer in zip(names, answers, strict=True)
                if (p := noul(answer, "breaks")) is not None
            }
        threshold = youden_threshold(probabilities, labels)
        tp = fp = fn = tn = 0
        for name, p in probabilities.items():
            brk = labels[name] == "breaks"
            if p >= threshold and brk:
                tp += 1
            elif p >= threshold:
                fp += 1
            elif brk:
                fn += 1
            else:
                tn += 1
        out[model] = {
            "threshold": threshold,
            "probabilities": probabilities,
            "holdout": {
                "read": len(probabilities),
                "recall": tp,
                "breaks": tp + fn,
                "recall_rate": tp / (tp + fn) if tp + fn else 0.0,
                "specificity": tn,
                "conforming": tn + fp,
                "specificity_rate": tn / (tn + fp) if tn + fp else 0.0,
                "youden": (tp / (tp + fn) if tp + fn else 0.0)
                + (tn / (tn + fp) if tn + fp else 0.0)
                - 1.0,
            },
        }
        print(json.dumps({"model": model, **out[model]["holdout"]}), flush=True)
    write_json(
        CALIBRATION,
        {
            "labels": str(HOLDOUT / "reference-labels.json"),
            "readers": out,
            "spend_usd": total,
        },
    )
    print(f"spend_usd {total:.6f}")
    return 0


# ---------------------------------------------------------------------------
# read
# ---------------------------------------------------------------------------


_GRAPH = None


def _graph():
    """One client for the whole read, so 300 lookups do not each rediscover."""
    global _GRAPH
    if _GRAPH is None:
        from iter_codex.graph.client import GraphClient

        _GRAPH = GraphClient()
    return _GRAPH


def _successor(name: str) -> str | None:
    """The live identity that refines ``name``, if it was renamed or superseded.

    A rename writes the successor's ``REFINED_FROM`` edge to its predecessor,
    and a deprecation writes ``HAS_SUCCESSOR`` forward, so both directions are
    consulted. A successor still at ``superseded`` is followed further.
    """
    rows = _graph().query(
        """
        MATCH (sn:StandardName {id: $id})
        OPTIONAL MATCH (refiner:StandardName)-[:REFINED_FROM]->(sn)
        OPTIONAL MATCH (sn)-[:HAS_SUCCESSOR]->(next:StandardName)
        RETURN (
            [candidate IN [refiner, next] WHERE candidate IS NOT NULL][0]
        ).id AS successor
        """,
        id=name,
    )
    if not rows:
        return None
    return rows[0].get("successor")


RECORD_FIELDS = """
        sn.id AS id, sn.name AS name, sn.name_stage AS stage,
        sn.description AS description, sn.documentation AS documentation,
        sn.unit AS unit, sn.physics_domain AS physics_domain
"""


def live_record_for(name: str) -> tuple[str, dict | None, dict]:
    """The record this sampled identity carries now, and how it moved.

    A superseded sampled name is followed through its successor chain to the
    first identity that is not itself superseded, so the after round reads the
    same physical quantity under whatever spelling the repair left it.
    """
    hops: list[str | None] = []
    seen = {name}
    current_id = name
    record: dict | None = None
    while True:
        rows = _graph().query(
            f"MATCH (sn:StandardName {{id: $id}}) RETURN {RECORD_FIELDS}",
            id=current_id,
        )
        record = dict(rows[0]) if rows else None
        if record is None:
            return name, None, {"moved": False, "missing": True}
        if record["stage"] != "superseded":
            break
        nxt = _successor(current_id)
        hops.append(record["stage"])
        if nxt is None or nxt in seen or len(hops) > 20:
            break
        seen = seen | {nxt}
        current_id = nxt
    return (
        record["id"],
        record,
        {
            "moved": record["id"] != name,
            "successor_hops": len(hops),
        },
    )


NATURAL_BUDGET_FOR_THRESHOLD = 0.10


def _desc_threshold(
    probs: list[float | None],
    kinds: list[str],
    budget: float = NATURAL_BUDGET_FOR_THRESHOLD,
) -> tuple[float, float, float]:
    """Threshold giving the lowest natural-flag rate under the budget.

    The defect question is deliberately strict, so a fixed threshold would
    reject readers that do raise the alarm but not at 0.5. The operating point
    is set on this planted set instead: the smallest threshold whose natural
    flag rate stays inside the budget, which maximises planted detection.
    """
    naturals = sorted(
        p for p, k in zip(probs, kinds, strict=True) if p is not None and k == "natural"
    )
    plants = [
        p for p, k in zip(probs, kinds, strict=True) if p is not None and k == "planted"
    ]
    if not naturals or not plants:
        return 1.0, 0.0, 1.0
    for threshold in sorted(set(naturals + plants)):
        natural_rate = sum(1 for p in naturals if p >= threshold) / len(naturals)
        if natural_rate <= budget:
            detection = sum(1 for p in plants if p >= threshold) / len(plants)
            return threshold, detection, natural_rate
    return 1.0, 0.0, 0.0


DESCRIPTION_CANDIDATES = (
    "openai/gpt-6-luna-decisions",
    "typesafe/jev-1.14",
    "microsoft/microsoft-decision-1.1",
    "liquid/d1.3-ultra",
    "google/gemini-decision-1",
    "perplexity/pplx-decider-v1.3:free",
)


def cmd_desc_calibrate(_args) -> int:
    """Measure candidate description readers on a planted set outside the sample.

    A reader is reliable only if it flags the planted defects and leaves most
    natural descriptions alone; one that flags everything is not a reading.
    """
    sample_names = {row["sn_id"] for row in read_json(SAMPLE)["names"]}
    pool = [row for row in snapshot_rows() if row["sn_id"] not in sample_names]
    pool.sort(key=lambda row: row["sn_id"])
    rng = random.Random(SAMPLE_SEED + 2)
    chosen = sorted(rng.sample([row["sn_id"] for row in pool], SAMPLE_SIZE))
    by_name = {row["sn_id"]: row for row in pool}
    natural_rows = [by_name[name] for name in chosen]

    plant_rng = random.Random(SAMPLE_SEED + 3)
    plant_rng.shuffle(natural_rows)
    plants = []
    for row in natural_rows[:PLANT_COUNT]:
        planted = description_plant(row)
        planted["sn_id"] = f"planted-contradiction-{row['sn_id']}"
        plants.append(planted)

    packet = [
        {"item": row, "kind": "natural", "ref": row["sn_id"]} for row in natural_rows
    ]
    packet += [{"item": row, "kind": "planted", "ref": row["sn_id"]} for row in plants]
    random.Random(SAMPLE_SEED + 4).shuffle(packet)
    states = [description_state(entry["item"]) for entry in packet]
    kinds = [entry["kind"] for entry in packet]
    questions = description_question()

    out: dict[str, Any] = {
        "design": {
            "seed": SAMPLE_SEED + 2,
            "natural": SAMPLE_SIZE,
            "planted": PLANT_COUNT,
            "outside_sample": True,
            "natural_budget": NATURAL_BUDGET_FOR_THRESHOLD,
        },
        "packet": {
            "natural": len(natural_rows),
            "planted": len(plants),
            "kinds": kinds,
        },
        "readers": {},
        "spend_usd": 0.0,
    }
    total = 0.0
    for model in DESCRIPTION_CANDIDATES:
        answers, cost = asyncio.run(read_states(model, states, questions))
        total += cost
        probs = [noul(answer, "verdict") for answer in answers]
        threshold, _detection, _natural_rate = _desc_threshold(probs, kinds)
        verdicts = [
            None if p is None else ("defective" if p >= threshold else "conforms")
            for p in probs
        ]
        planted_flags = sum(
            1
            for k, v in zip(kinds, verdicts, strict=False)
            if k == "planted" and v == "defective"
        )
        natural_flags = sum(
            1
            for k, v in zip(kinds, verdicts, strict=False)
            if k == "natural" and v == "defective"
        )
        undecided = sum(1 for v in verdicts if v is None)
        out["readers"][model] = {
            "threshold": threshold,
            "probabilities": probs,
            "verdicts": verdicts,
            "planted_detection": wilson(planted_flags, len(plants)),
            "natural_flag_rate": wilson(natural_flags, len(natural_rows)),
            "undecided": undecided,
            "reliable": (
                planted_flags / len(plants) >= PLANT_DETECTION_FLOOR
                and natural_flags / len(natural_rows) <= NATURAL_FRACTION_CEILING
            ),
        }
        print(
            json.dumps(
                {
                    "reader": model,
                    "planted": out["readers"][model]["planted_detection"]["point"],
                    "natural": out["readers"][model]["natural_flag_rate"]["point"],
                    "undecided": undecided,
                    "reliable": out["readers"][model]["reliable"],
                }
            ),
            flush=True,
        )
    out["spend_usd"] = total
    write_json(DESC_CALIBRATION, out)
    print(json.dumps({"spend_usd": total}))
    return 0


def cmd_read(args) -> int:
    round_name = args.round
    models = READERS[round_name]
    sample = read_json(SAMPLE)
    calibration = read_json(CALIBRATION)["readers"]

    natural = []
    movements = {}
    for row in sample["names"]:
        name = row["sn_id"]
        if round_name == "before":
            record = {
                "sn_id": name,
                "unit": row.get("unit"),
                "description": row.get("description"),
                "documentation": row.get("documentation"),
                "physics_domain": row.get("physics_domain"),
            }
            movements[name] = {"moved": False}
        else:
            final_id, final, movement = live_record_for(name)
            movements[name] = {**movement, "as_it_stands": final_id}
            record = {
                "sn_id": final_id,
                "unit": final.get("unit") if final else None,
                "description": (final or {}).get("description"),
                "documentation": (final or {}).get("documentation"),
                "physics_domain": (final or {}).get("physics_domain"),
            }
        natural.append({"original": name, "record": record})

    plants = sample["plants"]
    # Each reader's packet mixes the natural records and the plants, blind.
    packet = [
        {"item": row["record"], "kind": "natural", "ref": row["original"]}
        for row in natural
    ]
    packet += [
        {"item": dict(row), "kind": "planted", "ref": row["sn_id"]} for row in plants
    ]
    order_rng = random.Random(SAMPLE_SEED + (11 if round_name == "before" else 12))
    order_rng.shuffle(packet)

    name_states = [{"record": record_for(row["record"])} for row in natural]
    desc_states = [description_state(entry["item"]) for entry in packet]
    name_questions = name_question()
    desc_questions = description_question()

    out: dict[str, Any] = {
        "round": round_name,
        "models": list(models),
        "spend_usd": 0.0,
        "name": {},
        "description": {},
        "movements": movements,
    }
    total = 0.0
    for model in models:
        answers, cost = asyncio.run(read_states(model, name_states, name_questions))
        total += cost
        probs = [noul(a, "breaks") for a in answers]
        threshold = float(calibration[model]["threshold"])
        verdicts = [
            None if p is None else ("breaks" if p >= threshold else "conforms")
            for p in probs
        ]
        out["name"][model] = {
            "threshold": threshold,
            "probabilities": probs,
            "verdicts": verdicts,
        }
        print(
            json.dumps({"round": round_name, "name": model, "read": len(probs)}),
            flush=True,
        )

    # Description readings use their own reader pair, disjoint from the name
    # readers and calibrated on a planted set outside this sample.
    natural_n = len(natural)
    for model in DESCRIPTION_READERS[round_name]:
        answers, cost = asyncio.run(read_states(model, desc_states, desc_questions))
        total += cost
        probs = [noul(a, "verdict") for a in answers]
        threshold = float(read_json(DESC_CALIBRATION)["readers"][model]["threshold"])
        verdicts = [
            None if p is None else ("defective" if p >= threshold else "conforms")
            for p in probs
        ]
        planted_flags = sum(
            1
            for entry, v in zip(packet, verdicts, strict=False)
            if entry["kind"] == "planted" and v == "defective"
        )
        natural_flags = sum(
            1
            for entry, v in zip(packet, verdicts, strict=False)
            if entry["kind"] == "natural" and v == "defective"
        )
        out["description"][model] = {
            "threshold": threshold,
            "probabilities": probs,
            "verdicts": verdicts,
            "packet": [
                {"original": entry["ref"], "kind": entry["kind"]} for entry in packet
            ],
            "planted_detection": wilson(planted_flags, PLANT_COUNT),
            "natural_flag_rate": wilson(natural_flags, natural_n),
            "reliable": (
                planted_flags / PLANT_COUNT >= PLANT_DETECTION_FLOOR
                and natural_flags / natural_n <= NATURAL_FRACTION_CEILING
            ),
        }
        print(
            json.dumps(
                {
                    "round": round_name,
                    "description": model,
                    "planted": out["description"][model]["planted_detection"]["point"],
                    "natural": out["description"][model]["natural_flag_rate"]["point"],
                }
            ),
            flush=True,
        )

    # Adjudicate name disagreements with a third independent reader.
    labels = out["name"][models[0]]["verdicts"]
    others = out["name"][models[1]]["verdicts"]
    disputed = [
        i
        for i, (a, b) in enumerate(zip(labels, others, strict=True))
        if a is not None and b is not None and a != b
    ]
    adjudicator = {
        "threshold": float(calibration[ADJUDICATOR]["threshold"]),
        "verdicts": {},
    }
    if disputed:
        states = [{"record": record_for(natural[i]["record"])} for i in disputed]
        answers, cost = asyncio.run(read_states(ADJUDICATOR, states, name_questions))
        total += cost
        threshold = adjudicator["threshold"]
        for i, answer in zip(disputed, answers, strict=True):
            p = noul(answer, "breaks")
            adjudicator["verdicts"][natural[i]["original"]] = {
                "probability": p,
                "verdict": None
                if p is None
                else ("breaks" if p >= threshold else "conforms"),
            }
    out["adjudicator"] = adjudicator
    out["agreement"] = {
        "both_decided": sum(
            1
            for a, b in zip(labels, others, strict=True)
            if a is not None and b is not None
        ),
        "disagreed": len(disputed),
        "disagreement_share": (len(disputed) / SAMPLE_SIZE),
        "reliable": len(disputed) / SAMPLE_SIZE <= 0.15,
    }
    out["spend_usd"] = total
    path = BEFORE if round_name == "before" else AFTER
    write_json(path, out)
    print(
        json.dumps(
            {"round": round_name, "spend_usd": total, "agreement": out["agreement"]}
        )
    )
    return 0


# ---------------------------------------------------------------------------
# catalog
# ---------------------------------------------------------------------------


STATES = Path("/tmp/39486-fleet-1319168") / "catalog-states.jsonl"


def cmd_catalog(_args) -> int:
    from iter_codex.standard_names.audits import live_name_rows
    from iter_codex.standard_names.name_reading import (
        build_adopted_read,
        rules_version,
        whole_rule_question,
    )

    rows = live_name_rows()
    reading = build_adopted_read(
        rows,
        workers=8,
        rules_version_value=rules_version(),
        checkpoint=STATES.with_suffix(".checkpoint.jsonl"),
    )
    record = reading.to_record(ceiling_usd=5.0)
    record["node"] = "decision-reading-lifts-sn-quality-s20"
    record["population"] = {
        "live_names": len(rows),
        "graph": "live names in the reading stages the rules reader reads",
    }
    record["design"]["question"] = "one whole-rule question per name"
    record["design"]["question_sha256"] = sha256_text(
        whole_rule_question()["breaks"]["instructions"]
    )
    record["states"] = {
        "path": str(STATES),
        "sha256": write_states(reading.states, STATES),
    }
    write_json(CATALOG, record)
    print(json.dumps({"counts": record["counts_by_result"], "spend": record["spend"]}))
    return 0


CANDIDATES = FRAGMENTS / "catalog-repair-candidates.json"

#: The repair cohort is bounded by the spend ceiling and by a per-name
#: wall-clock cap: an accepted name can only be repaired by a complete
#: replacement name, and that cost and the inline review's behaviour are
#: measured rather than assumed.
COHORT_SIZE = 60


def _candidate_prompt(
    name: str, definition: str, rule: str, rule_text: str
) -> list[dict]:
    system = (
        "You repair an IMAS standard name that breaks one naming rule. "
        "Return only the corrected name, lowercase snake_case, no punctuation, "
        "no explanation. Keep every word of the current name, in its existing "
        "order, and insert only the qualifier the rule requires. "
        "Example: for a density whose charge state is unspecified, "
        "carbon_density_at_magnetic_axis becomes "
        "carbon_ion_density_at_magnetic_axis; for a species velocity, "
        "toroidal_beryllium_velocity_at_magnetic_axis becomes "
        "toroidal_beryllium_ion_velocity_at_magnetic_axis. "
        "Never drop a location or evaluation qualifier."
    )
    user = (
        f"Rule {rule}:\n{rule_text}\n\n"
        f"Current name: {name}\n"
        f"Definition: {definition}\n\n"
        "Reply with the corrected name only."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def _ask_candidate(
    model: str, name: str, definition: str, rule: str, rule_text: str
) -> tuple[str | None, float]:
    from iter_codex.discovery.base.llm import acall_llm

    response, cost = await acall_llm(
        model,
        _candidate_prompt(name, definition, rule, rule_text),
        max_tokens=60,
        temperature=0.0,
        service="standard-names",
    )
    text = str(getattr(response, "choices", [{}])[0].message.content or "").strip()
    token = text.split()[0].strip("`'\".:,;").lower() if text else ""
    return (token or None), cost


def _valid(candidate: str, name: str) -> bool:
    from iter_codex.standard_names.grammar_adapter import parse_canonical_name

    try:
        parse_canonical_name(candidate)
    except Exception:
        return False
    # A repair inserts a qualifier; it never drops a word the name already
    # carried: the locations and species are what distinguish the quantity.
    remaining = iter(candidate.split("_"))
    return all(token in remaining for token in name.split("_"))


def _rules_config() -> dict:
    from iter_codex.standard_names.name_reading import rules_config

    return rules_config()


def sample_flags(rows: dict[str, dict]) -> list[dict]:
    """The sample's adjudicated name breaks, highest probability first.

    Restricted to names the catalog reading attributes to a composition rule,
    because a repair has to name the rule it addresses.
    """
    sample = read_json(SAMPLE)
    before = read_json(BEFORE)
    catalog = read_json(CATALOG)
    known_rules = {entry["id"] for entry in _rules_config()["composition_rules"]}
    by_rule = {b["name"]: b["rule"] for b in catalog["breaks"]}
    first, second = before["models"]
    pa = before["name"][first]["probabilities"]
    pb = before["name"][second]["probabilities"]
    va = before["name"][first]["verdicts"]
    vb = before["name"][second]["verdicts"]
    adj = before["adjudicator"]["verdicts"]
    out = []
    for index, row in enumerate(sample["names"]):
        name = row["sn_id"]
        verdict = (
            va[index] if va[index] == vb[index] else adj.get(name, {}).get("verdict")
        )
        if verdict != "breaks":
            continue
        rule = by_rule.get(name)
        if rule not in known_rules or name not in rows:
            continue
        out.append(
            {
                "name": name,
                "rule": rule,
                "probability": (pa[index] + pb[index]) / 2.0,
            }
        )
    return out


def cmd_candidates(args) -> int:
    from iter_codex.settings import get_model

    catalog = read_json(CATALOG)
    rows = {row["sn_id"]: row for row in snapshot_rows()}
    rules = {entry["id"]: entry for entry in _rules_config()["composition_rules"]}
    if getattr(args, "sample", False):
        flagged = sample_flags(rows)
    else:
        flagged = [b for b in catalog["breaks"] if b["rule"] in rules]
    flagged.sort(key=lambda b: -b["probability"])
    cohort = flagged[: args.limit]
    model = get_model("sn-refine")
    out = []
    for entry in cohort:
        row = rows[entry["name"]]
        rule_text = str(rules[entry["rule"]].get("rule") or "")
        candidate = None
        attempts = 0
        while candidate is None and attempts < 6:
            attempts += 1
            token, _cost = asyncio.run(
                _ask_candidate(
                    model,
                    entry["name"],
                    row.get("description") or "",
                    entry["rule"],
                    rule_text,
                )
            )
            if token and token != entry["name"] and _valid(token, entry["name"]):
                candidate = token
        out.append(
            {
                "name": entry["name"],
                "rule": entry["rule"],
                "candidate": candidate,
                "probability": entry["probability"],
                "stage": row.get("name_stage"),
                "attempts": attempts,
            }
        )
        print(json.dumps(out[-1]), flush=True)
    write_json(CANDIDATES, {"model": model, "cohort": out})
    return 0


# ---------------------------------------------------------------------------
# result
# ---------------------------------------------------------------------------


SCRATCH = Path(
    "/tmp/reckon-crew-scratch/r-20261204T113401176695-decision-reading-lifts-sn-quality-s20"
)
REPAIR_OUTCOMES = SCRATCH / "repair-outcomes.tsv"
RETRY_OUTCOMES = SCRATCH / "retry-outcomes.tsv"
EXTRA_OUTCOMES = SCRATCH / "extra-outcomes.tsv"
REPAIR_LOG = SCRATCH / "repair-run.log"
RETRY_LOG = SCRATCH / "retry.log"
EXTRA_LOG = SCRATCH / "extra.log"
#: Repairs completed before the batch the outcomes files record: one name
#: rename and one description repair, and the graph checkpoint taken before
#: any of this node's writes.
EARLIER_REPAIRS = (
    {
        "name": "krypton_density_at_magnetic_axis",
        "new_name": "krypton_ion_density_at_magnetic_axis",
        "rule": "NR-1",
        "kind": "name",
        "status": "accepted",
    },
    {
        "name": "accumulated_ethylene_equivalent_electron_count",
        "new_name": "accumulated_ethylene_equivalent_electron_count",
        "rule": "description",
        "kind": "description",
        "status": "accepted",
    },
)
#: Inline review cost of the earlier description repair.
ETHYLENE_REPAIR_SPEND = 0.1128
CHECKPOINT = {
    "path": "/home/ITER/mcintos/.local/share/iter-codex/exports/iter-codex-graph-dev-4ecf03b-20261202T231008Z.tar.gz",
    "sha256": "63087fcedf166d49b4ee0d12fcd7ce9646b52794656e5698ca033ac5fe772cc2",
    "taken": "2026-12-02T23:10:08Z",
    "precedes_first_write": True,
    "verified": "sha256 recomputed 2026-12-05 over the recorded 2.7 GB archive",
}
PAIR_SEED = SAMPLE_SEED + 5


def _name_verdicts(record: dict, order: list[str]) -> list[str | None]:
    """Each sample identity's name verdict: agreed, else the adjudicator's."""
    first, second = record["models"]
    va = record["name"][first]["verdicts"]
    vb = record["name"][second]["verdicts"]
    adjudicator = record["adjudicator"]["verdicts"]
    out: list[str | None] = []
    for name, a, b in zip(order, va, vb, strict=True):
        if a == b:
            out.append(a)
        else:
            out.append(adjudicator.get(name, {}).get("verdict"))
    return out


def _description_consensus(record: dict) -> dict[str, bool]:
    """Whether both description readers flag each natural description."""
    models = list(record["description"])
    packets = [record["description"][m]["packet"] for m in models]
    verdicts = [record["description"][m]["verdicts"] for m in models]
    flags: dict[str, bool] = {}
    for index, entry in enumerate(packets[0]):
        if entry["kind"] != "natural":
            continue
        per = [verdicts[i][index] == "defective" for i in range(len(models))]
        flags[entry["original"]] = all(per)
    return flags


def _per_reader_description(record: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for model, block in record["description"].items():
        naturals = [
            verdicts
            for entry, verdicts in zip(block["packet"], block["verdicts"], strict=True)
            if entry["kind"] == "natural"
        ]
        flagged = sum(1 for verdicts in naturals if verdicts == "defective")
        out[model] = {
            "natural_defects": flagged,
            "rate": wilson(flagged, len(naturals)),
            "planted_detection": block["planted_detection"],
            "natural_flag_rate": block["natural_flag_rate"],
            "reliable": block["reliable"],
        }
    return out


def _outcome_rows(path: Path, default_rule: str) -> list[dict]:
    """Parse one outcomes file, whose column count differs by batch."""
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 5:
            name, new_name, rule, rc, verdict = parts
        elif len(parts) == 4:
            name, new_name, rc, verdict = parts
            rule = default_rule
        else:
            continue
        rows.append(
            {
                "name": name,
                "new_name": new_name,
                "rule": rule,
                "kind": "name",
                "status": "accepted"
                if rc == "0" and verdict == "accepted"
                else "refused",
                "exit_code": int(rc),
                "batch": path.stem,
            }
        )
    return rows


def _repair_rows() -> tuple[list[dict], dict[str, list[dict]]]:
    """Every repair attempted, one row per name, with the attempt history."""
    attempts = [dict(row, batch="earlier") for row in EARLIER_REPAIRS]
    attempts += _outcome_rows(REPAIR_OUTCOMES, "NR-1")
    attempts += _outcome_rows(RETRY_OUTCOMES, "NR-1")
    attempts += _outcome_rows(EXTRA_OUTCOMES, "NR-1")
    final: dict[str, dict] = {}
    history: dict[str, list[dict]] = {}
    for row in attempts:
        history.setdefault(row["name"], []).append(row)
        prior = final.get(row["name"])
        if prior is None or (
            prior["status"] != "accepted" and row["status"] == "accepted"
        ):
            final[row["name"]] = row
    rows = []
    for name, row in final.items():
        rows.append({**row, "attempts": len(history[name])})
    return rows, history


def _repair_spend() -> float:
    """Inline review cost summed over every batch log."""
    spent = 0.0
    marker = "Inline review cost: $"
    for log in (REPAIR_LOG, RETRY_LOG, EXTRA_LOG):
        if not log.exists():
            continue
        for line in log.read_text().splitlines():
            if marker in line:
                spent += float(line.split(marker, 1)[1].strip())
    return spent


def cmd_result(_args) -> int:
    sample = read_json(SAMPLE)
    before = read_json(BEFORE)
    after = read_json(AFTER)
    order = [row["sn_id"] for row in sample["names"]]
    by_name = {row["sn_id"]: row for row in sample["names"]}

    b_names = _name_verdicts(before, order)
    a_names = _name_verdicts(after, order)
    b_desc = _description_consensus(before)
    a_desc = _description_consensus(after)

    repairs, history = _repair_rows()
    changed = [row for row in repairs if row["status"] == "accepted"]
    refused = [row for row in repairs if row["status"] != "accepted"]
    changed_names = {row["name"] for row in changed}
    refused_names = {row["name"] for row in refused}
    breaks_before = {
        name
        for name, verdict in zip(order, b_names, strict=True)
        if verdict == "breaks"
    }
    unchanged = sorted(breaks_before - changed_names - refused_names)

    decided = [(i, name) for i, name in enumerate(order) if b_names[i] and a_names[i]]
    name_reliable = bool(
        before["agreement"]["reliable"] and after["agreement"]["reliable"]
    )
    b_break = sum(1 for i, _ in decided if b_names[i] == "breaks")
    a_break = sum(1 for i, _ in decided if a_names[i] == "breaks")
    name_paired = bootstrap_mean_ci(
        [
            (1.0 if a_names[i] == "breaks" else 0.0)
            - (1.0 if b_names[i] == "breaks" else 0.0)
            for i, _ in decided
        ]
    )

    desc_names = [name for name in order if name in b_desc and name in a_desc]
    d_paired = bootstrap_mean_ci(
        [float(a_desc[name]) - float(b_desc[name]) for name in desc_names]
    )
    b_dcount = sum(1 for name in desc_names if b_desc[name])
    a_dcount = sum(1 for name in desc_names if a_desc[name])

    untouched = [
        name
        for name in desc_names
        if name not in changed_names
        and not after["movements"].get(name, {}).get("moved")
    ]
    control_decided = [(i, name) for i, name in decided if name in untouched]
    control_paired = bootstrap_mean_ci(
        [
            (1.0 if a_names[i] == "breaks" else 0.0)
            - (1.0 if b_names[i] == "breaks" else 0.0)
            for i, _ in control_decided
        ]
    )
    control_desc = bootstrap_mean_ci(
        [float(a_desc[name]) - float(b_desc[name]) for name in untouched]
    )

    # The listed before-and-after names are drawn by seed from the changed set.
    rng = random.Random(PAIR_SEED)
    listed = sorted(changed, key=lambda row: row["name"])
    drawn = rng.sample(listed, min(20, len(listed)))
    drawn.sort(key=lambda row: row["name"])
    pairs = []
    for row in drawn:
        final_id, final, movement = live_record_for(row["name"])
        pairs.append(
            {
                "name": row["name"],
                "new_name": final_id,
                "rule": row["rule"],
                "kind": row["kind"],
                "status": row["status"],
                "moved": movement.get("moved"),
                "description_before": by_name.get(row["name"], {}).get("description"),
                "description_after": (final or {}).get("description"),
            }
        )

    readings_spend = sum(
        float(block.get("spend_usd") or 0.0) for block in (before, after)
    ) + sum(
        float(read_json(path).get("spend_usd") or 0.0)
        for path in (CALIBRATION, DESC_CALIBRATION, CATALOG)
    )
    repair_spend = _repair_spend() + ETHYLENE_REPAIR_SPEND

    def _attempt(row: dict) -> dict:
        return {
            "batch": row.get("batch"),
            "new_name": row["new_name"],
            "status": row["status"],
            "exit_code": row.get("exit_code"),
        }

    attempt_history = {
        name: [_attempt(row) for row in tries]
        for name, tries in sorted(history.items())
        if len(tries) > 1
    }

    result = {
        "node": "decision-reading-lifts-sn-quality-s20",
        "sample": {
            "path": str(SAMPLE),
            "seed": sample["design"]["sample_seed"],
            "size": len(order),
            "plants": len(sample["plants"]),
            "population": sample["design"]["population"],
        },
        "checkpoint": CHECKPOINT,
        "rules_version": read_json(CATALOG)["design"]["rules_version"],
        "readings": {
            "before": {
                "models": before["models"],
                "description_models": list(before["description"]),
                "path": str(BEFORE),
            },
            "after": {
                "models": after["models"],
                "description_models": list(after["description"]),
                "path": str(AFTER),
            },
            "adjudicator": ADJUDICATOR,
            "name_agreement": {
                "before": before["agreement"],
                "after": after["agreement"],
            },
            "description_reliability": {
                "before": _per_reader_description(before),
                "after": _per_reader_description(after),
            },
        },
        "rates": {
            "name_breaks": {
                "before": wilson(b_break, len(decided)),
                "after": wilson(a_break, len(decided)),
                "decided": len(decided),
                "undecided_before": sum(1 for v in b_names if v is None),
                "undecided_after": sum(1 for v in a_names if v is None),
                "reliable": {
                    "before": before["agreement"]["reliable"],
                    "after": after["agreement"]["reliable"],
                },
                "paired_difference": name_paired,
                "difference_claimed": name_reliable,
                "not_reliably_labelled": (
                    None
                    if name_reliable
                    else "the after-round readers disagreed on "
                    f"{after['agreement']['disagreed']} of {after['agreement']['both_decided']} "
                    f"names ({after['agreement']['disagreement_share']:.3f}), above the "
                    "0.15 gate, so no before-and-after name claim is made"
                ),
            },
            "description_defects_consensus": {
                "before": wilson(b_dcount, len(desc_names)),
                "after": wilson(a_dcount, len(desc_names)),
                "n": len(desc_names),
                "definition": "both description readers flag the recorded description",
                "paired_difference": d_paired,
            },
        },
        "repair": {
            "cohort_limit": 20,
            "cohort_limit_source": "coordinator ruling; the adopted reader flagged "
            f"{len(breaks_before)} of {len(order)} sampled names and 893 of 3150 live names",
            "flagged_in_sample": len(breaks_before),
            "changed": len(changed),
            "refused": len(refused),
            "unchanged": len(unchanged),
            "changed_names": sorted(changed_names),
            "refused_names": sorted(refused_names),
            "unchanged_names": unchanged,
            "rows": repairs,
            "attempt_history": attempt_history,
        },
        "negative_control": {
            "statement": "sampled names the repair did not touch show a before-and-after "
            "difference whose interval contains zero",
            "untouched": len(untouched),
            "name_paired_difference": control_paired,
            "description_paired_difference": control_desc,
        },
        "before_and_after": pairs,
        "spend_usd": {
            "readings_and_calibration": readings_spend,
            "repair": repair_spend,
            "total": readings_spend + repair_spend,
            "ceiling": 40.0,
            "within_ceiling": readings_spend + repair_spend <= 40.0,
            "notes": "repair spend sums every inline-review cost line in the batch log "
            "plus the recorded description repair; the krypton rename's inline cost "
            "was not separately captured",
        },
    }
    write_json(RESULT, result)
    print(
        json.dumps(
            {
                "name_before": result["rates"]["name_breaks"]["before"]["point"],
                "name_after": result["rates"]["name_breaks"]["after"]["point"],
                "name_paired": name_paired,
                "desc_paired": d_paired,
                "control": control_paired,
                "changed": len(changed),
                "refused": len(refused),
                "unchanged": len(unchanged),
            }
        )
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("draw").set_defaults(func=cmd_draw)
    sub.add_parser("calibrate").set_defaults(func=cmd_calibrate)
    sub.add_parser("desc-calibrate").set_defaults(func=cmd_desc_calibrate)
    read = sub.add_parser("read")
    read.add_argument("--round", choices=["before", "after"], required=True)
    read.set_defaults(func=cmd_read)
    sub.add_parser("catalog").set_defaults(func=cmd_catalog)
    cand = sub.add_parser("candidates")
    cand.add_argument("--limit", type=int, default=COHORT_SIZE)
    cand.add_argument("--sample", action="store_true", default=False)
    cand.set_defaults(func=cmd_candidates)
    sub.add_parser("result").set_defaults(func=cmd_result)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
