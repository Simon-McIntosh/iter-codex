"""Check a reader-backed cascade against names outside every labelled holdout.

Read-only against the graph.  The sample is drawn with a recorded seed from the
live names the rules reader reads, after excluding every name any labelled
packet or label file in this directory binds, and both cascade forms are scored
on the same names with no graph write.  A name's break label is the measured
reader's verdict at the adopted threshold, which is the reading the plan names
as the reference for this check.

The two forms are the incumbent judgment and the judgment whose semantic
question the measured reader answers.  Each form's break rate is taken among
the names it accepts, and the difference is bootstrapped over the drawn names
so the interval is paired: every replicate resamples one set of names and
scores both forms on it.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261204
DRAW = 64
BOOTSTRAP = 10_000
CEILING_USD = 5.0
OUT = HERE / "cascade-reader-heldout.json"
MEASURE_SCRIPT = HERE / "decision-reading-lifts-sn-quality-s12.py"
LABELLED_GLOBS = (
    "*.json",
    "final-holdout/*.json",
    "briefs/*.json",
)
# The full-catalogue reading is not a holdout: it labels every live name, so
# excluding it would remove exactly the names the reader flags and bias the
# measured break rate downward. It is used only to cross-check verdicts.
NOT_A_HOLDOUT = {"decision-reading-lifts-sn-quality-s2.json"}


def _name_values(node, found: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in {"id", "sn_id", "name", "standard_name"} and isinstance(
                value, str
            ):
                if value:
                    found.add(value)
            else:
                _name_values(value, found)
    elif isinstance(node, list):
        for value in node:
            _name_values(value, found)


def labelled_names() -> tuple[set[str], dict[str, int]]:
    found: set[str] = set()
    per_source: dict[str, int] = {}
    for pattern in LABELLED_GLOBS:
        for path in sorted(HERE.glob(pattern)):
            if path == OUT or path.name in NOT_A_HOLDOUT:
                continue
            before = len(found)
            _name_values(json.loads(path.read_text()), found)
            per_source[str(path.relative_to(HERE))] = len(found) - before
    return found, per_source


def _measure_module():
    spec = importlib.util.spec_from_file_location("s12_measure", MEASURE_SCRIPT)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {MEASURE_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw() -> dict:
    from iter_codex.standard_names.audits import live_name_rows

    rows = live_name_rows()
    live = sorted({str(row["sn_id"]) for row in rows if row.get("sn_id")})
    excluded, per_source = labelled_names()
    pool = [name for name in live if name not in excluded]
    drawn = random.Random(SEED).sample(pool, min(DRAW, len(pool)))
    return {
        "seed": SEED,
        "live_names": len(live),
        "excluded_by_a_labelled_source": len(excluded),
        "excluded_per_source": per_source,
        "pool": len(pool),
        "draw": DRAW,
        "sample": drawn,
    }


def _wilson(count: int, total: int) -> list[float] | None:
    if not total:
        return None
    import math

    z = 1.959963984540054
    phat = count / total
    denominator = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total))
    return [
        max(0.0, centre - spread / denominator),
        min(1.0, centre + spread / denominator),
    ]


def _form(records: list[dict], key: str) -> dict:
    accepted = [row for row in records if row[key] == "accept"]
    breaks = sum(1 for row in accepted if row["reader_break"])
    return {
        "accepted": len(accepted),
        "accepted_breaks": breaks,
        "break_rate": (breaks / len(accepted)) if accepted else None,
        "interval": _wilson(breaks, len(accepted)),
        "refused": len(records) - len(accepted),
    }


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("a percentile needs at least one value")
    index = min(len(sorted_values) - 1, max(0, int(fraction * len(sorted_values))))
    return sorted_values[index]


def paired_interval(records: list[dict], replicates: int = BOOTSTRAP) -> dict:
    rng = random.Random(SEED + 1)
    differences: list[float] = []
    for _ in range(replicates):
        resample = [records[rng.randrange(len(records))] for _ in records]
        previous = _form(resample, "previous_route")
        changed = _form(resample, "changed_route")
        if previous["break_rate"] is None or changed["break_rate"] is None:
            continue
        differences.append(changed["break_rate"] - previous["break_rate"])
    differences.sort()
    return {
        "changed_minus_previous": (
            None if not differences else _percentile(differences, 0.5)
        ),
        "interval": (
            None
            if not differences
            else [_percentile(differences, 0.025), _percentile(differences, 0.975)]
        ),
        "replicates": len(differences),
    }


def measure() -> dict:
    from iter_codex.standard_names import name_reading
    from iter_codex.standard_names.review import cascade

    state = json.loads(OUT.read_text()) if OUT.exists() else {}
    drawn = state if state.get("sample") else draw()
    names = drawn["sample"]
    items, context = _measure_module()._cohort_items(names)

    from iter_codex.standard_names.review.jev_review import review_names

    review = asyncio.run(review_names(items, concurrency=8))
    judgments = review.items

    with ThreadPoolExecutor(max_workers=8) as pool:
        reader = list(pool.map(cascade.whole_rule_semantic, items))

    records: list[dict] = []
    for item, judgment, asked in zip(items, judgments, reader, strict=True):
        name = item["id"]
        if not judgment.get("answered"):
            records.append({"name": name, "answered": False})
            continue
        probability, _cost, stamp = asked
        previous = cascade.route_name(judgment)
        changed = cascade.route_name_with_reader(
            judgment, probability, stamp["threshold"]
        )
        records.append(
            {
                "name": name,
                "answered": True,
                "previous_route": previous.route,
                "changed_route": changed.route,
                "reader_probability": probability,
                "reader_break": cascade.reader_refuses(probability, stamp["threshold"]),
                "stamp": stamp,
            }
        )

    answered = [row for row in records if row.get("answered")]
    s2 = json.loads((HERE / "decision-reading-lifts-sn-quality-s2.json").read_text())
    committed = {row["name"]: row["probability"] for row in s2["breaks"]}
    overlap = [row for row in answered if row["name"] in committed]
    agree = sum(
        1
        for row in overlap
        if row["reader_break"] == (committed[row["name"]] >= s2["design"]["threshold"])
    )

    reader_spend = sum(cost for _p, cost, _s in reader if cost)
    record = {
        **drawn,
        "status": "complete",
        "design": {
            "previous_form": "the cascade's calibrated judgment on every Jev answer",
            "changed_form": (
                "the measured reader answers the semantic question and a break at "
                "its own threshold refuses acceptance"
            ),
            "reader_seat": name_reading.ADOPTED_SEAT,
            "reader_rules_version": name_reading.rules_version(),
            "reader_threshold": name_reading.adopted_threshold(),
            "bootstrap_replicates": BOOTSTRAP,
            "ceiling_usd": CEILING_USD,
        },
        "source_context": context,
        "forms": {
            "previous": _form(answered, "previous_route"),
            "changed": _form(answered, "changed_route"),
        },
        "paired": paired_interval(answered),
        "committed_breaks_cross_check": {
            "sampled_names_in_committed_breaks": len(overlap),
            "verdicts_agreeing": agree,
        },
        "spend": {
            "judgment_usd": float(getattr(review, "cost", 0.0) or 0.0),
            "reader_usd": reader_spend,
            "total_usd": float(getattr(review, "cost", 0.0) or 0.0) + reader_spend,
            "ceiling_usd": CEILING_USD,
        },
        "records": records,
    }
    record["spend"]["within_ceiling"] = record["spend"]["total_usd"] <= CEILING_USD
    interval = record["paired"]["interval"]
    record["revert_required"] = bool(interval and interval[0] > 0)
    OUT.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("draw", "measure"))
    args = parser.parse_args()
    if args.step == "draw":
        record = draw()
        OUT.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
        print(json.dumps({key: record[key] for key in ("pool", "draw")}))
        return
    record = measure()
    print(json.dumps(record["forms"]))
    print(json.dumps(record["paired"]))
    print(json.dumps(record["spend"]))
    print(f"revert_required={record['revert_required']}")


if __name__ == "__main__":
    main()
