"""Project the full run's cost and duration from what the pilot measured.

Cost is projected per class from the cohort's own per-source spend: the pilot
charged each cohort source what the pipeline actually billed for the names that
source produced, so a class's mean cost per source is measured rather than
apportioned. The projection draws that class's per-source costs with
replacement, scales each draw by the class's population, and reports the
2.5th and 97.5th percentile of the total: an interval over the sources the
pilot saw, not a model.

Duration is projected from the wall clock each arm actually took and the number
of sources it advanced, and its interval spans the slowest and fastest measured
arm rate, because the pilot ran its pools at fixed widths and per-source time
varies with how many candidates a source needs.

    pilot-project.py --outcomes <outcomes.json> --arms <arms.json> \
        --population <census.json> --out <projection.json>
"""

from __future__ import annotations

import argparse
import json
import random
from statistics import mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--population", required=True, help="census class counts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    outcomes = json.load(open(args.outcomes))
    arms = json.load(open(args.arms))
    census = json.load(open(args.population))
    population = census["class_counts"]

    classes = sorted(set(population) & set(outcomes["by_class"]))
    missing = sorted(set(population) - set(outcomes["by_class"]))
    costs = outcomes["cost"]["per_source"]
    cls_of = {s["path"]: s["class"] for s in outcomes["sources"]}

    per_source: dict[str, list[float]] = {k: [] for k in classes}
    for path, klass in cls_of.items():
        if klass in per_source:
            per_source[klass].append(float(costs.get(path, 0.0)))

    rates = [arm["elapsed_s"] / arm["sources_advanced"] for arm in arms["arms"]]
    slow, fast = max(rates), min(rates)

    rng = random.Random(args.seed)
    class_rows, totals = {}, []
    for klass in classes:
        sample = per_source[klass]
        n = population[klass]
        if not sample:
            class_rows[klass] = {
                "population": n,
                "cohort": 0,
                "measured_cost_usd": None,
                "projected_cost_usd": None,
                "interval_usd": None,
                "projected_seconds": None,
            }
            totals.append(None)
            continue
        draws = sorted(
            sum(rng.choice(sample) for _ in range(n)) for _ in range(args.draws)
        )
        point = mean(sample) * n
        class_rows[klass] = {
            "population": n,
            "cohort": len(sample),
            "mean_cost_per_source_usd": round(mean(sample), 6),
            "measured_cost_usd": round(sum(sample), 6),
            "projected_cost_usd": round(point, 2),
            "interval_usd": [
                round(draws[int(0.025 * args.draws)], 2),
                round(draws[int(0.975 * args.draws) - 1], 2),
            ],
            "projected_seconds": [
                round(n * fast, 0),
                round(n * slow, 0),
            ],
        }
        totals.append(point)

    projected_total = sum(t for t in totals if t is not None)
    low = sum(
        row["interval_usd"][0] for row in class_rows.values() if row.get("interval_usd")
    )
    high = sum(
        row["interval_usd"][1] for row in class_rows.values() if row.get("interval_usd")
    )
    # The census reports no population total, so it is summed from the classes
    # this projection actually scales; a page quoting a total the record does
    # not carry would be quoting a number nothing measured.
    population_total = census.get("population_total") or sum(
        row["population"] for row in class_rows.values()
    )
    record = {
        "population_total": population_total,
        "population_total_basis": (
            "census-reported"
            if census.get("population_total")
            else "sum of by_class populations"
        ),
        "classes_in_cohort": len(classes),
        "classes_without_cohort_evidence": missing,
        "cohort_size": outcomes["cohort_size"],
        "spend_measured_usd": round(sum(float(v) for v in costs.values()), 2),
        "arms": arms["arms"],
        "seconds_per_source_measured": [round(fast, 2), round(slow, 2)],
        "by_class": class_rows,
        "total": {
            "projected_cost_usd": round(projected_total, 2),
            "interval_usd": [round(low, 2), round(high, 2)],
            "projected_seconds": [
                round(
                    sum(
                        r["projected_seconds"][0]
                        for r in class_rows.values()
                        if r.get("projected_seconds")
                    ),
                    0,
                ),
                round(
                    sum(
                        r["projected_seconds"][1]
                        for r in class_rows.values()
                        if r.get("projected_seconds")
                    ),
                    0,
                ),
            ],
            "projected_hours": [
                round(
                    sum(
                        r["projected_seconds"][0]
                        for r in class_rows.values()
                        if r.get("projected_seconds")
                    )
                    / 3600,
                    1,
                ),
                round(
                    sum(
                        r["projected_seconds"][1]
                        for r in class_rows.values()
                        if r.get("projected_seconds")
                    )
                    / 3600,
                    1,
                ),
            ],
        },
        "method": {
            "cost": "per-source spend measured from ledger rows naming each source's "
            "names; population scaled by bootstrap over the class's cohort sources",
            "duration": "wall clock per source advanced, measured per arm; interval "
            "spans the fastest and slowest measured arm rate",
            "draws": args.draws,
            "seed": args.seed,
        },
    }
    json.dump(record, open(args.out, "w"), indent=1)
    print(json.dumps(record["total"], indent=1))


if __name__ == "__main__":
    main()
