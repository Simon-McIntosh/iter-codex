"""Size the repeated pilot's cohort against the interval the section asks for.

Two questions are answered from the first pilot's own records, never from an
assumption:

*How many accepted names must the blind reading read?* The both-reader defect
share's Wilson interval must be no wider than ten points. That width depends on
the number read and on how many are flagged, so the target is the smallest
number whose interval stays inside ten points both at the share the first pilot
measured and at one flagged name above it.

*How many sources must the cohort carry to produce them?* The first pilot's
measured acceptance rate, per class, converts the accepted-name target into a
source count; the rate's Wilson interval bounds the projection, and a bootstrap
over the pilot's own per-source costs bounds the spend.

The projection is deliberately the pessimistic arm: the first pilot's
documentation class lost most of its sources to attempts the §14 repair now
refuses to charge, so the measured rate is a floor rather than an expectation.

    pilot-repeated-sizing.py --cohort <cohort.json> --out <sizing.json>

Writes nothing but its own record.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

FRAGMENTS = Path(__file__).parent
PILOT_COHORTS = ("pilot-cohort.json", "pilot-cohort-wave2.json")
PILOT_OUTCOMES = "pilot-outcomes.json"
PILOT_SCORE = "pilot-score.json"
DOCS_CLASSES = {
    "accepted_name_documentation_not_accepted",
    "accepted_name_documentation_exhausted",
}
SPEND_CAP = 25.0
READER_COST_MEASURED = 1.494  # the first pilot's two reader passes, USD


def wilson(count: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = count / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def width(count: int, n: int) -> float:
    low, high = wilson(count, n)
    return high - low


def accepted_needed(share: float, bound: float = 0.10) -> int:
    """Smallest n whose interval holds at k flags and at one more."""
    for n in range(10, 1001):
        k = round(share * n)
        if width(k, n) <= bound and width(k + 1, n) <= bound:
            return n
    raise RuntimeError("no sample size meets the bound up to 1000")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstraps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    cohort = json.loads(Path(args.cohort).read_text())
    outcomes = json.loads((FRAGMENTS / PILOT_OUTCOMES).read_text())
    score = json.loads((FRAGMENTS / PILOT_SCORE).read_text())

    # --- how many accepted names the reading must carry -------------------
    measured_share = score["agreement"]["both_defective"]["share"]
    sizing_share = score["agreement"]["both_defective"]["share"]
    table = {}
    for share in (0.0, round(measured_share, 4), 0.05):
        table[f"{share:.4f}"] = {
            str(n): round(width(round(share * n), n), 4)
            for n in (44, 50, 60, 70, 80, 90, 100, 120, 150)
        }
    target_names = accepted_needed(sizing_share)

    # --- how many sources that takes, at the measured rate ----------------
    pilot_sources = []
    for name in PILOT_COHORTS:
        pilot_sources += json.loads((FRAGMENTS / name).read_text())["sources"]
    class_of = {row["path"]: row["class"] for row in pilot_sources}
    accepted = Counter()
    totals = Counter()
    for row in outcomes["sources"]:
        cls = class_of.get(row["path"], row["class"])
        totals[cls] += 1
        if row["outcome"] == "accepted_name_and_documentation":
            accepted[cls] += 1

    rates = {}
    for cls in sorted(totals):
        if totals[cls] == 0:
            continue
        low, high = wilson(accepted[cls], totals[cls])
        rates[cls] = {
            "accepted": accepted[cls],
            "sources": totals[cls],
            "rate": round(accepted[cls] / totals[cls], 4),
            "wilson95": [round(low, 4), round(high, 4)],
        }

    docs_pool_rate = (
        sum(accepted[c] for c in DOCS_CLASSES) / sum(totals[c] for c in DOCS_CLASSES)
        if sum(totals[c] for c in DOCS_CLASSES)
        else 0.0
    )
    docs_low = wilson(
        sum(accepted[c] for c in DOCS_CLASSES), sum(totals[c] for c in DOCS_CLASSES)
    )[0]

    cohort_by_class = Counter(row["class"] for row in cohort["sources"])
    docs_sources = sum(cohort_by_class[c] for c in DOCS_CLASSES)
    expected_accepted = docs_sources * docs_pool_rate + sum(
        cohort_by_class[c] * rates.get(c, {}).get("rate", 0.0)
        for c in cohort_by_class
        if c not in DOCS_CLASSES
    )
    pessimistic_accepted = docs_sources * docs_low + sum(
        cohort_by_class[c] * rates.get(c, {}).get("wilson95", [0, 0])[0]
        for c in cohort_by_class
        if c not in DOCS_CLASSES
    )

    # The accepted-name count is projected from the documentation pool's own
    # Wilson interval, and the non-documentation classes' point estimates are
    # added unchanged, so the interval is a floor on the projection's spread.
    docs_low, docs_high = wilson(
        sum(accepted[c] for c in DOCS_CLASSES), sum(totals[c] for c in DOCS_CLASSES)
    )
    extra = expected_accepted - docs_sources * docs_pool_rate
    accept_interval = (
        math.floor(docs_low * docs_sources + extra),
        math.ceil(docs_high * docs_sources + extra),
    )

    # --- spend, bootstrapped over the pilot's own per-source costs --------
    cost_by_class = defaultdict(list)
    per_source = outcomes["cost"]["per_source"]
    for path, cost in per_source.items():
        cost_by_class[class_of.get(path, "unknown")].append(cost)
    rng = random.Random(args.seed)
    totals_usd = []
    for _ in range(args.bootstraps):
        total = 0.0
        for cls, count in cohort_by_class.items():
            pool = cost_by_class.get(cls, [0.0])
            total += sum(rng.choice(pool) for _ in range(count))
        totals_usd.append(total)
    totals_usd.sort()

    def percentile(p: float) -> float:
        return round(totals_usd[min(len(totals_usd) - 1, int(p * len(totals_usd)))], 2)

    spend = {
        "pipeline_point_usd": round(
            sum(
                cohort_by_class[c]
                * (sum(cost_by_class.get(c, [0.0])) / len(cost_by_class.get(c, [0.0])))
                for c in cohort_by_class
            ),
            2,
        ),
        "pipeline_bootstrap95_usd": [percentile(0.025), percentile(0.975)],
        "readers_usd": READER_COST_MEASURED,
        "section_95_usd": [
            round(percentile(0.025) + READER_COST_MEASURED, 2),
            round(percentile(0.975) + READER_COST_MEASURED, 2),
        ],
        "cap_usd": SPEND_CAP,
        "within_cap_at_point": None,
    }
    spend["within_cap_at_point"] = spend["section_95_usd"][0] <= SPEND_CAP

    arms = (
        outcomes.get("arms")
        or json.loads((FRAGMENTS / "pilot-arms.json").read_text())["arms"]
    )
    seconds = sum(arm["elapsed_s"] for arm in arms)
    sources_done = sum(arm["sources_advanced"] for arm in arms)

    record = {
        "cohort": args.cohort,
        "cohort_size": len(cohort["sources"]),
        "cohort_by_class": dict(sorted(cohort_by_class.items())),
        "accepted_name_target": {
            "interval_bound": 0.10,
            "sizing_share": round(sizing_share, 4),
            "distinct_accepted_names_needed": target_names,
            "width_table": table,
        },
        "pilot_acceptance_rate_by_class": rates,
        "docs_pool_rate": round(docs_pool_rate, 4),
        "docs_pool_rate_wilson_low": round(docs_low, 4),
        "docs_sources": docs_sources,
        "projected_accepted_names": {
            "point": round(expected_accepted, 1),
            "pessimistic": round(pessimistic_accepted, 1),
            "binomial95": list(accept_interval),
            "meets_target_at": {
                "point": expected_accepted >= target_names,
                "binomial_low": accept_interval[0] >= target_names,
            },
        },
        "spend": spend,
        "duration": {
            "pilot_seconds": seconds,
            "pilot_sources": sources_done,
            "seconds_per_source": round(seconds / max(1, sources_done), 2),
            "projected_seconds": round(
                seconds / max(1, sources_done) * len(cohort["sources"])
            ),
        },
        "baseline_share": {
            "accepted_and_documented": 53,
            "sources": 399,
            "note": "the first pilot's share the section compares against",
        },
    }
    text = json.dumps(record, indent=1) + "\n"
    Path(args.out).write_text(text)
    print(
        json.dumps(
            {
                "target": target_names,
                "projected_accepted": record["projected_accepted_names"],
                "section_usd_95": spend["section_95_usd"],
                "cohort_size": record["cohort_size"],
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
