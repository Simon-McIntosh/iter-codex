"""Compare the repeated pilot's accepted share with the first pilot's.

The first pilot converted 53 of 399 sources (13.28%). The repeated pilot runs
over a disjoint cohort, so the two shares are independent proportions and the
comparison is a difference of proportions with an interval: Newcombe's hybrid
score interval, built from the two Wilson intervals that each share carries on
its own.

A difference whose interval excludes zero is a change; one that straddles zero
is a tie at this sample size, whatever the point estimates say.

    pilot-repeated-compare.py --repeated <outcomes.json> --baseline <first outcomes.json> \
                              --out <record.json>
"""

from __future__ import annotations

import argparse
import json
import math

ACCEPTED = "accepted_name_and_documentation"


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    from iter_codex.standard_names.benchmark import wilson_interval

    return wilson_interval(successes, n)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Newcombe's hybrid score interval for p2 - p1 (method 10)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p2 - p1
    lower = d - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2)
    upper = d + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2)
    return d, lower, upper


def fisher_p(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact p for the 2x2 table, by summing tables no more
    likely than the observed one."""
    a, b = k1, n1 - k1
    c, d = k2, n2 - k2
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2

    def probability(x: int) -> float:
        # P(table) for k1 = x, with margins fixed
        return (
            math.comb(col1, x)
            * math.comb(total - col1, row1 - x)
            / math.comb(total, row1)
        )

    observed = probability(a)
    lo = max(0, row1 - (total - col1))
    hi = min(row1, col1)
    tail = sum(
        probability(x) for x in range(lo, hi + 1) if probability(x) <= observed + 1e-12
    )
    return min(1.0, tail)


def share(record: dict) -> tuple[int, int]:
    counts = record.get("outcome_counts") or record.get("outcomes") or {}
    n = (
        record.get("sources_total")
        or len(record.get("sources") or [])
        or sum(counts.values())
    )
    return counts.get(ACCEPTED, 0), n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeated", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    repeated = json.load(open(args.repeated))
    baseline = json.load(open(args.baseline))

    k2, n2 = share(repeated)
    k1, n1 = share(baseline)
    d, lower, upper = newcombe(k1, n1, k2, n2)
    rl, ru = wilson(k2, n2)
    bl, bu = wilson(k1, n1)

    record = {
        "baseline": {
            "accepted": k1,
            "n": n1,
            "share": k1 / n1,
            "wilson95": [bl, bu],
        },
        "repeated": {
            "accepted": k2,
            "n": n2,
            "share": k2 / n2,
            "wilson95": [rl, ru],
        },
        "difference": {
            "point": d,
            "newcombe95": [lower, upper],
            "excludes_zero": lower > 0 or upper < 0,
            "overlap": not (lower > 0 or upper < 0),
        },
        "fisher_exact_two_sided_p": fisher_p(k1, n1, k2, n2),
        "reading": (
            "the repeated pilot's accepted share is "
            + ("higher" if d > 0 else "lower")
            + " by "
            + f"{abs(d) * 100:.2f} points; the difference interval "
            + ("excludes" if lower > 0 or upper < 0 else "includes")
            + " zero"
        ),
    }
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(
        f"repeated {k2}/{n2} = {k2 / n2:.4f}; baseline {k1}/{n1} = {k1 / n1:.4f}; "
        f"difference {d:+.4f} [{lower:+.4f}, {upper:+.4f}]; fisher p={record['fisher_exact_two_sided_p']:.4g}"
    )


if __name__ == "__main__":
    main()
