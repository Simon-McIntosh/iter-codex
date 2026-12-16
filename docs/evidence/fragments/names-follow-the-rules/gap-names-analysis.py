"""Measure the gap-name regeneration from the two blind reading arms.

Reads the before and after arm files written by ``gap-names-regenerated.py``,
pairs the records by settled decision key, and reports for each reader the
break share before and after with the paired difference and its percentile
bootstrap interval. The control group answers the same question for names the
section did not touch, which must not move.

The bootstrap resamples decision keys with replacement, so a name's before and
after verdicts always travel together; the interval is the 2.5th to 97.5th
percentile of the resampled differences.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

BOOTSTRAP_ROUNDS = 20000
BOOTSTRAP_SEED = 20261216
READERS = ("chat", "whole")
DISAGREEMENT_BAR = 0.15


def wilson_interval(hits: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Wilson score interval for a share, which stays inside [0, 1] near its bounds."""
    centre = (hits + z * z / 2) / (total + z * z)
    spread = z * ((hits * (total - hits) / total + z * z / 4) ** 0.5) / (total + z * z)
    return [max(0.0, centre - spread), min(1.0, centre + spread)]


def verdict(record: dict, reader: str) -> str | None:
    state = record.get(reader)
    if not state:
        return None
    return state.get("result")


def paired(records: list[dict], reader: str) -> dict:
    """Break shares and the paired difference over records read in both arms."""
    usable = [
        (before, after)
        for before, after in records
        if verdict(before, reader) is not None and verdict(after, reader) is not None
    ]
    if not usable:
        return {"n": 0}

    def broken(pair: tuple[dict, dict]) -> tuple[int, int]:
        return (
            1 if verdict(pair[0], reader) == "breaks_a_rule" else 0,
            1 if verdict(pair[1], reader) == "breaks_a_rule" else 0,
        )

    n = len(usable)
    before_breaks = sum(broken(pair)[0] for pair in usable)
    after_breaks = sum(broken(pair)[1] for pair in usable)
    observed = (after_breaks - before_breaks) / n

    rng = random.Random(BOOTSTRAP_SEED)
    draws: list[float] = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = [usable[rng.randrange(n)] for _ in range(n)]
        delta = sum(broken(pair)[1] - broken(pair)[0] for pair in sample) / n
        draws.append(delta)
    draws.sort()
    low = draws[int(0.025 * BOOTSTRAP_ROUNDS)]
    high = draws[int(0.975 * BOOTSTRAP_ROUNDS) - 1]

    return {
        "n": n,
        "before_breaks": before_breaks,
        "after_breaks": after_breaks,
        "before_share": before_breaks / n,
        "after_share": after_breaks / n,
        "paired_difference": observed,
        "interval_95": [low, high],
        "interval_excludes_zero": low > 0 or high < 0,
        "moved_down": sum(
            1 for pair in usable if broken(pair)[0] == 1 and broken(pair)[1] == 0
        ),
        "moved_up": sum(
            1 for pair in usable if broken(pair)[0] == 0 and broken(pair)[1] == 1
        ),
    }


def disagreement(
    records: list[tuple[dict, dict]], which: int, reader_a: str, reader_b: str
) -> dict:
    """Share of names the two readers classify differently in one arm."""
    compared = 0
    differing = 0
    for pair in records:
        record = pair[which]
        left, right = verdict(record, reader_a), verdict(record, reader_b)
        if left is None or right is None:
            continue
        compared += 1
        if (left == "breaks_a_rule") != (right == "breaks_a_rule"):
            differing += 1
    if not compared:
        return {"n": 0}
    share = differing / compared
    low, high = wilson_interval(differing, compared)
    return {
        "n": compared,
        "differing": differing,
        "share": share,
        "wilson_95": [low, high],
        "gate_disagreement_bar": DISAGREEMENT_BAR,
        "gate_share_at_most_bar": share <= DISAGREEMENT_BAR,
        "gate_interval_within_bar": high <= DISAGREEMENT_BAR,
    }


def by_result(records: list[dict], reader: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        result = verdict(record, reader)
        if result is not None:
            counts[result] = counts.get(result, 0) + 1
    return dict(sorted(counts.items()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument(
        "--endings",
        required=True,
        type=Path,
        help="per-name ending record; its decided spelling says which names a "
        "regeneration was attempted on",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    before = json.loads(args.before.read_text())
    after = json.loads(args.after.read_text())
    endings = json.loads(args.endings.read_text())
    after_by_key = {(row["group"], row["key"]): row for row in after["records"]}

    # A name whose decided spelling is the spelling it already carries was never
    # regenerated, so it is not part of the population the section measures and
    # is reported apart from it.
    attempted = {
        row["name"]
        for row in endings["names"]
        if row.get("decided_spelling") and row["decided_spelling"] != row["name"]
    }

    pairs: dict[str, list[tuple[dict, dict]]] = {
        "decided": [],
        "unchanged": [],
        "control": [],
    }
    for row in before["records"]:
        partner = after_by_key.get((row["group"], row["key"]))
        if partner is None:
            continue
        group = row["group"]
        if group == "decided" and row["key"] not in attempted:
            group = "unchanged"
        pairs[group].append((row, partner))

    results = {
        "schema": "gap-names-analysis/1",
        "rules_version": before["rules_version"],
        "population_definition": {
            "decided": (
                "names whose decided spelling differs from the spelling they "
                "carried, so a regeneration was attempted on them"
            ),
            "unchanged": (
                "decided names whose decided spelling is the spelling they "
                "already carried, so no regeneration was attempted"
            ),
            "control": "names this section did not touch",
        },
        "arms": {
            "before": {
                "created": before["created"],
                "spend_usd": before["spend_usd"],
                "population": before["population"],
            },
            "after": {
                "created": after["created"],
                "spend_usd": after["spend_usd"],
                "population": after["population"],
            },
        },
        "paired": {
            group: {reader: paired(group_pairs, reader) for reader in READERS}
            for group, group_pairs in pairs.items()
        },
        "disagreement": {
            "before": disagreement(pairs["decided"], 0, "chat", "whole"),
            "after": disagreement(pairs["decided"], 1, "chat", "whole"),
            "whole_reading_before": disagreement(
                [pair for group in pairs.values() for pair in group],
                0,
                "chat",
                "whole",
            ),
            "whole_reading_after": disagreement(
                [pair for group in pairs.values() for pair in group],
                1,
                "chat",
                "whole",
            ),
        },
        "counts_by_result": {
            group: {
                "before": {
                    reader: by_result([p[0] for p in group_pairs], reader)
                    for reader in READERS
                },
                "after": {
                    reader: by_result([p[1] for p in group_pairs], reader)
                    for reader in READERS
                },
            }
            for group, group_pairs in pairs.items()
        },
        "spend_usd": {
            "before": before["spend_usd"],
            "after": after["spend_usd"],
            "total": sum(
                value
                for arm in (before["spend_usd"], after["spend_usd"])
                for value in arm.values()
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for group in pairs:
        print(group, json.dumps(results["paired"][group]))
    print("disagreement", json.dumps(results["disagreement"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
