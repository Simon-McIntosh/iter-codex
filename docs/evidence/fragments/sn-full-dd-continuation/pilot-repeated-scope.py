"""Count the names the repeated pilot changed, inside its cohort and outside it.

Other sessions write to the same graph, so a count of every change since the
pilot began would measure the fleet rather than this run. Changes are therefore
attributed by ``run_id``: the run identifiers are read from this pilot's own
pass logs and its ledger rows, and a change is this pilot's only when it carries
one of them. Rows that carry no run id in the window are reported apart, so the
record states what it could not attribute instead of folding it into the count.

    pilot-repeated-scope.py --outcomes <outcomes.json> --runs <runs.txt> \
                            --since <iso> --out <record.json>
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from iter_codex.graph.client import GraphClient

# An admission is charged against a text fingerprint rather than a name, so a
# pool event's ``from_name`` is a 64-digit hex digest for every name that has
# never been composed. Those are counted apart from names.
FINGERPRINT = re.compile(r"[0-9a-f]{64}")

# A provider receipt is charged against a reservation rather than a name, so a
# provider event's ``from_name`` is the reservation's maximum cost as a decimal
# string. Counting those as names would report thousands of names outside the
# cohort that no source and no pool ever mentioned.
COST_FIGURE = re.compile(r"[0-9]+(?:\.[0-9]+)?")

# A provider refusal records its whole explanation in ``from_name``. A standard
# name never contains whitespace, so any value that does is a message rather
# than a name and is counted apart.
MESSAGE = re.compile(r".*\s.*", re.DOTALL)

CHANGES = """
MATCH (c:StandardNameChange)
WHERE c.changed_at > datetime($since)
RETURN c.id AS id, c.operation AS operation, c.from_name AS from_name,
       c.to_name AS to_name, c.origin AS origin, c.run_id AS run_id,
       c.reason AS reason, toString(c.changed_at) AS at
"""

# Operations that rewrite the stored name, description or documentation. Every
# other operation records a claim, an admission or a status move.
TEXT_OPERATIONS = {
    "rename",
    "edit",
    "edit_name",
    "edit_docs",
    "supersede",
    "reverse_fold",
    "fold",
    "harmonize",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--since", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    record = json.load(open(args.outcomes))
    cohort_paths = {s["path"] for s in record["sources"]}
    cohort_names = {s["name_id"] for s in record["sources"] if s.get("name_id")}
    runs = {line.strip() for line in open(args.runs) if line.strip()}

    with GraphClient() as client:
        rows = client.query(CHANGES, since=args.since)

    mine = [row for row in rows if row["run_id"] in runs]
    unattributed = [
        row
        for row in rows
        if row["run_id"] is None and any(
            op in TEXT_OPERATIONS for op in [row["operation"] or ""]
        )
    ]

    inside = Counter()
    outside = Counter()
    outside_names = Counter()
    outside_rows = []
    text_breaches = []
    fingerprints = 0
    cost_figures = 0
    messages = 0
    stage_labels = 0
    for row in mine:
        names = {n for n in (row["from_name"], row["to_name"]) if n}
        op = row["operation"] or "unrecorded"
        if op == "adopt_pending_projection":
            # A projection adoption moves a source between stage labels, so its
            # from/to values name stages rather than names.
            stage_labels += len(names)
            continue
        for name in names:
            if FINGERPRINT.fullmatch(name):
                fingerprints += 1
                continue
            if COST_FIGURE.fullmatch(name):
                cost_figures += 1
                continue
            if MESSAGE.fullmatch(name):
                messages += 1
                continue
            if name in cohort_names:
                inside[name] += 1
            else:
                outside_names[name] += 1
                outside[name] += 1
                outside_rows.append(
                    {
                        "name": name,
                        "operation": op,
                        "reason": row["reason"],
                        "at": row["at"],
                    }
                )
        if op in TEXT_OPERATIONS and not names <= cohort_names:
            text_breaches.append(
                {
                    "id": row["id"],
                    "operation": op,
                    "names": sorted(names),
                    "at": row["at"],
                }
            )

    operations = Counter()
    for row in mine:
        operations[row["operation"] or "unrecorded"] += 1

    out = {
        "cohort_size": len(record["sources"]),
        "cohort_names": len(cohort_names),
        "runs": sorted(runs),
        "since": args.since,
        "mine": {
            "rows": len(mine),
            "by_operation": dict(sorted(operations.items())),
            "cohort_names_touched": len(inside),
            "outside_names_touched": len(outside_names),
            "outside_events": sum(outside.values()),
            "fingerprint_events": fingerprints,
            "cost_figure_events": cost_figures,
            "message_events": messages,
            "stage_label_events": stage_labels,
        },
        "outside": {
            "names": dict(outside_names.most_common()),
            "events": len(outside_rows),
            "rows": outside_rows,
            "text_changes": len(text_breaches),
            "text_change_rows": text_breaches,
        },
        "unattributed": {
            "text_change_rows_in_window": len(unattributed),
            "note": (
                "changes recorded with no run id since the pilot began; they "
                "belong to concurrent sessions and are excluded from every "
                "attributed count above"
            ),
        },
        "cohort_paths": len(cohort_paths),
        "ok": not text_breaches,
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(
        f"{out['mine']['rows']} rows, {out['outside']['text_changes']} "
        f"text-changing rows outside the cohort, "
        f"{len(outside_names)} outside names touched "
        f"({fingerprints} fingerprint events, {cost_figures} cost figures, "
        f"{messages} refusal messages, {stage_labels} stage labels)"
    )


if __name__ == "__main__":
    main()