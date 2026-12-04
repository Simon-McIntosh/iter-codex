"""Recompute the composition-form record from the evidence committed beside it.

Every figure the evidence page reports is derived here again from the files
that stand as its record: the draw and each drawn path's disposition, the
candidate pools with the reader cost of each candidate, the shuffled blind
packet, the first blind reading, and the four forms' break counts, Wilson
intervals and paired differences. The page's own tables are parsed as well, so
a number edited into the document without its recomputation fails.

Exit status 0 means the record holds. Exit status 1 names each figure that does
not, and nothing else is reported as checked.

Run it from the repository root:

    UV_PROJECT_ENVIRONMENT=<main checkout>/.venv PYTHONPATH=$PWD \
      uv run --no-sync python \
      docs/figures/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s17/check-composition-form-record.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from iter_codex.discovery.base.evaluation import bootstrap_interval, cohen_kappa
from iter_codex.standard_names.benchmark import wilson_interval

NODE = "decision-reading-lifts-sn-quality-s17"
PLAN = "decision-reading-lifts-sn-quality"
FRAGMENTS = (
    Path(__file__).resolve().parents[4] / "docs" / "evidence" / "fragments" / PLAN
)

FORMS = ("current", "select", "seeded", "control")
# Names the page uses for each form, in the order its tables list them.
FORM_LABELS = {
    "current": "current single composition",
    "select": "keep the lowest reader probability",
    "seeded": "seeded pick from the same candidates",
    "control": "keep the highest reader probability",
}

failures: list[str] = []


def expect(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def table_rows(html: str, table_id: str) -> list[list[str]]:
    """The data cells of a table, one row per <tr>, tags stripped."""
    block = re.search(rf'<table id="{re.escape(table_id)}".*?</table>', html, re.S)
    if block is None:
        return []
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", block.group(0), re.S):
        cells = [
            re.sub(r"<[^>]+>", "", cell).strip()
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        if cells:
            rows.append(cells)
    return rows


def paired(select: list[int], other: list[int]) -> dict[str, Any]:
    """The paired difference and its bootstrap interval, as the record computes it."""
    draw = bootstrap_interval(
        [index % 2 for index in range(len(select))],
        [float(value) for value in select],
        scores_b=[float(value) for value in other],
        copy_groups=list(range(len(select))),
        n_resamples=2000,
        seed=20261207,
        statistic=lambda _labels, scores: float(np.mean(scores)),
    )
    return {
        "difference": round(float(np.mean(select)) - float(np.mean(other)), 4),
        "interval": [round(draw["lower"], 4), round(draw["upper"], 4)],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--html",
        type=Path,
        default=FRAGMENTS / f"{NODE}.html",
        help="the record to check; defaults to the committed page",
    )
    args = parser.parse_args()
    batch = read(FRAGMENTS / f"{NODE}-batch.json")
    selection = read(FRAGMENTS / f"{NODE}-selection.json")
    packet = read(FRAGMENTS / f"{NODE}-packet.json")
    reading = read(FRAGMENTS / f"{NODE}-reading-a.json")
    descriptive = read(FRAGMENTS / f"{NODE}-descriptive.json")
    record = read(FRAGMENTS / f"{NODE}.json")
    html = args.html.read_text()

    # The draw: every drawn path carries a disposition, and the paths that
    # reach a form are the ones the selection record holds.
    expect(batch["draw_size"] >= 100, "the draw is below the 100 paths the plan needs")
    expect(
        len(batch["paths"]) == batch["draw_size"],
        f"the batch records {len(batch['paths'])} drawn paths, not {batch['draw_size']}",
    )
    qualified = sum(
        1 for p in batch["paths"].values() if p["disposition"] == "qualifies"
    )
    with_form = sum(1 for d in selection["dispositions"].values() if d == "qualifies")
    declined = sum(
        1 for d in selection["dispositions"].values() if d == "dropped_by_composition"
    )
    expect(
        qualified == with_form + declined,
        f"{qualified} paths qualified but {with_form} carry a form and {declined} "
        "are recorded as declined",
    )
    expect(
        len(selection["paths"]) == with_form,
        f"{len(selection['paths'])} paths carry a form but the dispositions say {with_form}",
    )
    expect(
        len(selection["paths"]) == record["paths_with_a_form"],
        "the node record's paths_with_a_form disagrees with the selection record",
    )

    # The pool and the packet: 250 distinct names means 250 distinct items.
    labels: dict[str, int] = {}
    for row in reading["items"]:
        if row["label"] is None:
            continue
        labels[row["id"]] = int(row["label"])
    expect(
        len(packet["items"]) == len({item["id"] for item in packet["items"]}),
        "the packet repeats an item id",
    )
    contents = {
        (item["name"], item["unit"], item["definition"], tuple(item["sources"]))
        for item in packet["items"]
    }
    expect(
        len(contents) == len(packet["items"]),
        "the packet repeats a candidate that differs in nothing, so de-duplication missed one",
    )
    # The page states how many items carry a name string of their own and how
    # the rest group. Both are recomputed here so the sentence cannot drift.
    counts = Counter(item["name"] for item in packet["items"])
    unique_items = sum(1 for name in counts if counts[name] == 1)
    sizes = sorted(count for count in counts.values() if count > 1)
    expect(
        unique_items + sum(sizes) == len(packet["items"]),
        "the packet's name-string groups do not cover its items",
    )
    grouping = (
        f"{unique_items} of the {len(packet['items'])} carry a name string no other "
        f"item carries; the remaining {len(packet['items']) - unique_items} fall into "
        f"{len(sizes)} groups of {sizes[0]} to {sizes[-1]} that share a name string but "
        "differ in unit, definition or sources, so de-duplication keeps them apart as "
        "separate items."
    )
    expect(
        grouping in " ".join(html.split()),
        "the page's account of the packet's name strings does not match the packet: "
        + grouping,
    )
    expect(
        packet["items_sha256"] == reading["packet_sha256"],
        "the first reading was taken on a packet whose digest differs",
    )
    expect(
        len(reading["items"]) == len(packet["items"]),
        "the first reading does not cover every packet item",
    )
    expect(
        sum(1 for value in labels.values() if value == 1)
        == descriptive["reader_a_flagged"],
        "the first reading's flagged count disagrees with the record",
    )

    # The four forms, recomputed from each path's item id and the reading.
    paths = selection["paths"]
    breaks: dict[str, int] = {}
    vectors: dict[str, list[int]] = {}
    for form in FORMS:
        vector = [
            1 if labels.get(path["item_ids"].get(form)) == 1 else 0 for path in paths
        ]
        vectors[form] = vector
        breaks[form] = sum(vector)
    expect(
        all(path["item_ids"].get(form) for path in paths for form in FORMS),
        "a path carries no packet item for one of the four forms",
    )

    total = len(paths)
    for form in FORMS:
        stated = descriptive["forms"][form]
        expect(
            breaks[form] == stated["breaks"],
            f"{form}: {breaks[form]} breaks recomputed, record states {stated['breaks']}",
        )
        low, high = wilson_interval(breaks[form], total)
        expect(
            [round(low, 4), round(high, 4)] == stated["wilson"],
            f"{form}: Wilson interval {low:.4f}-{high:.4f} does not match the record",
        )
        expect(
            round(breaks[form] / total, 4) == stated["break_rate"],
            f"{form}: break rate disagrees with the record",
        )

    comparisons = {
        "select_minus_current": paired(vectors["select"], vectors["current"]),
        "select_minus_seeded": paired(vectors["select"], vectors["seeded"]),
    }
    for key, computed in comparisons.items():
        stated = descriptive["comparisons"][key]
        expect(
            computed["difference"] == stated["difference"],
            f"{key}: difference {computed['difference']} does not match {stated['difference']}",
        )
        expect(
            computed["interval"] == stated["interval"],
            f"{key}: interval {computed['interval']} does not match {stated['interval']}",
        )

    # The negative control: keeping the highest probability is not better.
    expect(
        breaks["control"] >= breaks["current"],
        "the negative control breaks fewer paths than the current form, so its condition fails",
    )
    # The adoption rule, as the record reads it.
    favouring = [
        comparisons["select_minus_current"]["interval"][1] < 0,
        comparisons["select_minus_seeded"]["interval"][1] < 0,
    ]
    expect(
        record["adoption"]["adopted"] is False or all(favouring),
        "the adoption decision contradicts the intervals",
    )
    expect(
        record["labels_reliable"] is False,
        "the record claims reliable labels, but only one reading exists",
    )

    # The agreement table: kappa recomputes from its four counts alone.
    agreement = table_rows(html, f"{NODE}-agreement")
    if len(agreement) != 2 or any(len(row) != 3 for row in agreement):
        failures.append(
            "the agreement table is missing or is not the two-by-two it records"
        )
    else:
        cells = [int(cell) for row in agreement for cell in row[1:]]
        table = {
            "items_read_twice": sum(cells),
            "agree": cells[0] + cells[3],
            "disagree": cells[1] + cells[2],
        }
        stated = descriptive["agreement_a_vs_draft"]
        expect(
            table["items_read_twice"] == stated["items_read_twice"],
            "the agreement table covers a different number of items",
        )
        expect(
            table["agree"] == stated["agree"]
            and table["disagree"] == stated["disagree"],
            "the agreement table's counts disagree with the record",
        )
        kappa = cohen_kappa(
            [1] * cells[0] + [1] * cells[1] + [0] * cells[2] + [0] * cells[3],
            [1] * cells[0] + [0] * cells[1] + [1] * cells[2] + [0] * cells[3],
        )
        expect(
            round(float(kappa), 4) == stated["kappa"],
            f"kappa recomputed from the table is {kappa:.4f}, the record states {stated['kappa']}",
        )

    # The per-accepted-name spend, recomputed from the candidate costs.
    pass_cost = round(
        sum(
            float(candidate.get("cost") or 0.0)
            for path in paths
            for candidate in path.get("pool") or []
        ),
        6,
    )
    needs_ranking = {"current": False, "select": True, "seeded": False, "control": True}
    spend_rows = table_rows(html, f"{NODE}-spend-per-accepted")
    expect(
        len(spend_rows) == len(FORMS),
        "the per-accepted-name table does not carry one row per form",
    )
    for row in spend_rows:
        if len(row) != 4:
            failures.append(f"malformed per-accepted-name row: {row}")
            continue
        label, accepted, spend, per_name = row
        form = next(
            (key for key, name in FORM_LABELS.items() if name == label),
            None,
        )
        if form is None:
            failures.append(f"per-accepted-name row names an unknown form: {label} |")
            continue
        accepted_here = total - breaks[form]
        expect(
            int(accepted) == accepted_here,
            f"{form}: {accepted_here} accepted names recomputed, page states {accepted}",
        )
        spend_here = pass_cost if needs_ranking[form] else 0.0
        expect(
            float(spend) == round(spend_here, 4),
            f"{form}: reader spend {spend_here:.4f} does not match the page's {spend}",
        )
        per_here = spend_here / accepted_here
        expect(
            float(per_name) == round(per_here, 6),
            f"{form}: {per_here:.6f} per accepted name, page states {per_name}",
        )

    # The page points at the check and at the step that closes the open gate.
    expect(
        "check-composition-form-record.py" in html,
        "the record does not name the check that reproduces its figures",
    )
    expect(
        f"{NODE}-reading-b.json" in html,
        "the record does not name the second reading a closed gate needs",
    )

    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
        return 1
    print(
        f"OK {total} paths, breaks "
        + ", ".join(f"{form} {breaks[form]}" for form in FORMS)
        + f"; selection pass {pass_cost:.6f} USD over "
        f"{sum(len(path.get('pool') or []) for path in paths)} candidates"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
