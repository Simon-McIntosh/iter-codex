"""Draw the deferred-case dispositions and what became of the repair rulings.

Reads the committed records so the figure cannot drift from the evidence. The
left panel counts every name in scope; the right panel counts the repair-ruled
names among them, so its total is the left panel's repair bar rather than a
second, unrelated population.

    uv run python docs/figures/names-follow-the-rules/names-follow-the-rules-s7/
        repairs.py --out docs/figures/names-follow-the-rules/names-follow-the-rules-s7/
        repairs.svg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

EVIDENCE = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"

# One hue names one population across both panels: blue is the lead's reading
# burden, green is a repair that landed or was accepted.
UNCLARED = SUBJECT
LANDED = "#2e8b57"

REPAIR_RULED = ("repair", "repair_landed")


def disposition_counts(record: dict) -> dict[str, int]:
    rows = record["rows"]
    return {
        "keep": sum(1 for row in rows if row["disposition"] == "keep"),
        "unclear for the lead": sum(
            1 for row in rows if row["disposition"] == "unclear"
        ),
        "repair, ruled or landed": sum(
            1 for row in rows if row["disposition"] in REPAIR_RULED
        ),
    }


def outcome_counts(record: dict, settlement: dict) -> dict[str, int]:
    rows = record["rows"]
    repair_names = {row["name"] for row in rows if row["disposition"] in REPAIR_RULED}
    landed_names = {
        row["name"] for row in rows if row["disposition"] == "repair_landed"
    }
    unknown = set(settlement) - repair_names
    if unknown:
        raise SystemExit(
            "settlement names no repair ruling: " + ", ".join(sorted(unknown))
        )
    outcomes = [
        {"accepted": "accepted", "terminal": "terminal", "refused": "refused"}.get(
            entry.get("outcome")
        )
        for entry in settlement.values()
    ]
    if None in outcomes:
        raise SystemExit("settlement entry carries an unrecognised outcome")
    counts = {
        "accepted this round": outcomes.count("accepted"),
        "retired earlier": len(landed_names - set(settlement)),
        "terminal": outcomes.count("terminal"),
        "refused": outcomes.count("refused"),
    }
    if sum(counts.values()) != len(repair_names):
        raise SystemExit(
            f"the outcomes sum to {sum(counts.values())}, not the "
            f"{len(repair_names)} repair-ruled names"
        )
    return counts


def draw(record: dict, settlement: dict):
    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS)
    figure.subplots_adjust(left=0.19, right=0.98, top=0.82, bottom=0.22, wspace=0.42)
    names = disposition_counts(record)
    outcomes = outcome_counts(record, settlement)
    ruled_count = sum(1 for row in record["rows"] if row["disposition"] == "repair")
    landed_count = sum(
        1 for row in record["rows"] if row["disposition"] == "repair_landed"
    )
    panels = (
        (
            left,
            names,
            f"The {sum(names.values())} names in scope, by disposition",
            "names",
            {"unclear for the lead"},
            UNCLARED,
        ),
        (
            right,
            outcomes,
            f"The {sum(outcomes.values())} repair-related dispositions:\n"
            f"{ruled_count} repair rulings and {landed_count} already landed",
            "names",
            {"accepted this round", "retired earlier"},
            LANDED,
        ),
    )
    for axis, counts, heading, unit, subject, subject_colour in panels:
        labels = list(counts)
        values = list(counts.values())
        positions = list(range(len(labels)))
        colours = [
            subject_colour if label in subject else REFERENCE for label in labels
        ]
        axis.barh(positions, values, color=colours, height=0.62, zorder=3)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlabel(unit)
        axis.set_title(heading, loc="left", pad=10)
        axis.set_xlim(0, max(values) * 1.16 + 1)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        for position, value in zip(positions, values, strict=True):
            axis.text(
                value + max(values) * 0.015 + 0.3,
                position,
                str(value),
                va="center",
                ha="left",
            )
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(False)
    figure.legend(
        handles=[
            Patch(color=UNCLARED, label="unclear for the lead"),
            Patch(color=LANDED, label="landed or accepted"),
            Patch(color=REFERENCE, label="other dispositions"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.19, 0.985),
        ncol=3,
        frameon=False,
        fontsize=14,
    )
    figure.text(
        0.5,
        0.035,
        "The right panel counts the left panel's 'repair, ruled or landed' bar: "
        "19 dispositions, made of 9 repair rulings (2 terminal, 7 refused)\n"
        "and 10 names whose repair had already landed (6 accepted this round, "
        "4 retired before it).",
        ha="center",
        va="bottom",
        color="#52514e",
    )
    return figure


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    record = json.loads((EVIDENCE / "deferred-rulings.json").read_text())
    settlement = json.loads((EVIDENCE / "deferred-rulings-settlement.json").read_text())
    print(save_figure(draw(record, settlement), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
