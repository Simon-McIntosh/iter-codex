"""Draw the deferred-case dispositions and how the repair rulings settled.

Reads the committed records so the figure cannot drift from the evidence.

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
from matplotlib.ticker import MaxNLocator  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

EVIDENCE = REPO_ROOT / "docs/evidence/fragments/names-follow-the-rules"


def disposition_counts(record: dict) -> dict[str, int]:
    rows = record["rows"]
    return {
        "kept": sum(1 for row in rows if row["disposition"] == "keep"),
        "unclear for the lead": sum(
            1 for row in rows if row["disposition"] == "unclear"
        ),
        "repair ruled": sum(1 for row in rows if row["disposition"] == "repair"),
        "already landed": sum(
            1 for row in rows if row["disposition"] == "repair_landed"
        ),
    }


def settlement_counts(settlement: dict) -> dict[str, int]:
    counts = {"landed": 0, "terminal": 0, "refused": 0, "ceiling-blocked": 0}
    for entry in settlement.values():
        outcome = entry.get("outcome") if isinstance(entry, dict) else entry
        outcome = {"accepted": "landed"}.get(outcome, outcome)
        if outcome in counts:
            counts[outcome] += 1
    return counts


def draw(record: dict, settlement: dict):
    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS)
    settled = settlement_counts(settlement)
    panels = (
        (
            left,
            disposition_counts(record),
            f"Disposition of the {record['cases_ruled']} deferred names",
            "unclear for the lead",
        ),
        (
            right,
            settled,
            f"How this node's {sum(settled.values())} repair rulings settled",
            "landed",
        ),
    )
    for axis, counts, heading, subject in panels:
        labels = list(counts)
        values = list(counts.values())
        positions = list(range(len(labels)))
        colours = [SUBJECT if label == subject else REFERENCE for label in labels]
        axis.barh(positions, values, color=colours, height=0.62, zorder=3)
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlabel("cases")
        axis.set_title(heading, loc="left")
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
    figure.tight_layout()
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
