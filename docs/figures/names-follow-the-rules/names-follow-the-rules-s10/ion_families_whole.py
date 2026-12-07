"""Draw the ion-family record: bare members before and after, per species.

Reads the measured record beside the evidence fragment and writes one figure
under this directory: a dumbbell of bare members per family, and the total
bare-member population split into what this node renamed and what a blocking
member keeps.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import CANVAS, REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).parent
RECORD = (
    HERE.parents[2]
    / "evidence/fragments/names-follow-the-rules/ion-families-whole.json"
)


def draw(record: dict, out: Path) -> dict:
    use_style()
    families = sorted(record["families"], key=lambda f: (not f["whole"], f["species"]))
    labels = [f["species"].replace("_", " ") for f in families]
    before = [len(f["bare_before"]) for f in families]
    after = [len(f["bare_after"]) for f in families]
    rows = range(len(families))

    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [2.1, 1.0], "wspace": 0.32}
    )

    for row in rows:
        left.plot(
            [before[row], after[row]],
            [row, row],
            color=REFERENCE,
            lw=1.2,
            zorder=1,
            solid_capstyle="round",
        )
    left.scatter(
        before,
        rows,
        s=150,
        facecolors="none",
        edgecolors=REFERENCE,
        linewidths=1.4,
        zorder=2,
        label="before",
    )
    left.scatter(after, rows, s=36, color=SUBJECT, zorder=3, label="after")

    left.set_yticks(list(rows))
    left.set_yticklabels(labels)
    left.set_xlabel("bare members in the family")
    left.set_xlim(-0.35, 5.1)
    left.set_xticks([0, 1, 2, 3, 4])
    left.invert_yaxis()
    for row in rows:
        if after[row]:
            left.text(
                after[row] + 0.18, row, str(after[row]), va="center", color=SUBJECT
            )

    totals = {
        "before": sum(before),
        "after": sum(after),
        "remaining": sum(len(f["bare_after"]) for f in families if not f["whole"]),
    }
    removed = totals["before"] - totals["remaining"]
    categories = ["before", "after"]
    right.barh(
        categories,
        [totals["before"], totals["after"]],
        color=[REFERENCE, SUBJECT],
        height=0.42,
    )
    right.set_xlabel("bare members, all families")
    right.set_xlim(0, totals["before"] * 1.22)
    right.text(totals["before"] + 0.4, 0, str(totals["before"]), va="center")
    right.text(totals["after"] + 0.4, 1, str(totals["after"]), va="center")
    right.set_xticks([0, 5, 10, 15, 20])

    figure.legend(
        loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02)
    )
    figure.subplots_adjust(left=0.19, right=0.98, top=0.97, bottom=0.17)
    receipt = save_figure(figure, out)
    plt.close(figure)
    return {"receipt": receipt, "totals": totals, "removed": removed}


def main() -> int:
    record = json.loads(RECORD.read_text())
    result = draw(record, HERE / "ion_families_whole.svg")
    print(json.dumps({"totals": result["totals"], "removed": result["removed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
