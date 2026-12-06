"""Draw per-family coverage of the stored family sentence and family wording.

Reads the per-family table produced from the live graph and writes one slide
figure: the members of every family split by whether their stored description
is the family's one-line wording, beside the count of families whose every
member's documentation carries the sentence in the ruled position (after the
registry template's opening, before anything the name states for itself).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from iter_codex.plotting.style import REFERENCE, SUBJECT, save_figure, use_style

HERE = Path(__file__).resolve().parent
BREAKS = ("_due_to_", "_to_", "_at_", "_of_")


def wrap(name: str) -> str:
    """Break a family template onto two lines at the boundary nearest its middle."""
    best = None
    for sep in BREAKS:
        start = name.find(sep)
        while start != -1:
            offset = abs(start + len(sep) / 2 - len(name) / 2)
            if best is None or offset < best[0]:
                best = (offset, start, sep)
            start = name.find(sep, start + 1)
    if best is None:
        return name
    _, start, sep = best
    return name[:start] + "\n" + name[start + 1 :]


def draw(table: dict, path: Path) -> dict:
    families = sorted(
        table["families"],
        key=lambda f: (f["description_rendered"], f["family"]),
    )
    labels = [wrap(f["family"]) for f in families]
    carried = [f["description_rendered"] for f in families]
    absent = [f["member_count"] - f["description_rendered"] for f in families]

    use_style()
    figure, (left, right) = plt.subplots(
        1,
        2,
        figsize=(14, 12),
        gridspec_kw={"width_ratios": [2.2, 1.5], "wspace": 0.5},
    )

    y = range(len(families))
    left.barh(y, absent, height=0.78, color=REFERENCE, label="not the family wording")
    left.barh(
        y,
        carried,
        left=absent,
        height=0.78,
        color=SUBJECT,
        label="the family wording",
    )
    left.set_yticks(list(y), labels, fontsize=11)
    left.set_xlabel("members [count]")
    left.set_xlim(0, max(f["member_count"] for f in families) + 1)

    at_one = sum(
        1 for f in families if f["documentation_rendered"] == f["member_count"]
    )
    described = sum(
        1 for f in families if f["description_rendered"] == f["member_count"]
    )
    layers = [("documentation", at_one), ("description", described)]
    right.barh(
        [0, 1],
        [value for _, value in layers],
        height=0.55,
        color=[SUBJECT, SUBJECT],
    )
    for row, (_, value) in enumerate(layers):
        right.text(
            value + 0.5,
            row,
            f"{value}",
            va="center",
            ha="left",
            fontsize=14,
        )
    right.set_yticks([0, 1], [name for name, _ in layers], fontsize=13)
    right.set_xlabel("families [count]")
    right.set_xticks([0, 5, 10, 15, 20, 25])
    right.set_xlim(0, 27)

    for axis in (left, right):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    handles, names = left.get_legend_handles_labels()
    figure.legend(
        handles,
        names,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=14,
        handlelength=1.2,
        handleheight=0.9,
    )
    figure.subplots_adjust(left=0.33, right=0.985, top=0.90, bottom=0.07)
    return save_figure(
        figure,
        path,
        decoration=list(left.patches) + list(right.patches),
    )


if __name__ == "__main__":
    table = json.loads(Path(sys.argv[1]).read_text())
    receipt = draw(table, HERE / "family-wording-coverage.svg")
    print(json.dumps(receipt, indent=1))
