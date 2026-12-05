"""Coverage of JT-60SA graph signals and declared units per database.

Reads the census JSON beside this script and writes one checked SVG through the
repository's shared figure style, so the layout checks and the slide size are
the ones every other JT-60SA figure uses.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from iter_codex.plotting.style import (
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "jt60sa-discovery-completion-s51-coverage.json"
OUT = (
    Path(__file__).resolve().parents[3]
    / "figures"
    / "jt60sa-discovery-completion"
    / "jt60sa-discovery-completion-s51"
    / "signal-coverage.svg"
)

LABELS = {
    "edas": "EDDB",
    "UDDB": "UDDB",
    "LCDB": "LCDB",
    "EQDB": "EQDB records",
    "G-EQDSK": "G-EQDSK fields",
}
ORDER = ["edas", "UDDB", "LCDB", "EQDB", "G-EQDSK"]


def main() -> None:
    rows = json.loads(DATA.read_text())["coverage"]
    by_database = {row["database"]: row for row in rows}

    use_style()
    fig, ax = plt.subplots(figsize=CANVAS)
    positions = list(range(len(ORDER)))[::-1]
    signals = [by_database[name]["signals"] for name in ORDER]
    units = [by_database[name]["with_unit"] for name in ORDER]

    ax.barh(
        [p + 0.18 for p in positions],
        signals,
        height=0.34,
        color=REFERENCE,
        label="signals in graph",
        zorder=2,
    )
    ax.barh(
        [p - 0.18 for p in positions],
        units,
        height=0.34,
        color=SUBJECT,
        label="with a declared unit",
        zorder=3,
    )

    for position, value in zip([p + 0.18 for p in positions], signals, strict=True):
        ax.text(value * 1.35, position, f"{value:,}", va="center", fontsize=14)
    for position, value in zip([p - 0.18 for p in positions], units, strict=True):
        ax.text(
            max(value, 1) * 1.35,
            position,
            f"{value:,}",
            va="center",
            fontsize=14,
            color=SUBJECT,
        )

    ax.set_xscale("log")
    ax.set_xlim(1, 30000)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.minorticks_off()
    ax.set_yticks(positions)
    ax.set_yticklabels([LABELS[name] for name in ORDER], fontsize=14)
    ax.set_xlabel("count [-] (log scale)", fontsize=16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=14, loc="lower right")
    fig.tight_layout()

    receipt = save_figure(fig, OUT)
    print(f"{receipt['path']} {receipt['bytes']} bytes {receipt.get('declared_cm')}")


if __name__ == "__main__":
    main()
