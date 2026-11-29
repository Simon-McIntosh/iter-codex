#!/usr/bin/env python3
"""Draw how many members each family of the equilibrium group has, by size band.

Bars are families per member-count band, split into the families the pass left consistent and
the families it flagged, both read from the committed evidence JSON so a drifting pass shows up as
a drifting figure. Bands keep the sixty small families legible beside the one very large family,
which a one-bar-per-family chart would flatten into nothing.

Run from the repository root; the SVG lands beside this script.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from iter_codex.plotting.style import save_figure, use_style  # noqa: E402

EVIDENCE = Path(
    "docs/evidence/fragments/sn-case-file-generation/family-consistency.json"
)
SVG = Path("docs/figures/sn-case-file-generation/family-consistency/family-sizes.svg")

POPULATION = "#929292"
FLAGGED = "#2e8b57"

BANDS: tuple[tuple[str, int, int], ...] = (
    ("1", 1, 1),
    ("2-3", 2, 3),
    ("4-6", 4, 6),
    ("7-10", 7, 10),
    ("11-20", 11, 20),
    ("21+", 21, 10**6),
)


def load() -> list[dict]:
    return json.loads(EVIDENCE.read_text())["families"]


def band_of(size: int) -> str:
    for label, low, high in BANDS:
        if low <= size <= high:
            return label
    raise ValueError(size)


def draw(families: list[dict], path: Path) -> None:
    use_style()
    consistent = np.zeros(len(BANDS))
    flagged = np.zeros(len(BANDS))
    labels = [label for label, _low, _high in BANDS]
    for family in families:
        index = labels.index(band_of(len(family["members_read"])))
        if family["flags"]:
            flagged[index] += 1
        else:
            consistent[index] += 1

    positions = np.arange(len(BANDS))
    figure, axes = plt.subplots(figsize=(14, 7.2), constrained_layout=True)
    axes.bar(
        positions,
        consistent,
        color=POPULATION,
        width=0.6,
        zorder=2,
        label=f"not flagged, {int(consistent.sum())}",
    )
    axes.bar(
        positions,
        flagged,
        bottom=consistent,
        color=FLAGGED,
        width=0.6,
        zorder=3,
        label=f"flagged, {int(flagged.sum())}",
    )
    for position, total in zip(positions, consistent + flagged, strict=True):
        axes.annotate(
            f"{int(total)}",
            xy=(position, total),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=14,
            color="#333333",
            zorder=4,
        )

    axes.set_xlabel("members in the family")
    axes.set_ylabel("families")
    axes.set_xticks(positions, labels)
    top = (consistent + flagged).max()
    axes.set_ylim(0, top * 1.25)
    axes.set_yticks(np.arange(0, top * 1.25, 5))
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.legend(frameon=False, loc="upper right", fontsize=14)

    save_figure(figure, path)
    plt.close(figure)


def main() -> int:
    draw(load(), SVG)
    print(SVG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
