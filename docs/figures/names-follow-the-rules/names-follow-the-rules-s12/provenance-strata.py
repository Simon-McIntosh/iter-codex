"""Draw the frozen detector's score by provenance, on each sample.

Stratum A is a pair whose two names are both produced by a live DD source,
stratum B one produced name, stratum C neither. Precision and recall come from
the cleaned labels, each with Wilson's 95% interval. A stratum whose true
duplicates number in single digits cannot support a precision estimate, and its
interval is drawn wide so the figure says so rather than reading as perfect.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from study import (
    CANVAS,
    CONTRAST,
    PRECISION_BAR,
    REFERENCE,
    SAMPLES,
    SUBJECT,
    export,
    use_style,
)

DATA = Path(
    "/home/ITER/mcintos/.config/reckon/crew/runs/"
    "r-20261208T000657585479-names-follow-the-rules-s12/work/strata.json"
)
OUT = Path(__file__).with_suffix(".svg")

STRATA = ("A", "B", "C")

use_style()

block = json.loads(DATA.read_text())["samples"]

figure, axes = plt.subplots(1, 3, figsize=CANVAS, sharey=True)
figure.subplots_adjust(bottom=0.16, top=0.82, wspace=0.12, left=0.07, right=0.98)

offset = 0.13
for axis, (key, title) in zip(axes, SAMPLES, strict=True):
    row = block[key]
    axis.axhline(PRECISION_BAR, color=REFERENCE, linewidth=1.2, linestyle=":", zorder=1)
    for index, stratum in enumerate(STRATA):
        cell = row["by_stratum"][stratum]["cleaned"]
        if cell["precision"] is not None:
            low, high = cell["precision_wilson"]
            axis.errorbar(
                index - offset,
                cell["precision"],
                yerr=[[cell["precision"] - low], [high - cell["precision"]]],
                fmt="o",
                color=SUBJECT,
                markersize=9,
                capsize=4,
                linewidth=2.0,
                zorder=4,
            )
        if cell["recall"] is not None:
            low, high = cell["recall_wilson"]
            axis.errorbar(
                index + offset,
                cell["recall"],
                yerr=[[cell["recall"] - low], [high - cell["recall"]]],
                fmt="s",
                color=CONTRAST,
                markersize=9,
                capsize=4,
                linewidth=2.0,
                zorder=4,
            )
        axis.annotate(
            f"{cell['tp']} found",
            (index, 1.045),
            ha="center",
            va="bottom",
            color="#444444",
            fontsize=14,
            annotation_clip=False,
        )
    axis.set_xticks(range(len(STRATA)))
    axis.set_xticklabels([f"{s}\n{row['counts'][s]} pairs" for s in STRATA])
    axis.set_xlim(-0.55, 2.55)
    axis.set_ylim(-0.06, 1.10)
    axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_title(title, fontsize=16, pad=34)
    axis.set_xlabel("provenance stratum")

axes[0].set_ylabel("score against cleaned labels")
axes[0].plot([], [], "o", color=SUBJECT, markersize=9, label="precision")
axes[0].plot([], [], "s", color=CONTRAST, markersize=9, label="recall")
axes[0].legend(frameon=False, loc="lower left", fontsize=14)

export(figure, OUT)
