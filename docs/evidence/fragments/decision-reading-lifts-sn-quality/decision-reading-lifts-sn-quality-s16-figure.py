"""Render the review-scoring figure from the committed record.

The left panel shows the name arm's detection curves on the final holdout's
adjudicated labels: the measured reader's break probability against one minus
the chat review's overall score.  The right panel shows the docs arm's
reliability gate: each blind reader's flag rate on the planted documents and on
the natural documents, against the 80% recall floor and the 20% natural
ceiling.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from iter_codex.plotting.style import SUBJECT, save_figure, use_style  # noqa: E402

RECORD = Path(__file__).resolve().parent / "review-scoring.json"
FIGURE = (
    ROOT
    / "docs"
    / "figures"
    / "decision-reading-lifts-sn-quality"
    / "decision-reading-lifts-sn-quality-s16"
    / "review-scoring.svg"
)


def _curve(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    thresholds = np.unique(scores)
    false_alarms, hits = [], []
    for threshold in thresholds:
        flagged = scores >= threshold
        false_alarms.append(float(flagged[labels == 0].mean()))
        hits.append(float(flagged[labels == 1].mean()))
    return np.asarray(false_alarms), np.asarray(hits)


def main() -> int:
    record = json.loads(RECORD.read_text())
    use_style()

    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7.2))

    items = record["names"]["items"]
    labels = [row["label"] for row in items]
    reader_fa, reader_hits = _curve(
        labels, [row["reader_probability"] for row in items]
    )
    chat_fa, chat_hits = _curve(labels, [1.0 - row["chat_score"] for row in items])
    left.plot(
        reader_fa,
        reader_hits,
        color=SUBJECT,
        linewidth=3.0,
        zorder=3,
        label=f"measured reader  area {record['names']['area']['first_auc']:.3f}",
    )
    left.plot(
        chat_fa,
        chat_hits,
        color="#2b2b2b",
        linewidth=2.6,
        linestyle="--",
        zorder=2,
        label=f"chat review  area {record['names']['area']['second_auc']:.3f}",
    )
    left.plot(
        [0, 1],
        [0, 1],
        color="#929292",
        linewidth=1.2,
        linestyle=":",
        zorder=1,
        label="chance",
    )
    left.set_xlabel("share of conforming names flagged")
    left.set_ylabel("share of rule-breaking names flagged")
    left.set_xlim(0, 1)
    left.set_ylim(0, 1)
    left.legend(frameon=False, loc="lower right", fontsize=14)
    left.set_title("name reviews, 300 holdout names")

    reliability = record["docs_measurement"]["reliability"]["readers"]
    readers = list(reliability)
    x = np.arange(len(readers))
    readers_short = [reader.split("/")[1] for reader in readers]
    planted = [reliability[reader]["planted_flagged"]["rate"] for reader in readers]
    natural = [reliability[reader]["natural_flagged"]["rate"] for reader in readers]
    width = 0.32
    right.bar(x - width / 2, planted, width, color="#4d4d4d", label="planted flagged")
    right.bar(x + width / 2, natural, width, color="#929292", label="natural flagged")
    right.axhline(0.80, color=SUBJECT, linewidth=1.2, linestyle=":")
    right.axhline(0.20, color="#2b2b2b", linewidth=1.2, linestyle=":")
    right.set_xticks(x, readers_short)
    right.set_ylabel("share of documents flagged")
    right.set_ylim(0, 1)
    right.annotate(
        f"{planted[-1]:.2f}\nbelow the 0.80 floor",
        xy=(x[-1] - width / 2, planted[-1] + 0.02),
        ha="center",
        va="bottom",
        color="#b3261e",
        fontsize=13,
    )
    right.annotate(
        "80% planted floor",
        xy=(0.98, 0.82),
        xycoords="axes fraction",
        ha="right",
        color=SUBJECT,
        fontsize=14,
    )
    right.annotate(
        "20% ceiling",
        xy=(0.30, 0.22),
        xycoords="axes fraction",
        ha="left",
        va="bottom",
        color="#2b2b2b",
        fontsize=14,
    )
    right.legend(frameon=False, loc="upper center", fontsize=14)
    right.set_title("docs reviews, blind-reading reliability")

    save_figure(figure, FIGURE)
    print(FIGURE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
