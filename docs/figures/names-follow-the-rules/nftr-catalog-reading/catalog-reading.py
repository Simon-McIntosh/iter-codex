"""Draw the catalog reading: counts by result and by rule.

Reads the committed report so the figure cannot drift from it.

    uv run python docs/figures/names-follow-the-rules/nftr-catalog-reading/
        catalog-reading.py --report <catalog-reading.json> --out <figure.svg>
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
from matplotlib.ticker import NullLocator  # noqa: E402

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

RESULTS = (
    ("conforms", "conforms"),
    ("breaks_a_rule", "breaks a rule"),
    ("edge_case", "edge case"),
)


def draw(report: dict):
    use_style()
    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1, 1.35]}
    )

    counts = report["counts_by_result"]
    labels = [title for _, title in RESULTS]
    values = [counts[key] for key, _ in RESULTS]
    y = range(len(labels))
    bars = left.barh(list(y), values, color=[SUBJECT, SUBJECT, REFERENCE], height=0.5)
    left.set_yticks(list(y), labels)
    left.invert_yaxis()
    left.set_xscale("log")
    left.set_xlim(1, max(values) * 4)
    left.set_xlabel("live names (log scale)")
    left.set_xticks([1, 10, 100, 1000])
    left.set_xticklabels(["1", "10", "100", "1000"])
    left.xaxis.set_minor_locator(NullLocator())
    for bar, value in zip(bars, values, strict=True):
        left.annotate(
            f"{value:,}",
            (bar.get_width(), bar.get_y() + bar.get_height() / 2),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=14,
        )

    by_rule = report["counts_by_rule"]
    rules = list(by_rule)
    breaking = [by_rule[rule]["breaking"] for rule in rules]
    edges = [by_rule[rule]["edge_case"] for rule in rules]
    ys = list(range(len(rules)))
    height = 0.36
    right.barh(
        [value - height / 2 for value in ys],
        breaking,
        height=height,
        color=SUBJECT,
        label="breaks",
    )
    right.barh(
        [value + height / 2 for value in ys],
        edges,
        height=height,
        color=REFERENCE,
        label="edge case",
    )
    right.set_yticks(ys, rules)
    right.invert_yaxis()
    right.set_xlabel("live names")
    span = max(breaking + edges + [1])
    right.set_xlim(0, span * 1.18)
    for value, total in zip(ys, breaking, strict=True):
        if total:
            right.annotate(
                str(total),
                (total, value - height / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=14,
            )
    for value, total in zip(ys, edges, strict=True):
        if total:
            right.annotate(
                str(total),
                (total, value + height / 2),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=14,
            )
    right.legend(loc="lower right", frameon=False)

    for axis in (left, right):
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    figure = draw(report)
    print(save_figure(figure, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
