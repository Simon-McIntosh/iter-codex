"""Draw what the repeated pilot measured, from its own records.

Three panels: the end state of the cohort's sources, the accepted share beside
the first pilot's with its 95% Wilson interval, and the difference between the
two shares with the Newcombe interval the comparison script computes. Every
number is read from a record another script owns, so the figure cannot drift
from the measurements it illustrates.

    pilot-repeated-results-figure.py --out <svg> [--png <path>]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

FRAGMENTS = Path(__file__).resolve().parent

SUBJECT = "#2a6fb0"
POPULATION = "#929292"
NEUTRAL = "#2b2b2b"
LIMIT = "#929292"


def load_owner(name: str):
    spec = importlib.util.spec_from_file_location(
        "_results_" + name.replace("-", "_"), FRAGMENTS / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_record(path: Path) -> dict:
    return json.loads(path.read_text())


def draw(svg: Path, png: Path | None) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # loaded by path: matplotlib's config directory is not writable under the
    # fence, so a style name would not resolve
    from iter_codex.plotting.style import BASE_STYLE

    plt.style.use(BASE_STYLE)

    outcomes = read_record(FRAGMENTS / "pilot-repeated-outcomes.json")
    compare = read_record(FRAGMENTS / "pilot-repeated-compare.json")
    score = read_record(FRAGMENTS / "pilot-repeated-score.json")

    counts: dict[str, int] = outcomes["outcomes"]
    total = outcomes["cohort_size"]
    order = sorted(counts, key=lambda name: counts[name])
    heights = [counts[name] / total * 100 for name in order]

    fig = plt.figure(figsize=(14, 7.2))
    grid = fig.add_gridspec(
        1, 3, width_ratios=(1.5, 0.8, 0.95), wspace=0.55, left=0.30, right=0.97
    )
    labels = []

    ax = fig.add_subplot(grid[0, 0])
    colours = [
        SUBJECT if name == "accepted_name_and_documentation" else POPULATION
        for name in order
    ]
    ax.barh(range(len(order)), heights, color=colours, height=0.72, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([name.replace("_", " ") for name in order])
    ax.set_xlabel("share of the cohort [%]")
    ax.set_xlim(0, max(heights) * 1.18)
    ax.set_xticks([t for t in (0, 10, 20, 30) if t <= max(heights) * 1.18])
    for row, (name, height) in enumerate(zip(order, heights, strict=True)):
        if name == "accepted_name_and_documentation":
            labels.append(
                ax.annotate(
                    f"{counts[name]}",
                    (height, row),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    color=SUBJECT,
                )
            )

    ax = fig.add_subplot(grid[0, 1])
    rows = [
        ("first pilot", compare["baseline"], POPULATION),
        ("this pilot", compare["repeated"], SUBJECT),
    ]
    for row, (label, share, colour) in enumerate(rows):
        low, high = share["wilson95"]
        ax.plot(
            [100 * low, 100 * high], [row, row], color=colour, linewidth=2.6, zorder=3
        )
        ax.scatter([100 * share["share"]], [row], s=70, color=colour, zorder=4)
        labels.append(
            ax.annotate(
                label,
                (100 * high, row),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                color=colour,
            )
        )
    ax.set_yticks([])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("accepted share [%]")
    ax.set_xlim(0, 38)
    ax.set_xticks([0, 10, 20, 30])

    ax = fig.add_subplot(grid[0, 2])
    difference = compare["difference"]
    low, high = difference["newcombe95"]
    ax.plot([100 * low, 100 * high], [0, 0], color=SUBJECT, linewidth=2.6, zorder=3)
    ax.scatter([100 * difference["point"]], [0], s=70, color=SUBJECT, zorder=4)
    ax.axvline(0, color=LIMIT, linewidth=1.2, linestyle=":", zorder=2)
    labels.append(
        ax.annotate(
            "no change",
            (0, 0.42),
            xytext=(3, 0),
            textcoords="offset points",
            va="bottom",
            color=LIMIT,
        )
    )
    labels.append(
        ax.annotate(
            f"+{100 * difference['point']:.1f} points",
            (100 * difference["point"], 0),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=SUBJECT,
        )
    )
    ax.set_yticks([])
    ax.set_ylim(-0.6, 0.9)
    ax.set_xlabel("difference [points]")
    hi = max(100 * high + 2, 4)
    ax.set_xlim(-2, hi)
    ax.set_xticks([t for t in (0, 10, 20, 30) if t <= hi])

    saver = load_owner("pilot-figure")
    checks = saver.figure_checks(fig, labels, {})
    inches = (fig.get_size_inches()[0], fig.get_size_inches()[1])
    fig.savefig(svg, format="svg", bbox_inches=None)
    if png is not None:
        fig.savefig(png, format="png", dpi=200, bbox_inches=None)
    plt.close(fig)
    saver.declare_canvas_cm(svg, inches)
    return {
        "svg": str(svg),
        "png": str(png) if png else None,
        "outcomes": len(order),
        "both_defective_share": score["agreement"]["both_defective"]["share"],
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default=None)
    args = ap.parse_args()
    result = draw(Path(args.out), Path(args.png) if args.png else None)
    print(json.dumps(result, indent=1))
    checks = result["checks"]
    # figure_checks raises on any failure, so reaching here means every
    # counted defect is zero; the counts are printed rather than asserted.
    print(
        f"{checks['texts_checked']} texts checked, "
        f"{checks['outside_canvas'] + checks['overlapping_labels']} failed"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
