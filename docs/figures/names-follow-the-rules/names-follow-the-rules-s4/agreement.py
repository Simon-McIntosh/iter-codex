"""Draw the re-reading: reader agreement with the blind hand read, and where it differs.

Reads the committed report so the solution cannot drift from it.

    uv run python docs/figures/names-follow-the-rules/nftr-catalog-rereading/
        agreement.py --report <catalog-rereading.json> --out <figure.svg>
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


def disagreement_classes(sample: dict) -> list[tuple[str, int]]:
    """Group disagreements by what each side decided."""
    classes: dict[tuple[str, str], int] = {}
    for row in sample["rows"]:
        if row["agree"]:
            continue
        classes[(row["coordinator"], row["reader"])] = (
            classes.get((row["coordinator"], row["reader"]), 0) + 1
        )
    titles = {
        ("breaks_a_rule", "conforms"): "hand breaks, reader conforms",
        ("edge_case", "conforms"): "hand edge case, reader conforms",
        ("conforms", "breaks_a_rule"): "hand conforms, reader breaks",
        ("conforms", "edge_case"): "hand conforms, reader edge case",
        ("edge_case", "breaks_a_rule"): "hand edge case, reader breaks a rule",
        ("breaks_a_rule", "edge_case"): "hand breaks, reader edge case",
    }
    return sorted(
        (
            (titles.get(key, f"{key[0]} to {key[1]}"), value)
            for key, value in classes.items()
        ),
        key=lambda item: -item[1],
    )


def draw(report: dict):
    use_style()
    sample = report["hand_sample"]
    figure, (left, right) = plt.subplots(
        1, 2, figsize=CANVAS, gridspec_kw={"width_ratios": [1, 1.4]}
    )
    figure.subplots_adjust(left=0.11, right=0.97, wspace=0.62)

    agreement = sample["agreement"]
    total = sample["total"]
    floor = sample["minimum_agreement"]
    low, high = sample["wilson_95"]
    left.errorbar(
        [agreement],
        [0],
        xerr=[[agreement - low * total], [high * total - agreement]],
        fmt="o",
        markersize=9,
        color=SUBJECT,
        capsize=8,
        elinewidth=2.4,
    )
    left.axvline(floor, color=REFERENCE, linestyle=":", linewidth=1.2)
    left.annotate(
        f"gate {floor}",
        (floor, -0.32),
        xytext=(6, 0),
        textcoords="offset points",
        color=REFERENCE,
        fontsize=14,
    )
    left.annotate(
        f"{agreement}/{total}",
        (agreement, -0.32),
        xytext=(-4, 0),
        textcoords="offset points",
        ha="right",
        fontsize=14,
    )
    left.set_yticks([0], ["agreement"])
    left.set_ylim(-0.55, 0.3)
    left.set_xlim(0, total)
    left.set_xlabel("names of 100")
    left.xaxis.set_minor_locator(NullLocator())

    classes = disagreement_classes(sample)
    labels = [title for title, _ in classes]
    values = [value for _, value in classes]
    ys = list(range(len(labels)))
    bars = right.barh(ys, values, height=0.5, color=SUBJECT)
    right.set_yticks(ys, labels)
    right.invert_yaxis()
    right.set_xlim(0, max(values) * 1.22)
    right.set_xticks([0, 5, 10, 15, 20])
    right.set_xlabel("names")
    right.xaxis.set_minor_locator(NullLocator())
    for item, value in zip(bars, values, strict=True):
        right.annotate(
            str(value),
            (item.get_width(), item.get_y() + item.get_height() / 2),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=14,
        )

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
