"""Draw what the conventions establish for ITER's archive field codes.

The left panel counts the 259 code nodes by state, read before and after the
meanings moved onto cited definitions; the right panel counts the signals
carrying a code each convention defines against those no convention in the
census defines. A code keeps its node either way, so the left panel's total
does not move.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

from iter_codex.plotting import save_figure
from iter_codex.plotting.style import CANVAS, REFERENCE, SUBJECT, use_style

STATES = ["unestablished", "established", "conflicting"]
BEFORE = [225, 28, 6]
AFTER = [227, 26, 6]
COVERAGE = [
    ("plant-wide\nconvention", 3889),
    ("naming-utility\nworkbook", 2326),
    ("electrical-network\nconvention", 9193),
    ("no convention", 19558),
]


def main() -> None:
    use_style()
    figure, (left, right) = plt.subplots(1, 2, figsize=CANVAS, layout="constrained")
    positions = range(len(STATES))
    width = 0.36
    left.barh(
        [p + width / 2 for p in positions],
        BEFORE,
        height=width,
        color=REFERENCE,
        label="before",
    )
    left.barh(
        [p - width / 2 for p in positions],
        AFTER,
        height=width,
        color=SUBJECT,
        label="after",
    )
    left.set_yticks(list(positions), STATES)
    left.set_xlabel("field codes")
    left.set_xlim(0, 260)
    left.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    right.barh(
        range(len(COVERAGE)),
        [value for _, value in COVERAGE],
        color=[SUBJECT, SUBJECT, SUBJECT, REFERENCE],
        height=0.55,
    )
    right.set_yticks(range(len(COVERAGE)), [name for name, _ in COVERAGE])
    right.set_xlim(0, 24000)
    right.set_xticks([0, 5000, 10000, 15000, 20000])
    right.set_xlabel("signals carrying a code")
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    for axis in (left, right):
        axis.spines[["top", "bottom", "left", "right"]].set_visible(False)
        axis.tick_params(length=0)
        axis.invert_yaxis()

    for position, value in enumerate(AFTER):
        left.annotate(
            f"{value:,}", (value + 5, position - width / 2), va="center", fontsize=14
        )
    for position, value in enumerate(BEFORE):
        left.annotate(
            f"{value:,}",
            (value + 5, position + width / 2),
            va="center",
            fontsize=14,
            color=REFERENCE,
        )
    for position, (_, value) in enumerate(COVERAGE):
        right.annotate(f"{value:,}", (value + 300, position), va="center", fontsize=14)

    for axis, entries in (
        (left, (("before", REFERENCE), ("after", SUBJECT))),
        (
            right,
            (("defined by a convention", SUBJECT), ("no convention", REFERENCE)),
        ),
    ):
        axis.legend(
            handles=[
                plt.Rectangle((0, 0), 1, 1, color=colour) for _, colour in entries
            ],
            labels=[name for name, _ in entries],
            loc="lower right" if axis is left else "upper right",
            frameon=False,
        )

    save_figure(figure, __file__.rsplit("/", 1)[0] + "/field-code-coverage.svg")
    plt.close(figure)


if __name__ == "__main__":
    main()
