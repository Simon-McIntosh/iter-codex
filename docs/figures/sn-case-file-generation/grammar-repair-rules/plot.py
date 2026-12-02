"""Plot where the sample's flags fall, by detection pass and by group.

Two panels from the committed flags file, both counting flags rather than names:
a name can raise more than one flag, and one can raise flags in more than one
pass, so the 21 flags belong to 14 distinct names. The bars therefore are not a
tally of names, and the axis labels say so. Each group bar carries the number of
distinct names behind its flags, and the group's sample size, because a group's
raw flag count tracks how many of its names were drawn as well as how many flags
each of them raised: transport is the largest group and supplies a third of the
sample, so its leading count is expected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
FLAGS = (
    ROOT / "docs/evidence/fragments/sn-case-file-generation/grammar-reading-flags.json"
)
SAMPLE = (
    ROOT / "docs/evidence/fragments/sn-case-file-generation/grammar-reading-sample.json"
)
OUT = Path(__file__).resolve().parent / "grammar-repair-rules.svg"

STYLE = Path("/home/ITER/mcintos/.config/matplotlib/stylelib/data-ink.mplstyle")
if STYLE.exists():
    plt.style.use(str(STYLE))

FEATURE = "#1f6fb4"  # the flags the proposal answers; the subject of the figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--png",
        type=Path,
        default=None,
        help="also render a PNG here, for inspecting the figure where no SVG renderer exists",
    )
    args = parser.parse_args(argv)
    flags = json.loads(FLAGS.read_text())
    sample = json.loads(SAMPLE.read_text())
    rows = flags["flags"]

    by_pass: dict[str, int] = {}
    for row in rows:
        by_pass[row["pass"]] = by_pass.get(row["pass"], 0) + 1
    pass_order = ["qualifier", "subject", "multiplicity", "term"]

    size = {group: body["drawn"] for group, body in sample["groups"].items()}
    by_group: dict[str, int] = {}
    names_by_group: dict[str, set[str]] = {}
    for row in rows:
        by_group[row["group"]] = by_group.get(row["group"], 0) + 1
        names_by_group.setdefault(row["group"], set()).add(row["member"])

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.2), gridspec_kw={"width_ratios": [1, 2.1]}
    )

    names = [p for p in pass_order if p in by_pass]
    counts = [by_pass[p] for p in names]
    bars = left.barh(names, counts, color=FEATURE, height=0.6, zorder=2)
    left.set_xlabel("flags raised [of 200 sampled names]")
    left.set_xlim(0, 8)
    for bar, count in zip(bars, counts, strict=True):
        left.annotate(
            str(count),
            xy=(count, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=14,
        )
    left.invert_yaxis()
    left.set_title("by detection pass", fontsize=16, loc="left")

    flagged = sorted(
        (g for g in size if by_group.get(g)), key=lambda g: (by_group[g], g)
    )
    labels = [f"{g} (n={size[g]})" for g in flagged]
    counts_by_group = [by_group[g] for g in flagged]
    bars = right.barh(labels, counts_by_group, color=FEATURE, height=0.6, zorder=2)
    right.set_xlabel("flags raised [of the group's sample]")
    right.set_xlim(0, 9)
    for bar, group, count in zip(bars, flagged, counts_by_group, strict=True):
        distinct = len(names_by_group[group])
        noun = "name" if distinct == 1 else "names"
        right.annotate(
            f"{count} ({distinct} {noun})",
            xy=(count, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=14,
        )
    right.set_title(
        "by physics group, where the 21 flags came from",
        fontsize=16,
        loc="left",
    )

    for ax in (left, right):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(False)

    fig.tight_layout()
    fig.savefig(OUT, format="svg")
    if args.png:
        fig.savefig(args.png, format="png", dpi=100)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
