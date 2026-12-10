"""Draw the one measure in the record that a figure carries better than prose.

The distribution of review scores on exhausted names against the accept bar,
with the band one recorded reviewer swing wide marked. It reads the committed
record, so the figure and the JSON cannot disagree.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib as mpl

FRAGMENT = Path(__file__).resolve().parent
REPO = Path(
    subprocess.check_output(
        ["git", "-C", str(FRAGMENT), "rev-parse", "--show-toplevel"], text=True
    ).strip()
)
OUT = (
    REPO
    / "docs/figures/sn-pipeline-hygiene/sn-pipeline-hygiene-s7/exhausted-score-band.svg"
)

POPULATION = "#929292"
BAND = "#3b6fb0"
INK = "#222222"
RULE = "#8c8c8c"


def style() -> None:
    src = Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle"
    if src.exists():
        mpl.rc_file(src)
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "axes.linewidth": 1.2,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
        }
    )


def main() -> int:
    style()
    import matplotlib.pyplot as plt

    record = json.loads((FRAGMENT / "off-path-rows-reconfirmed.json").read_text())
    row = next(
        r
        for r in record["rows"]
        if r["id"] == "reviewer-swing-wider-than-exhaustion-margin"
    )
    counts = {float(k): v for k, v in row["detail"]["score_counts"].items()}
    bar = row["detail"]["accept_bar"]
    low = row["detail"]["band"][0]

    edges = [i / 40 for i in range(0, 36)]  # 0.000 .. 0.875 in 0.025 steps
    pops = []
    bands = []
    for e in edges[:-1]:
        hi = e + 0.025
        n = sum(v for s, v in counts.items() if e <= s < hi)
        pops.append(n)
        bands.append(n if low <= e < bar else 0)
    centres = [e + 0.025 / 2 for e in edges[:-1]]

    fig, ax = plt.subplots(figsize=(14, 7.2), dpi=100)
    ax.bar(
        centres,
        pops,
        width=0.021,
        color=POPULATION,
        linewidth=0,
        label="exhausted names",
        zorder=2,
    )
    ax.bar(
        centres,
        bands,
        width=0.021,
        color=BAND,
        linewidth=0,
        label=(
            "within one reviewer swing of the bar "
            f"({row['names_touched']} of {row['detail']['scored']})"
        ),
        zorder=3,
    )
    ax.axvline(low, color=RULE, linewidth=1.2, linestyle=(0, (2, 3)), zorder=1)
    ax.axvline(bar, color=RULE, linewidth=1.2, linestyle=(0, (2, 3)), zorder=1)

    top = max(pops) * 1.30
    ax.set_ylim(0, top)
    ax.annotate(
        f"{low:.3f}",
        xy=(low, top * 0.97),
        xytext=(low - 0.008, top * 0.97),
        ha="right",
        va="top",
        fontsize=14,
        color=INK,
    )
    ax.annotate(
        f"accept bar {bar}",
        xy=(bar, top * 0.99),
        xytext=(bar + 0.010, top * 0.99),
        ha="left",
        va="top",
        fontsize=14,
        color=INK,
    )
    ax.set_xlabel("review score")
    ax.set_ylabel("exhausted names")
    ax.set_xlim(0, 0.90)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=2,
        frameon=False,
        fontsize=14,
    )
    fig.tight_layout(pad=0.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="svg")
    _resize_svg(OUT)
    print(f"wrote {OUT.relative_to(REPO)}")
    return 0


def _resize_svg(path: Path) -> None:
    """Declare the canvas in cm so the figure drops onto a slide at 31.1 x 16 cm."""
    import re

    text = path.read_text()
    text = re.sub(
        r'(<svg[^>]*?)width="[^"]*" height="[^"]*"',
        r'\1width="31.1cm" height="16cm"',
        text,
        count=1,
    )
    path.write_text(text)


if __name__ == "__main__":
    raise SystemExit(main())
