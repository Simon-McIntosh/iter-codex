"""Draw the one measure in the record that a figure carries better than prose.

The distribution of review scores on exhausted names against the accept bar,
with the band one recorded reviewer swing wide marked. It reads the committed
record, so the figure and the JSON cannot disagree.
"""

from __future__ import annotations

import json
import subprocess
from decimal import Decimal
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
    bar = Decimal(str(row["detail"]["accept_bar"]))
    low = Decimal(str(row["detail"]["band"][0]))
    expected_total = int(row["detail"]["scored"])
    expected_band = int(row["names_touched"])

    # Scores are recorded to four decimals; binning on integer ten-thousandths
    # keeps an edge exclusive to the bar above it, so no score is counted twice.
    scale = 10_000
    counts = {
        int(Decimal(k) * scale): v for k, v in row["detail"]["score_counts"].items()
    }
    width = 250  # 0.025
    lo, hi = 0, int(Decimal("0.875") * scale)
    low_units = int(low * scale)
    bar_units = int(bar * scale)
    pops = []
    bands = []
    centres = []
    for edge in range(lo, hi, width):
        n = sum(v for s, v in counts.items() if edge <= s < edge + width)
        pops.append(n)
        bands.append(n if low_units <= edge < bar_units else 0)
        centres.append((edge + width / 2) / scale)

    _assert_partition(counts, pops, bands, expected_total, expected_band)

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
    ax.axvline(float(low), color=RULE, linewidth=1.2, linestyle=(0, (2, 3)), zorder=1)
    ax.axvline(float(bar), color=RULE, linewidth=1.2, linestyle=(0, (2, 3)), zorder=1)

    top = max(pops) * 1.30
    ax.set_ylim(0, top)
    ax.annotate(
        f"{low:.3f}",
        xy=(float(low), top * 0.97),
        xytext=(float(low) - 0.008, top * 0.97),
        ha="right",
        va="top",
        fontsize=14,
        color=INK,
    )
    ax.annotate(
        f"accept bar {bar:.2f}",
        xy=(float(bar), top * 0.99),
        xytext=(float(bar) + 0.010, top * 0.99),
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


def _assert_partition(
    counts: dict[int, int],
    pops: list[int],
    bands: list[int],
    expected_total: int,
    expected_band: int,
) -> None:
    """Refuse to draw unless every scored name falls in exactly one bar."""
    scored = sum(counts.values())
    if scored != expected_total:
        raise SystemExit(
            f"record holds {scored} scored names, its own total states {expected_total}"
        )
    total = sum(pops)
    if total != expected_total:
        raise SystemExit(
            f"bars sum to {total}, the record states {expected_total} scored names"
        )
    band = sum(bands)
    if band != expected_band:
        raise SystemExit(
            f"highlighted bars sum to {band}, the record states {expected_band} "
            "names in band"
        )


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
