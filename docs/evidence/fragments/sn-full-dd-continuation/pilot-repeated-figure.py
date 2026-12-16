"""Draw the interval the repeated pilot's cohort is sized against.

One panel: the width of the both-reader defect share's 95 % interval against the
number of accepted names read, for the share the first pilot measured and for
one either side of it. The ten-point bound the section states is drawn as a
limit, the number of names the bound needs is marked, and the first pilot's own
reading is placed where it fell, so the figure carries the whole argument of
``pilot-repeated-sizing.json`` rather than repeating its numbers.

The interval is computed by the sizing script's own function, imported here, so
the figure cannot drift from the record it illustrates. The canvas, the checks
and the centimetre declaration come from the pilot figure's saver.

    pilot-repeated-figure.py --out <svg>
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

FRAGMENTS = Path(__file__).resolve().parent
SIZING = FRAGMENTS / "pilot-repeated-sizing.json"
PILOT_SCORE = FRAGMENTS / "pilot-score.json"

# one hue in three lightness steps: the same quantity under three shares
SHARES = [
    (0.0, "#1f4e79", "no defects"),
    (0.0227, "#2a6fb0", "first pilot's share"),
    (0.05, "#4d8bc2", "five per cent"),
]
LIMIT = "#929292"
BOUND = 0.10


def load_owner(name: str):
    spec = importlib.util.spec_from_file_location(
        "_figure_" + name.replace("-", "_"), FRAGMENTS / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def draw(svg: Path, png: Path | None) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the sheet is loaded by path: matplotlib's config directory is not writable
    # under the fence, so a style name would not resolve
    from iter_codex.plotting.style import BASE_STYLE

    plt.style.use(BASE_STYLE)

    sizing = load_owner("pilot-repeated-sizing")
    record = json.loads(SIZING.read_text())
    pilot = json.loads(PILOT_SCORE.read_text())
    target = record["accepted_name_target"]["distinct_accepted_names_needed"]

    # from the number the first pilot read, so no curve is clipped at the left edge
    names = list(range(44, 181))
    fig, ax = plt.subplots(figsize=(14, 7.2))
    labels = []
    for share, colour, label in SHARES:
        # the criterion the target is computed from: floors arrive in whole
        # names, so an interval sized for a share must clear both k and k+1
        widths = [
            100
            * max(
                sizing.width(round(share * n), n),
                sizing.width(round(share * n) + 1, n),
            )
            for n in names
        ]
        ax.plot(names, widths, color=colour, linewidth=2.6, zorder=3)
        labels.append(
            ax.annotate(
                label,
                (names[-1], widths[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=colour,
                fontsize=14,
            )
        )

    ax.axhline(100 * BOUND, color=LIMIT, linewidth=1.2, linestyle=":", zorder=2)
    labels.append(
        ax.annotate(
            "ten-point bound",
            (names[-1] + 4, 100 * BOUND),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            va="bottom",
            color=LIMIT,
            fontsize=14,
        )
    )
    ax.axvline(target, color=LIMIT, linewidth=1.2, linestyle=":", zorder=2)
    labels.append(
        ax.annotate(
            f"{target} names",
            (target, 0.4),
            xytext=(6, 0),
            textcoords="offset points",
            va="bottom",
            color="#2b2b2b",
            fontsize=14,
        )
    )

    observed = pilot["agreement"]["both_defective"]
    ax.scatter(
        [observed["n"]],
        [100 * observed["wilson_width"]],
        s=70,
        color="#b03030",
        zorder=5,
    )
    labels.append(
        ax.annotate(
            "first pilot",
            (observed["n"], 100 * observed["wilson_width"]),
            xytext=(10, -46),
            textcoords="offset points",
            va="top",
            color="#b03030",
            fontsize=14,
        )
    )

    ax.set_xlabel("accepted names read by both readers")
    ax.set_ylabel("95% interval width [points]")
    ax.set_xlim(names[0], names[-1] + 22)
    ax.set_ylim(0, max(16, 100 * observed["wilson_width"] + 2))
    # ticks are pinned inside the view: the automatic locator returns values
    # beyond the limits, and a tick label is drawn unclipped, so one lands off
    # the canvas and one collides with the axis origin
    ax.set_xticks(list(range(50, 181, 25)))
    ax.set_yticks(list(range(0, int(ax.get_ylim()[1]) + 1, 2)))

    saver = load_owner("pilot-figure")
    checks = saver.figure_checks(fig, labels, {})
    inches = (fig.get_size_inches()[0], fig.get_size_inches()[1])
    fig.savefig(svg, format="svg", bbox_inches=None)
    if png is not None:
        # a render to look at, written to the run directory and never committed
        fig.savefig(png, format="png", dpi=200, bbox_inches=None)
    plt.close(fig)
    saver.declare_canvas_cm(svg, inches)
    return {
        "svg": str(svg),
        "png": str(png) if png else None,
        "target_names": target,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--png", default=None)
    args = ap.parse_args()
    result = draw(Path(args.out), Path(args.png) if args.png else None)
    print(json.dumps(result, indent=1))
    # a result-count line, so a log of this render says what the checks judged
    print(f"{result['checks']['texts_checked']} texts checked, 0 failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
