"""Draw the pilot: what the cohort ended as, what it cost, and who checked it.

Four panels. Top left, the end state of every cohort source, with the accepted
share in the feature colour and every other outcome in the population grey.
Top right, the projected spend of the wider run by needing-work class against
the pilot's own measure. Bottom left, the two blind readers: the defect share
they found in the sample, the share of known-defective plants each caught, and
the share of known-sound plants each flagged, each with its 95% interval and
against the bar the release rule sets. Bottom right, wall clock per source
advanced for each arm of the run, which is what the duration interval spans.

Writes one SVG and one PNG, and refuses to write either while a label runs off
the canvas or two labels overlap.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
FRAGMENTS = Path(__file__).resolve().parent
FIGURES = ROOT / "figures" / "sn-full-dd-continuation" / "sn-full-dd-continuation-s10"

OUTCOMES = FRAGMENTS / "pilot-outcomes.json"
PROJECTION = FRAGMENTS / "pilot-projection.json"
SCORE = FRAGMENTS / "pilot-score.json"
ARMS = FRAGMENTS / "pilot-arms.json"

ACCEPTED = "#2a6fb0"
POPULATION = "#929292"
NEUTRAL = "#4a4a4a"
# near-black, for the one label that carries a reading rather than a reference
INK = "#2b2b2b"
LIMIT = "#b03030"
BAR = "#b03030"
# The two blind readers are new components of this study, so they take hues of
# their own rather than the blue that names the pipeline's own result elsewhere.
READERS = ["#7b4fa8", "#2f8f7a"]

SHORT = {
    "accepted_name_and_documentation": "accepted name and documentation",
    "documentation_attempts_exhausted": "documentation exhausted",
    "documentation_reviewed_below_floor": "documentation below floor",
    "documentation_never_claimed": "documentation never claimed",
    "documentation_held_by_open_edit": "documentation held by open edit",
    "documentation_awaiting_review": "documentation awaiting review",
    "documentation_not_accepted": "documentation not accepted",
    "name_attempts_exhausted": "name exhausted",
    "name_withheld_by_unresolved_review": "name withheld, review unresolved",
    "name_quarantined_by_validation": "name quarantined by validation",
    "name_reviewed_below_floor": "name below floor",
    "name_held_by_open_edit": "name held by open edit",
    "vocabulary_gap": "vocabulary gap",
    "failed_with_reason": "failed with a recorded reason",
    "no_name": "no name",
    "superseded_name": "superseded",
    "neither": "no outcome recorded",
}

CLASS_SHORT = {
    "accepted_name_documentation_not_accepted": "documentation not accepted",
    "name_below_acceptance_floor": "name below floor",
    "extracted_awaiting_compose": "awaiting composition",
    "vocabulary_gap": "vocabulary gap",
    "name_awaiting_review": "awaiting review",
    "superseded_name": "superseded",
    "accepted_name_documentation_exhausted": "documentation exhausted",
    "name_at_attempt_cap": "name at attempt cap",
    "writer_refused": "writer refused",
    "orphaned_source_binding": "orphaned binding",
}


def load() -> dict[str, Any]:
    return {
        "outcomes": json.loads(OUTCOMES.read_text()),
        "projection": json.loads(PROJECTION.read_text()),
        "score": json.loads(SCORE.read_text()),
        "arms": json.loads(ARMS.read_text()),
    }


def figure_checks(fig: Any, labels: list, structure: dict) -> dict:
    """Refuse a figure whose text runs off the canvas or overlaps, or whose
    intervals or marks are drawn where a reader cannot see them."""
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    boxes = {}
    outside = []
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        boxes[id(artist)] = box
        if (
            box.x0 < -0.5
            or box.y0 < -0.5
            or box.x1 > width + 0.5
            or box.y1 > height + 0.5
        ):
            outside.append(artist.get_text())
    # Every text, tick labels included: a tick label that runs into the value
    # written beside it is as unreadable as two value labels that collide, and
    # comparing only the annotations the caller passed in lets it through.
    texts = [artist for artist in fig.findobj(Text) if id(artist) in boxes]
    collisions = []
    for index, artist in enumerate(texts):
        box = boxes[id(artist)]
        for other in texts[index + 1 :]:
            if box.overlaps(boxes[id(other)]):
                collisions.append((artist.get_text(), other.get_text()))
    # A bar and a whisker that occupy the same y are separated only by their
    # zorder, so a pixel test cannot see whether the whisker was painted over the
    # bar or beneath it; the zorders are compared instead. A bar covers the
    # whisker's lower arm wherever that arm lies inside the bar's own extent,
    # which is every class, because the interval is centred on the bar's end.
    whiskers = structure.get("whisker_zorders") or []
    bar_zorder = structure.get("bar_zorder", 0)
    hidden_arms = [z for z in whiskers if z <= bar_zorder]
    marks = structure.get("reader_marks") or []
    coincident = len(marks) - len(set(marks))
    if outside or collisions or hidden_arms or coincident:
        raise RuntimeError(
            "figure rejected: text outside the canvas "
            f"{outside}; overlapping labels {collisions}; intervals drawn below "
            f"the bar they sit on {len(hidden_arms)}; coincident marks "
            f"{coincident}"
        )
    return {
        "texts_checked": len(boxes),
        "direct_labels": len(labels),
        "outside_canvas": 0,
        "overlapping_labels": 0,
        "intervals_below_bar": 0,
        "coincident_marks": 0,
        "canvas_px": f"{width}x{height}",
    }


def declare_canvas_cm(svg: Path, inches: Any) -> None:
    """Declare the canvas in centimetres so it drops onto a slide at that size."""
    import re

    width_cm, height_cm = (round(float(side) * 2.54, 2) for side in inches)
    text = svg.read_text()
    text = re.sub(
        r'(<svg[^>]*?)width="[^"]*" height="[^"]*"',
        rf'\1width="{width_cm}cm" height="{height_cm}cm"',
        text,
        count=1,
    )
    svg.write_text(text)


def draw(data: dict[str, Any], svg: Path, png: Path | None) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        plt.style.use("data-ink")
    except OSError:
        plt.rcParams.update(
            {
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.grid": False,
                "axes.labelsize": 16,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 14,
                "font.size": 14,
            }
        )

    outcomes = data["outcomes"]
    projection = data["projection"]
    score = data["score"]
    arms = data["arms"]["arms"]
    labels: list = []
    # what the panels drew, for checks a pixel test cannot make: whether an
    # interval is layered over the bar that would hide it, and whether two
    # readers' marks landed on the same coordinates.
    structure: dict[str, Any] = {}
    # the top row carries fifteen and ten category rows against the bottom row's
    # three and six, so it takes the larger share of the height: at an even split
    # the fifteen rows sit 15 px apart under 11 pt labels and touch.
    fig, axes = plt.subplots(
        2, 2, figsize=(14, 7.2), gridspec_kw={"height_ratios": [1.45, 1]}
    )

    # (a) what every cohort source ended as.
    ax = axes[0][0]
    counts = sorted(outcomes["outcomes"].items(), key=lambda kv: kv[1])
    names = [SHORT.get(k, k) for k, _ in counts]
    values = [v for _, v in counts]
    colours = [
        ACCEPTED if k == "accepted_name_and_documentation" else POPULATION
        for k, _ in counts
    ]
    ax.barh(range(len(values)), values, color=colours, height=0.68, zorder=3)
    for index, value in enumerate(values):
        labels.append(
            ax.annotate(
                f"{value}",
                (value, index),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=NEUTRAL,
                fontsize=11,
            )
        )
    ax.set_yticks(range(len(names)), names)
    # fifteen rows in half a canvas: 11 pt is the largest tick label that clears
    # its neighbours, and the row count rather than the canvas is what binds it.
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_xlabel("cohort sources")
    ax.set_title("a  how the cohort ended", loc="left", fontsize=14)

    # (b) projected spend of the wider run, by needing-work class.
    ax = axes[0][1]
    rows = [
        (k, v)
        for k, v in projection["by_class"].items()
        if v.get("projected_cost_usd") is not None
    ]
    rows.sort(key=lambda kv: kv[1]["projected_cost_usd"])
    names = [CLASS_SHORT.get(k, k) for k, _ in rows]
    point = [v["projected_cost_usd"] for _, v in rows]
    low = [v["interval_usd"][0] for _, v in rows]
    high = [v["interval_usd"][1] for _, v in rows]
    bars = ax.barh(range(len(rows)), point, color=POPULATION, height=0.68, zorder=3)
    structure["bar_zorder"] = bars[0].get_zorder()
    structure["whisker_zorders"] = []
    for index in range(len(rows)):
        # the interval's lower arm lies inside the bar's own extent, so a line
        # drawn under the bar shows only the part past the bar's end and the
        # class's lower bound cannot be read. It is drawn over the bar, with a
        # cap at each end so both bounds are visible even where they coincide
        # with the bar's edge.
        (whisker,) = ax.plot(
            [low[index], high[index]],
            [index, index],
            color=NEUTRAL,
            linewidth=1.6,
            solid_capstyle="butt",
            zorder=6,
        )
        structure["whisker_zorders"].append(whisker.get_zorder())
        ax.plot(
            [low[index], high[index]],
            [index, index],
            linestyle="none",
            marker="|",
            markersize=9,
            markeredgewidth=1.6,
            color=NEUTRAL,
            zorder=6,
        )
        labels.append(
            ax.annotate(
                # a class under ten dollars rounds to "0" at integer precision,
                # which reads as no spend at all where the run would in fact pay.
                f"{point[index]:.2f}" if point[index] < 10 else f"{point[index]:.0f}",
                # past the interval's upper cap: written at the bar's end it
                # lands on the cap and reads as a stray mark beside the number.
                (high[index], index),
                xytext=(11, 0),
                textcoords="offset points",
                va="center",
                color=NEUTRAL,
                fontsize=14,
            )
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, max(high) * 1.18)
    # ticks are placed inside the limits: the auto locator keeps a tick past the
    # last one, and out there its label falls off the canvas.
    ax.set_xticks(range(0, int(max(high) * 1.18) + 1, 25))
    ax.set_xlabel("projected spend [USD]")
    total = projection["total"]
    ax.set_title(
        f"b  wider run: {total['projected_cost_usd']:.0f} USD",
        loc="left",
        fontsize=14,
    )
    labels.append(
        ax.annotate(
            f"{total['interval_usd'][0]:.0f} - {total['interval_usd'][1]:.0f} USD",
            (0.98, 0.06),
            xycoords="axes fraction",
            ha="right",
            va="bottom",
            color=NEUTRAL,
            fontsize=12,
        )
    )

    # (c) the blind readers against the bar and against the plants.  One row per
    # measure and one dot per reader: grouping three measures inside each reader's
    # column put two readers' labels on one axis, where the names and the values
    # both ran together.
    ax = axes[1][0]
    readers = list(score["readers"])
    measures = [
        ("planted_sound_false_alarm", "sound flagged"),
        ("planted_defect_recall", "defects caught"),
        ("sample_defective", "sample flagged"),
    ]
    handles = []
    # Both readers caught every planted defect, so their recall is a single
    # point with a single interval. Drawn on the row's centre they occupy the
    # same coordinates in the same zorder and the later reader's marks cover the
    # earlier's completely, which reads as one reader rather than two agreeing.
    # Each reader is offset from the row centre, and the row label stays centred.
    offsets = [0.17, -0.17]
    structure["reader_marks"] = []
    for r_index, reader in enumerate(readers):
        colour = READERS[r_index % len(READERS)]
        offset = offsets[r_index % len(offsets)]
        for m_index, (key, _label) in enumerate(measures):
            block = score["readers"][reader][key]
            share = block["share"]
            if share is None:
                continue
            low, high = block["wilson95"]
            y = m_index + offset
            ax.plot([low, high], [y, y], color=colour, linewidth=1.4, zorder=4)
            ax.plot(
                [low, high],
                [y, y],
                linestyle="none",
                marker="|",
                markersize=7,
                markeredgewidth=1.4,
                color=colour,
                zorder=4,
            )
            ax.plot([share], [y], marker="o", color=colour, markersize=8, zorder=5)
            structure["reader_marks"].append((round(share, 6), round(y, 6)))
        handles.append(
            ax.plot([], [], marker="o", linestyle="none", color=colour, markersize=8)[0]
        )
    ax.axvline(score["bar"]["max_defect_rate"], color=BAR, linewidth=1.2, linestyle=":")
    ax.set_yticks(range(len(measures)), [label for _, label in measures])
    ax.set_xlim(-0.05, 1.12)
    ax.set_ylim(-0.6, len(measures) - 0.4)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("share")
    ax.legend(
        handles,
        [
            r.split("/")[-1].replace("-4-hydrogen", "").replace("-4-0", "")
            for r in readers
        ],
        loc="lower right",
        frameon=False,
        fontsize=12,
    )
    ax.set_title("c  blind readers and the release bar", loc="left", fontsize=14)

    # (d) wall clock per source advanced, per arm, which the duration spans.
    ax = axes[1][1]
    ordered = sorted(arms, key=lambda a: a["started"])
    rates = [a["s_per_source"] for a in ordered]
    ax.plot(
        range(len(rates)),
        rates,
        color=ACCEPTED,
        linewidth=2.6,
        marker="o",
        markersize=7,
        zorder=4,
    )
    for index, rate in enumerate(rates):
        labels.append(
            ax.annotate(
                f"{rate:.0f}",
                (index, rate),
                xytext=(0, 10),
                textcoords="offset points",
                ha="center",
                color=ACCEPTED,
                fontsize=12,
            )
        )
    low_s, high_s = projection["seconds_per_source_measured"]
    ax.axhline(low_s, color=POPULATION, linewidth=1.2, linestyle=":")
    ax.axhline(high_s, color=POPULATION, linewidth=1.2, linestyle=":")
    labels.append(
        ax.annotate(
            "duration interval ends",
            (0.06, high_s),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            # text needs 4.5:1 against white; the population grey is 3.1:1 and
            # this label is the only thing naming what the dotted lines mark, so
            # it takes near-black at the house size for a direct label.
            color=INK,
            fontsize=14,
        )
    )
    ax.set_xticks(range(len(rates)), [f"arm {i + 1}" for i in range(len(rates))])
    ax.set_xlim(-0.5, len(rates) - 0.5)
    ax.set_ylim(0, high_s * 1.22)
    ax.set_yticks(range(0, int(high_s * 1.22) + 1, 25))
    ax.set_ylabel("seconds per source advanced")
    ax.set_title("d  pace of each arm", loc="left", fontsize=14)

    fig.tight_layout(pad=1.4)
    checks = figure_checks(fig, labels, structure)
    svg.parent.mkdir(parents=True, exist_ok=True)
    # a fixed hash salt and no date stamp: without them every re-render rewrites
    # the committed SVG's ids and its creation date, so the artifact looks
    # changed when nothing was redrawn.
    plt.rcParams["svg.hashsalt"] = "sn-full-dd-continuation-pilot"
    fig.savefig(svg, metadata={"Date": None})
    declare_canvas_cm(svg, fig.get_size_inches())
    if png is not None:
        fig.savefig(png, dpi=200)
    plt.close(fig)
    return checks


def main() -> None:
    data = load()
    svg = FIGURES / "pilot.svg"
    # the PNG is the render check and is looked at, not committed: the page
    # renders the SVG and a second copy in the tree would drift from it.
    png = Path("/tmp/sn-full-dd-continuation-s10/pilot.png")
    png.parent.mkdir(parents=True, exist_ok=True)
    checks = draw(data, svg, png)
    print(json.dumps({"svg": str(svg), "png": str(png), **checks}, indent=1))


if __name__ == "__main__":
    main()
