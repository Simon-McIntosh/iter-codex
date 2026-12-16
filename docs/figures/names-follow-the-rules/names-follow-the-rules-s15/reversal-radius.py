"""Draw how much binding a reversal of each disputed fold would move back.

One bar per pair: the number of Data Dictionary sources the fold moved off the
retired name, which is what the reversal returns to it. A filled bar is a pair
the command reversed; a hatched bar, labelled refused, is a pair the command's
guard refuses because a write made to one of the two names after the fold would
be overwritten. The refusal is marked by hatch and label as well as by colour.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from iter_codex.plotting import style

R = Path(__file__).resolve().parents[3] / "evidence/fragments/names-follow-the-rules"
DISPUTED = R / "disputed-folds-for-ruling.json"
REVERSAL = R / "fold-reversals.json"
APPLIED = R / "fold-reversals-applied.json"
FIG_DIR = Path(__file__).with_suffix("").parent

REFUSED = "#b8322e"


def load() -> list[dict]:
    disputed = {p["series"]: p for p in json.loads(DISPUTED.read_text())["pairs"]}
    reversal = {p["series"]: p for p in json.loads(REVERSAL.read_text())["pairs"]}
    counts = json.loads(APPLIED.read_text())["counts"]
    reversible = sum(bool(p["dry_run"].get("reversible")) for p in reversal.values())
    # Every pair the dry run accepts was applied, so one mark states both facts.
    assert counts["applied"] == reversible and counts["failed"] == 0, counts
    assert counts["refused"] == len(reversal) - reversible, counts
    rows = []
    for series, pair in sorted(disputed.items()):
        verdict = reversal[series]
        moved = len(pair["old_before"]["bound_sources"])
        if verdict["dry_run"].get("reversible"):
            assert verdict["dry_run"]["sources_restored"] == moved, series
        rows.append(
            {
                "series": series,
                "stratum": pair["stratum"],
                "moved": moved,
                "reversible": bool(verdict["dry_run"].get("reversible")),
            }
        )
    return rows


def main() -> int:
    rows = load()
    style.use_style()
    figure, axis = plt.subplots(figsize=style.CANVAS)

    y = list(range(len(rows)))
    colours = [style.SUBJECT if r["reversible"] else REFUSED for r in rows]
    bars = axis.barh(
        y,
        [r["moved"] for r in rows],
        height=0.56,
        color=colours,
        edgecolor="none",
        zorder=2,
    )
    for row, bar in zip(rows, bars, strict=True):
        if not row["reversible"]:
            bar.set_hatch("///")
            bar.set_edgecolor("white")
            bar.set_linewidth(0)
    for row, bar in zip(rows, bars, strict=True):
        end = bar.get_width()
        axis.annotate(
            str(row["moved"]) if row["reversible"] else f"{row['moved']}  refused",
            (end, bar.get_y() + bar.get_height() / 2),
            textcoords="offset points",
            xytext=(6, 0),
            va="center",
            fontsize=14,
            color=style.SUBJECT if row["reversible"] else REFUSED,
        )

    axis.set_yticks(y, [f"{r['series']} ({r['stratum']})" for r in rows], fontsize=14)
    axis.invert_yaxis()
    axis.set_xlabel("sources the fold moved off the retired name [count]")
    axis.set_xlim(0, max(r["moved"] for r in rows) * 1.3)
    axis.set_ylim(len(rows) - 0.4, -0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="x", labelsize=14)
    axis.xaxis.label.set_size(16)

    handles = [
        Patch(facecolor=style.SUBJECT, edgecolor="none", label="reversed"),
        Patch(
            facecolor=REFUSED,
            edgecolor="white",
            hatch="///",
            linewidth=0,
            label="refused: a write after the fold would be overwritten",
        ),
    ]
    figure.subplots_adjust(top=0.84)
    figure.legend(
        handles=handles,
        frameon=False,
        fontsize=14,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.985),
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    receipt = style.save_figure(figure, FIG_DIR / "reversal-radius.svg")
    print(json.dumps(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
