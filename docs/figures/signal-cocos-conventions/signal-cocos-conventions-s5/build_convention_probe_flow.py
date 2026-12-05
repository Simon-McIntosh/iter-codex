"""Build the convention-probe flow diagram as font-independent SVG paths.

Labels are saved as outlines rather than as ``<text>`` elements, so a renderer
without a usable font still shows every box's meaning instead of empty
rectangles.
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

GREEN = "#2e8b57"
GREY = "#929292"
INK = "#1a1a1a"
NOTE = "#444444"
HERE = Path(__file__).resolve().parent
OUT = HERE / "convention-probe-flow.svg"

plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["font.family"] = "DejaVu Sans"

fig = plt.figure(figsize=(14, 7.2))
ax = fig.add_axes((0, 0, 1, 1))
ax.set_xlim(0, 14)
ax.set_ylim(7.2, 0)
ax.axis("off")


def box(x0, y0, x1, y1, edge=GREEN):
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            facecolor="white",
            edgecolor=edge,
            linewidth=1.2,
            zorder=2,
        )
    )


def label(x, y, text, size=14, color=INK):
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=color,
        linespacing=1.35,
        zorder=3,
    )


def line(points, color=GREEN, dash=None, width=1.8):
    xs, ys = zip(*points, strict=True)
    ax.plot(xs, ys, color=color, linewidth=width, linestyle=dash or "solid", zorder=1)


def arrow(start, end, color=GREEN, dash=None):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.8,
            color=color,
            linestyle=dash or "solid",
            shrinkA=0,
            shrinkB=0,
            zorder=1,
        )
    )


# boxes
box(0.30, 1.15, 2.50, 2.15, GREY)
box(3.00, 1.00, 5.20, 2.30, GREY)
box(5.70, 1.10, 7.90, 2.20)
box(8.40, 1.15, 10.60, 2.15)
box(11.10, 1.15, 13.30, 2.15)
box(8.40, 0.20, 10.60, 0.80, GREY)
box(5.70, 3.00, 7.90, 3.80, GREY)
box(0.40, 5.60, 3.40, 6.60, GREY)
box(4.00, 5.60, 7.00, 6.60)
box(7.60, 5.60, 10.60, 6.60)

# measured path
arrow((2.50, 1.65), (3.00, 1.65))
arrow((5.20, 1.40), (5.70, 1.40))
arrow((5.20, 1.90), (5.70, 1.90))
arrow((7.90, 1.65), (8.40, 1.65))
arrow((10.60, 1.65), (11.10, 1.65))
line([(12.20, 2.15), (12.20, 5.20), (1.90, 5.20)])
arrow((9.10, 5.20), (9.10, 5.56))
arrow((5.50, 5.20), (5.50, 5.56))
arrow((1.90, 5.20), (1.90, 5.56))

# failure and declaration paths
arrow((6.80, 2.20), (6.80, 3.00), GREY, "--")
arrow((9.50, 0.80), (9.50, 1.18), GREY, "--")

# labels
label(1.40, 1.66, "SignalSource\n+ DataAccess\ntemplate")
label(4.10, 1.65, "remote script\nrun_python_script\nIp+ shot\nIp− shot")
label(6.80, 1.65, "measured sign\nper read\n+1 / −1")
label(9.50, 1.65, "score 16\nconventions\nsurvivor set")
label(12.20, 1.65, "verdict\ncocos or none\nconfidence")
label(9.50, 0.50, "facility prior\ndeclarations only")
label(6.80, 3.40, "failed read\nerror recorded,\nno sign")
label(1.90, 6.10, "ConventionObservation\none per read\nsign or error")
label(5.50, 6.10, "SignalSource\nsurvivors, confidence\nstatus probed")
label(9.10, 6.10, "MappingEvidence\ndata_validation\nclass factor, unanimity")

label(2.75, 2.50, "stored code", size=12, color=NOTE)
ax.text(10.00, 2.50, "prior contradicted:\nown survivors kept", ha="left", va="center", fontsize=12, color=NOTE)

fig.savefig(OUT, format="svg", metadata={"Date": None})
svg = OUT.read_text()
svg = re.sub(r'width="[\d.]+pt" height="[\d.]+pt"',
             'width="31.1cm" height="16cm"', svg, count=1)
OUT.write_text(svg)
print(OUT)
