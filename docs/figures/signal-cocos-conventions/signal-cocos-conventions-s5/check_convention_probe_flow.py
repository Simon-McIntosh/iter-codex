"""Check that the flow diagram shows its labels wherever it is rendered.

Two properties are asserted, because a diagram can fail either one:

1. No label is a ``<text>`` element. A renderer without a usable font draws
   those as nothing, so the boxes arrive empty.
2. Every box interior carries ink once the file is rasterized. This catches a
   label that is a path but sits outside its box, is white, or is missing.

Usage: python3 check_convention_probe_flow.py [path/to/figure.svg]
Exits 0 when both hold and 1 with the failing boxes otherwise.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent / "convention-probe-flow.svg"

# Interior sampling rectangles in inches (x0, y0, x1, y1).
BOXES = {
    "source": (0.38, 1.23, 2.42, 2.07),
    "remote": (3.08, 1.08, 5.12, 2.22),
    "sign": (5.78, 1.18, 7.82, 2.12),
    "scorer": (8.48, 1.23, 10.52, 2.07),
    "verdict": (11.18, 1.23, 13.22, 2.07),
    "prior": (8.48, 0.28, 10.52, 0.72),
    "failure": (5.78, 3.08, 7.82, 3.72),
    "observation": (0.48, 5.68, 3.32, 6.52),
    "signal_source": (4.08, 5.68, 6.92, 6.52),
    "evidence": (7.68, 5.68, 10.52, 6.52),
}


def main(path: Path) -> int:
    svg = path.read_text()
    failures = []

    text_elements = len(re.findall(r"<text\b", svg))
    if text_elements:
        failures.append(
            f"{text_elements} <text> label elements: labels must be paths so a "
            "renderer without a font still shows them"
        )

    view = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    if not view:
        failures.append("no viewBox; cannot map box coordinates to pixels")
        print_failures(failures)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "figure.png"
        subprocess.run(
            ["convert", "-density", "160", "-background", "white", str(path), str(png)],
            check=True,
        )
        size = subprocess.run(
            ["identify", "-format", "%w %h", str(png)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        width, height = int(size[0]), int(size[1])
        for name, (x0, y0, x1, y1) in BOXES.items():
            # Boxes are stated in inches on a 14 x 7.2 layout, so sample
            # by fraction of the canvas whatever unit the SVG declares.
            left = int(x0 / 14.0 * width)
            top = int(y0 / 7.2 * height)
            crop = (
                f"{int((x1 - x0) / 14.0 * width)}"
                f"x{int((y1 - y0) / 7.2 * height)}"
                f"+{left}+{top}"
            )
            trimmed = subprocess.run(
                [
                    "convert",
                    str(png),
                    "-crop",
                    crop,
                    "+repage",
                    "-fuzz",
                    "4%",
                    "-trim",
                    "-format",
                    "%w %h",
                    "info:",
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.split()
            trimmed_w, trimmed_h = int(trimmed[0]), int(trimmed[1])
            if trimmed_w < 6 or trimmed_h < 6:
                failures.append(f"{name}: box interior is blank")

    print_failures(failures)
    return 1 if failures else 0


def print_failures(failures: list[str]) -> None:
    if failures:
        for failure in failures:
            print(f"FAIL {failure}")
    else:
        print("PASS every box carries labels drawn as paths")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    raise SystemExit(main(target))
