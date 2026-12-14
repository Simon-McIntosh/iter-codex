"""What this study's three figures share: its inputs, its roles and its export.

The style itself is the repository's, from :mod:`iter_codex.plotting.style`, so
the sheet load, the slide canvas and the export checks are not restated here.
What lives here is only what is this study's own: where the two measurements
are read from, the three samples every panel draws, the two bars the detector
was published against, and the roles the colours name.

A role names the part a series plays, and keeps naming it in every figure:
``SUBJECT`` is the thing a figure is about, ``CONTRAST`` the second measured
arm, ``CHANGED`` the labels a cleaning pass replaced, and ``REFERENCE`` the
bars and the configurations that are context rather than result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from iter_codex.plotting.style import (  # noqa: E402
    CANVAS,
    REFERENCE,
    SUBJECT,
    save_figure,
    use_style,
)

FRAGMENT = (
    ROOT / "docs/evidence/fragments/names-follow-the-rules/"
    "duplicate-detection-measured.json"
)

CONTRAST = "#2e8b57"
CHANGED = "#b8327e"

PRECISION_BAR = 0.95
RECALL_BAR = 0.85

SAMPLES = (
    ("tuning", "tuning pool"),
    ("fresh", "fresh sample"),
    ("holdout", "third sample"),
)


def fragment() -> dict:
    """The machine-readable evidence page both the labels and the detector read."""
    return json.loads(FRAGMENT.read_text())


def export(figure, path: Path) -> dict:
    """Write the figure through the house export, which refuses bad text layout."""
    receipt = save_figure(figure, path)
    print(json.dumps(receipt, indent=1))
    return receipt


__all__ = [
    "CANVAS",
    "CHANGED",
    "CONTRAST",
    "FRAGMENT",
    "PRECISION_BAR",
    "RECALL_BAR",
    "REFERENCE",
    "ROOT",
    "SAMPLES",
    "SUBJECT",
    "export",
    "fragment",
    "save_figure",
    "use_style",
]
