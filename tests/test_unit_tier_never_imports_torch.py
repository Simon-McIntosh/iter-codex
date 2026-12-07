"""The unit tier must not build the real embedding encoder.

Several unit tests reach embedding paths incidentally. Building the encoder
imports torch and loads weights, which outlasts the per-test timeout under
parallel load. This guard runs a cross-section of the unit tier in a fresh
interpreter and fails if torch lands in ``sys.modules``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPRESENTATIVE_UNIT_FILES = (
    "tests/standard_names/test_house_style_checks.py",
    "tests/standard_names/test_review_quorum_pool.py",
    "tests/standard_names/test_embedding_preflight_stamping.py",
    "tests/discovery/test_context_quality.py",
)

_CHILD = """
import sys
import pytest

rc = pytest.main(["-p", "no:cacheprovider", "-q", "--tb=short", *sys.argv[1:]])
imported = "torch" in sys.modules
print(f"TORCH_IN_SYS_MODULES={imported}")
raise SystemExit(rc if rc else (1 if imported else 0))
"""


def test_unit_tier_never_imports_torch() -> None:
    root = Path(__file__).resolve().parent.parent
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD, *_REPRESENTATIVE_UNIT_FILES],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert completed.returncode == 0, (
        "the unit tier imported torch or failed:\n"
        f"{completed.stdout}\n{completed.stderr}"
    )
