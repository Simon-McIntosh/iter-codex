"""A fraction preserves a source's explicitly stated subset-to-total ratio."""

from iter_codex.standard_names.worker_tasks.worker_extraction_and_enrichment import (
    _is_attachment_consistent,
)

PATH = "plasma_initiation/b_field_lines/open_fraction"
TEXT = (
    "Fraction of open magnetic field lines, defined as the ratio of open field "
    "lines to the total number of traced lines (open plus closed)."
)


def test_a_fraction_spelling_preserves_the_stated_ratio():
    ok, reason = _is_attachment_consistent(
        PATH, "open_field_line_fraction", dd_text=TEXT
    )
    assert ok, reason


def test_a_nonfraction_spelling_still_loses_the_stated_ratio():
    ok, reason = _is_attachment_consistent(PATH, "open_field_line_count", dd_text=TEXT)
    assert not ok
    assert "stated operation mismatch" in reason
    assert "state no ratio" in reason
