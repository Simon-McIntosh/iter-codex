"""What `sn reverse-fold` prints about the changes it decided to keep.

A reader audits a reversal from its output, so each kept item must appear with
the value it kept and the name that holds it, in the dry run as in the applied
run. The fold itself is exercised against a disposable graph in
``test_fold_reversal``; these checks drive the command's own printing from the
result it is given, so a field that stops being printed fails here rather than
in a live run.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from click.testing import CliRunner

from iter_codex.cli.sn import sn

OLD = "probe_density_at_the_wall"
INTO = "density_at_the_wall"
DETECTOR = "first_local_tangential_coordinate_of_detector"
OPTICAL = "first_local_tangential_coordinate_of_optical_element"
SOURCE = "dd:spectrometer_uv/channel/detector/outline/x1"
PATH = "spectrometer_uv/channel/detector/outline/x1"


def _kept_result() -> dict[str, Any]:
    """The result of a reversal that kept two fields, one source and one path."""
    return {
        "ok": True,
        "old_id": OLD,
        "into_id": INTO,
        "predecessor_stage": "accepted",
        "fold_change_id": "sn-change:fold",
        "change_id": "sn-change:reversal",
        "text_digest_before_fold": {
            "retired": "efb3f44eb95a" * 2,
            "surviving": "04e0bf6edc5e" * 2,
        },
        "documentation_lifecycle_kept": [
            {
                "name": "retired name",
                "field": "docs_stage",
                "kept": "pending",
                "fold_left": "exhausted",
                "pre_fold": "exhausted",
            },
            {
                "name": "retired name",
                "field": "generate_docs_count",
                "kept": 4,
                "fold_left": 0,
                "pre_fold": 0,
            },
        ],
        "sources_kept": [{"source": SOURCE, "held_by": DETECTOR, "fold_left": OPTICAL}],
        "backings_kept": [{"backing": PATH, "held_by": DETECTOR, "fold_left": OPTICAL}],
        "mutation_plan": {
            "retired_name": {
                "set": ["name_stage", "source_paths"],
                "remove": ["superseded_from_stage"],
            },
            "surviving_name": {"set": ["source_paths"]},
            "sources_to_retired": [
                {
                    "source": "dd:camera/aperture/outline/x1",
                    "remove_bindings_to": [INTO],
                    "bind_to": OLD,
                }
            ],
            "backings_to_retired": [
                {
                    "backing": "camera/aperture/outline/x1",
                    "remove_projections_to": [INTO],
                    "bind_to": OLD,
                }
            ],
            "lineage_removed": {"start": INTO, "type": "REFINED_FROM", "end": OLD},
            "change_row": {
                "operation": "unfold_identity",
                "from": INTO,
                "to": OLD,
            },
            "active_writers": [],
        },
    }


def _run(*args: str) -> str:
    runner = CliRunner()
    with patch(
        "iter_codex.standard_names.edit.reverse_fold", return_value=_kept_result()
    ):
        result = runner.invoke(
            sn, ["reverse-fold", OLD, "--into", INTO, "--reason", "distinct", *args]
        )
    assert result.exit_code == 0, result.output
    return result.output


def test_the_dry_run_prints_every_kept_item_with_its_value_and_holder() -> None:
    output = _run("--dry-run")

    assert f"would restore {OLD} at name_stage=accepted" in output
    assert (
        "keep retired name docs_stage at 'pending' "
        "(fold left 'exhausted', pre-fold was 'exhausted')" in output
    )
    assert (
        "keep retired name generate_docs_count at 4 (fold left 0, pre-fold was 0)"
        in output
    )
    assert (
        f"keep source {SOURCE} on {DETECTOR} (the fold left it on {OPTICAL})" in output
    )
    assert f"keep path {PATH} on {DETECTOR} (the fold left it on {OPTICAL})" in output
    assert "reversal change:" not in output


def test_the_applied_run_prints_the_same_kept_items_and_its_change_id() -> None:
    output = _run()

    assert f"restored {OLD} at name_stage=accepted" in output
    assert (
        "keep retired name docs_stage at 'pending' "
        "(fold left 'exhausted', pre-fold was 'exhausted')" in output
    )
    assert (
        f"keep source {SOURCE} on {DETECTOR} (the fold left it on {OPTICAL})" in output
    )
    assert f"keep path {PATH} on {DETECTOR} (the fold left it on {OPTICAL})" in output
    assert "reversal change: sn-change:reversal" in output
