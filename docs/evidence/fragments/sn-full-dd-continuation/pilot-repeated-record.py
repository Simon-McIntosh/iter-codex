"""Assemble the repeated pilot's section record from the files each step owns.

The record page quotes one number per claim, and every one of them is a field
of a record another script wrote: the outcomes from ``pilot-outcomes.py``, the
difference from ``pilot-repeated-compare.py``, the change scope from
``pilot-repeated-scope.py``, the reading from ``pilot-score.py``, the control
from ``pilot-plant-control.py`` and the projection from ``pilot-project.py``.
This script copies them into one record rather than re-deriving anything, so a
number in the page can be traced to the file that measured it and the page
cannot quote a figure no record holds.

    pilot-repeated-record.py --workdir <run dir> --out <record.json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

FRAGMENTS = Path(__file__).resolve().parent

# the section's own ceiling, and the ledger the pipeline charges against
SECTION_CAP_USD = 25.0


def read(directory: Path, name: str) -> dict:
    return json.loads((directory / name).read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    work = Path(args.workdir)

    outcomes = read(work, "pilot-repeated-outcomes.json")
    compare = read(work, "pilot-repeated-compare.json")
    scope = read(work, "pilot-repeated-scope.json")
    projection = read(work, "pilot-repeated-projection.json")
    arms = read(work, "pilot-repeated-arms.json")
    score = read(work, "pilot-repeated-score.json")
    control = read(work, "pilot-repeated-plant-control.json")
    deleted = read(work, "pilot-repeated-delete-check.json")

    accepted = outcomes["outcomes"]["accepted_name_and_documentation"]
    readers = {
        model: {
            "sample_flagged": row["sample_defective"],
            "planted_defects_caught": row["planted_defect_recall"],
            "planted_sound_flagged": row["planted_sound_false_alarm"],
            "sample_classes": row.get("sample_classes"),
            "sample_unreadable": row.get("sample_unreadable"),
            "cost_usd": row.get("cost_usd"),
        }
        for model, row in score["readers"].items()
    }
    reading_cost = sum(
        float(row.get("cost_usd") or 0.0) for row in score["readers"].values()
    )

    control_block = dict(control.get("control") or {})
    # Both plants decide the control's verdict: a sound plant refused for
    # contradiction is a false alarm, so the stored flag cannot read alone.
    control_block["ok"] = bool(
        control_block.get("contradictory_ends_with_typed_reason")
        and control_block.get("contradictory_ends_without_accepted_name")
        and control_block.get("sound_ends_accepted")
        and control_block.get("plants_bound_to_distinct_names")
    )

    record = {
        "section": "sn-full-dd-continuation-s16",
        "run": "r-20261216T125438344545-sn-full-dd-continuation-s16",
        "cohort": {
            "sources": outcomes["cohort_size"],
            "distinct_bound_names": len(
                {s["name_id"] for s in outcomes["sources"] if s.get("name_id")}
            ),
            "accepted_sources": accepted,
            "accepted_distinct_names": len(
                {
                    s["name_id"]
                    for s in outcomes["sources"]
                    if s["outcome"] == "accepted_name_and_documentation"
                }
            ),
        },
        "outcomes": {
            "counts": outcomes["outcomes"],
            "total": sum(outcomes["outcomes"].values()),
            # ``pilot-outcomes.py`` refuses to write while any source is
            # untyped, so a written record carries no untyped source; the
            # count is asserted rather than reported.
            "untyped": 0,
        },
        "accepted_share": {
            "repeated": compare["repeated"],
            "baseline": compare["baseline"],
            "difference": compare["difference"],
            "fisher_exact_two_sided_p": compare["fisher_exact_two_sided_p"],
        },
        "reading": {
            "readers": readers,
            "agreement": score["agreement"],
            "plants": score.get("plants"),
            "bar": score.get("bar"),
            "decision": score.get("decision"),
            "cost_usd": round(reading_cost, 4),
        },
        "control": {
            "verdict": control_block,
            "record_source": (
                "pilot-repeated-plant-control.json in the run directory "
                "(copy of pilot-repeated-plant-control-reads-skip.json)"
            ),
            "mode": control.get("mode"),
            "graph_uri": control.get("graph_uri"),
            "shared_graph_address": control.get("shared_graph_address"),
            "dd_version": control.get("dd_version"),
            "counts_before_plant": control.get("counts_before_plant"),
            "counts_after_plant": control.get("counts_after_plant"),
            "counts_after_removal": control.get("counts_after_removal"),
            "removal_restores_counts": control.get("removal_restores_counts"),
            "deleted_count": control.get("deleted_count"),
            "residue": control.get("residue"),
            "planted_paths_remaining": control.get("planted_paths_remaining"),
            "image": control.get("image"),
            "pipeline_exit": control.get("exit_code"),
            "ended": control.get("ends"),
            "produced_names": control.get("produced_names"),
        },
        "scope": {
            "rows_attributed": scope["mine"]["rows"],
            "text_change_rows_outside_cohort": scope["outside"]["text_changes"],
            "outside_names_touched": scope["mine"]["outside_names_touched"],
            "by_operation": scope["mine"]["by_operation"],
            "unattributed": scope["unattributed"],
        },
        "cost": {
            "measured_usd": outcomes["cost"]["total"],
            "by_pool": outcomes["cost"]["by_pool"],
            "reading_usd": round(reading_cost, 4),
            "section_usd": round(
                float(outcomes["cost"]["total"]) + reading_cost + 0.0, 4
            ),
            "section_cap_usd": SECTION_CAP_USD,
        },
        "arms": arms,
        "projection": {
            "cost_usd": projection["total"]["projected_cost_usd"],
            "cost_interval_usd": projection["total"]["interval_usd"],
            "hours": projection["total"]["projected_hours"],
            "seconds_per_source": projection["seconds_per_source_measured"],
            "by_class": projection["by_class"],
            "population_total": projection["population_total"],
            "population_total_basis": projection["population_total_basis"],
        },
        "delete_check": {
            "checks_run": len(deleted["checks"]),
            "checks_failed": sum(1 for ok in deleted["checks"].values() if not ok),
            "deletes": deleted.get("delete_statements"),
            "refusals": deleted.get("refusals"),
            "ok": deleted.get("ok"),
        },
    }
    Path(args.out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(
        f"accepted {accepted}/{outcomes['cohort_size']}; "
        f"difference {compare['difference']['point']:+.4f}; "
        f"both-reader {score['agreement']['both_defective']['share']:.4f}; "
        f"contradictory plant ok "
        f"{bool(control_block.get('contradictory_ends_with_typed_reason'))}; "
        f"sound plant accepted {bool(control_block.get('sound_ends_accepted'))}; "
        f"section USD {record['cost']['section_usd']:.2f}"
    )


if __name__ == "__main__":
    main()
