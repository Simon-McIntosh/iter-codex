"""Project a disposable group planted above the bar through the real gate.

The group is built in memory and has no graph identity, so this is a projection
rather than a release: it asks the shipped gate, reading the committed ruling,
what it would say about a group whose audited defect rate is above the bar.
Nothing is written anywhere; the command prints one JSON document.

The members and the audit-record builder are the gate's own test fixture, so
the projection differs from a planted test only in that it reports instead of
asserting, and in reading the live committed ruling.
"""

import json
import sys
import tempfile
from pathlib import Path

from tests.standard_names.test_release_group_bar import (
    _gate,
    _member,
    _ruled,
    _write_audit_record,
)


def main() -> int:
    names = [
        "disposable_group_member_equilibrium_axis_height",
        "disposable_group_member_equilibrium_boundary_gap",
        "disposable_group_member_equilibrium_elongation",
        "disposable_group_member_equilibrium_toroidal_current",
    ]
    candidates = {name: _member(name) for name in names}
    defective = names[2]
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        _write_audit_record(
            directory,
            candidates,
            defects={defective: ["definition_contradicts_source"]},
        )
        result = _gate(
            members=dict.fromkeys(candidates, "accepted"),
            candidates=candidates,
            audit_dir=directory,
        )

    causes = sorted({str(issue["type"]) for issue in result.issues})
    payload = {
        "projection": "disposable group planted above the ruled bar",
        "group": "equilibrium",
        "members": len(candidates),
        "planted_defective": [defective],
        "bar": {
            "source": "imas_codex/standard_names/release_bar.json",
            "max_defect_rate": _ruled().max_defect_rate,
            "class_maximum": _ruled().class_maxima.get("definition_contradicts_source"),
        },
        "gate": "group_release_bar",
        "passed": result.passed,
        "all_gates_passed": result.passed,
        "causes": causes,
        "issues": result.issues,
        "wrote": "nothing: no graph write, no catalog, no audit record outside a temporary directory",
    }
    json.dump(payload, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")
    return 0 if not result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
