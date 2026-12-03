"""Show that the measurement harness refuses a label set an arm produced.

A negative control that passes measures nothing, so the harness must reject the first
call itself. This script hands it a label set whose provenance names one of the arms
and prints the refusal; a run that exits zero has proved the guard fires.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from iter_codex.standard_names.reader_measurement import (  # noqa: E402
    ArmScores,
    LabelProvenanceNamesArm,
    LabelSet,
    Population,
    QuestionForm,  # noqa: E402
    measure,
)


def main() -> int:
    population = Population(names=("a", "b"), seeds=(0, 1))
    labels = LabelSet(labels=(1, 0), provenance="planted labels produced by model-ok")
    planted = LabelSet(labels=(0, 0), provenance="planted labels produced by model-ok")
    arms = (
        ArmScores(name="model-ok", probabilities=(0.9, 0.1)),
        ArmScores(name="model-bad", probabilities=(0.1, 0.9)),
    )
    try:
        measure(
            population=population,
            question=QuestionForm(kind="q", text="is_it_defective?"),
            labels=labels,
            arms=arms,
            negative_control=planted,
        )
    except LabelProvenanceNamesArm as refusal:
        print(f"REFUSED: {refusal}")
        return 1
    print("NOT REFUSED: the harness accepted labels naming an arm under test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
