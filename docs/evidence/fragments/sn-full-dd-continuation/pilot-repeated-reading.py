"""Drive the repeated pilot's blind reading through the owners of each step.

Every step already has an owner and this script copies none of them: the sample
and the planted sound items come from ``pilot-sample.py``, the sheet and the
labels from ``pilot-sheet.py``, one reader from ``pilot-read.py`` and the join
from ``pilot-score.py``. What a second run needs on top is the part no step
owns: the order, the filed commands, and the two plant checks the section's
negative control states.

The stages are separate so a spend stop cannot lose a paid reading:

``prepare``  sample, planted items and sheet; refuses to overwrite a sheet.
``read``     one reader per ``--reader``, each into its own verdict file.
``score``    the join, plus the plant checks, into the committed record.

The plant checks are the section's negative control, measured rather than
asserted: every planted defective item must be flagged by both readers, and
every planted sound item by neither. A failure names the items, so the record
carries the evidence rather than a verdict alone.

    pilot-repeated-reading.py --stage prepare --workdir <run dir>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
PYTHON = sys.executable


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")


def run(command: list[str], log: Path) -> None:
    """Run one owner's command, keeping its whole output beside the record."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        handle.write("# command: " + " ".join(command) + "\n")
        handle.flush()
        completed = subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, cwd=str(HERE.parents[3])
        )
        handle.write(f"\nEXIT={completed.returncode}\n")
    if completed.returncode != 0:
        raise SystemExit(f"{log}: exited {completed.returncode}; see {log}")


def stage_prepare(workdir: Path, cohort: Path, sound: int, seed: int) -> dict:
    sample = workdir / "pilot-repeated-sample.json"
    plants = workdir / "pilot-repeated-plants.json"
    sheet = workdir / "pilot-repeated-sheet.json"
    labels = workdir / "pilot-repeated-labels.json"
    if sheet.exists():
        raise SystemExit(
            f"{sheet} exists; a second sheet would not be blind to the first"
        )
    verbose = HERE / "pilot-plants-defective.json"
    run(
        [
            PYTHON,
            str(HERE / "pilot-sample.py"),
            "--cohort",
            str(cohort),
            "--sample",
            str(sample),
            "--plants",
            str(plants),
            "--defective",
            str(verbose),
            "--sound",
            str(sound),
            "--seed",
            str(seed),
        ],
        workdir / "pilot-repeated-sample.log",
    )
    run(
        [
            PYTHON,
            str(HERE / "pilot-sheet.py"),
            "--sample",
            str(sample),
            "--plants",
            str(plants),
            "--out",
            str(sheet),
            "--labels",
            str(labels),
            "--seed",
            str(seed),
        ],
        workdir / "pilot-repeated-sheet.log",
    )
    return {
        "sample": str(sample),
        "plants": str(plants),
        "sheet": str(sheet),
        "labels": str(labels),
        "sample_items": len(json.loads(sample.read_text())["items"]),
    }


def stage_read(workdir: Path, readers: list[str], limit: int) -> dict:
    sheet = workdir / "pilot-repeated-sheet.json"
    verdicts = {}
    for model in readers:
        out = workdir / f"pilot-repeated-verdicts-{slug(model)}.json"
        run(
            [
                PYTHON,
                str(HERE / "pilot-read.py"),
                "--sheet",
                str(sheet),
                "--model",
                model,
                "--out",
                str(out),
                "--limit",
                str(limit),
            ],
            workdir / f"pilot-repeated-read-{slug(model)}.log",
        )
        verdicts[model] = str(out)
    return {"verdicts": verdicts}


def stage_score(workdir: Path, readers: list[str], bar: float) -> dict:
    labels = json.loads((workdir / "pilot-repeated-labels.json").read_text())["labels"]
    verdicts = {
        model: json.loads(
            (workdir / f"pilot-repeated-verdicts-{slug(model)}.json").read_text()
        )
        for model in readers
    }
    score = HERE / "pilot-repeated-score.json"
    command = [
        PYTHON,
        str(HERE / "pilot-score.py"),
        "--labels",
        str(workdir / "pilot-repeated-labels.json"),
        "--out",
        str(score),
        "--bar",
        str(bar),
    ]
    for model in readers:
        command += [
            "--verdicts",
            str(workdir / f"pilot-repeated-verdicts-{slug(model)}.json"),
        ]
    run(command, workdir / "pilot-repeated-score.log")

    def flagged(model: str, item: str) -> bool:
        for row in verdicts[model]["items"]:
            if row["id"] == item:
                return row["verdict"] == "defective"
        return False

    defective = [
        i
        for i, lab in labels.items()
        if lab["kind"] == "planted" and lab["label"] == "defective"
    ]
    sound = [
        i
        for i, lab in labels.items()
        if lab["kind"] == "planted" and lab["label"] == "sound"
    ]
    missed_by_both = [i for i in defective if not all(flagged(m, i) for m in readers)]
    flagged_on_sound = [i for i in sound if any(flagged(m, i) for m in readers)]
    plants = {
        "planted_defective": len(defective),
        "defective_flagged_by_both": len(defective) - len(missed_by_both),
        "defective_missed_by_at_least_one": missed_by_both,
        "planted_sound": len(sound),
        "sound_flagged_by_neither": len(sound) - len(flagged_on_sound),
        "sound_flagged_by_at_least_one": flagged_on_sound,
        "both_readers_flag_every_planted_defect": not missed_by_both,
        "neither_reader_flags_a_planted_sound": not flagged_on_sound,
    }
    record = json.loads(score.read_text())
    record["plants"] = plants
    score.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(plants, indent=1))
    return plants


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("prepare", "read", "score"), required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--cohort", default=str(HERE / "pilot-repeated-cohort.json"))
    ap.add_argument("--reader", action="append", default=[])
    ap.add_argument("--sound", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bar", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261216)
    args = ap.parse_args()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        result = stage_prepare(workdir, Path(args.cohort), args.sound, args.seed)
    elif args.stage == "read":
        if len(args.reader) != 2:
            raise SystemExit("--stage read needs exactly two --reader models")
        result = stage_read(workdir, args.reader, args.limit)
    else:
        if len(args.reader) != 2:
            raise SystemExit("--stage score needs exactly two --reader models")
        result = stage_score(workdir, args.reader, args.bar)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
