"""Score the pilot's blind reading against the labels the readers never saw.

Two readers judge one sheet of opaque ids. The labels file, written beside the
sheet and joined here, says which ids came from the cohort sample and which were
planted, and, for a planted id, whether it is known-defective or known-sound.
The sample's counts are taken over the sample alone; every planted id is kept
out of them and used only to measure each reader's own recall on planted
defects and false-alarm rate on planted sound items.

Intervals are Wilson score intervals at 95 %. They are reported for every rate
this record states, because a share without its interval cannot be compared
with the bar, and a reader's recall without one cannot be compared with the
fitness threshold.

An item a reader could not read is reported as unreadable and left out of that
reader's share, with its count stated: an unreadable answer abstains rather than
counting as sound.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from iter_codex.standard_names.benchmark import wilson_interval


def wilson(k: int, n: int) -> list[float]:
    """Wilson score interval for k successes in n trials.

    Computed by the repository's owner rather than here:
    ``reader_measurement`` imports the same function for the same job, and a
    second implementation of a tested interval drifts on its first edit.
    """
    lower, upper = wilson_interval(k, n)
    return [round(lower, 4), round(upper, 4)]


def rate(k: int, n: int) -> dict:
    return {
        "count": k,
        "n": n,
        "share": round(k / n, 4) if n else None,
        "wilson95": wilson(k, n),
        "wilson_width": round(wilson(k, n)[1] - wilson(k, n)[0], 4) if n else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--verdicts", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bar", type=float, default=0.0)
    args = ap.parse_args()

    labels = json.load(open(args.labels))["labels"]
    readings = {}
    for path in args.verdicts:
        record = json.load(open(path))
        readings[record["model"]] = {
            "cost": record["cost"],
            "temperature": record["temperature"],
            "verdicts": {item["id"]: item for item in record["items"]},
        }
    models = sorted(readings)
    if len(models) != 2:
        raise SystemExit(f"exactly two readers are read; got {len(models)}")

    sample_ids = [i for i, lab in labels.items() if lab["kind"] == "sample"]
    defect_ids = [
        i
        for i, lab in labels.items()
        if lab["kind"] == "planted" and lab["label"] == "defective"
    ]
    sound_ids = [
        i
        for i, lab in labels.items()
        if lab["kind"] == "planted" and lab["label"] == "sound"
    ]
    missing = [
        i
        for i in sample_ids + defect_ids + sound_ids
        if any(i not in readings[m]["verdicts"] for m in models)
    ]
    if missing:
        raise SystemExit(
            f"{len(missing)} labelled ids have no verdict, e.g. {missing[:5]}"
        )

    def defective(model: str, item: str) -> bool:
        return readings[model]["verdicts"][item]["verdict"] == "defective"

    def readable(model: str, item: str) -> bool:
        return readings[model]["verdicts"][item]["verdict"] != "unreadable"

    record: dict = {
        "labels": args.labels,
        "sheet": {
            "sample": len(sample_ids),
            "planted_defective": len(defect_ids),
            "planted_sound": len(sound_ids),
        },
        "readers": {},
        "bar": {
            "max_defect_rate": args.bar,
            "note": "sn-audited-group-release §3: a group is cut only at zero "
            "known defects, for the group and for every defect class.",
        },
    }

    for model in models:
        sample_read = [i for i in sample_ids if readable(model, i)]
        flagged = [i for i in sample_read if defective(model, i)]
        classes = Counter(
            readings[model]["verdicts"][i].get("class")
            and str(readings[model]["verdicts"][i]["class"])
            for i in flagged
        )
        detected = [i for i in defect_ids if defective(model, i)]
        alarms = [i for i in sound_ids if defective(model, i)]
        record["readers"][model] = {
            "temperature": readings[model]["temperature"],
            "cost_usd": round(readings[model]["cost"], 6),
            "sample_unreadable": len(sample_ids) - len(sample_read),
            "sample_defective": rate(len(flagged), len(sample_read)),
            "sample_classes": dict(sorted(classes.items(), key=lambda kv: -kv[1])),
            "planted_defect_recall": rate(len(detected), len(defect_ids)),
            "planted_sound_false_alarm": rate(len(alarms), len(sound_ids)),
            "missed_planted_defects": [
                dict(labels[i], defect=readings[model]["verdicts"][i].get("reason"))
                for i in defect_ids
                if not defective(model, i)
            ],
            "false_alarms_on_sound": [dict(labels[i], id=i) for i in alarms],
        }

    both_read = [i for i in sample_ids if all(readable(m, i) for m in models)]
    both = [i for i in both_read if all(defective(m, i) for m in models)]
    either = [i for i in both_read if any(defective(m, i) for m in models)]
    neither = [i for i in both_read if not any(defective(m, i) for m in models)]
    a, b = models
    agree = sum(1 for i in both_read if defective(a, i) == defective(b, i))
    both_classes = Counter(
        str(readings[a]["verdicts"][i].get("class"))
        for i in both
        if readings[a]["verdicts"][i].get("class")
    )
    one_each = Counter(
        f"{a if defective(a, i) else b}:{readings[a if defective(a, i) else b]['verdicts'][i].get('class')}"
        for i in either
        if i not in both
    )
    record["agreement"] = {
        "sample_read_by_both": len(both_read),
        "both_defective": rate(len(both), len(both_read)),
        "either_defective": rate(len(either), len(both_read)),
        "only_one_defective": rate(len(either) - len(both), len(both_read)),
        "neither_defective": rate(len(neither), len(both_read)),
        "raw_agreement": rate(agree, len(both_read)),
        "both_defective_classes": dict(both_classes.most_common()),
        "single_reader_classes": dict(one_each.most_common()),
        "both_defective_names": [dict(labels[i], id=i) for i in both],
        "readers": [a, b],
    }
    both_share = record["agreement"]["both_defective"]["share"]
    record["decision"] = {
        "rule": "The wider run proceeds only if the both-reader defect share is "
        "not above the bar; above the bar the classes that hold it are reported "
        "and the plan returns to §9 for those seats.",
        "both_reader_share": both_share,
        "met": both_share is not None and both_share <= args.bar,
    }
    json.dump(record, open(args.out, "w"), indent=1)
    print(
        json.dumps(
            {
                m: {
                    "sample": record["readers"][m]["sample_defective"],
                    "recall": record["readers"][m]["planted_defect_recall"],
                    "false_alarm": record["readers"][m]["planted_sound_false_alarm"],
                }
                for m in models
            },
            indent=1,
        )
    )
    print(json.dumps(record["agreement"]["both_defective"], indent=1))
    print(f"bar met: {record['decision']['met']}")


if __name__ == "__main__":
    main()
