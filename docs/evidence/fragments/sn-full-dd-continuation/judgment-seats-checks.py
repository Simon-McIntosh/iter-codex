"""Read the live seat facts the judgment-seat record cites.

Prints, and asserts, the facts that cannot be read from source alone: the
rules version the process resolves, the digest of the question the whole-rule
reader actually sends, the bar it applies, the model each seat resolves to,
and whether the seat's own refusal and the acceptance mapping agree at the
bar. Every line is a fact about the code as it loads in this checkout.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from iter_codex.settings import get_model
from iter_codex.standard_names import name_reading
from iter_codex.standard_names.defaults import DEFAULT_MIN_SCORE
from iter_codex.standard_names.review.cascade import (
    reader_decision_score,
    reader_refuses,
)

ROOT = Path(__file__).resolve().parents[4]
THRESHOLDS = ROOT / "iter_codex/standard_names/review/cascade_thresholds.json"


def digest(obj: object) -> str:
    """The digest production records: sha256 of the breaks instructions text."""
    return hashlib.sha256(str(obj).encode()).hexdigest()


def main() -> int:
    version = name_reading.rules_version()
    question = name_reading.whole_rule_question()
    bar = name_reading.adopted_threshold()
    # The recorded digest covers the breaks instructions only, the same text
    # AdoptedCatalogRead.to_record() stamps.
    seat_digest = digest(question["breaks"]["instructions"])

    print(f"rules_version={version}")
    print(f"whole_rule_question_sha256={seat_digest}")
    print(f"whole_rule_bar={bar!r}")
    print(f"min_score={DEFAULT_MIN_SCORE!r}")

    print("seat_models:")
    for section in (
        name_reading.ADOPTED_SEAT,
        "sn-name-reading",
        "sn-judge",
        "sn-docs",
        "sn-refine",
        "sn-escalation",
        "sn-family-consistency",
        "sn-parent-enrich",
        "sn-domain-tree",
        "sn-prose-adjudicator",
        "sn-compose",
    ):
        print(f"  {section}={get_model(section)}")

    chat = name_reading.CHAT_SEAT
    print(f"chat_seat_model={chat.model}")
    print(f"chat_seat_bar={chat.threshold!r}")
    print(f"chat_seat_rules_version={chat.rules_version}")
    print(f"chat_seat_question_sha256={chat.question_sha256}")

    at_bar = reader_refuses(bar, bar)
    at_bar_score = reader_decision_score(
        bar, threshold=bar, min_score=DEFAULT_MIN_SCORE
    )
    print("boundary_at_bar:")
    print(f"  refuses={at_bar}")
    print(f"  score={at_bar_score!r}")
    print(f"  accepts_at_min_score={not at_bar_score < DEFAULT_MIN_SCORE}")
    below = bar * (1 - 1e-12)
    above = bar * (1 + 1e-12)
    print(f"  just_below_refuses={reader_refuses(below, bar)}")
    print(f"  just_above_refuses={reader_refuses(above, bar)}")

    data = json.loads(THRESHOLDS.read_text())
    raw = json.dumps(data)
    print("cascade_calibration:")
    print(f"  schema={data['schema']}")
    print(f"  content_sha256={data['content_sha256']}")
    print(f"  has_rules_version={'rules_version' in raw}")
    print(f"  has_question_digest={'question_sha256' in raw}")
    for axis in ("name", "docs"):
        block = data[axis]
        print(
            f"  {axis}: n={block['n']} threshold={block['accept_threshold']!r} "
            f"score_kind={block['score_kind']} "
            f"validation_n={block['report']['validation']['n']}"
        )

    failures = []
    if version != "3.16":
        failures.append(f"live rules version moved to {version}")
    if seat_digest != (
        "7859329265ff7a138a3c1f40cb12d3a50d01e90ab83edf4f64fe9fc6b1a89eca"
    ):
        failures.append("the production question no longer matches the measured one")
    if not at_bar:
        failures.append("the seat no longer refuses at the bar")
    if at_bar_score != DEFAULT_MIN_SCORE:
        failures.append("the mapping no longer places the bar at min_score")
    for failure in failures:
        print(f"MISMATCH: {failure}")
    print("EXIT=0" if not failures else "EXIT=1")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
