"""Measure dangling and missing ``name:`` links across the live catalog.

Dangling links are read by the resolver's own predicate
(:func:`find_dangling_doc_links`). Missing links are prose mentions of a live
catalog name found by :func:`find_name_mentions` in either free-text field a
live name carries, its ``documentation`` and its ``description``; a decision
reader then chooses which of those candidates the text genuinely names.
Recall and precision are scored per field on two blind hand-labelled samples,
one drawn from documentation texts and one from descriptions.

Phases
------
``packet``
    Write the blind labelling packet: a seeded sample from each field and the
    mention candidates code found in that field's text, with no reader output.
``measure``
    Read the hand labels, ask the decision reader, score per field and
    combined, run the negative controls, and write the JSON record.

Environment
-----------
Run with the project environment on the main checkout's virtualenv, from the
worktree root, e.g.::

    UV_PROJECT_ENVIRONMENT=/home/ITER/mcintos/Code/imas-codex/.venv \
      PYTHONPATH="$PWD" uv run --no-sync python \
      docs/evidence/fragments/decision-reading-lifts-sn-quality/decision-reading-lifts-sn-quality-s8.py measure
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PACKET_PATH = HERE / "decision-reading-lifts-sn-quality-s8-packet.json"
LABELS_PATH = HERE / "decision-reading-lifts-sn-quality-s8-labels.json"
DESCRIPTION_LABELS_PATH = (
    HERE / "decision-reading-lifts-sn-quality-s8-description-labels.json"
)
RECORD_PATH = HERE / "decision-reading-lifts-sn-quality-s8.json"
CONTROL_LOG_PATH = HERE / "decision-reading-lifts-sn-quality-s8-negative-control.log"

DOCUMENTATION_SAMPLE_SIZE = 100
DOCUMENTATION_SAMPLE_SEED = 20261203
DESCRIPTION_SAMPLE_SIZE = 40
DESCRIPTION_SAMPLE_SEED = 20261204
READER_SEAT = "local/deepseek-v4.1-flash"

LIVE_NAME_QUERY = (
    "MATCH (s:StandardName) WHERE s.name_stage IN ['accepted', 'approved'] "
    "RETURN s.id AS id, coalesce(s.physics_domain, '(none)') AS domain, "
    "s.description AS description, s.documentation AS documentation "
    "ORDER BY s.id"
)


def load_population() -> list[dict[str, Any]]:
    from iter_codex.graph import GraphClient

    with GraphClient() as gc:
        return list(gc.query(LIVE_NAME_QUERY))


def live_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {row["id"] for row in rows}


def dangling_links() -> list[dict[str, Any]]:
    from iter_codex.graph import GraphClient
    from iter_codex.standard_names.graph_store.graph_doc_links import (
        find_dangling_doc_links,
    )

    with GraphClient() as gc:
        return [
            {
                "documenting_id": link.documenting_id,
                "target": link.target,
                "successor": link.successor,
            }
            for link in find_dangling_doc_links(gc)
        ]


MENTION_FIELDS = ("documentation", "description")


def mention_occurrences(
    rows: list[dict[str, Any]], known: set[str]
) -> dict[str, list[dict[str, Any]]]:
    """Prose mentions of another live name, in each text field of a live name."""
    from iter_codex.standard_names.doc_links import find_name_mentions

    by_doc: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        mentions = [
            {"name": mention.name, "phrase": mention.phrase, "field": field}
            for field in MENTION_FIELDS
            for mention in find_name_mentions(row[field] or "", known=known)
            if mention.name != row["id"]
        ]
        if mentions:
            by_doc[row["id"]] = mentions
    return by_doc


def _field_candidates(
    mentions: dict[str, list[dict[str, Any]]], field: str
) -> list[str]:
    return sorted(
        doc_id
        for doc_id, items in mentions.items()
        if any(item["field"] == field for item in items)
    )


def write_packet(
    rows: list[dict[str, Any]], mentions: dict[str, list[dict[str, Any]]]
) -> None:
    domains = {row["id"]: row["domain"] for row in rows}
    texts = {
        field: {row["id"]: row[field] or "" for row in rows} for field in MENTION_FIELDS
    }

    def stratum(field: str, size: int, seed: int, exclude: set[str]) -> list[dict]:
        candidates = [
            doc for doc in _field_candidates(mentions, field) if doc not in exclude
        ]
        rng = random.Random(seed)
        chosen = sorted(rng.sample(candidates, min(size, len(candidates))))
        return [
            {
                "id": doc_id,
                "domain": domains[doc_id],
                "field": field,
                "text": texts[field][doc_id],
                "candidates": sorted(
                    {
                        item["name"]
                        for item in mentions[doc_id]
                        if item["field"] == field
                    }
                ),
            }
            for doc_id in chosen
        ]

    documentation_sample = stratum(
        "documentation", DOCUMENTATION_SAMPLE_SIZE, DOCUMENTATION_SAMPLE_SEED, set()
    )
    description_sample = stratum(
        "description",
        DESCRIPTION_SAMPLE_SIZE,
        DESCRIPTION_SAMPLE_SEED,
        {item["id"] for item in documentation_sample},
    )
    packet = {
        "population": len(rows),
        "documentation_sample_seed": DOCUMENTATION_SAMPLE_SEED,
        "documentation_candidate_documents": len(
            _field_candidates(mentions, "documentation")
        ),
        "documentation_sample": documentation_sample,
        "description_sample_seed": DESCRIPTION_SAMPLE_SEED,
        "description_candidate_documents": len(
            _field_candidates(mentions, "description")
        ),
        "description_sample": description_sample,
    }
    PACKET_PATH.write_text(json.dumps(packet, indent=2) + "\n")
    print(
        f"wrote {PACKET_PATH} ({len(documentation_sample)} documentation texts, "
        f"{len(description_sample)} descriptions)"
    )


def reader_question(packet_item: dict[str, Any]) -> list[dict[str, str]]:
    candidates = "\n".join(f"- {name}" for name in packet_item["candidates"])
    return [
        {
            "role": "system",
            "content": (
                "You read one standard-name documentation text and decide which "
                "of a list of catalog quantities the text names in prose. A "
                "catalog quantity is named only when the text refers to that "
                "quantity itself, not when its words merely occur as part of a "
                "longer name or as ordinary English. Answer with a single JSON "
                'object of the form {"ids": ["<candidate id>", ...]} holding '
                "exactly the candidate ids the text itself names, and nothing "
                "else. Use an empty list when the text names none of them."
            ),
        },
        {
            "role": "user",
            "content": (
                "Documentation text:\n\n"
                f"{packet_item['text']}\n\n"
                "Candidate catalog quantities mentioned in this text:\n"
                f"{candidates}\n\n"
                "Return the candidate ids the text itself names."
            ),
        },
    ]


def ask_reader(items: list[dict[str, Any]]) -> tuple[dict[str, list[str]], float]:
    from pydantic import BaseModel, Field

    from iter_codex.discovery.base.llm import call_llm_structured

    class MentionChoice(BaseModel):
        ids: list[str] = Field(
            description="candidate ids the documentation text itself names"
        )

    chosen: dict[str, list[str]] = {}
    spend = 0.0
    for item in items:
        answer, cost, _tokens = call_llm_structured(
            model=READER_SEAT,
            messages=reader_question(item),
            response_model=MentionChoice,
            temperature=0.0,
            timeout=600,
            service="standard-names",
        )
        allowed = set(item["candidates"])
        chosen[item["id"]] = sorted(
            {identity for identity in answer.ids if identity in allowed}
        )
        spend += float(cost or 0.0)
    return chosen, spend


def rates(tp: int, fp: int, fn: int) -> dict[str, Any]:
    from iter_codex.standard_names.benchmark import wilson_interval

    def interval(count: int, total: int) -> dict[str, Any] | None:
        if not total:
            return None
        lower, upper = wilson_interval(count, total)
        return {"rate": count / total, "wilson_95": [float(lower), float(upper)]}

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "recall": interval(tp, tp + fn),
        "precision": interval(tp, tp + fp),
    }


def score(chosen: dict[str, list[str]], labels: dict[str, list[str]]) -> dict[str, Any]:
    tp = fp = fn = 0
    per_doc = []
    for doc_id, truth in sorted(labels.items()):
        picked = set(chosen.get(doc_id, []))
        expected = set(truth)
        doc_tp = len(picked & expected)
        tp += doc_tp
        fp += len(picked - expected)
        fn += len(expected - picked)
        per_doc.append(
            {
                "id": doc_id,
                "labelled": sorted(expected),
                "chosen": sorted(picked),
                "missed": sorted(expected - picked),
                "spurious": sorted(picked - expected),
            }
        )
    return {"mention_level": rates(tp, fp, fn), "per_document": per_doc}


def negative_control(rows: list[dict[str, Any]], known: set[str]) -> dict[str, Any]:
    """Plant a missing mention and a dangling link; show each is reported."""
    from iter_codex.standard_names.doc_links import find_name_mentions
    from iter_codex.standard_names.graph_store.graph_doc_links import (
        _LIVE_TARGETS_QUERY,
        _SUCCESSOR_QUERY,
        find_dangling_doc_links,
    )

    planted_name = sorted(known)[0]
    phrase = planted_name.replace("_", " ")
    text = f"The plasma is described here only through the {phrase} of the discharge."
    planted_mentions = [
        mention.name
        for mention in find_name_mentions(text, known=known)
        if mention.name == planted_name
    ]

    class _ControlGraph:
        def __init__(self) -> None:
            self.rows = [
                {
                    "id": "control_documentation_owner",
                    "docs": "[retired quantity](name:retired_quantity_for_control)",
                    "links": [],
                }
            ]

        def query(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
            if cypher == _LIVE_TARGETS_QUERY:
                return [{"id": identity} for identity in known]
            if cypher == _SUCCESSOR_QUERY:
                return []
            return self.rows

    dangling = find_dangling_doc_links(_ControlGraph())
    retired_reported = [
        {"target": link.target, "successor": link.successor} for link in dangling
    ]
    passed = planted_mentions == [planted_name] and [
        item["target"] for item in retired_reported
    ] == ["retired_quantity_for_control"]
    lines = [
        "negative control: planted mention and planted retired-name link",
        f"planted mention of live name {planted_name!r}: found={planted_mentions}",
        f"planted link to retired name: reported={retired_reported}",
        "PASS" if passed else "FAIL",
    ]
    CONTROL_LOG_PATH.write_text("\n".join(lines) + "\n")
    return {
        "planted_mention_name": planted_name,
        "planted_mention_found": planted_mentions,
        "planted_dangling_reported": retired_reported,
        "passed": passed,
    }


def per_domain(
    rows: list[dict[str, Any]],
    dangling: list[dict[str, Any]],
    mentions: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    domain = {row["id"]: row["domain"] for row in rows}
    table: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {
            "documents": 0,
            "documents_with_mention": 0,
            "mentions": 0,
            "documentation_mentions": 0,
            "description_mentions": 0,
            "dangling": 0,
        }
    )
    for doc_id in domain:
        table[domain[doc_id]]["documents"] += 1
    for doc_id, items in mentions.items():
        counts = table[domain[doc_id]]
        counts["documents_with_mention"] += 1
        counts["mentions"] += len(items)
        for item in items:
            counts[f"{item['field']}_mentions"] += 1
    for link in dangling:
        table[domain[link["documenting_id"]]]["dangling"] += 1
    return [
        {"domain": name, **counts}
        for name, counts in sorted(
            table.items(), key=lambda kv: (-kv[1]["dangling"], kv[0])
        )
    ]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["packet", "measure"])
    args = parser.parse_args(argv)

    rows = load_population()
    known = live_ids(rows)
    mentions = mention_occurrences(rows, known)

    if args.phase == "packet":
        write_packet(rows, mentions)
        return 0

    dangling = dangling_links()
    documentation_labels = json.loads(LABELS_PATH.read_text())["labels"]
    description_labels = json.loads(DESCRIPTION_LABELS_PATH.read_text())["labels"]
    packet = json.loads(PACKET_PATH.read_text())
    chosen, spend = ask_reader(
        packet["documentation_sample"] + packet["description_sample"]
    )
    by_field = {
        "documentation": {
            "labelled_texts": len(documentation_labels),
            "sample_seed": packet["documentation_sample_seed"],
            **score(chosen, documentation_labels),
        },
        "description": {
            "labelled_texts": len(description_labels),
            "sample_seed": packet["description_sample_seed"],
            **score(chosen, description_labels),
        },
    }
    combined_labels = {**documentation_labels, **description_labels}
    control = negative_control(rows, known)
    record = {
        "population": {
            "live_names": len(rows),
            "documents_with_a_prose_mention": len(mentions),
            "prose_mention_occurrences": sum(len(v) for v in mentions.values()),
            "distinct_mention_pairs": sum(
                len({m["name"] for m in v}) for v in mentions.values()
            ),
            "by_field": {
                field: {
                    "documents_with_a_mention": len(_field_candidates(mentions, field)),
                    "mention_occurrences": sum(
                        1
                        for items in mentions.values()
                        for item in items
                        if item["field"] == field
                    ),
                    "distinct_mention_pairs": sum(
                        len({item["name"] for item in items if item["field"] == field})
                        for items in mentions.values()
                    ),
                }
                for field in MENTION_FIELDS
            },
        },
        "dangling": {
            "count": len(dangling),
            "distinct_targets": sorted({link["target"] for link in dangling}),
            "resolvable_to_a_successor": sum(
                1 for link in dangling if link["successor"]
            ),
            "links": dangling,
        },
        "missing": {
            "labelled_texts": len(combined_labels),
            "reader": READER_SEAT,
            "by_field": by_field,
            "combined": score(chosen, combined_labels),
        },
        "by_domain": per_domain(rows, dangling, mentions),
        "negative_control": control,
        "spend_usd": spend,
        "labels_sha256": hashlib.sha256(LABELS_PATH.read_bytes()).hexdigest(),
        "description_labels_sha256": hashlib.sha256(
            DESCRIPTION_LABELS_PATH.read_bytes()
        ).hexdigest(),
        "packet_sha256": hashlib.sha256(PACKET_PATH.read_bytes()).hexdigest(),
    }
    RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "dangling"}, indent=2))
    print(
        f"measure: {len(combined_labels)} texts scored, "
        f"{0 if control['passed'] else 1} failed, "
        f"negative control {'PASS' if control['passed'] else 'FAIL'}"
    )
    return 0 if control["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
