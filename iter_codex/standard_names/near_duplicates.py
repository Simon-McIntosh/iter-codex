"""Worklist of live standard names whose description embeddings nearly coincide."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from iter_codex.standard_names.audits import synonym_matches
from iter_codex.standard_names.duplicate_detection import (
    DETECTION,
    judge_pairs,
    lexical_overlap,
)
from iter_codex.standard_names.grammar_adapter import parse_canonical_name

SEGMENTS = {
    "physical_base": "base",
    "subject": "qualifiers",
    "component": "projection",
    "operator": "operators",
    "locus": "locus",
    "process": "mechanism",
}


def _grammar_parts(name: str) -> dict[str, Any]:
    try:
        data = parse_canonical_name(name).ir.model_dump(mode="json")
        return {segment: data[key] for segment, key in SEGMENTS.items()}
    except ValueError:
        return {"spelling": name.split("_")}


def _differences(left: str, right: str) -> dict[str, dict[str, Any]]:
    first, second = _grammar_parts(left), _grammar_parts(right)
    if first.keys() != second.keys():
        return {"spelling": {"left": left, "right": right}}
    changes = {
        segment: {"left": value, "right": second[segment]}
        for segment, value in first.items()
        if value != second[segment]
    }
    return changes or {"spelling": {"left": left, "right": right}}


def _overlap_key(changes: Mapping[str, Mapping[str, Any]]) -> str:
    """Group the same grammar substitution across different quantity names."""
    substitutions = [
        (
            segment,
            sorted(
                (
                    json.dumps(change["left"], sort_keys=True),
                    json.dumps(change["right"], sort_keys=True),
                )
            ),
        )
        for segment, change in sorted(changes.items())
    ]
    return json.dumps(substitutions, separators=(",", ":"))


def _group_overlaps(pairs: list[dict[str, Any]]) -> None:
    """Group one varying grammar axis without chaining unrelated axes."""
    contexts: dict[str, list[dict[str, Any]]] = {}
    for pair in pairs:
        changes = pair["divergent_segments"]
        first = _grammar_parts(pair["left"])
        if "spelling" in changes:
            context = json.dumps((pair["left"], pair["right"]))
        else:
            fixed = {
                segment: value
                for segment, value in first.items()
                if segment not in changes
            }
            context = json.dumps((pair["unit"], sorted(changes), fixed), sort_keys=True)
        pair["_context"] = context
        contexts.setdefault(context, []).append(pair)

    cluster_keys: dict[int, str] = {}
    for context, members in contexts.items():
        remaining = set(range(len(members)))
        while remaining:
            component = {remaining.pop()}
            names = {
                name
                for index in component
                for name in (members[index]["left"], members[index]["right"])
            }
            while True:
                connected = {
                    index
                    for index in remaining
                    if names & {members[index]["left"], members[index]["right"]}
                }
                if not connected:
                    break
                component.update(connected)
                remaining.difference_update(connected)
                names.update(
                    name
                    for index in connected
                    for name in (members[index]["left"], members[index]["right"])
                )
            if len(component) > 1:
                identities = sorted(
                    (members[index]["left"], members[index]["right"])
                    for index in component
                )
                key = f"context:{context}:{json.dumps(identities)}"
                for index in component:
                    cluster_keys[id(members[index])] = key

    groups: dict[str, list[dict[str, Any]]] = {}
    for pair in pairs:
        pair.pop("_context")
        key = cluster_keys.get(id(pair), f"substitution:{pair['overlap']}")
        groups.setdefault(key, []).append(pair)
    for members in groups.values():
        identities = sorted((pair["left"], pair["right"]) for pair in members)
        digest = hashlib.sha256(json.dumps(identities).encode()).hexdigest()[:12]
        for pair in members:
            pair["overlap"] = f"overlap-{digest}"
            pair["overlap_size"] = len(members)


def build_worklist(
    names: Sequence[Mapping[str, Any]],
    *,
    west_names: set[str] | frozenset[str] = frozenset(),
    threshold: float | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build same-unit candidate pairs under the delivered detection's gates.

    A pair is a candidate when its description embeddings are close or its
    names share enough tokens, so a respelling the embeddings separate is not
    lost. *threshold* overrides the cosine gate for a caller that states its
    own; the default is the delivered configuration's.
    """
    cosine_gate = DETECTION.cosine_gate if threshold is None else threshold
    members: list[dict[str, Any]] = []
    for name in names:
        if name.get("unit") is None or name.get("embedding") is None:
            continue
        members.append(
            {
                "name": str(name.get("name") or name["id"]),
                "unit": str(name["unit"]),
                "description": name.get("description") or "",
                "documentation": name.get("documentation") or "",
                "sources": name.get("sources") or [],
                "description_embedding": name["embedding"],
            }
        )

    worklist: dict[str, list[dict[str, Any]]] = {"west": [], "other": []}
    members.sort(key=lambda row: row["name"])
    for index, candidate in enumerate(members):
        for existing, cosine in synonym_matches(
            {"id": candidate["name"], **candidate},
            members[index + 1 :],
            same_unit_only=True,
            threshold=-1.0,
            inclusive=True,
        ):
            left, right = candidate["name"], existing["name"]
            if (
                cosine < cosine_gate
                and lexical_overlap(left, right) < DETECTION.lexical_gate
            ):
                continue
            changes = _differences(left, right)
            pair = {
                "left": left,
                "right": right,
                "unit": candidate["unit"],
                "cosine": round(cosine, 6),
                "description_left": candidate["description"],
                "description_right": existing["description"],
                "divergent_segments": changes,
                "overlap": _overlap_key(changes),
            }
            scope = "west" if left in west_names or right in west_names else "other"
            worklist[scope].append(pair)
    _group_overlaps(worklist["west"] + worklist["other"])
    return worklist


async def judge_worklist(
    pairs: Sequence[dict[str, Any]], *, model: str | None = None
) -> tuple[list[dict[str, Any]], float]:
    """Read each candidate pair with the delivered detection and rank the results.

    Both readings come from :func:`duplicate_detection.judge_pairs`, so the
    worklist and a review cannot disagree about what counts as one quantity.
    """
    records = [
        {
            "left": {
                "name": pair["left"],
                "unit": pair["unit"],
                "description": pair["description_left"],
            },
            "right": {
                "name": pair["right"],
                "unit": pair["unit"],
                "description": pair["description_right"],
            },
        }
        for pair in pairs
    ]
    readings, cost = await judge_pairs(records, model=model)
    judged: list[dict[str, Any]] = []
    for pair, reading in zip(pairs, readings, strict=True):
        item = dict(pair)
        item.update(
            name_probability=reading["name_probability"],
            record_probability=reading["record_probability"],
            same_quantity=reading["same_quantity"],
            detection_configuration=reading["detection_configuration"],
        )
        judged.append(item)
    judged.sort(
        key=lambda item: (
            -int(bool(item["same_quantity"])),
            -float(item["name_probability"] or 0.0),
            -float(item["record_probability"] or 0.0),
            item["overlap"],
            item["left"],
            item["right"],
        )
    )
    return judged, cost
