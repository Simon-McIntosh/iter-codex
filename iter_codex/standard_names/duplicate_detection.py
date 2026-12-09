"""The one duplicate-detection configuration the catalog lists, reviews and folds with.

Two standard names are one quantity when their stored records read as one
quantity *and* their names do not declare different quantities. A name whose
definition describes another quantity is a defect in that name rather than
evidence that the two names agree, so the names reading vetoes the pair however
its records read.

The configuration — the decision model, both question texts, the two thresholds
and the candidate gates — was measured on a labelled set (see
``docs/evidence/fragments/names-follow-the-rules/duplicate-detection-measured.json``).
Every path that reports or acts on a duplicate reads it from here, so a change
to the detection is one edit and one measurement.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

NAME_QUESTION = (
    "Two standard names from one catalog are below. Read the names only, as "
    "the grammar declares them. Return the probability that they name the same "
    "physical quantity, differing in spelling alone. They name different "
    "quantities when they differ in species or population, in operator such as "
    "a normalised or averaged form, between a quantity and its source or flux, "
    "between a direction and a position, or in geometry or locus. A shared base "
    "word is not identity."
)

RECORD_QUESTION = (
    "Two records from one standard-name catalog are below. Read each name "
    "together with its definition, documentation, unit and data-dictionary "
    "source descriptions. Return the probability that the two names denote the "
    "SAME physical quantity. Judge the quantity each name declares: where a "
    "definition contradicts the name's own words, the quantity the name "
    "declares governs (a name whose definition describes a different quantity "
    "is a defect in that name, not evidence that the two names agree). They are "
    "the same quantity when they differ only in spelling: the same physical "
    "base, species or population, operator (including normalised or averaged "
    "forms), quantity-versus-source-or-flux role, direction versus position, "
    "and geometry or locus. A difference in any one of those is a different "
    "quantity, not a respelling. A lexical similarity alone is not identity."
)


@dataclass(frozen=True)
class DetectionConfiguration:
    """The settings one measurement fixed, and the fingerprint that names them."""

    model: str
    cosine_gate: float
    lexical_gate: float
    name_veto: float = 0.1
    record_threshold: float = 0.5
    documentation_chars: int = 900
    source_chars: int = 350
    source_limit: int = 2
    name_instructions: str = NAME_QUESTION
    record_instructions: str = RECORD_QUESTION

    def fingerprint(self) -> str:
        payload = {
            "model": self.model,
            "cosine_gate": self.cosine_gate,
            "lexical_gate": self.lexical_gate,
            "name_veto": self.name_veto,
            "record_threshold": self.record_threshold,
            "documentation_chars": self.documentation_chars,
            "source_chars": self.source_chars,
            "source_limit": self.source_limit,
            "name_instructions": self.name_instructions,
            "record_instructions": self.record_instructions,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def same_as(self, fingerprint: str | None) -> bool:
        return fingerprint == self.fingerprint()


DETECTION = DetectionConfiguration(
    model="perplexity/pplx-decider-v1.3:free",
    cosine_gate=0.85,
    lexical_gate=0.6,
)


def record_text(record: Mapping[str, Any]) -> str:
    """Render the stored record a reader reads: name, unit, definition, sources."""
    parts = [
        f"NAME: {record.get('name')}",
        f"UNIT: {record.get('unit') or '(none)'}",
    ]
    description = (record.get("description") or "").strip()
    if description:
        parts.append(f"DEFINITION: {description}")
    documentation = (record.get("documentation") or "").strip()
    if documentation:
        parts.append(f"DOCUMENTATION: {documentation[: DETECTION.documentation_chars]}")
    sources = record.get("sources") or []
    blocks = []
    for index, source in enumerate(sources[: DETECTION.source_limit], 1):
        text = (
            source.get("description") if isinstance(source, Mapping) else source
        ) or ""
        text = str(text).strip()
        if text:
            blocks.append(f"[{index}] {text[: DETECTION.source_chars]}")
    if blocks:
        parts.append("SOURCES:\n" + "\n".join(blocks))
    return "\n".join(parts)


def names_state(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "left": {"name": left.get("name"), "unit": left.get("unit")},
        "right": {"name": right.get("name"), "unit": right.get("unit")},
    }


def records_state(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "left": {
            "name": left.get("name"),
            "unit": left.get("unit"),
            "record": record_text(left),
        },
        "right": {
            "name": right.get("name"),
            "unit": right.get("unit"),
            "record": record_text(right),
        },
    }


def lexical_overlap(left: str, right: str) -> float:
    first, second = set(left.split("_")) - {""}, set(right.split("_")) - {""}
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def passes_candidate_gate(*, cosine: float | None, left: str, right: str) -> bool:
    """Whether the pair is worth reading at all, under the delivered gates."""
    if cosine is not None and cosine >= DETECTION.cosine_gate:
        return True
    return lexical_overlap(left, right) >= DETECTION.lexical_gate


def configuration_fingerprint() -> str:
    return DETECTION.fingerprint()


def verdict(name_probability: float | None, record_probability: float | None) -> bool:
    return (
        record_probability is not None
        and record_probability >= DETECTION.record_threshold
        and name_probability is not None
        and name_probability >= DETECTION.name_veto
    )


async def judge_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    model: str | None = None,
    concurrency: int = 12,
) -> tuple[list[dict[str, Any]], float]:
    """Read each pair with both questions and return the measured verdict.

    *pairs* carry the two records under ``left`` and ``right``. The result
    records both probabilities, the verdict and its cost.
    """
    from iter_codex.discovery.base.judgment import decide_batch

    configuration = DETECTION if model is None else replace(DETECTION, model=model)
    name_question = {
        "same_quantity": {
            "type": "noul",
            "instructions": configuration.name_instructions,
        }
    }
    record_question = {
        "same_quantity": {
            "type": "noul",
            "instructions": configuration.record_instructions,
        }
    }
    name_states = [names_state(p["left"], p["right"]) for p in pairs]
    record_states = [records_state(p["left"], p["right"]) for p in pairs]
    name_results, name_cost = await decide_batch(
        name_states,
        name_question,
        model=configuration.model,
        service="standard-names",
        concurrency=concurrency,
    )
    record_results, record_cost = await decide_batch(
        record_states,
        record_question,
        model=configuration.model,
        service="standard-names",
        concurrency=concurrency,
    )
    judged: list[dict[str, Any]] = []
    for pair, name_result, record_result in zip(
        pairs, name_results, record_results, strict=True
    ):
        name_probability = _probability(name_result)
        record_probability = _probability(record_result)
        item = dict(pair)
        item.update(
            name_probability=name_probability,
            record_probability=record_probability,
            same_quantity=verdict(name_probability, record_probability),
            detection_configuration=configuration.fingerprint(),
        )
        judged.append(item)
    return judged, name_cost + record_cost


def _probability(result: Any) -> float | None:
    if result is None:
        return None
    answers, _ = result
    return float(answers["same_quantity"]["noul"])


async def classify_components(
    components: Iterable[Any],
    names: Sequence[Mapping[str, Any]],
    *,
    model: str | None = None,
) -> list[Any]:
    """Replace review's candidate components with the ones the configuration confirms.

    Each component is broken into its pairs, every pair is read, and only pairs
    the configuration calls one quantity survive. Surviving pairs are regrouped
    into components so the rest of the review sees the same shape.
    """
    from iter_codex.standard_names.review.audits import DuplicateComponent, UnionFind

    by_name = {str(n.get("id") or n.get("name")): n for n in names}
    pairs: list[dict[str, Any]] = []
    for component in components:
        for left, right, similarity in getattr(component, "pairs", []):
            if left in by_name and right in by_name:
                pairs.append(
                    {
                        "left": by_name[left],
                        "right": by_name[right],
                        "similarity": similarity,
                    }
                )
        if not getattr(component, "pairs", []):
            members = [n for n in component.names if n in by_name]
            for index, left in enumerate(members):
                for right in members[index + 1 :]:
                    pairs.append(
                        {
                            "left": by_name[left],
                            "right": by_name[right],
                            "similarity": component.max_similarity,
                        }
                    )
    if not pairs:
        return []
    judged, _ = await judge_pairs(pairs, model=model)
    configuration = (
        judged[0]["detection_configuration"] if judged else configuration_fingerprint()
    )
    union = UnionFind()
    similarities: dict[tuple[str, str], float] = {}
    for item in judged:
        if not item["same_quantity"]:
            continue
        left = str(item["left"].get("name") or item["left"].get("id"))
        right = str(item["right"].get("name") or item["right"].get("id"))
        union.union(left, right)
        similarities[(min(left, right), max(left, right))] = float(
            item.get("similarity") or 0.0
        )
    grouped: dict[str, set[str]] = {}
    for left, right in similarities:
        grouped.setdefault(union.find(left), set()).update({left, right})
    results = []
    for members in grouped.values():
        member_set = set(members)
        component_pairs = [
            (left, right, round(similarity, 4))
            for (left, right), similarity in sorted(similarities.items())
            if left in member_set and right in member_set
        ]
        results.append(
            DuplicateComponent(
                names=sorted(members),
                max_similarity=round(
                    max((s for _l, _r, s in component_pairs), default=0.0), 4
                ),
                pairs=component_pairs,
                configuration=configuration,
            )
        )
    return results
