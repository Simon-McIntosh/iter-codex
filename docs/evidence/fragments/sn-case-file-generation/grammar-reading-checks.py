"""Check every proposed grammar addition against every live name and every term.

A proposed term has to clear three questions before it can be added to a closed
vocabulary: it must not already exist, it must not already be a live standard
name, and it must not be a second spelling of a meaning the vocabulary already
carries. This driver answers those three questions against the installed
grammar and the live catalog, and it also re-proves that each addition's
refused spelling really fails strict parsing today, so an addition is never
proposed for a gap the grammar has already closed.

The check is only worth the reader's trust if it fires, so it runs three
controls on every run: a candidate that collides with a live name, a candidate
that respells an existing term, and a candidate this node actually proposed and
then withdrew because it respells a registered term. All must be reported or
the run fails.

Usage::

    uv run python docs/evidence/fragments/sn-case-file-generation/grammar-reading-checks.py \\
        --live-names /path/to/live-names.jsonl \\
        --json grammar-reading-checks.json

Exit status is 0 only when every real candidate is clear and both controls are
caught.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
ADDITIONS = ROOT / "grammar-reading-additions.json"
OUTPUT = ROOT / "grammar-reading-checks.json"
DEFAULT_LIVE = Path(
    "/home/ITER/mcintos/.config/reckon/crew/archive/runs/"
    "r-20261129T153309446154-nftr-catalog-reading/live-names.jsonl"
)

PLANTED_COLLISION = {
    "id": "planted_collision",
    "token": "plasma_current",
    "expect": "collides with a live name",
}
PLANTED_RESPELLING = {
    "id": "planted_respelling",
    "token": "inductance_internal",
    "expect": "respells the existing term internal_inductance",
}

# Words a source uses for a term the vocabulary already carries under another
# word. A multiset comparison alone misses these: "main" and "primary" are
# different words naming the same ranking, so main_x_point looks distinct from
# primary_x_point word for word while being a second spelling of it. The map is
# deliberately short and each entry is a synonym a source document actually
# uses; it is a check aid, never input to a proposal.
SYNONYMS = {
    "main": "primary",
    "inboard": "inner",
    "outboard": "outer",
    "q": "safety_factor",
    "li": "internal_inductance",
}

WITHDRAWN = {
    "id": "withdrawn_main_x_point",
    "token": "main_x_point",
    "expect": "respells the registered primary_x_point locus",
}


def grammar_source() -> str:
    """The grammar tree this run reads.

    A distribution version is not a reliable label here: the grammar may be an
    editable install whose metadata predates its own source, or a released tree
    reached through PYTHONPATH. The module path says which bytes answered.
    """
    import imas_standard_names

    return str(Path(imas_standard_names.__file__).resolve())


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")


def canonical(token: str) -> str:
    """Normalise *token* and replace every word the synonym map knows."""
    return "_".join(
        SYNONYMS.get(word, word) for word in normalise(token).split("_") if word
    )


def word_multiset(token: str) -> tuple[str, ...]:
    return tuple(sorted(canonical(token).split("_")))


def grammar_vocabulary() -> dict[str, Any]:
    from imas_standard_names import get_grammar_context

    context = get_grammar_context()
    segments: dict[str, set[str]] = {}
    for section in context.get("vocabulary_sections") or []:
        segment = str(section.get("segment") or "")
        tokens = {str(token) for token in section.get("tokens") or []}
        if segment and tokens:
            segments[segment] = tokens
    registry = (
        context.get("grammar", {}).get("vocabularies", {}).get("locus_registry", {})
    )
    segments["locus_registry"] = {str(token) for token in registry}
    # The served context strips qualifiable and the locus-qualifier list, which
    # are exactly what the composition check needs, so read them from the
    # installed package's registry file.
    import imas_standard_names
    import yaml

    registry_path = (
        Path(imas_standard_names.__file__).parent
        / "grammar"
        / "vocabularies"
        / "locus_registry.yml"
    )
    raw = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    qualifiable = {
        str(token)
        for token, body in (raw.get("loci") or {}).items()
        if isinstance(body, dict) and body.get("qualifiable")
    }
    qualifiers: set[str] = {str(token) for token in raw.get("locus_qualifiers") or []}
    qualifiers |= segments.get("locus_qualifier", set())
    aliases: dict[str, str] = {}
    for segment_aliases in (
        context.get("grammar", {}).get("advisory_aliases", {}) or {}
    ).values():
        for alias, details in (segment_aliases or {}).items():
            if isinstance(details, dict):
                aliases[str(alias)] = str(details.get("canonical") or "")
    return {
        "segments": segments,
        "aliases": aliases,
        "qualifiable_loci": qualifiable,
        "locus_qualifiers": qualifiers,
    }


def live_names(path: Path) -> set[str]:
    names: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("sn_id"):
                names.add(str(row["sn_id"]))
    return names


def build_index(vocab: dict[str, Any]) -> dict[str, Any]:
    segments = vocab["segments"]
    by_token: dict[str, set[str]] = defaultdict(set)
    by_words: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for segment, tokens in segments.items():
        for token in tokens:
            by_token[token].add(segment)
            # A token that is only a synonym alias (li, q) is not a term in
            # its own right; comparing against it would report every spelling
            # of the term it abbreviates.
            if canonical(token) == normalise(token):
                by_words[word_multiset(token)].add(token)
    qualifiable = {word_multiset(token): token for token in vocab["qualifiable_loci"]}
    return {
        "by_token": dict(by_token),
        "by_words": dict(by_words),
        "qualifiable_loci": qualifiable,
        "locus_qualifiers": {normalise(token) for token in vocab["locus_qualifiers"]},
    }


def _partitionable(remainder: list[str], qualifiers: set[str]) -> bool:
    """True when every remainder word belongs to a locus-qualifier token."""
    if not remainder:
        return False
    if " ".join(remainder) in qualifiers:
        return True
    if len(remainder) == 1:
        return remainder[0] in qualifiers
    for cut in range(1, len(remainder)):
        head = "_".join(remainder[:cut])
        if head in qualifiers and _partitionable(remainder[cut:], qualifiers):
            return True
    return False


def composition_second_spelling(
    words: tuple[str, ...], index: dict[str, Any]
) -> list[str]:
    """Registered loci which compose with a qualifier to spell *words*.

    A qualifiable locus plus a locus qualifier is already a valid spelling, so a
    new token made of exactly those words is a second spelling of it even though
    neither half is the whole token. main_x_point is this case: x_point is
    qualifiable and primary is a locus qualifier, so primary_x_point is already
    admissible and main_x_point (main being a synonym of primary) adds nothing.
    """
    found: list[str] = []
    for locus_words, locus in sorted(index["qualifiable_loci"].items()):
        remainders = list(words)
        for word in locus_words:
            if word in remainders:
                remainders.remove(word)
            else:
                break
        else:
            if _partitionable(remainders, index["locus_qualifiers"]):
                found.append(locus)
    return found


def check_token(
    token: str,
    index: dict[str, Any],
    live: set[str],
    aliases: dict[str, str],
    expected_segment: str | None = None,
) -> dict[str, Any]:
    """Return the collision findings for one candidate token.

    *expected_segment* is ``"*"`` when the check runs against the release that
    carries the addition: the candidate is then registered by design, so the
    registration is recorded as ``registered_in`` rather than reported as a
    collision. Every other finding still applies.
    """
    key = normalise(token)
    findings: list[dict[str, str]] = []
    segments = index["by_token"].get(key)
    if expected_segment == "*":
        unexpected: set[str] = set()
    else:
        unexpected = set(segments or ()) - (
            {expected_segment} if expected_segment else set()
        )
    if unexpected:
        findings.append(
            {
                "kind": "collision_existing_term",
                "detail": f"token {key} already registered in {', '.join(sorted(unexpected))}",
            }
        )
    if key in live:
        findings.append(
            {
                "kind": "collision_live_name",
                "detail": f"token {key} is already a live standard name",
            }
        )
    words = word_multiset(key)
    same_words = index["by_words"].get(words, set()) - {key}
    for existing in sorted(same_words):
        via = " (through a curated synonym)" if canonical(key) != key else ""
        findings.append(
            {
                "kind": "second_spelling",
                "detail": (
                    f"token {key} uses the same words as the existing term "
                    f"{existing}{via}"
                ),
            }
        )
    for locus in composition_second_spelling(words, index):
        findings.append(
            {
                "kind": "second_spelling",
                "detail": (
                    f"token {key} compounds the qualifiable locus {locus} with a "
                    f"locus qualifier, so its meaning is already spellable"
                ),
            }
        )
    alias_target = aliases.get(key)
    if alias_target and normalise(alias_target) != key:
        findings.append(
            {
                "kind": "second_spelling",
                "detail": f"token {key} is a grammar advisory alias of {alias_target}",
            }
        )
    return {
        "token": key,
        "findings": findings,
        "registered_in": sorted(segments or ()),
    }


def strict_parse_fails(spelling: str) -> dict[str, Any]:
    from imas_standard_names import parse

    try:
        parse(spelling, strict=True)
    except Exception as error:  # noqa: BLE001 - the failure is the finding
        return {"spelling": spelling, "refused": True, "error": str(error)[:220]}
    return {"spelling": spelling, "refused": False, "error": ""}


def spellings_in_expected_state(parses: list[dict[str, Any]], expectation: str) -> bool:
    """True when every spelling is refused or accepted, as *expectation* says.

    The check is run twice in the record's life. Against the grammar the
    proposal was made on, every unblocked spelling must still be refused or the
    addition is proposed for a gap that does not exist. Against the release
    that carries the additions, the same spellings must be accepted or the
    release did not deliver what the proposal claimed.
    """
    if expectation == "accepted":
        return all(not entry["refused"] for entry in parses)
    return all(entry["refused"] for entry in parses)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live-names", type=Path, default=DEFAULT_LIVE)
    parser.add_argument("--json", type=Path, default=OUTPUT)
    parser.add_argument(
        "--grammar-expects",
        choices=["refused", "accepted"],
        default="refused",
        help=(
            "state each unblocked spelling must be in on the installed grammar: "
            "refused on the grammar the proposal was made on, accepted once the "
            "release carrying the additions is installed"
        ),
    )
    args = parser.parse_args(argv)

    additions = json.loads(ADDITIONS.read_text())
    vocab = grammar_vocabulary()
    index = build_index(vocab)
    live = live_names(args.live_names)

    candidates: list[dict[str, Any]] = []
    real_findings = 0
    for term in additions["terms"]:
        result = check_token(
            term["id"],
            index,
            live,
            vocab["aliases"],
            expected_segment="*" if args.grammar_expects == "accepted" else None,
        )
        parses = [strict_parse_fails(spelling) for spelling in term["unblocks"]]
        gap_state = spellings_in_expected_state(parses, args.grammar_expects)
        candidates.append(
            {
                "id": term["id"],
                "segment": term["segment"],
                "check": result,
                "clear": not result["findings"],
                "unblocked_spellings": parses,
                "expected_state_met": gap_state,
            }
        )
        real_findings += len(result["findings"])

    controls = []
    for planted in (PLANTED_COLLISION, PLANTED_RESPELLING, WITHDRAWN):
        result = check_token(planted["token"], index, live, vocab["aliases"])
        controls.append(
            {
                "id": planted["id"],
                "token": planted["token"],
                "expect": planted["expect"],
                "findings": result["findings"],
                "caught": bool(result["findings"]),
            }
        )

    controls_caught = all(control["caught"] for control in controls)
    gaps_confirmed = all(candidate["expected_state_met"] for candidate in candidates)
    ok = real_findings == 0 and controls_caught and gaps_confirmed

    document = {
        "schema": "grammar-reading-checks/2",
        "node": additions["node"],
        "grammar_source": grammar_source(),
        "grammar_proposed_against": additions["grammar_version"],
        "grammar_expects": args.grammar_expects,
        "live_names_checked": len(live),
        "terms_checked": len(candidates),
        "segments_indexed": len(vocab["segments"]),
        "candidates": candidates,
        "controls": controls,
        "summary": {
            "collisions_or_respellings_in_proposed_terms": real_findings,
            "controls_caught": controls_caught,
            "every_unblocked_spelling_in_expected_state": gaps_confirmed,
            "verdict": "clear" if ok else "findings",
        },
        "ok": ok,
    }
    args.json.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(document["summary"], indent=1)
        + f"\nlive names {len(live)}, terms {len(candidates)}, "
        + f"controls caught {sum(c['caught'] for c in controls)}/{len(controls)}",
        file=sys.stderr,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
