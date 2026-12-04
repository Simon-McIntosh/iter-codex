"""The one versioned house-style policy for standard-name documentation.

Accepted-name documentation states *what* a quantity is, in the house style the
``sn-house-style`` evidence records: the opening sentence states the quantity,
specification follows, one construction is spelled one way, and the text
carries no meta-language, typical magnitudes, estimator recipes, or procedural padding.

The policy lives in ``iter_codex/llm/config/sn_house_style.yaml`` and nowhere
else. This module is the documentation stage's reader of that file: it compiles
the deterministic detectors (the banned-prose vocabulary and the meta-language
openings) and exposes the rules text the style reader and the adjudicator ask
against. A second copy of the vocabulary in code would answer the same question
differently the first time the file changed, so there is none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

CONFIG_NAME = "sn_house_style"


@lru_cache(maxsize=1)
def house_style_config() -> dict[str, Any]:
    """The house-style file, read through the shared prompt-config loader."""
    from iter_codex.llm.prompt_loader import load_prompt_config

    return load_prompt_config(CONFIG_NAME)


def house_style_version() -> str:
    """The version of the house-style file both consumers load."""
    return str(house_style_config().get("version") or "unknown")


@lru_cache(maxsize=1)
def house_style_rules() -> tuple[dict[str, Any], ...]:
    """The house-style rules, by id, as the file states them."""
    return tuple(house_style_config().get("rules") or ())


def house_style_rules_text() -> str:
    """The rules rendered for a model question, from the file alone.

    The docs stage owns no prose here: this is the same text the style reader
    puts in its question and the adjudicator puts in its system prompt, so a
    ruling that changes a rule reaches both at the version that carries it.
    """
    config = house_style_config()
    version = str(config.get("version") or "unknown")
    parts = [f"House-style version: {version}", ""]
    for rule in config.get("rules") or ():
        rule_id = str(rule.get("id") or "")
        title = str(rule.get("title") or rule_id)
        parts.append(f"## {rule_id} {title}")
        parts.append(str(rule.get("statement") or "").strip())
        examples = rule.get("violation_examples") or ()
        if examples:
            parts.append("Breaks the opening rule, for example:")
            parts.extend(f"- {example}" for example in examples)
        parts.append("")
    return "\n".join(parts).strip()


def house_style_system_prompt() -> str:
    """The adjudicator's system prompt, with this file's rules rendered in."""
    prompt = str(house_style_config().get("adjudicator", {}).get("system_prompt") or "")
    if not prompt.strip():
        raise ValueError(
            f"the house-style file {CONFIG_NAME!r} carries no adjudicator prompt"
        )
    return prompt.replace("__RULES__", house_style_rules_text())


def description_rules_text() -> str:
    """The versioned semantic agreement rules for prose and decision readers."""
    config = house_style_config()
    parts = [f"Description rules version: {house_style_version()}"]
    for rule in config.get("description_rules") or ():
        parts.extend((f"## {rule['id']} {rule['title']}", rule["statement"].strip()))
        parts.append("Constructed counterexample: " + rule["counterexample"])
        parts.append("Constructed conforming form: " + rule["conforming"])
    return "\n\n".join(parts)


def docs_stage_rules_text() -> str:
    """The rules both documentation stages render, at the file's one version.

    The house style says how a description is written; the description rules
    say what it has to agree with. A first draft and a refinement are judged
    against both, so both stages render them from this one call: appending only
    part of the policy to one stage leaves that stage repairing text against
    rules its reviewer applied and its prompt never showed it.
    """
    return house_style_rules_text() + "\n\n" + description_rules_text()


def documentation_system_prompt(context: dict[str, Any]) -> str:
    """Render a first draft with the rules its reviewer also loads."""
    from iter_codex.llm.prompt_loader import render_prompt

    return (
        render_prompt("sn/generate_docs_system", context)
        + "\n\n"
        + docs_stage_rules_text()
    )


def refine_documentation_system_prompt(context: dict[str, Any]) -> str:
    """Render a refinement with the same rules the first draft was written
    with."""
    from iter_codex.llm.prompt_loader import render_prompt

    return (
        render_prompt("sn/refine_docs_system", context)
        + "\n\n"
        + docs_stage_rules_text()
    )


def _compile(classes: Any) -> dict[str, list[re.Pattern]]:
    """Compile one file section of pattern strings, preserving class order."""
    return {
        str(name): [
            re.compile(str(pattern).strip(), re.IGNORECASE)
            for pattern in patterns or ()
        ]
        for name, patterns in (classes or {}).items()
    }


#: Banned-prose classes and their compiled patterns, loaded from the file.
BANNED_PROSE_PATTERNS: dict[str, list[re.Pattern]] = _compile(
    house_style_config().get("banned_prose")
)

#: Meta-language openings, the deterministic part of the HS-1 rule.
META_LANGUAGE_PATTERNS: list[re.Pattern] = [
    re.compile(str(pattern).strip(), re.IGNORECASE)
    for pattern in house_style_config().get("meta_language_patterns") or ()
]


def banned_prose_findings(text: str) -> dict[str, int]:
    """Count banned-prose matches per class in *text*.

    Returns a dict ``{class: match_count}`` including zero-count classes so the
    caller can aggregate uniformly.
    """
    text = text or ""
    return {
        cls: sum(len(p.findall(text)) for p in pats)
        for cls, pats in BANNED_PROSE_PATTERNS.items()
    }


def meta_language_matches(text: str) -> list[str]:
    """Return the meta-language phrases *text* opens or narrates with."""
    text = text or ""
    matches: list[str] = []
    for pattern in META_LANGUAGE_PATTERNS:
        matches.extend(match.group(0).strip() for match in pattern.finditer(text))
    return matches


@dataclass(frozen=True)
class StylePolicyFinding:
    """One deterministic house-style finding, counted under its rule id."""

    rule: str
    detail: str


def style_policy_findings(text: str) -> list[StylePolicyFinding]:
    """Return the deterministic style findings for one description or document.

    The lexical detectors cover HS-1 (an opening that talks about the entry
    instead of stating the quantity) and HS-4 (banned prose classes). HS-2 and
    HS-3 are semantic: whether the specification is complete and whether a
    construction is spelled the same way cannot be decided lexically, so they
    are the style reader's, not this function's.
    """
    findings: list[StylePolicyFinding] = []
    for phrase in meta_language_matches(text):
        findings.append(
            StylePolicyFinding(
                rule="HS-1",
                detail=f"opens or narrates in meta-language: '{phrase}'",
            )
        )
    for cls, count in banned_prose_findings(text).items():
        if count:
            findings.append(
                StylePolicyFinding(
                    rule="HS-4",
                    detail=f"{cls}: {count} match(es)",
                )
            )
    return findings


def style_policy_counts(text: str) -> dict[str, int]:
    """Count deterministic style findings per rule id, zero-filled."""
    counts = {str(rule.get("id") or ""): 0 for rule in house_style_rules()}
    for finding in style_policy_findings(text):
        counts[finding.rule] += 1
    return counts
