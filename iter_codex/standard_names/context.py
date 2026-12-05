"""Rich grammar context for SN compose prompts.

Imports grammar context from imas_standard_names public API
(``get_grammar_context()``) and augments with codex-specific data
(curated examples, tokamak parameter ranges, enum lists).

Caches assembled context in-process (module-level dict).
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from iter_codex.standard_names.source_reads import source_paths_projection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cached context builder
# ---------------------------------------------------------------------------

_CONTEXT_CACHE: dict[str, Any] | None = None


def conventions_context_for(name: str) -> dict[str, list[dict[str, Any]]] | None:
    """Return only the registry conventions selected for this name's prompt.

    ``select_conventions`` parses the name with the public grammar and raises
    for a name the local build cannot parse — a legacy id, or one whose
    vocabulary an ISN release has not yet reached this checkout. The prompts
    that render these conventions render a missing selection as an empty block,
    so a parse failure yields no conventions rather than aborting the caller.
    """
    from imas_standard_names.grammar.parser import ParseError
    from imas_standard_names.grammar.terms import select_conventions

    try:
        selected = select_conventions(name)
    except ParseError:
        logger.debug("conventions selection failed for %r", name, exc_info=True)
        return None
    if not (selected.concepts or selected.notation or selected.templates):
        return None
    return {
        "concepts": [entry.model_dump() for entry in selected.concepts],
        "notation": [entry.model_dump() for entry in selected.notation],
        "templates": [entry.model_dump() for entry in selected.templates],
    }


def _get_isn_context() -> dict[str, Any]:
    """Return the ISN grammar context (cached by ISN internally)."""
    from imas_standard_names.grammar.context import get_grammar_context

    return get_grammar_context()


def build_compose_context() -> dict[str, Any]:
    """Build rich context dict for sn/generate_name_system.md template.

    Pulls all grammar, vocabulary, field-guidance, tag, and applicability
    data from ISN's ``get_grammar_context()`` public API, then augments
    with codex-specific data (curated examples, tokamak ranges, enum lists).

    Returns keys needed by both system and user prompts:
    - grammar: structured public ISN contract (IR groups, operator metadata,
      ordered qualifier categories, templates, and parse API)
    - grammar_rules: canonical pattern, order constraint, template rules
    - vocabulary: per-segment token lists with descriptions
    - segment_descriptions: detailed segment usage guidance
    - field_guidance: per-field content rules and validation
    - examples: curated standard name examples (YAML)
    - tokamak_ranges: machine parameter data for grounding
    - exclusive_pairs: mutually exclusive segment pairs
    - naming_guidance, kind_definitions, anti_patterns, quick_start,
      common_patterns, critical_distinctions, vocabulary_usage_stats,
      base_requirements, type_specific_requirements, documentation_guidance
    - enum lists: subjects, positions, etc. (for user prompt backward compat)
    """
    global _CONTEXT_CACHE
    if _CONTEXT_CACHE is not None:
        return _CONTEXT_CACHE

    # Single call to ISN's public API provides all grammar context
    isn = _get_isn_context()

    ctx: dict[str, Any] = {}

    # Grammar rules (from ISN)
    ctx["canonical_pattern"] = isn["canonical_pattern"]
    ctx["segment_order"] = isn["segment_order"]
    ctx["template_rules"] = isn["template_rules"]
    ctx["exclusive_pairs"] = isn["exclusive_pairs"]
    ctx["grammar"] = isn["grammar"]

    # Vocabulary with descriptions (from ISN)
    ctx["vocabulary_sections"] = isn["vocabulary_sections"]

    # Segment descriptions and usage guidance (from ISN)
    ctx["segment_descriptions"] = isn["segment_descriptions"]

    # Field guidance for documentation generation (from ISN)
    ctx["field_guidance"] = isn["field_guidance"]

    # Applicability rules (from ISN)
    ctx["applicability"] = isn["applicability"]

    # New ISN-provided keys
    ctx["naming_guidance"] = isn["naming_guidance"]
    ctx["kind_definitions"] = isn["kind_definitions"]
    ctx["anti_patterns"] = isn["anti_patterns"]
    ctx["quick_start"] = isn["quick_start"]
    ctx["common_patterns"] = isn["common_patterns"]
    ctx["critical_distinctions"] = isn["critical_distinctions"]
    ctx["vocabulary_usage_stats"] = isn["vocabulary_usage_stats"]
    ctx["base_requirements"] = isn["base_requirements"]
    ctx["type_specific_requirements"] = isn["type_specific_requirements"]
    ctx["documentation_guidance"] = isn["documentation_guidance"]

    # Codex-specific data (not from ISN)
    ctx["examples"] = _load_curated_examples()
    ctx["tokamak_ranges"] = _load_tokamak_ranges()

    # Full closed-vocabulary token map (per-segment) — injected verbatim
    # into the prompt so the LLM never has to guess whether a token is a
    # closed-vocab member.  This is the primary defence against decomposition
    # failures (closed tokens absorbed into physical_base).
    ctx["closed_vocab_full"] = _load_closed_vocab_full()

    # Full operator registry (grouped by attachment kind).  Operators are a
    # grammar mechanism SEPARATE from SEGMENT_TOKEN_MAP, so they are absent from
    # ``closed_vocab_full``; without the complete list the composer only sees a
    # static prose subset and mis-slots real operators (line_integrated, square,
    # inverse, change_in, variation …) as qualifiers or false vocab gaps.
    ctx["operators_full"] = _load_operators_full()

    # Curated examples + anti-patterns from the snapshot YAMLs.  These
    # are static, cacheable, and survive `sn clear`; the graph-driven
    # `compose_scored_examples` injection still complements them at runtime
    # once the graph repopulates.
    ctx["w0_curated_examples"] = _load_snapshot_examples()
    ctx["decomposition_anti_patterns"] = _load_decomposition_anti_patterns()

    # Physics domain enum (for prompt context — LLM doesn't set it but
    # needs domain awareness for better naming decisions)
    from iter_codex.core.physics_domain import PhysicsDomain

    ctx["physics_domains"] = [e.value for e in PhysicsDomain]

    # NC composition rules (for _nc_rules.md include in system prompt)
    from iter_codex.llm.prompt_loader import load_prompt_config

    try:
        _rules_cfg = load_prompt_config("sn_composition_rules")
        ctx["composition_rules"] = _rules_cfg.get("composition_rules", [])
        # Settled rulings are binding rules that the rule prose does not yet
        # carry. A composer that never sees them composes against a different
        # rule set than the reader that judges its names.
        ctx["composition_edge_case_rulings"] = _rules_cfg.get("edge_case_rulings", [])
        ctx["composition_rules_version"] = str(_rules_cfg.get("version", ""))
    except Exception:
        logger.warning(
            "Failed to load sn_composition_rules.yaml; NC rules will be empty"
        )
        ctx["composition_rules"] = []
        ctx["composition_edge_case_rulings"] = []
        ctx["composition_rules_version"] = ""

    # Component-token reuse threshold — surfaced to the prompt so the agent
    # sees the same cosine bar the compose retry loop applies when it flags a
    # candidate-new token as a likely synonym of a registered one.
    from iter_codex.settings import get_sn_dedup_threshold

    ctx["dedup_similarity_threshold"] = get_sn_dedup_threshold()

    # Bare enum lists (backward compat for user prompt)
    ctx.update(_build_enum_lists())

    _CONTEXT_CACHE = ctx
    return ctx


def clear_context_cache() -> None:
    """Clear cached context (for testing)."""
    global _CONTEXT_CACHE
    _CONTEXT_CACHE = None


def build_retired_spelling_retry_reason(
    items: Sequence[Mapping[str, Any]], *, gc: Any = None
) -> str:
    """Render persisted retired-spelling refusals for exact verified claims.

    This context is source-specific and never enters the grammar cache. The
    claim is checked again at the read so a stale batch cannot inherit another
    owner's refusal. The returned text belongs in the compose ``retry_reason``.
    """
    claims = [
        {key: item[key] for key in ("id", "claim_token", "claim_seq")}
        for item in items
        if item.get("id")
        and item.get("claim_token")
        and item.get("claim_seq") is not None
    ]
    if not claims:
        return ""

    from iter_codex.graph.client import GraphClient

    with nullcontext(gc) if gc is not None else GraphClient() as graph:
        rows = graph.query(
            """
            UNWIND $claims AS claim
            MATCH (sns:StandardNameSource {id: claim.id})
            WHERE sns.claim_token = claim.claim_token
              AND sns.claim_seq = claim.claim_seq
              AND sns.status = 'extracted'
            RETURN sns.id AS id, sns.last_error AS last_error
            ORDER BY sns.id
            """,
            claims=claims,
        )
    reasons = []
    for row in rows:
        error = row.get("last_error") or ""
        retired = re.search(
            r'candidate "([^"]+)" has non-bindable name_stage "(superseded|exhausted)"',
            error,
        )
        if retired:
            reasons.append(
                f"Source `{row['id']}`: {error}\n"
                f"Do not propose the retired spelling `{retired[1]}` again for "
                "this source. Compose a different identity consistent with its "
                "quantity, unit and locus."
            )
    return "\n\n".join(reasons)


# ---------------------------------------------------------------------------
# Curated examples
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_curated_examples() -> list[dict[str, Any]]:
    """Load all curated standard name examples from imas_standard_names resources."""
    import imas_standard_names

    pkg_path = Path(imas_standard_names.__path__[0])
    examples_dir = pkg_path / "resources" / "standard_name_examples"

    if not examples_dir.exists():
        logger.warning("No curated examples directory at %s", examples_dir)
        return []

    examples = []
    for yml_path in sorted(examples_dir.rglob("*.yml")):
        try:
            with open(yml_path) as f:
                data = yaml.safe_load(f)
            if data and isinstance(data, dict) and "name" in data:
                # Add the category from directory name
                data["category"] = yml_path.parent.name
                examples.append(data)
        except Exception:
            logger.debug("Failed to load example: %s", yml_path)

    logger.info("Loaded %d curated standard name examples", len(examples))
    return examples


# ---------------------------------------------------------------------------
# Full closed-vocabulary injection
# ---------------------------------------------------------------------------

# Aliased segments in the ISN SEGMENT_TOKEN_MAP that share an identical token
# list — emit only the canonical name to avoid duplicating ~400 tokens in the
# rendered prompt (and to keep the cached system prompt deterministic).
_SEGMENT_ALIASES: dict[str, str] = {
    # alias -> canonical
    "coordinate": "component",
    "object": "device",
    "position": "geometry",
}


@lru_cache(maxsize=1)
def _load_closed_vocab_full() -> list[dict[str, Any]]:
    """Return every closed-vocabulary segment with its FULL token list.

    The returned structure is a list of dicts ordered for stable, cache-friendly
    rendering::

        [
          {"segment": "component", "aliases": ["coordinate"],
           "tokens": ["binormal", "normal", ..., "z"]},
          ...
        ]

    Tokens within a segment are sorted alphabetically.  Segments with
    empty token lists (if any) are omitted.

    The data source is :data:`imas_standard_names.grammar.constants.SEGMENT_TOKEN_MAP`
    which is the single source of truth used by the parser, the
    ``is_known_token`` primitive, and the decomposition audit.  When the
    package is unavailable an empty list is returned so prompt rendering
    degrades gracefully rather than raising.
    """
    try:
        from imas_standard_names.grammar.constants import SEGMENT_TOKEN_MAP
    except ImportError:
        logger.warning("imas_standard_names not available — closed_vocab_full empty")
        return []

    # Group aliased segments under their canonical name.
    canonical_to_aliases: dict[str, list[str]] = {}
    for segment in SEGMENT_TOKEN_MAP:
        canonical = _SEGMENT_ALIASES.get(segment, segment)
        if canonical == segment:
            canonical_to_aliases.setdefault(canonical, [])
        else:
            canonical_to_aliases.setdefault(canonical, []).append(segment)

    out: list[dict[str, Any]] = []
    for segment in sorted(canonical_to_aliases):
        tokens = SEGMENT_TOKEN_MAP.get(segment) or ()
        if not tokens:
            continue  # skip segments with no tokens
        out.append(
            {
                "segment": segment,
                "aliases": sorted(canonical_to_aliases[segment]),
                "tokens": sorted(tokens),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Full operator registry injection
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_operators_full() -> dict[str, list[dict[str, Any]]] | None:
    """Return the complete ISN operator vocabulary grouped by attachment kind.

    Operators (``line_integrated``, ``flux_surface_averaged``, ``square``,
    ``inverse``, ``change_in``, ``variation`` …) compose through
    the ordered ``operators`` expression list rather than occupying a
    ``SEGMENT_TOKEN_MAP`` slot, so they never appear in
    :func:`_load_closed_vocab_full`.  The compose prompt otherwise sees only a
    hand-written prose subset of operators and mis-slots the rest — reporting a
    known operator as a ``qualifier`` (validation failure) or as a
    ``vocab_gap`` (fabricated deficiency), stranding the source.

    The vocabulary is derived at runtime from ISN's public
    ``get_grammar_context()`` — ISN owns the operator vocabulary; codex never
    hardcodes it.  Returns a mapping ``kind -> [{token, separator}, …]`` with
    kinds ``unary_prefix`` / ``unary_postfix`` / ``binary``, tokens sorted
    within each kind.  Returns ``None`` when ISN is unavailable so the prompt
    block degrades out rather than raising.
    """
    try:
        isn = _get_isn_context()
        operators = isn["grammar"]["vocabularies"]["operators"]
    except Exception:
        logger.warning(
            "imas_standard_names operators unavailable — operators_full empty"
        )
        return None

    grouped: dict[str, list[dict[str, Any]]] = {
        "unary_prefix": [],
        "unary_postfix": [],
        "binary": [],
    }
    for token in sorted(operators):
        spec = operators[token] or {}
        kind = (
            spec.get("kind", "unary_prefix")
            if isinstance(spec, dict)
            else "unary_prefix"
        )
        separator = spec.get("separator") if isinstance(spec, dict) else None
        grouped.setdefault(kind, []).append(
            {
                "token": token,
                "separator": separator,
                "precedence": spec.get("precedence")
                if isinstance(spec, dict)
                else None,
            }
        )
    for entries in grouped.values():
        entries.sort(
            key=lambda entry: (
                -int(entry["precedence"] or 0),
                str(entry["token"]),
            )
        )
    return grouped


# ---------------------------------------------------------------------------
# Snapshot corpus — curated examples + decomposition anti-patterns
# ---------------------------------------------------------------------------


def _snapshot_examples_path() -> Path:
    return Path(__file__).parent / "examples_curated.yaml"


def _anti_patterns_path() -> Path:
    return Path(__file__).parent / "anti_patterns.yaml"


@lru_cache(maxsize=1)
def _load_snapshot_examples() -> dict[str, list[dict[str, Any]]]:
    """Load the snapshot ``examples_curated.yaml`` for prompt injection.

    Returns a dict keyed by tier — ``outstanding``, ``good``, ``adequate``,
    ``inadequate``, ``poor`` — each mapping to a list of example entries with
    ``id``, ``description``, ``documentation``, ``reviewer_comments_name``,
    ``grammar_decomposition``, etc.  When the YAML file is absent or
    malformed an empty dict is returned.

    The compose system prompt template selects the strongest entries
    (top of ``outstanding`` and ``good``) for the cacheable
    "EXEMPLAR DECOMPOSITIONS" section.
    """
    path = _snapshot_examples_path()
    if not path.exists():
        logger.warning("Curated snapshot examples not found at %s", path)
        return {}
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            return {}
        return {
            tier: [e for e in (entries or []) if isinstance(e, dict)]
            for tier, entries in data.items()
            if isinstance(entries, list)
        }
    except Exception:
        logger.exception("Failed to load curated snapshot examples from %s", path)
        return {}


@lru_cache(maxsize=1)
def _load_decomposition_anti_patterns() -> list[dict[str, Any]]:
    """Load ``anti_patterns.yaml`` — curated decomposition-failure exemplars.

    Each entry contains ``bad_name``, ``issue_category``, ``reviewer_comment``,
    ``absorbed_tokens``, ``correct_decomposition``, and ``rewritten_name``.
    See ``iter_codex/standard_names/anti_patterns.yaml`` for the schema and
    ``tests/standard_names/test_anti_patterns_yaml.py`` for the validator.
    """
    path = _anti_patterns_path()
    if not path.exists():
        logger.warning("Decomposition anti-patterns YAML missing at %s", path)
        return []
    try:
        with open(path) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, list):
            return []
        return [e for e in data if isinstance(e, dict) and e.get("bad_name")]
    except Exception:
        logger.exception("Failed to load decomposition anti-patterns from %s", path)
        return []


# ---------------------------------------------------------------------------
# Tokamak parameters
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _load_tokamak_ranges() -> dict[str, dict[str, Any]]:
    """Load tokamak machine parameters for documentation grounding."""
    import imas_standard_names

    pkg_path = Path(imas_standard_names.__path__[0])
    params_dir = pkg_path / "resources" / "tokamak_parameters"

    if not params_dir.exists():
        logger.warning("No tokamak parameters directory at %s", params_dir)
        return {}

    machines: dict[str, dict[str, Any]] = {}
    for yml_path in sorted(params_dir.glob("*.yml")):
        if yml_path.name in ("schema.yml", "README.md"):
            continue
        try:
            with open(yml_path) as f:
                data = yaml.safe_load(f)
            if data and isinstance(data, dict) and "machine" in data:
                machines[data["machine"]] = data
        except Exception:
            logger.debug("Failed to load tokamak params: %s", yml_path)

    logger.info("Loaded %d tokamak parameter sets", len(machines))
    return machines


# ---------------------------------------------------------------------------
# Backward-compatible enum lists
# ---------------------------------------------------------------------------


def _build_enum_lists() -> dict[str, list[str]]:
    """Build bare enum lists for user prompt template variables.

    MUST cover every closed grammar segment — reviewers judge tokens
    "unregistered" when a segment is missing here — 'thermal'/'launched'
    were once docked -4 because the population and qualifier registries
    were absent from the reviewer context.
    """
    from imas_standard_names.grammar import (
        BinaryOperator,
        Component,
        GeometricBase,
        Object,
        Position,
        Process,
        Subject,
        Transformation,
    )
    from imas_standard_names.grammar.model_types import (
        Aggregation,
        Orbit,
        Population,
    )
    from imas_standard_names.grammar.vocab_loaders import load_qualifiers

    return {
        "subjects": [e.value for e in Subject],
        "positions": [e.value for e in Position],
        "components": [e.value for e in Component],
        "coordinates": [e.value for e in Component],  # same enum
        "processes": [e.value for e in Process],
        "transformations": [e.value for e in Transformation],
        "geometric_bases": [e.value for e in GeometricBase],
        "objects": [e.value for e in Object],
        "binary_operators": [e.value for e in BinaryOperator],
        "populations": [e.value for e in Population],
        "orbits": [e.value for e in Orbit],
        "aggregations": [e.value for e in Aggregation],
        "qualifiers": sorted(load_qualifiers()),
    }


#: The assembled enum lists are read by prompt builders and by the pricing
#: table that names the same segments. Both need the full closed vocabulary,
#: which no narrower accessor exposes; moving the builder would split a cache
#: from the segment registries it reads.
build_enum_lists = _build_enum_lists


def build_domain_vocabulary_preseed(domain: str | None) -> str:
    """Build a vocabulary pre-seed section for compose prompts.

    Queries the graph for all StandardName nodes in *domain* that are
    live (``name_stage`` not superseded/exhausted) AND
    ``validation_status = 'valid'``, returning up to 40 canonical
    ``(name, description-first-sentence)`` pairs.

    Ordered by name_stage priority (accepted > reviewed > refining > drafted),
    then alphabetically by name.

    Returns empty string when *domain* is None or no names are found.
    """
    if not domain:
        return ""

    try:
        from iter_codex.graph.client import GraphClient

        with GraphClient() as gc:
            rows = gc.query(
                """
                MATCH (sn:StandardName)
                WHERE sn.physics_domain = $domain
                  AND NOT coalesce(sn.name_stage, '') IN ['superseded', 'exhausted']
                  AND sn.validation_status = 'valid'
                RETURN sn.id AS name,
                       sn.description AS description,
                       sn.name_stage AS name_stage
                ORDER BY
                    CASE sn.name_stage
                        WHEN 'accepted' THEN 0
                        WHEN 'reviewed' THEN 1
                        WHEN 'refining' THEN 2
                        WHEN 'drafted' THEN 3
                    END,
                    sn.id
                LIMIT 40
                """,
                domain=domain,
            )
            if not rows:
                return ""

            lines = []
            for row in rows:
                name = row.get("name", "")
                desc = row.get("description", "")
                # Take first sentence only
                first_sentence = desc.split(". ")[0].rstrip(".") + "." if desc else ""
                lines.append(f"- `{name}`: {first_sentence}")

            return "\n".join(lines)
    except Exception:
        logger.debug("Domain vocabulary preseed unavailable", exc_info=True)
        return ""


def render_cocos_guidance(label: str, cocos_params: dict) -> str:
    """Render sign guidance for a transformation label using COCOS node properties.

    Args:
        label: COCOS transformation label (e.g., 'psi_like')
        cocos_params: Properties dict from the COCOS graph node
            (sigma_bp, psi_increasing_outward, phi_increasing_ccw, etc.)

    Returns:
        Rendered guidance string for the LLM prompt.
    """
    from iter_codex.llm.prompt_loader import load_prompt_config

    config = load_prompt_config("cocos_sign_guidance")
    label_config = config.get("labels", {}).get(label)
    if not label_config:
        return config.get("generic_fallback", "")

    guidance = label_config["guidance"]

    # Substitute raw Sauter parameters directly
    for param in ("sigma_bp", "sigma_r_phi_z", "sigma_rho_theta_phi", "e_bp"):
        guidance = guidance.replace(f"{{{param}}}", str(cocos_params.get(param, "?")))

    # Resolve template variables from COCOS node boolean/sign properties
    for var_name, var_spec in label_config.get("variables", {}).items():
        source_prop = var_spec["from"]
        source_val = cocos_params.get(source_prop)
        # Normalize lookup key: booleans → "true"/"false", numbers → str
        if isinstance(source_val, bool):
            lookup_key = str(source_val).lower()
        else:
            lookup_key = str(source_val)
        replacement = var_spec.get(lookup_key, f"[unknown {source_prop}]")
        guidance = guidance.replace(f"{{{var_name}}}", replacement)

    return guidance


# ---------------------------------------------------------------------------
# Reviewer neighbourhood (third-party-critic context)
# ---------------------------------------------------------------------------


def _path_ids_prefix(path: str) -> str | None:
    """Extract the leading IDS segment from a DD path.

    ``equilibrium/time_slice/0/global_quantities/ip`` -> ``equilibrium``.
    Returns ``None`` for empty input.
    """
    if not path:
        return None
    head = path.split("/", 1)[0]
    return head or None


def fetch_review_neighbours(
    sn: dict[str, Any],
    *,
    gc: Any = None,
    n_vector: int = 5,
    n_same_base: int = 3,
    n_same_path: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch nearest-neighbour SNs to inject into reviewer prompts.

    Returns three lists used as third-party comparators by the reviewer:

    * ``vector_neighbours`` — up to ``n_vector`` accepted SNs nearest to the
      candidate description by embedding similarity (vector index lookup).
    * ``same_base_neighbours`` — up to ``n_same_base`` accepted SNs sharing
      the candidate's ``physical_base`` token (sibling-by-base comparator).
    * ``same_path_neighbours`` — up to ``n_same_path`` accepted SNs whose
      ``source_paths`` share the candidate's leading IDS prefix.
    * ``sibling_family`` — the candidate's HAS_PARENT sibling family
      (:func:`fetch_sibling_family`) for the parallel-structure check;
      ``None`` when the candidate has no qualifying family.

    All result lists exclude the candidate itself by ``id``. On any failure
    (no graph client, missing index, etc.) the corresponding list is empty
    and the function logs at DEBUG level — never raises. An empty list alone
    cannot distinguish "nothing in the catalog" from "the lookup did not run",
    so ``channel_status`` reports one state per channel: ``ok`` (the lookup
    answered, even if empty), ``unavailable`` (it was attempted and failed),
    or ``skipped`` (its input field was absent). A caller that must not read a
    failed lookup as an empty result — the case file's completeness verdict —
    reads that key rather than the list.

    Each entry dict contains:
        ``id, name, description, kind, unit, score`` (score only for vector).

    The candidate ``sn`` dict must contain at least ``id``; ``description``
    drives the vector lookup, ``physical_base`` the same-base lookup, and
    ``source_paths`` the same-path lookup.
    """
    from iter_codex.standard_names.source_reads import source_paths_projection

    sn_id = sn.get("id") or sn.get("name") or ""
    desc = sn.get("description") or sn.get("name") or sn.get("id") or ""
    physical_base = (
        sn.get("physical_base")
        or sn.get("base_token")
        or (sn.get("grammar_segments") or {}).get("physical_base")
    )
    source_paths = sn.get("source_paths") or []
    ids_prefix = next(
        (p for p in (_path_ids_prefix(sp) for sp in source_paths) if p), None
    )

    out: dict[str, Any] = {
        "vector_neighbours": [],
        "same_base_neighbours": [],
        "same_path_neighbours": [],
        "sibling_family": None,
        "channel_status": {
            "vector": "skipped",
            "same_base": "skipped",
            "same_path": "skipped",
            "sibling_family": "skipped",
        },
    }

    own_gc = False
    _gc_ctx: Any = None
    if gc is None:
        try:
            from iter_codex.graph.client import GraphClient

            _gc_ctx = GraphClient()
            gc = _gc_ctx.__enter__() if hasattr(_gc_ctx, "__enter__") else _gc_ctx
            own_gc = True
        except Exception:
            logger.debug("fetch_review_neighbours: GraphClient unavailable")
            for channel in ("vector", "same_base", "same_path", "sibling_family"):
                if out["channel_status"][channel] == "skipped":
                    out["channel_status"][channel] = "unavailable"
            return out

    try:
        # --- Vector nearest --------------------------------------------------
        if desc:
            try:
                from iter_codex.standard_names.search import (
                    search_standard_names_vector,
                )

                rows = search_standard_names_vector(
                    desc, k=n_vector + 1, gc=gc, include_superseded=False
                )
                out["vector_neighbours"] = [r for r in rows if r.get("id") != sn_id][
                    :n_vector
                ]
                out["channel_status"]["vector"] = "ok"
            except Exception:
                out["channel_status"]["vector"] = "unavailable"
                logger.debug("fetch_review_neighbours: vector lookup failed")

        # --- Same physical_base ---------------------------------------------
        if physical_base:
            try:
                rows = (
                    gc.query(
                        """
                        MATCH (sn:StandardName)
                        WHERE sn.physical_base = $base
                          AND sn.id <> $sn_id
                          AND coalesce(sn.validation_status, '') <> 'quarantined'
                          AND coalesce(sn.name_stage, '') = 'accepted'
                        OPTIONAL MATCH (sn)-[:HAS_UNIT]->(u:Unit)
                        RETURN sn.id AS id,
                               sn.id AS name,
                               sn.description AS description,
                               sn.kind AS kind,
                               coalesce(u.id, sn.unit) AS unit
                        ORDER BY sn.id
                        LIMIT $k
                        """,
                        base=physical_base,
                        sn_id=sn_id,
                        k=n_same_base,
                    )
                    or []
                )
                out["same_base_neighbours"] = [dict(r) for r in rows]
                out["channel_status"]["same_base"] = "ok"
            except Exception:
                out["channel_status"]["same_base"] = "unavailable"
                logger.debug("fetch_review_neighbours: same-base lookup failed")

        # --- Same DD IDS prefix ---------------------------------------------
        if ids_prefix:
            try:
                rows = (
                    gc.query(
                        f"""
                        MATCH (sn:StandardName)
                        WHERE sn.id <> $sn_id
                          AND coalesce(sn.validation_status, '') <> 'quarantined'
                          AND coalesce(sn.name_stage, '') = 'accepted'
                          AND ANY(p IN {source_paths_projection()}
                                  WHERE p STARTS WITH $prefix)
                        OPTIONAL MATCH (sn)-[:HAS_UNIT]->(u:Unit)
                        RETURN sn.id AS id,
                               sn.id AS name,
                               sn.description AS description,
                               sn.kind AS kind,
                               coalesce(u.id, sn.unit) AS unit
                        ORDER BY sn.id
                        LIMIT $k
                        """,
                        sn_id=sn_id,
                        prefix=ids_prefix + "/",
                        k=n_same_path,
                    )
                    or []
                )
                out["same_path_neighbours"] = [dict(r) for r in rows]
                out["channel_status"]["same_path"] = "ok"
            except Exception:
                out["channel_status"]["same_path"] = "unavailable"
                logger.debug("fetch_review_neighbours: same-path lookup failed")

        # --- HAS_PARENT sibling family (parallel-structure comparator) -------
        if sn_id:
            try:
                out["sibling_family"] = fetch_sibling_family(sn_id, gc=gc)
                out["channel_status"]["sibling_family"] = "ok"
            except Exception:
                out["channel_status"]["sibling_family"] = "unavailable"
                logger.debug("fetch_review_neighbours: sibling-family lookup failed")

        return out
    finally:
        if own_gc and _gc_ctx is not None:
            try:
                if hasattr(_gc_ctx, "__exit__"):
                    _gc_ctx.__exit__(None, None, None)
                else:
                    gc.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Sibling-family (parallel-structure) context
# ---------------------------------------------------------------------------

DOCUMENTATION_FAMILY_OPERATOR_KINDS: tuple[str, ...] = (
    "projection",
    "qualifier",
    "coordinate",
)


def _doc_opening(text: str | None, limit: int = 240) -> str:
    """First ``limit`` characters of *text*, cut at a word boundary."""
    t = (text or "").strip()
    if len(t) <= limit:
        return t
    cut = t[:limit]
    head, _, _ = cut.rpartition(" ")
    return (head or cut) + " …"


def fetch_sibling_family(
    sn_id: str,
    *,
    gc: Any = None,
    max_siblings: int = 12,
) -> dict[str, Any] | None:
    """Return the pattern family of *sn_id* for prompt grounding.

    The family is every live (non-superseded) StandardName whose grammar
    parses identically except along :data:`PATTERN_VARIATION_AXES` (subject /
    component / coordinate / position / geometry / region / device). The
    invariant segments are ``physical_base``, ``geometric_base``,
    ``transformation``, ``process`` and ``object`` (the entity locus), so a
    reduction operator and its unreduced parent land in different families,
    and two names describing different entities never share one. A name with
    no axis sibling is a family of one.

    Returns ``None`` when the seed is absent, superseded, or the family's only
    live name (or on any graph failure — never raises). Otherwise a dict:

    - ``parent``: ``{name, description, docs_accepted}`` — the base physical
      quantity the family is expressed over (the seed's ``physical_base``).
      ``name`` is the base quantity's own StandardName id; when the token
      names no node the parent is ``None``, never a bare token with no node
      behind it.
    - ``anchor``: the documentation-template authority — the base quantity
      when its docs are accepted and its description is real, else the
      docs-accepted sibling that
      :func:`~iter_codex.standard_names.families.select_anchor` picks (highest
      ``reviewer_score_docs``, ties broken by id — the same rule the harmonize
      command applies, so the prompt names the anchor it does); ``None`` when
      the family has no accepted member yet (defer semantics — siblings are
      still returned for structural comparison).
    - ``siblings``: up to *max_siblings* entries of ``{name, operator_kind,
      axis, description, documentation_opening, docs_stage}``, where
      ``operator_kind`` names the variation axis a member differs on and
      ``axis`` carries its value.
    """
    from iter_codex.standard_names.defaults import (
        DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER,
    )
    from iter_codex.standard_names.families import (
        PATTERN_VARIATION_AXES,
        fetch_family_base,
        fetch_pattern_family,
        select_anchor,
    )

    own_gc = False
    if gc is None:
        try:
            from iter_codex.graph.client import GraphClient

            gc = GraphClient()
            own_gc = True
        except Exception:
            logger.debug("fetch_sibling_family: GraphClient unavailable")
            return None

    seed: dict[str, Any] | None = None
    base_row: dict[str, Any] = {}
    other_rows: list[dict[str, Any]] = []
    base_token = ""
    try:
        rows = fetch_pattern_family(sn_id, gc)
        seed = next((r for r in rows if r.get("id") == sn_id), None)
        base_token = str((seed or {}).get("physical_base") or "")
        member_ids = {r.get("id") for r in rows}
        if base_token and base_token in member_ids:
            base_row = next((r for r in rows if r.get("id") == base_token), {})
        elif base_token:
            base_row = fetch_family_base(base_token, gc)
        other_rows = [r for r in rows if r.get("id") not in (sn_id, base_token)]
    except Exception:
        logger.debug("fetch_sibling_family: query failed for %s", sn_id)
    finally:
        if own_gc:
            try:
                gc.close()
            except Exception:
                pass

    if not seed or not other_rows:
        return None

    placeholder = DETERMINISTIC_PARENT_DESCRIPTION_PLACEHOLDER

    def _real(text: str | None) -> str:
        t = (text or "").strip()
        return "" if t == placeholder else t

    def _base_segment(segment: str) -> str:
        return str(base_row.get(segment) or "")

    # A parent is the base quantity's own StandardName. When the seed's
    # ``physical_base`` names no node, there is no parent to report: exposing
    # the bare token would hand the docs prompt a phantom with no description.
    parent_name = base_row.get("id") if base_row else None
    parent_desc = _real(base_row.get("description"))
    parent_docs_accepted = base_row.get("docs_stage") == "accepted" and bool(
        parent_desc
    )

    siblings = []
    for row in other_rows:
        differing = [
            (segment, str(row.get(segment) or ""))
            for segment in PATTERN_VARIATION_AXES
            if str(row.get(segment) or "") != _base_segment(segment)
        ]
        siblings.append(
            {
                "name": row.get("id"),
                "operator_kind": "+".join(segment for segment, _ in differing),
                "axis": "+".join(value for _, value in differing),
                "description": _real(row.get("description")),
                "documentation_opening": _doc_opening(row.get("documentation")),
                "docs_stage": row.get("docs_stage") or "",
            }
        )
    siblings = sorted(siblings, key=lambda s: (s["operator_kind"], s["name"]))[
        :max_siblings
    ]

    anchor: dict[str, Any] | None = None
    anchor_id = select_anchor(
        parent_name,
        base_row.get("docs_stage"),
        base_row.get("description"),
        [r for r in other_rows if r.get("docs_stage") == "accepted"],
        parent_has_dd_source=base_row.get("has_dd_source"),
    )
    if anchor_id is not None and anchor_id == parent_name:
        anchor = {
            "name": parent_name,
            "description": parent_desc,
            "documentation": _doc_opening(base_row.get("documentation"), 2000),
            "is_parent": True,
        }
    elif anchor_id is not None:
        best = next((r for r in other_rows if r.get("id") == anchor_id), None)
        if best is not None:
            anchor = {
                "name": anchor_id,
                "description": _real(best.get("description")),
                "documentation": _doc_opening(best.get("documentation"), 2000),
                "is_parent": False,
            }

    return {
        "parent": (
            {
                "name": parent_name,
                "description": parent_desc,
                "docs_accepted": parent_docs_accepted,
            }
            if parent_name
            else None
        ),
        "anchor": anchor,
        "siblings": siblings,
    }


_LOCUS_NEIGHBOUR_QUERY = f"""
// SN_LOCUS_NEIGHBOURS
UNWIND $paths AS own_path
WITH replace(own_path, 'dd:', '') AS own
MATCH (sn:StandardName)
WHERE sn.id <> $sn_id
  AND coalesce(sn.validation_status, '') <> 'quarantined'
WITH sn, own, {source_paths_projection()} AS others
WHERE size(others) > 0
UNWIND others AS other_path
WITH sn, own, replace(other_path, 'dd:', '') AS other
WITH sn, other,
     [i IN range(0, size(split(own, '/')) - 1)
      WHERE i < size(split(other, '/'))
        AND split(own, '/')[i] = split(other, '/')[i]] AS same
WITH sn, other, size(same) AS shared
WITH sn, max(shared) AS deepest,
     collect(DISTINCT {{path: other, depth: shared}}) AS pairs
WHERE deepest >= $min_shared
WITH sn, deepest, [p IN pairs WHERE p.depth = deepest | p.path] AS shared_paths
OPTIONAL MATCH (sn)-[:HAS_UNIT]->(u:Unit)
RETURN sn.id AS id,
       sn.id AS name,
       sn.description AS description,
       sn.kind AS kind,
       coalesce(u.id, sn.unit) AS unit,
       deepest AS shared_depth,
       shared_paths
ORDER BY shared_depth DESC, sn.id ASC
LIMIT $k
"""


def fetch_locus_neighbours(
    source_paths: Sequence[str],
    *,
    sn_id: str = "",
    gc: Any = None,
    k: int = 5,
    min_shared: int = 2,
) -> list[dict[str, Any]]:
    """Return the catalog's nearest standard names by DD locus.

    The neighbour is a live standard name whose own ``source_paths`` share the
    longest leading path prefix with one of *source_paths*, so a name sourced
    from ``equilibrium/time_slice/profiles_1d/elongation`` is nearest to the
    other profile quantities of that structure, ahead of everything that merely
    lives in the ``equilibrium`` IDS. This is the locus ordering the case file's
    same-locus block needs; :func:`fetch_review_neighbours` answers the same
    path prefix alphabetically, and employed as a case file's locus channel it
    would do that. ``same_path_neighbours`` deliberately keeps its defined
    order, which the reviewer prompt consumes.

    A path has ``n`` segments; two paths share the count of leading segments
    equal at the same index, so a shared ``equilibrium/time_slice`` scores 2.
    Only neighbours scoring at least ``min_shared`` (an IDS plus one structure,
    default) are returned, ordered by that depth descending and then by id, so a
    run repeats. An entry carries ``id, name, description, kind, unit,
    shared_depth, shared_paths`` — the paths that make it a locus neighbour.

    Raises nothing on a graph failure: the caller that must not read an empty
    answer as "no neighbour" passes its own client and catches, exactly as
    :func:`fetch_review_neighbours` records ``channel_status``.
    """
    wanted = [p for p in source_paths if p]
    if not wanted:
        return []

    own_gc = False
    if gc is not None:
        rows = gc.query(
            _LOCUS_NEIGHBOUR_QUERY,
            paths=wanted,
            sn_id=sn_id,
            k=k,
            min_shared=min_shared,
        )
    else:
        from iter_codex.graph.client import GraphClient

        client = GraphClient()
        own_gc = True
        try:
            rows = client.query(
                _LOCUS_NEIGHBOUR_QUERY,
                paths=wanted,
                sn_id=sn_id,
                k=k,
                min_shared=min_shared,
            )
        finally:
            if own_gc:
                try:
                    client.close()
                except Exception:
                    logger.debug("fetch_locus_neighbours: close failed", exc_info=True)
    return [dict(row) for row in rows or []]


def locus_context_for(sn_id: str) -> dict[str, Any] | None:
    """Resolve the ISN locus-registry context for a name's evaluation locus.

    Returns ``{token, description, defining_quantity}`` for the locus of
    *sn_id* when the installed ISN registry supplies a DD-anchored gloss or a
    position-defining standard quantity; ``None`` otherwise. Injected into the
    docs prompt so the locus-defining cross-link rule (PR-9) can link a name to
    the standard quantity that fixes its locus (e.g. ``*_at_pedestal_top`` ->
    ``normalized_poloidal_flux_coordinate_of_pedestal``) — data-driven: the
    mapping lives in the ISN vocab, the rule lives in the prompt.
    """
    try:
        from imas_standard_names.grammar.parser import parse as _isn_parse
        from imas_standard_names.grammar.vocab_loaders import (
            load_locus_registry as _load_locus_registry,
        )

        ir = getattr(_isn_parse(sn_id), "ir", None)
        if ir is None or getattr(ir, "locus", None) is None:
            return None
        token = ir.locus.token
        entry = _load_locus_registry().loci.get(token)
        if entry is None or not (entry.definition or entry.defining_quantity):
            return None
        return {
            "token": token,
            "description": entry.definition or "",
            "defining_quantity": entry.defining_quantity or "",
        }
    except Exception:
        logger.debug("locus_context_for: failed for %s", sn_id, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Comparator-block rerank
# ---------------------------------------------------------------------------

# Judgements in flight at once within one item's comparator rerank.
_COMPARATOR_RERANK_CONCURRENCY = 32

# Wall-time budget for one item's rerank. One item's pool is bounded by the
# comparator cap and the judge answers that pool together, so this is a
# ceiling, not a schedule.
_COMPARATOR_RERANK_BUDGET_SECONDS = 30.0

# Service tag the decisions call layer uses for the API key and the request
# title. The standard-names stages share it.
_COMPARATOR_RERANK_SERVICE = "standard-names"

# Whether a compose run reranks the nearby-name comparator block through the
# judge. Off by default so the composed prompt is unchanged until a labelled
# measurement adopts the rerank.
_COMPARATOR_RERANK_ENV = "ITER_CODEX_SN_COMPOSE_RERANK_COMPARATORS"

_COMPARATOR_RERANK_QUESTION = {
    "relevance_grade": {
        "type": "score",
        "instructions": (
            "How useful is this nearby standard name as a comparator for "
            "composing a name for the described quantity? Judge whether its "
            "scope and quantity are close enough to compare against, not "
            "whether its wording is good."
        ),
        "criteria": [
            "unrelated to the described quantity",
            "shares a domain but names a different quantity",
            "a neighbouring quantity worth comparing against",
            "names the same quantity at a different locus or setting",
            "names the same quantity and would collide with the new name",
        ],
    }
}


def comparator_rerank_enabled() -> bool:
    """Whether compose reranks its nearby-name comparator block through Jev.

    Off by default: with the switch off the comparator block reaches the
    prompt exactly as the embedding retrieval produced it, so the compose
    prompt is byte-identical to a run without the rerank.

    Priority: ``ITER_CODEX_SN_COMPOSE_RERANK_COMPARATORS`` env → ``False``.
    """
    raw = os.getenv(_COMPARATOR_RERANK_ENV)
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _comparator_rerank_query(item: Mapping[str, Any]) -> str:
    """Build one item's query from its description and DD path."""
    description = (item.get("description") or "").strip()
    path = (item.get("path") or "").strip()
    if description and path:
        return f"{description} ({path})"
    return description or path


def _comparator_rerank_state(
    query: str, comparator: Mapping[str, Any]
) -> dict[str, Any]:
    """Build the judgement state for one comparator against an item's query."""
    return {
        "query": query,
        "candidate": {
            "locator": comparator.get("id", ""),
            "text": (comparator.get("description") or "")[:1500],
        },
    }


async def rerank_name_comparators(
    items: Sequence[Mapping[str, Any]],
    comparators: Sequence[Mapping[str, Any]],
    *,
    model: str | None = None,
    concurrency: int = _COMPARATOR_RERANK_CONCURRENCY,
    budget_seconds: float | None = _COMPARATOR_RERANK_BUDGET_SECONDS,
) -> tuple[list[Mapping[str, Any]], float, str]:
    """Reorder a batch's nearby-name comparators by their judged relevance.

    The comparators arrive in the retrieval's embedding order. Each batch item
    judges the whole comparator list once through
    :func:`iter_codex.discovery.base.judgment.rerank_pool`: the query is the
    item's description and DD path, and each comparator's name and description
    are its state. The item orders are fused by
    :func:`iter_codex.search.fusion.rrf_fuse_in_input_order`, the repository's
    rank-fusion owner, breaking ties by the pool's embedding order, so the
    merged order is never worse than the retrieval order it replaces and a
    failed rerank returns the pool unchanged.

    Ranking is not a gate: a failed or slow rerank keeps the embedding order
    rather than raising, and a pool the decision service could not serve costs
    nothing.

    Args:
        items: The batch's items; each carries a ``description`` and a ``path``.
        comparators: The comparator pool, in embedding order.
        model: Decisions model id; defaults to the ``sn-judge`` seat.
        concurrency: Maximum judgements in flight at once within one rerank.
        budget_seconds: Wall-time budget per item's rerank.

    Returns:
        ``(ordered, cost, seat)``. ``cost`` is the summed reported decision cost,
        ``0.0`` when no call was made or every call failed. ``seat`` is the model
        the call was billed under, empty when no call was made, so a caller can
        charge the spend to the seat that raised it.
    """
    pool = list(comparators)
    if not pool or not items:
        return pool, 0.0, ""

    from iter_codex.discovery.base.judgment import rerank_pool
    from iter_codex.search.fusion import rrf_fuse_in_input_order
    from iter_codex.settings import get_model

    if model is None:
        model = get_model("sn-judge")

    question = _COMPARATOR_RERANK_QUESTION["relevance_grade"]
    keys = [
        str(candidate.get("id") or f"#{index}") for index, candidate in enumerate(pool)
    ]
    identity = {id(candidate): index for index, candidate in enumerate(pool)}
    streams: list[list[str]] = []
    cost = 0.0

    for item in items:
        query = _comparator_rerank_query(item)
        if not query:
            continue
        ordered, _note, item_cost = await rerank_pool(
            query,
            pool,
            state_for=_comparator_rerank_state,
            levels=question["criteria"],
            instructions=question["instructions"],
            model=model,
            service=_COMPARATOR_RERANK_SERVICE,
            concurrency=concurrency,
            budget_seconds=budget_seconds,
        )
        cost += item_cost
        streams.append(
            [
                keys[identity[id(candidate)]]
                for candidate in ordered
                if id(candidate) in identity
            ]
        )

    fused = rrf_fuse_in_input_order(streams, keys)
    by_key = dict(zip(keys, pool, strict=True))
    return [by_key[key] for key, _mass in fused], cost, model
