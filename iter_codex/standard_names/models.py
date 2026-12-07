"""Pydantic models for standard name pipeline LLM responses."""

from __future__ import annotations

import functools
import logging
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    computed_field,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

# Valid enum values for NULLABLE IR segment fields.  Plain ``str`` is used on
# the Pydantic model (instead of ``Literal``) because Anthropic/OpenRouter
# rejects ``anyOf: [{enum: [...]}, {type: null}]`` patterns in structured
# output schemas.  Validators below enforce the allowed values.  This caveat
# applies only to nullable fields — a non-nullable Literal with a default
# emits a clean ``{"enum": [...], "type": "string"}`` that providers accept,
# so required enums (e.g. entry ``kind``) carry the constraint in-schema and
# the model sees the permitted values instead of guessing from examples.
_BASE_KINDS = {"quantity", "geometry"}
_LOCUS_RELATIONS = {"of", "at", "over"}
_LOCUS_TYPES = {"entity", "position", "region", "geometry"}

# Entry kind of a catalog entry. In-schema enum: structured-output providers
# constrain generation to these literals, so validity does not depend on
# scored examples happening to demonstrate a kind. A static Literal (not the
# generated StandardNameKind enum class) keeps the JSON schema a flat
# ``{"enum": [...], "type": "string"}`` with no $ref indirection; a unit test
# asserts it stays equal to the LinkML-generated enum and the ISN Kind enum,
# so the LinkML schema remains the source of truth.
EntryKind = Literal["scalar", "vector", "tensor", "complex", "metadata"]

# Stray DD-leaf axis short-forms the LLM sometimes emits instead of the
# canonical word (cylindrical-axis-naming decision: one canonical spelling,
# not a second vocabulary). Coerced to the canonical word at generation time
# so the stored name is always canonical — the ISN parser itself stays
# strict and never accepts these short forms. ``z`` is deliberately excluded:
# it is a valid canonical Cartesian axis, and disambiguating it from
# cylindrical ``vertical`` is a DD-ingest concern (see
# families._classify_suffix), not a compose-time one.
_AXIS_SHORT_FORM_TO_CANONICAL = {
    "r": "radial",
    "phi": "toroidal",
    "tor": "toroidal",
    "pol": "poloidal",
}


@functools.cache
def _operator_registry_kinds() -> dict[str, str]:
    """Map each registered operator token to its registry ``kind``.

    Returns ``{token: "unary_prefix" | "unary_postfix" | "binary"}`` from the
    public grammar context. The registry ``kind`` is authoritative for whether
    an operator is a prefix transformation or a postfix decomposition; it is
    the only operator routing codex needs because the ISN model layer
    (``compose_standard_name``) owns the bare-vs-``_of_`` prefix distinction.
    """
    try:
        from imas_standard_names import get_grammar_context
    except ImportError:  # pragma: no cover - ISN always present in this repo
        return {}
    ctx = get_grammar_context()
    ops = ctx.get("grammar", {}).get("vocabularies", {}).get("operators", {})
    return {token: meta.get("kind", "") for token, meta in ops.items()}


@functools.cache
def _operator_registry() -> dict[str, dict[str, Any]]:
    """Return the public ISN operator registry keyed by bare token."""
    try:
        from imas_standard_names import get_grammar_context
    except ImportError:  # pragma: no cover - ISN always present in this repo
        return {}
    ctx = get_grammar_context()
    ops = ctx.get("grammar", {}).get("vocabularies", {}).get("operators", {})
    return {token: dict(meta) for token, meta in ops.items()}


@functools.cache
def _operator_uses_bare_prefix(token: str) -> bool:
    """Return whether a registered unary-prefix operator uses a bare join."""
    from imas_standard_names.grammar.ir import BARE_PREFIX_OPERATORS

    metadata = _operator_registry().get(token)
    return bool(
        metadata
        and metadata.get("kind") == "unary_prefix"
        and token in BARE_PREFIX_OPERATORS
    )


class GrammarOperator(BaseModel):
    """One operator application in an outer-to-inner expression chain."""

    token: str = Field(
        description=(
            "Exact bare token from the ISN operator registry, e.g. "
            "'flux_surface_averaged', 'inverse', 'magnitude', or 'ratio'"
        )
    )
    coordinate: str | None = Field(
        default=None,
        description=(
            "Bound coordinate carrier for a coordinate-indexed operator; null "
            "for every other operator"
        ),
    )
    secondary_operand: str | None = Field(
        default=None,
        description=(
            "Canonical standard name for the second operand of a binary "
            "operator; null for unary operators"
        ),
    )

    @property
    def kind(self) -> str:
        """Return the live registry kind; the model never asks the LLM for it."""
        return _operator_registry_kinds().get(self.token, "")

    @model_validator(mode="after")
    def _validate_registry_contract(self) -> GrammarOperator:
        registry = _operator_registry()
        if not registry:
            return self
        metadata = registry.get(self.token)
        if metadata is None:
            raise ValueError(
                f"operator token '{self.token}' is not registered in ISN. "
                "Use an exact bare operator token from the live registry."
            )

        kind = metadata.get("kind")
        coordinate_indexed = bool(metadata.get("indexed") and kind == "unary_prefix")
        if coordinate_indexed and not self.coordinate:
            raise ValueError(
                f"operator '{self.token}' is coordinate-indexed and requires "
                "coordinate (for example 'poloidal_magnetic_flux_coordinate')."
            )
        if self.coordinate and not coordinate_indexed:
            raise ValueError(
                f"operator '{self.token}' does not bind a coordinate; "
                "coordinate must be null."
            )

        if kind == "binary" and not self.secondary_operand:
            raise ValueError(
                f"binary operator '{self.token}' requires secondary_operand as "
                "a canonical standard name."
            )
        if kind != "binary" and self.secondary_operand:
            raise ValueError(
                f"operator '{self.token}' is {kind}, not binary; "
                "secondary_operand must be null."
            )
        if self.secondary_operand:
            from iter_codex.standard_names.grammar_adapter import (
                parse_canonical_name,
            )

            try:
                parse_canonical_name(self.secondary_operand)
            except Exception as exc:
                raise ValueError(
                    f"secondary_operand '{self.secondary_operand}' for operator "
                    f"'{self.token}' is not a valid standard name: {exc}"
                ) from exc
        return self


class GrammarSegments(BaseModel):
    """IR grammar segment fields — the LLM's output target.

    Separated into its own sub-model to keep the per-object property
    count under Anthropic/OpenRouter's undocumented structured-output
    schema limit (~13 properties per ``$defs`` item).
    """

    base_token: str = Field(
        description=(
            "Physical quantity or geometry carrier token, "
            "e.g. 'temperature', 'position'"
        )
    )
    base_kind: str = Field(
        description="'quantity' for physical_base, 'geometry' for geometric_base"
    )

    projection_axis: str | None = Field(
        default=None,
        description=(
            "Axis token for component/coordinate projection, e.g. 'radial', 'toroidal'"
        ),
    )

    qualifiers: list[str] = Field(
        default_factory=list,
        description=(
            "Species or source-entity qualifier tokens, "
            "e.g. ['electron'] or ['thermal', 'ion']"
        ),
    )

    locus_token: str | None = Field(
        default=None,
        description="Location reference token, e.g. 'magnetic_axis', 'flux_loop'",
    )
    locus_relation: str | None = Field(
        default=None, description="Locus preposition: 'of', 'at', or 'over'"
    )
    locus_type: str | None = Field(
        default=None,
        description="Locus classification: 'entity', 'position', 'region', or 'geometry'",
    )
    locus_value: str | None = Field(
        default=None,
        description=(
            "Numeric value for value-parameterized at-positions, underscores "
            "as decimal separator (e.g. '0_95' for q95 → "
            "at_normalized_poloidal_magnetic_flux_equal_to_0_95). Requires "
            "locus_relation='at' and locus_type='position'."
        ),
    )

    process_token: str | None = Field(
        default=None,
        description="Causal process token for due_to_ suffix, e.g. 'collisions'",
    )

    operators: list[GrammarOperator] = Field(
        default_factory=list,
        description=(
            "Ordered operator applications from outermost to innermost. Each "
            "item supplies an exact bare registry token and only the operand "
            "data required by that operator. Use [] when no operator applies."
        ),
    )

    @computed_field  # serialized in model_dump(), absent from the LLM (validation) schema
    @property
    def projection_shape(self) -> str | None:
        """Projection shape, fully derived from ``base_kind``.

        ISN IR fixes the correspondence: a physical-quantity base projects to a
        ``component``, a geometry carrier projects to a ``coordinate``.  There
        is therefore nothing for the LLM to choose — the field was previously an
        input the validator overwrote — so it is a derived property, keeping the
        LLM ``GrammarSegments`` schema at 13 properties (Anthropic/OpenRouter
        reject a ``$defs`` object above ~13 with "Schema is too complex").
        ``None`` when there is no projection axis.
        """
        if self.projection_axis is None:
            return None
        return "coordinate" if self.base_kind == "geometry" else "component"

    @model_validator(mode="after")
    def _validate_enum_fields(self) -> GrammarSegments:
        """Enforce allowed values for enum-like str fields."""
        if self.base_kind not in _BASE_KINDS:
            raise ValueError(
                f"base_kind must be one of {_BASE_KINDS}, got '{self.base_kind}'"
            )
        # projection_shape is a derived property (see the computed field): it is
        # always canonical for base_kind, so there is nothing to validate or
        # coerce here anymore.
        if (
            self.locus_relation is not None
            and self.locus_relation not in _LOCUS_RELATIONS
        ):
            raise ValueError(
                f"locus_relation must be one of {_LOCUS_RELATIONS}, "
                f"got '{self.locus_relation}'"
            )
        if self.locus_type is not None and self.locus_type not in _LOCUS_TYPES:
            raise ValueError(
                f"locus_type must be one of {_LOCUS_TYPES}, got '{self.locus_type}'"
            )
        return self

    @model_validator(mode="after")
    def _validate_base_token(self) -> GrammarSegments:
        """Validate base_token is a registered physical_base or geometric_base."""
        try:
            from imas_standard_names import get_grammar_context
        except ImportError:
            return self

        ctx = get_grammar_context()
        vocab = ctx.get("vocabulary_sections", [])

        if self.base_kind == "quantity":
            pb_section = next(
                (s for s in vocab if s["segment"] == "physical_base"), None
            )
            tokens = pb_section.get("tokens", []) if pb_section else []
            if tokens and self.base_token not in tokens:
                raise ValueError(
                    f"base_token '{self.base_token}' is not a registered "
                    f"physical_base. Use a vocab_gap entry instead."
                )
        elif self.base_kind == "geometry":
            gb_section = next(
                (s for s in vocab if s["segment"] == "geometric_base"), None
            )
            tokens = gb_section.get("tokens", []) if gb_section else []
            if tokens and self.base_token not in tokens:
                raise ValueError(
                    f"base_token '{self.base_token}' is not a registered "
                    f"geometric_base."
                )
        return self

    @model_validator(mode="after")
    def _validate_projection_axis(self) -> GrammarSegments:
        """Validate projection_axis against closed component/coordinate vocab."""
        if self.projection_axis is None:
            return self
        # Generation-time catch-and-promote: a stray r/phi/tor/pol short-form
        # is promoted to its canonical word before the registered-token check
        # below, so composition succeeds with the one canonical spelling
        # instead of bouncing on a token the LLM should have written as a word.
        if self.projection_axis in _AXIS_SHORT_FORM_TO_CANONICAL:
            self.projection_axis = _AXIS_SHORT_FORM_TO_CANONICAL[self.projection_axis]
        try:
            from imas_standard_names import get_grammar_context
        except ImportError:
            return self

        ctx = get_grammar_context()
        vocab = ctx.get("vocabulary_sections", [])

        segment = "component" if self.projection_shape == "component" else "coordinate"
        section = next((s for s in vocab if s["segment"] == segment), None)
        tokens = section.get("tokens", []) if section else []
        if tokens and self.projection_axis not in tokens:
            raise ValueError(
                f"projection_axis '{self.projection_axis}' is not a registered "
                f"{segment} token."
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _promote_operator_qualifiers(cls, data: Any) -> Any:
        """Move registered operators from qualifiers into the ordered chain.

        Explicit ``operators`` are outer applications. Mis-slotted qualifier
        operators are closest to the base, so they are appended as inner
        applications in their original order.
        """
        if not isinstance(data, dict):
            return data
        qualifiers = data.get("qualifiers")
        if not isinstance(qualifiers, list) or not qualifiers:
            return data

        from iter_codex.standard_names.segments import grammar_tokens_by_segment

        operators = set(grammar_tokens_by_segment().get("operator", ()))
        if not operators:
            return data

        promoted: list[dict[str, str]] = []
        kept: list[str] = []
        for qualifier in qualifiers:
            if qualifier in operators:
                promoted.append({"token": qualifier})
            else:
                kept.append(qualifier)
        if not promoted:
            return data

        data = dict(data)
        data["qualifiers"] = kept
        existing = data.get("operators")
        data["operators"] = [
            *(existing if isinstance(existing, list) else []),
            *promoted,
        ]
        logger.info(
            "Promoted operators %s out of qualifiers into the ordered chain",
            [item["token"] for item in promoted],
        )
        return data

    @model_validator(mode="after")
    def _validate_qualifiers(self) -> GrammarSegments:
        """Validate qualifier tokens against all grammar vocabularies.

        The ``qualifiers`` field can hold tokens from subject, qualifier,
        component, or coordinate segments — the ISN compose step validates
        actual grammar compatibility.  We only reject tokens that appear
        in *no* grammar class at all.

        Registered operators are promoted before this validator runs.
        """
        if not self.qualifiers:
            return self
        try:
            from imas_standard_names import get_grammar_context
        except ImportError:
            return self

        from iter_codex.standard_names.segments import grammar_tokens_by_segment

        ctx = get_grammar_context()
        allowed: set[str] = set()
        for section in ctx.get("vocabulary_sections", []):
            allowed.update(section.get("tokens", []))
        # Union both vocabulary views: the sections carry the per-segment enums
        # the prompt renders, the accessor adds the operator class they omit.
        by_segment = grammar_tokens_by_segment()
        for tokens in by_segment.values():
            allowed.update(tokens)
        operators = set(by_segment.get("operator", ()))

        if not allowed:
            return self
        for q in self.qualifiers:
            if q in operators:
                raise ValueError(
                    f"qualifier '{q}' is a registered OPERATOR, not a qualifier — "
                    "route it through the ordered operators list."
                )
            if q not in allowed:
                raise ValueError(f"qualifier '{q}' is not a registered grammar token.")
        return self

    def _to_model_dict(self) -> dict[str, Any]:
        """Build the operator-free flat ISN model dict from segment fields."""
        d: dict[str, Any] = {}

        # Base (+ qualifiers folded as a canonical-order compound prefix).
        base = self.base_token
        if self.qualifiers:
            base = "_".join([*self.qualifiers, base])

        if self.base_kind == "geometry":
            d["geometric_base"] = base
        else:
            d["physical_base"] = base

        # Projection → component / coordinate.
        if self.projection_axis is not None:
            if self.projection_shape == "coordinate":
                d["coordinate"] = self.projection_axis
            else:
                d["component"] = self.projection_axis

        # Locus → object / position(+value) / geometry / region. Map by type
        # (and relation for the position split), mirroring ISN's locus matrix;
        # an out-of-matrix relation is normalised by the type-based mapping.
        if (
            self.locus_token is not None
            and self.locus_relation is not None
            and self.locus_type is not None
        ):
            lt = self.locus_type
            if lt == "entity":
                d["object"] = self.locus_token
            elif lt == "region":
                d["region"] = self.locus_token
            elif lt == "position":
                if self.locus_relation == "of":
                    d["geometry"] = self.locus_token
                else:  # 'at' (or normalised from an invalid relation)
                    d["position"] = self.locus_token
                    if self.locus_value is not None:
                        d["position_value"] = self.locus_value
            else:  # geometry-type locus
                d["geometry"] = self.locus_token

        # Mechanism → process.
        if self.process_token is not None:
            d["process"] = self.process_token

        return d

    def compose_name(self) -> str:
        """Compose the ordered expression and require a strict ISN round-trip."""
        from imas_standard_names import StandardNameIR
        from imas_standard_names.grammar import compose_standard_name

        from iter_codex.standard_names.grammar_adapter import (
            compose_canonical_ir,
            parse_canonical_name,
        )

        base_name = compose_standard_name(self._to_model_dict())
        current = parse_canonical_name(base_name).ir
        current_data = current.model_dump(mode="python")
        mechanism = current_data.pop("mechanism", None)
        current = StandardNameIR.model_validate(current_data)

        registry = _operator_registry()
        for operator in reversed(self.operators):
            metadata = registry.get(operator.token, {})
            kind = metadata.get("kind") or operator.kind
            token = (
                f"{operator.token}_{operator.coordinate}"
                if operator.coordinate
                else operator.token
            )
            if kind == "binary":
                separator = str(metadata.get("separator") or "").strip("_")
                secondary = parse_canonical_name(operator.secondary_operand or "").ir
                current = StandardNameIR.model_validate(
                    {
                        "operators": [
                            {
                                "kind": "binary",
                                "op": operator.token,
                                "args": [current, secondary],
                                "separator": separator,
                            }
                        ],
                        "base": {"token": "placeholder", "kind": "quantity"},
                    }
                )
                continue

            application = {
                "kind": kind,
                "op": token,
                "bare_prefix": (
                    _operator_uses_bare_prefix(operator.token)
                    if kind == "unary_prefix"
                    else False
                ),
            }
            current_data = current.model_dump(mode="python")
            current_data["operators"] = [
                application,
                *current_data.get("operators", []),
            ]
            current = StandardNameIR.model_validate(current_data)

        current_data = current.model_dump(mode="python")
        if mechanism is not None:
            current_data["mechanism"] = mechanism
        current = StandardNameIR.model_validate(current_data)
        try:
            return compose_canonical_ir(current)
        except Exception as exc:
            chain = " -> ".join(op.token for op in self.operators) or "(none)"
            raise ValueError(
                f"ISN rejected operator chain {chain}: {exc}. "
                "Reorder the outer-to-inner operators or correct their operands."
            ) from exc

    def to_ir(self) -> Any:
        """Return the ISN IR for this segment set's canonical name.

        Derived by parsing the canonical name so the IR is always consistent
        with :meth:`compose_name`. Raises if the segments do not form an
        expressible canonical name (callers already guard ``compose_name``).
        """
        from iter_codex.standard_names.grammar_adapter import parse_canonical_name

        return parse_canonical_name(self.compose_name()).ir


# Module-level constant: segment field names used by flat-wrap validators.
_GRAMMAR_SEGMENT_FIELDS = frozenset(GrammarSegments.model_fields)


class StandardNameCandidate(BaseModel):
    """A single standard name candidate — LLM fills grammar segments.

    The ``segments`` sub-model contains all IR grammar fields. This
    split keeps each JSON schema ``$defs`` item under Anthropic's
    ~13-property limit for structured output.
    """

    source_id: str = Field(description="Source entity ID (DD path or signal ID)")
    segments: GrammarSegments = Field(description="ISN grammar segment fields")

    # --- Non-IR fields ---
    description: str = Field(
        min_length=1,
        description="1-line ≤120 char summary of the physical quantity",
    )
    kind: EntryKind = Field(
        default="scalar",
        description=(
            "Structural entry kind: scalar | vector | tensor | complex | "
            "metadata (scalar for projected components and reductions)"
        ),
    )
    dd_paths: list[str] = Field(
        default_factory=list, description="Mapped IMAS DD paths"
    )
    reason: str = Field(description="Brief justification (≤25 words)")

    @field_validator("description")
    @classmethod
    def _description_has_meaningful_text(cls, value: str) -> str:
        """Reject prose that cannot ground persistence or review."""
        if not value.strip():
            raise ValueError("description must contain non-whitespace text")
        return value

    @model_validator(mode="before")
    @classmethod
    def _wrap_flat_segments(cls, data: Any) -> Any:
        """Auto-wrap flat segment fields into a ``segments`` sub-dict.

        Allows callers to pass ``base_token='temperature'`` at the top
        level instead of ``segments={'base_token': 'temperature', ...}``.
        """
        if not isinstance(data, dict):
            return data
        if "segments" in data:
            return data
        seg_keys = _GRAMMAR_SEGMENT_FIELDS & data.keys()
        if seg_keys:
            segments = {k: data.pop(k) for k in seg_keys}
            data["segments"] = segments
        return data

    # --- Convenience accessors delegating to segments ---

    @property
    def base_token(self) -> str:
        return self.segments.base_token

    @property
    def base_kind(self) -> str:
        return self.segments.base_kind

    @property
    def projection_axis(self) -> str | None:
        return self.segments.projection_axis

    @property
    def projection_shape(self) -> str | None:
        return self.segments.projection_shape

    @property
    def qualifiers(self) -> list[str]:
        return self.segments.qualifiers

    @property
    def locus_token(self) -> str | None:
        return self.segments.locus_token

    @property
    def locus_relation(self) -> str | None:
        return self.segments.locus_relation

    @property
    def locus_type(self) -> str | None:
        return self.segments.locus_type

    @property
    def process_token(self) -> str | None:
        return self.segments.process_token

    @property
    def operators(self) -> list[GrammarOperator]:
        return self.segments.operators

    def to_ir(self) -> Any:
        """Delegate to segments."""
        return self.segments.to_ir()

    def compose_name(self) -> str:
        """Delegate to segments."""
        return self.segments.compose_name()


class StandardNameVocabGap(BaseModel):
    """A path where naming requires vocabulary expansion."""

    source_id: str = Field(description="DD path that needs naming")
    segment: str = Field(
        description=(
            "Grammar class missing a token — one of the grammar segments "
            "(e.g. 'physical_base', 'qualifier', 'position'), 'operator' for the "
            "operator registry, or 'grammar_ambiguity' for a structural finding"
        )
    )
    token: str = Field(description="Proposed token value for the grammar segment")
    reason: str = Field(description="Why this token is needed for naming this path")

    @field_validator("segment")
    @classmethod
    def _segment_is_a_real_class(cls, value: str) -> str:
        """Reject a segment class the grammar does not have.

        Free text here mis-files a gap into a class nothing reads, where it is
        invisible to the reconcile that would otherwise resolve or retire it.
        The legal set is derived from the installed grammar, so it tracks ISN.

        :meth:`StandardNameComposeBatch._normalise_gap_segments` repairs what it
        can before this runs, which is why raising here is safe: a whole batch
        never fails on one mis-named class.
        """
        from iter_codex.standard_names.segments import reportable_segments

        legal = reportable_segments()
        if not legal:
            return value  # grammar unavailable — nothing to constrain against
        if value not in legal:
            raise ValueError(
                f"'{value}' is not a grammar segment class. Legal classes: "
                f"{', '.join(sorted(legal))}."
            )
        return value


DDGapKindValue = Literal[
    "unit_defect",
    "self_contradiction",
    "doc_mismatch",
    "type_wiring",
    "missing_declaration",
    "rename_inconsistency",
]


class DDGapEvidence(BaseModel):
    """Flag-only evidence that one exact DD source declaration is defective.

    This response object deliberately has no lifecycle, disposition, or
    enforcement field. It records an observation for later graph persistence;
    the graph owns triage state and curated registries own pipeline behavior.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    path: str = Field(
        min_length=1,
        description=(
            "Exact claimed DD source-binding path carrying the suspected defect; "
            "patterns, parent paths, and unclaimed neighbours are forbidden"
        ),
    )
    kind: DDGapKindValue = Field(
        description="Schema-owned category of contradicted DD declaration"
    )
    reason: str = Field(
        min_length=12,
        description="Substantive evidence explaining the concrete contradiction",
    )
    observed_dd_version: str | None = Field(
        default=None, description="DD version in which the evidence was observed"
    )
    observed_value: str | None = Field(
        default=None,
        description="Observed declared value, serialized without interpretation",
    )
    expected_value: str | None = Field(
        default=None,
        description="Expected declaration grounded in the stated evidence rule",
    )
    evidence_rule: str | None = Field(
        default=None,
        description="Physical or schema invariant used to compare the values",
    )
    reference_path: str | None = Field(
        default=None,
        description="Exact DD path supplying independent comparison evidence",
    )
    reference_value: str | None = Field(
        default=None,
        description="Declaration observed at reference_path",
    )
    reference_evidence_repaired: bool = Field(
        default=False,
        description=(
            "True when a half reference-evidence pair was detected and both "
            "fields cleared so no half pair is ever stored"
        ),
    )
    reference_field_missing: str | None = Field(
        default=None,
        description=(
            "Which of reference_path / reference_value was absent when the "
            "pair was cleared; null when no repair happened"
        ),
    )

    @field_validator("path", "reference_path")
    @classmethod
    def _require_exact_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if any(marker in value for marker in ("*", "?", "[", "]")):
            raise ValueError("DD-gap evidence requires an exact DD path, not a pattern")
        return value

    @model_validator(mode="after")
    def _reference_evidence_is_complete(self) -> DDGapEvidence:
        if (self.reference_path is None) != (self.reference_value is None):
            missing = (
                "reference_value"
                if self.reference_path is not None
                else "reference_path"
            )
            self.reference_path = None
            self.reference_value = None
            self.reference_evidence_repaired = True
            self.reference_field_missing = missing
        return self


class StandardNameAttachment(BaseModel):
    """A DD path that should attach to an existing standard name without regeneration."""

    source_id: str = Field(description="DD path to attach")
    standard_name: str = Field(description="Existing standard name to attach to")
    reason: str = Field(description="Why this path maps to this existing name")


class StandardNameComposeBatch(BaseModel):
    """LLM response for a batch of standard name compositions."""

    candidates: list[StandardNameCandidate]
    attachments: list[StandardNameAttachment] = Field(
        default_factory=list,
        description=(
            "DD paths that map to existing standard names — attach without regeneration. "
            "Use when a path measures the exact same quantity as an existing name."
        ),
    )
    skipped: list[str] = Field(
        default_factory=list, description="Source IDs skipped (not physics quantities)"
    )
    vocab_gaps: list[StandardNameVocabGap] = Field(
        default_factory=list,
        description="Paths where naming requires vocabulary expansion in imas-standard-names",
    )
    dd_gaps: list[DDGapEvidence] = Field(
        default_factory=list,
        description=(
            "Flag-only DD declaration evidence for exact claimed source paths; "
            "does not alter composition outcomes"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _normalise_skipped_sources(cls, data: Any) -> Any:
        """Keep object skip identities and log their explanations independently."""
        if not isinstance(data, dict) or not isinstance(data.get("skipped"), list):
            return data
        skipped = []
        for entry in data["skipped"]:
            if not isinstance(entry, dict):
                skipped.append(entry)
                continue
            source_id = entry.get("source_id")
            if not isinstance(source_id, str) or not source_id.strip():
                logger.warning("Dropping skipped entry without source_id: %r", entry)
                continue
            skipped.append(source_id)
            if entry.get("reason"):
                logger.info("Compose skipped source %s: %s", source_id, entry["reason"])
        return {**data, "skipped": skipped}

    @model_validator(mode="before")
    @classmethod
    def _normalise_gap_segments(cls, data: Any) -> Any:
        """Repair or drop gap reports naming a grammar class that does not exist.

        ``StandardNameVocabGap.segment`` only accepts a real class, so this runs
        first and guarantees it: a field spelling is mapped to its class
        (``operators`` → ``operator``), and otherwise the class is inferred
        from the token itself, which is the more reliable signal — a registered
        token knows where it belongs regardless of what the composer called the
        slot.

        A gap that is neither mappable nor diagnosable from its token is dropped
        rather than raised: it names no class and no known token, so there is
        nothing for a reconcile to act on, and failing the batch would discard
        every well-formed candidate and gap beside it.
        """
        if not isinstance(data, dict):
            return data
        gaps = data.get("vocab_gaps")
        if not isinstance(gaps, list) or not gaps:
            return data
        data = dict(data)
        data["vocab_gaps"] = _normalise_gap_records(gaps)
        return data

    @model_validator(mode="before")
    @classmethod
    def _rescue_failed_candidates(cls, data: Any) -> Any:
        """Validate candidates individually; move vocab-gap failures to vocab_gaps.

        Without this, a single candidate with an unregistered grammar token
        fails Pydantic validation for the entire batch, marking ALL sources
        as vocab_gap.  This validator catches per-candidate errors and
        converts them to explicit vocab_gap entries, preserving valid
        candidates in the same batch.
        """
        if not isinstance(data, dict):
            return data
        raw_candidates = data.get("candidates")
        if not raw_candidates or not isinstance(raw_candidates, list):
            return data

        valid: list[dict] = []
        rescued_gaps: list[dict] = []

        for raw in raw_candidates:
            if not isinstance(raw, dict):
                valid.append(raw)
                continue
            try:
                StandardNameCandidate.model_validate(raw)
                valid.append(raw)
            except (ValidationError, ValueError) as exc:
                exc_str = str(exc)
                if "not a registered" not in exc_str:
                    # Non-vocab-gap error — keep for normal batch failure
                    valid.append(raw)
                    continue
                # Extract source_id and failed token info from the error
                source_id = raw.get("source_id", "unknown")
                segments = raw.get("segments", raw)
                segment, token = _extract_gap_from_error(exc_str, segments)
                rescued_gaps.append(
                    {
                        "source_id": source_id,
                        "segment": segment,
                        "token": token,
                        # Record WHY the token failed and what to use instead.
                        # Restating the failure ("unregistered <segment> token")
                        # tells a later reader nothing they cannot see from the
                        # segment and token fields, and tells a composer nothing
                        # it can act on.
                        "reason": _gap_reason(segment, token),
                    }
                )
                logger.info(
                    "Rescued candidate %s from batch failure: %s '%s' not registered",
                    source_id,
                    segment,
                    token,
                )

        if rescued_gaps:
            data["candidates"] = valid
            # The error text names a model FIELD, which is not always a grammar
            # class; normalise before these reach the constrained gap model.
            rescued_gaps = _normalise_gap_records(rescued_gaps)
            existing_gaps = data.get("vocab_gaps", [])
            if isinstance(existing_gaps, list):
                data["vocab_gaps"] = existing_gaps + rescued_gaps
            else:
                data["vocab_gaps"] = rescued_gaps
            logger.warning(
                "Batch rescue: %d candidates → vocab_gap, %d valid preserved",
                len(rescued_gaps),
                len(valid),
            )

        return data


def reconcile_compose_sources(
    result: Any, allowed_source_ids: set[str]
) -> dict[str, str]:
    """Move an entry whose source id misses a claimed source onto that source.

    The composer frequently echoes a path without copying it verbatim: rewritten
    under another IDS prefix, truncated with an ellipsis, repeated, or followed
    by an explanation.  The claimed-source fence correctly rejects an id it was
    not given, but that leaves the claimed item with no outcome at all — no
    candidate, gap, attachment or skip — so the item is dropped without a reason
    and re-claimed on the next pass.

    An entry is re-attributed only when the correspondence is unambiguous: it
    shares the claimed path's leaf, or one is a prefix or suffix of the other,
    and that claimed source has no entry of the same kind yet.  An entry that
    names a genuinely different path keeps its id and is rejected as before.
    Only the first entry of each kind per claimed source is moved, so one item
    with several proposed names still yields one candidate.

    Returns the ``{reported_id: claimed_id}`` mapping applied.
    """

    def _clean(value: Any) -> str:
        text = value.strip() if isinstance(value, str) else ""
        # A model annotation after the path is not part of the path, and a DD
        # path never contains whitespace.
        text = text.split()[0] if text else ""
        for suffix in ("...", "…"):
            if text.endswith(suffix):
                text = text[: -len(suffix)].rstrip()
        return text

    allowed = {_clean(source_id) for source_id in allowed_source_ids if source_id}
    entries: list[tuple[str, Any, str, int]] = []
    for candidate in result.candidates:
        reported = _clean(candidate.source_id)
        if reported:
            candidate.source_id = reported
        entries.append(("candidate", candidate, reported, -1))
    for attachment in result.attachments:
        reported = _clean(attachment.source_id)
        if reported:
            attachment.source_id = reported
        entries.append(("attachment", attachment, reported, -1))
    for gap in result.vocab_gaps:
        reported = _clean(gap.source_id)
        if reported:
            gap.source_id = reported
        entries.append(("gap", gap, reported, -1))
    for index, source_id in enumerate(result.skipped):
        reported = _clean(source_id)
        if reported:
            result.skipped[index] = reported
        entries.append(("skipped", None, reported, index))

    matched = {reported for _, _, reported, _ in entries if reported in allowed}
    unaccounted = sorted(allowed - matched)
    unmatched = [
        (kind, obj, reported, index)
        for kind, obj, reported, index in entries
        if reported and reported not in allowed
    ]
    if not unaccounted or not unmatched:
        return {}

    def affinity(reported: str, claimed: str) -> int:
        if reported == claimed:
            return 3
        if reported.rsplit("/", 1)[-1] == claimed.rsplit("/", 1)[-1]:
            return 2
        if (
            claimed.startswith(reported)
            or reported.startswith(claimed)
            or claimed.endswith(reported)
            or reported.endswith(claimed)
        ):
            return 1
        return 0

    applied: dict[str, str] = {}
    taken: dict[str, set[str]] = {}
    for kind, obj, reported, index in unmatched:
        available = [
            claim for claim in unaccounted if claim not in taken.get(kind, set())
        ]
        if not available:
            continue
        if len(unaccounted) == 1:
            if affinity(reported, unaccounted[0]) == 0:
                continue
            claim = unaccounted[0]
        else:
            scored = sorted(
                ((affinity(reported, candidate), candidate) for candidate in available),
                reverse=True,
            )
            best = scored[0][0]
            winners = [candidate for score, candidate in scored if score == best]
            if best == 0 or len(winners) != 1:
                continue
            claim = winners[0]
        taken.setdefault(kind, set()).add(claim)
        if kind == "skipped":
            result.skipped[index] = claim
        else:
            obj.source_id = claim
        applied[reported] = claim
    return applied


def _gap_reason(segment: str, token: str) -> str:
    """Why a rescued candidate's token failed, and which slot it belongs in.

    Falls back to a bare statement of the failure only when the grammar cannot be
    consulted; a gap whose ``reason`` merely repeats its own ``segment`` and
    ``token`` fields carries no information.
    """
    try:
        from iter_codex.standard_names.segments import describe_gap

        guidance = describe_gap(segment, token).guidance
    except Exception:  # noqa: BLE001 — never fail a batch over its own annotation
        guidance = ""
    return guidance or f"proposed {segment} token '{token}' is not registered"


def _normalise_gap_records(gaps: list[Any]) -> list[Any]:
    """Coerce every gap record's ``segment`` to a real grammar class, or drop it.

    Shared by the batch normaliser and the per-candidate rescue path so the
    guarantee holds no matter which produced the record — relying on the
    relative order of two ``mode="before"`` validators would make it depend on
    pydantic internals.

    A class is resolved from a field spelling (``operators`` → ``operator``)
    or, failing that, from the token itself, which is the stronger signal: a
    registered token knows its own class whatever the composer called the slot.
    A record with neither is dropped — it names no class and no known token, so
    no reconcile can act on it, and raising would take the whole batch down.
    """
    from iter_codex.standard_names.segments import (
        grammar_token_index,
        reportable_segments,
    )

    legal = reportable_segments()
    if not legal:
        return gaps  # grammar unavailable — nothing to normalise against

    index = grammar_token_index()
    kept: list[Any] = []
    for gap in gaps:
        if not isinstance(gap, dict):
            kept.append(gap)
            continue
        segment = gap.get("segment")
        if segment in legal:
            kept.append(gap)
            continue

        resolved: str | None = None
        if isinstance(segment, str):
            trimmed = segment.removesuffix("_token").removesuffix("_segment")
            if trimmed in legal:
                resolved = trimmed
        if resolved is None:
            classes = index.get(gap.get("token", ""))
            if classes:
                resolved = classes[0]

        if resolved is None:
            logger.warning(
                "Dropping vocab gap for %s: segment '%s' is not a grammar class "
                "and token '%s' is unregistered, so nothing can act on it",
                gap.get("source_id", "unknown"),
                segment,
                gap.get("token", ""),
            )
            continue

        logger.info(
            "Re-filed vocab gap for %s from segment '%s' to '%s'",
            gap.get("source_id", "unknown"),
            segment,
            resolved,
        )
        kept.append({**gap, "segment": resolved})
    return kept


def _extract_gap_from_error(exc_str: str, segments: dict[str, Any]) -> tuple[str, str]:
    """Extract (segment_name, token_value) from a vocab-gap validation error.

    Parses error messages like:
      "qualifier 'cumulative' is not a registered grammar token."
      "base_token 'foo' is not a registered physical_base."
      "projection_axis 'bar' is not a registered component token."
    """
    import re

    # Pattern: "<field_or_segment> '<token>' is not a registered"
    m = re.search(r"(\w+)\s+'([^']+)'\s+is not a registered", exc_str)
    if m:
        field_name = m.group(1)
        token = m.group(2)
        # Map field names to grammar segments
        # Model field → the grammar class that field's token belongs to.  An
        # An operator token belongs to the operator class, not the qualifier
        # vocabulary.
        segment_map = {
            "base_token": "physical_base",
            "projection_axis": "component",
            "qualifier": "qualifier",
            "qualifiers": "qualifier",
            "locus_token": "geometry",
            "process_token": "process",
            "operator": "operator",
            "operators": "operator",
            "token": "operator",
        }
        return segment_map.get(field_name, field_name), token

    # Fallback: find the first unknown token from segments
    for field in [
        "base_token",
        "qualifiers",
        "projection_axis",
        "locus_token",
        "operators",
    ]:
        val = segments.get(field)
        if isinstance(val, str) and val:
            return field, val
        if isinstance(val, list):
            for v in val:
                if isinstance(v, str):
                    return field, v
                if field == "operators" and isinstance(v, dict) and v.get("token"):
                    return "operator", str(v["token"])
    return "unknown", "unknown"


# =============================================================================
# Publish models — YAML catalog export (Feature 08)
# =============================================================================


class StandardNameProvenance(BaseModel):
    """Provenance metadata for a standard name entry."""

    source: str = Field(description="Source type: dd or signal")
    source_id: str = Field(description="Source entity ID")
    ids_name: str | None = Field(default=None, description="IDS name (for DD source)")
    generated_by: str = Field(
        default="iter-codex", description="Tool that generated this"
    )


class StandardNamePublishEntry(BaseModel):
    """A single standard name entry ready for YAML catalog export."""

    name: str = Field(description="The standard name")
    kind: str = Field(
        default="scalar", description="Name kind: scalar, vector, or metadata"
    )
    unit: str | None = Field(default=None, description="SI unit string")
    status: str = Field(default="drafted", description="Entry status")
    physics_domain: str | None = Field(
        default=None,
        description="Primary physics domain (scalar, promoted by rank).",
    )
    source_domains: list[str] = Field(
        default_factory=list,
        description=(
            "All physics domains that have contributed a source to "
            "this StandardName (append-only, deduplicated)."
        ),
    )
    description: str = Field(default="", description="Human-readable description")
    # Rich fields
    documentation: str | None = Field(
        default=None, description="Rich documentation with LaTeX"
    )
    links: list[str] = Field(default_factory=list, description="Related standard names")
    dd_paths: list[str] = Field(
        default_factory=list, description="Mapped IMAS DD paths"
    )
    constraints: list[str] = Field(
        default_factory=list, description="Physical constraints"
    )
    validity_domain: str | None = Field(
        default=None, description="Physical region where valid"
    )
    cocos_transformation_type: str | None = Field(
        default=None,
        description="COCOS transformation type (e.g., psi_like, ip_like). Null for non-COCOS quantities.",
    )
    cocos: int | None = Field(
        default=None,
        description="COCOS convention index (e.g. 11, 17). Null for non-COCOS quantities.",
    )
    provenance: StandardNameProvenance = Field(description="Generation provenance")


class StandardNamePublishBatch(BaseModel):
    """A batch of entries to publish as a PR."""

    group_key: str = Field(description="Batch group key (IDS name or domain)")
    entries: list[StandardNamePublishEntry]
    confidence_tier: str = Field(description="high, medium, or low")


# =============================================================================
# Cross-model review models
# =============================================================================


class StandardNameReviewItem(BaseModel):
    """Review of a single standard name candidate."""

    source_id: str = Field(description="Source entity ID being reviewed")
    standard_name: str = Field(description="The standard name under review")
    reason: str = Field(description="Justification for the review")
    revised_name: str | None = Field(
        default=None, description="Suggested revised name, if any"
    )
    revised_fields: dict[str, Any] | None = Field(
        default=None, description="Revised grammar fields"
    )
    issues: list[str] = Field(default_factory=list, description="Specific issues found")


class StandardNameReviewBatch(BaseModel):
    """LLM response for reviewing a batch of standard name candidates."""

    reviews: list[StandardNameReviewItem]


class StandardNameQualityComments(BaseModel):
    """Per-dimension comments for the full 6-dimensional review rubric."""

    grammar: str | None = Field(default=None, description="Comment on grammar score")
    semantic: str | None = Field(default=None, description="Comment on semantic score")
    documentation: str | None = Field(
        default=None, description="Comment on documentation score"
    )
    convention: str | None = Field(
        default=None, description="Comment on convention score"
    )
    completeness: str | None = Field(
        default=None, description="Comment on completeness score"
    )
    compliance: str | None = Field(
        default=None, description="Comment on compliance score"
    )


class StandardNameQualityCommentsNameOnly(BaseModel):
    """Per-dimension comments for the 4-dimensional name-only review rubric."""

    grammar: str | None = Field(default=None, description="Comment on grammar score")
    semantic: str | None = Field(default=None, description="Comment on semantic score")
    convention: str | None = Field(
        default=None, description="Comment on convention score"
    )
    completeness: str | None = Field(
        default=None, description="Comment on completeness score"
    )


class StandardNameQualityCommentsDocs(BaseModel):
    """Per-dimension comments for the 4-dimensional docs review rubric.

    Note: uses independent dimension names (description_quality etc.),
    NOT a subset of the full 6-dim names.
    """

    description_quality: str | None = Field(
        default=None, description="Comment on description quality score"
    )
    documentation_quality: str | None = Field(
        default=None, description="Comment on documentation quality score"
    )
    completeness: str | None = Field(
        default=None, description="Comment on completeness score"
    )
    physics_accuracy: str | None = Field(
        default=None, description="Comment on physics accuracy score"
    )


# =============================================================================
# Unified quality review models (used by both mint and benchmark)
# =============================================================================


def suggestion_is_semantically_distinct(
    reviewed_identity: str, proposed_spelling: str
) -> bool:
    """Whether a proposed spelling is a genuine objection to a reviewed name.

    A proposal earns the word "objection" only when it is both emittable and
    semantically different from the identity under review: it must parse under
    the grammar, compose back to a canonical spelling, and that canonical
    spelling must differ from the reviewed identity's canonical spelling. An
    equal composed form means the reviewer restated the same name and there is
    no objection to record.

    This decides suggestion identity, not suggestion quality: nothing here
    scores a coherent alternative or judges whether a different name is better.
    ``normalize_standard_name`` must NOT be used as this instrument — it is a
    passthrough that calls every spelling canonical, so it cannot discriminate
    between two spellings of one name.
    """
    from imas_standard_names import compose, parse

    try:
        proposed_canonical = compose(parse(proposed_spelling).ir)
        reviewed_canonical = compose(parse(reviewed_identity).ir)
    except Exception:
        return False
    return proposed_canonical != reviewed_canonical


class StandardNameQualityScore(BaseModel):
    """6-dimensional quality score for a standard name entry."""

    grammar: int = Field(ge=0, le=20, description="Grammar correctness (0-20)")
    semantic: int = Field(ge=0, le=20, description="Semantic accuracy (0-20)")
    documentation: int = Field(ge=0, le=20, description="Documentation quality (0-20)")
    convention: int = Field(ge=0, le=20, description="Naming conventions (0-20)")
    completeness: int = Field(ge=0, le=20, description="Entry completeness (0-20)")
    compliance: int = Field(
        ge=0, le=20, description="Prompt instruction compliance (0-20)"
    )

    @property
    def total(self) -> int:
        return (
            self.grammar
            + self.semantic
            + self.documentation
            + self.convention
            + self.completeness
            + self.compliance
        )

    @property
    def score(self) -> float:
        """Normalized quality score (0-1). Sum of 6 dimensions / 120."""
        return self.total / 120.0

    @property
    def tier(self) -> str:
        s = self.score
        if s >= 0.85:
            return "outstanding"
        elif s >= 0.65:
            return "good"
        elif s >= 0.40:
            return "inadequate"
        return "poor"


class StandardNameQualityReview(BaseModel):
    """Review of a single standard name with quality scoring."""

    source_id: str = Field(description="Source entity ID being reviewed")
    standard_name: str = Field(description="The standard name under review")
    scores: StandardNameQualityScore = Field(description="6-dimensional quality scores")
    comments: StandardNameQualityComments | None = Field(
        default=None, description="Per-dimension reviewer comments"
    )
    reasoning: str = Field(description="Specific justification per dimension")
    revised_name: str | None = Field(
        default=None, description="Suggested revised name, if any"
    )
    revised_fields: dict[str, Any] | None = Field(
        default=None, description="Revised grammar fields"
    )
    suggested_name: str | None = Field(
        default=None,
        description=(
            "Reviewer-recommended improved name when the candidate could be "
            "improved; null when no better name is offered."
        ),
    )
    suggestion_justification: str | None = Field(
        default=None,
        description=(
            "1–3 sentence justification for suggested_name. Null when "
            "suggested_name is null."
        ),
    )
    issues: list[str] = Field(default_factory=list, description="Specific issues found")

    @model_validator(mode="after")
    def _clear_unparseable_suggestion(self) -> StandardNameQualityReview:
        if self.suggested_name is not None:
            from imas_standard_names import compose, parse

            try:
                compose(parse(self.suggested_name).ir)
            except Exception as exc:
                logger.warning(
                    "Cleared reviewer suggested_name %r on %r because it failed "
                    "a strict grammar parse: %s",
                    self.suggested_name,
                    self.standard_name,
                    exc,
                )
                self.suggested_name = None
                self.suggestion_justification = None
        return self


class StandardNameQualityReviewBatch(BaseModel):
    """LLM response for quality-scored review of a batch."""

    reviews: list[StandardNameQualityReview]


# =============================================================================
# Name-only review — 4-dimensional rubric for --name-only cycles
# =============================================================================


class StandardNameQualityScoreNameOnly(BaseModel):
    """4-dimensional quality score for name-only review mode.

    Scores the name itself (grammar, semantic, convention, completeness)
    without penalising missing documentation or compliance, which are
    intentionally deferred in name-only generation cycles. Normalised
    over 80 rather than 120.
    """

    grammar: int = Field(ge=0, le=20, description="Grammar correctness (0-20)")
    semantic: int = Field(ge=0, le=20, description="Semantic accuracy (0-20)")
    convention: int = Field(ge=0, le=20, description="Naming conventions (0-20)")
    completeness: int = Field(ge=0, le=20, description="Entry completeness (0-20)")

    @property
    def total(self) -> int:
        return self.grammar + self.semantic + self.convention + self.completeness

    @property
    def score(self) -> float:
        """Normalized quality score (0-1). Sum of 4 dimensions / 80."""
        return self.total / 80.0

    @property
    def tier(self) -> str:
        s = self.score
        if s >= 0.85:
            return "outstanding"
        elif s >= 0.65:
            return "good"
        elif s >= 0.40:
            return "inadequate"
        return "poor"


class StandardNameQualityReviewNameOnly(BaseModel):
    """Review of a single standard name using the 4-dimensional rubric."""

    source_id: str = Field(description="Source entity ID being reviewed")
    standard_name: str = Field(description="The standard name under review")
    scores: StandardNameQualityScoreNameOnly = Field(
        description="4-dimensional quality scores"
    )
    comments: StandardNameQualityCommentsNameOnly | None = Field(
        default=None, description="Per-dimension reviewer comments"
    )
    reasoning: str = Field(description="Specific justification per dimension")
    revised_name: str | None = Field(
        default=None, description="Suggested revised name, if any"
    )
    suggested_name: str | None = Field(
        default=None,
        description=(
            "Reviewer-recommended improved name when the candidate could be "
            "improved; null when no better name is offered."
        ),
    )
    suggestion_justification: str | None = Field(
        default=None,
        description=(
            "1–3 sentence justification for suggested_name, grounded in ISN "
            "grammar and the per-item DD context. Null when suggested_name is null."
        ),
    )
    issues: list[str] = Field(default_factory=list, description="Specific issues found")
    dd_gaps: list[DDGapEvidence] = Field(
        default_factory=list,
        description=(
            "Flag-only DD declaration evidence; independent of review scores and "
            "name-stage decisions"
        ),
    )

    @model_validator(mode="after")
    def _clear_unparseable_suggestion(self) -> StandardNameQualityReviewNameOnly:
        if self.suggested_name is not None:
            from imas_standard_names import compose, parse

            try:
                compose(parse(self.suggested_name).ir)
            except Exception as exc:
                logger.warning(
                    "Cleared reviewer suggested_name %r on %r because it failed "
                    "a strict grammar parse: %s",
                    self.suggested_name,
                    self.standard_name,
                    exc,
                )
                self.suggested_name = None
                self.suggestion_justification = None
        return self


class StandardNameQualityReviewNameOnlyBatch(BaseModel):
    """LLM response for name-only quality-scored review of a batch."""

    reviews: list[StandardNameQualityReviewNameOnly]


# =============================================================================
# Docs review — 4-dimensional rubric for --target docs cycles
# =============================================================================


class StandardNameQualityScoreDocs(BaseModel):
    """4-dimensional quality score for docs review mode.

    Scores the generated documentation (description, documentation body,
    completeness of doc fields, and physics accuracy of prose) without
    re-scoring the name itself — the name was already reviewed in a prior
    ``--target names`` cycle. Normalised over 80 rather than 120.
    """

    description_quality: int = Field(
        ge=0, le=20, description="Clarity and precision of short description (0-20)"
    )
    documentation_quality: int = Field(
        ge=0,
        le=20,
        description="Documentation body: equations, variables, sign conventions (0-20)",
    )
    completeness: int = Field(
        ge=0,
        le=20,
        description="Required doc fields filled (links, aliases, cross-refs) (0-20)",
    )
    physics_accuracy: int = Field(
        ge=0,
        le=20,
        description="Physics correctness of documentation prose and equations (0-20)",
    )

    @property
    def total(self) -> int:
        return (
            self.description_quality
            + self.documentation_quality
            + self.completeness
            + self.physics_accuracy
        )

    @property
    def score(self) -> float:
        """Normalized quality score (0-1). Sum of 4 dimensions / 80."""
        return self.total / 80.0

    @property
    def tier(self) -> str:
        s = self.score
        if s >= 0.85:
            return "outstanding"
        elif s >= 0.65:
            return "good"
        elif s >= 0.40:
            return "inadequate"
        return "poor"


class StandardNameQualityReviewDocs(BaseModel):
    """Review of a single standard name's docs using the 4-dimensional rubric."""

    source_id: str = Field(description="Source entity ID being reviewed")
    standard_name: str = Field(description="The standard name under review")
    scores: StandardNameQualityScoreDocs = Field(
        description="4-dimensional docs quality scores"
    )
    comments: StandardNameQualityCommentsDocs | None = Field(
        default=None, description="Per-dimension reviewer comments"
    )
    reasoning: str = Field(description="Specific justification per dimension")
    revised_description: str | None = Field(
        default=None, description="Suggested revised description, if any"
    )
    revised_documentation: str | None = Field(
        default=None, description="Suggested revised documentation body"
    )
    issues: list[str] = Field(default_factory=list, description="Specific issues found")
    dd_gaps: list[DDGapEvidence] = Field(
        default_factory=list,
        description=(
            "Flag-only DD declaration evidence; independent of review scores and "
            "docs-stage decisions"
        ),
    )


class StandardNameQualityReviewDocsBatch(BaseModel):
    """LLM response for docs quality-scored review of a batch."""

    reviews: list[StandardNameQualityReviewDocs]


# =============================================================================
# Derived-PARENT docs review — distinct dimension set (abstraction rubric)
# =============================================================================
# A derived parent is an abstraction OVER its children, not a standalone
# specific name. Scoring it on the standard docs dims (description_quality /
# documentation_quality / completeness / physics_accuracy) systematically
# penalises it for lacking child-level specifics it should not have. Parents
# therefore get their OWN dimension set, judging the role they are designed for:
#   - generalization: captures the COMMON quantity its children share, without
#       over-specialising to any one child (the core parent virtue);
#   - positioning:    correctly placed as an abstraction — distinct from a
#       single child, cross-references representative children, not a redundant
#       restatement of one child;
#   - physics_accuracy: the GENERALISED physics is sound (no wrong claims, units/
#       conventions correct at the general level) — child-specific detail is not
#       required and its absence is NOT penalised;
#   - clarity:        clear, well-structured overview prose (concise is fine —
#       an abstraction legitimately says less than a specific name).
# Normalised over 80 (4×20) so the accept tiers match the standard docs mode.


class StandardNameQualityScoreDocsParent(BaseModel):
    """4-dimensional quality score for a DERIVED-PARENT docs review."""

    generalization: int = Field(
        ge=0,
        le=20,
        description=(
            "Captures the common quantity shared by the children without "
            "over-specialising to any one child's species/component/axis/"
            "qualifier/normalization (0-20)"
        ),
    )
    positioning: int = Field(
        ge=0,
        le=20,
        description=(
            "Correctly positioned as an abstraction over its children — "
            "distinct from a single child, cross-references representative "
            "children, not a redundant restatement (0-20)"
        ),
    )
    physics_accuracy: int = Field(
        ge=0,
        le=20,
        description=(
            "The generalised physics is sound; child-level specifics are NOT "
            "required and their absence is not penalised (0-20)"
        ),
    )
    clarity: int = Field(
        ge=0,
        le=20,
        description="Clear, well-structured overview prose; concision is fine (0-20)",
    )

    @property
    def total(self) -> int:
        return (
            self.generalization
            + self.positioning
            + self.physics_accuracy
            + self.clarity
        )

    @property
    def score(self) -> float:
        """Normalized quality score (0-1). Sum of 4 parent dimensions / 80."""
        return self.total / 80.0

    @property
    def tier(self) -> str:
        s = self.score
        if s >= 0.85:
            return "outstanding"
        elif s >= 0.65:
            return "good"
        elif s >= 0.40:
            return "inadequate"
        return "poor"


class StandardNameQualityCommentsDocsParent(BaseModel):
    """Per-dimension comments for the derived-parent docs rubric."""

    generalization: str | None = Field(
        default=None, description="Comment on generalization score"
    )
    positioning: str | None = Field(
        default=None, description="Comment on positioning score"
    )
    physics_accuracy: str | None = Field(
        default=None, description="Comment on physics accuracy score"
    )
    clarity: str | None = Field(default=None, description="Comment on clarity score")


class StandardNameQualityReviewDocsParent(BaseModel):
    """Review of one derived parent's docs using the parent rubric."""

    source_id: str = Field(description="Source entity ID being reviewed")
    standard_name: str = Field(description="The standard name under review")
    scores: StandardNameQualityScoreDocsParent = Field(
        description="4-dimensional derived-parent docs quality scores"
    )
    comments: StandardNameQualityCommentsDocsParent | None = Field(
        default=None, description="Per-dimension reviewer comments"
    )
    reasoning: str = Field(description="Specific justification per dimension")
    revised_description: str | None = Field(
        default=None, description="Suggested revised description, if any"
    )
    revised_documentation: str | None = Field(
        default=None, description="Suggested revised documentation body"
    )
    issues: list[str] = Field(default_factory=list, description="Specific issues found")


class StandardNameQualityReviewDocsParentBatch(BaseModel):
    """LLM response for derived-parent docs quality review of a batch."""

    reviews: list[StandardNameQualityReviewDocsParent]


# =============================================================================
# Description review — 4-dimensional rubric for compose-time descriptions
# =============================================================================


class StandardNameQualityScoreDescription(BaseModel):
    """4-dimensional quality score for the SHORT compose-time description.

    Scores the one-line description that a name-generation model emits
    alongside the name (NOT the longer enrichment ``documentation``). Used
    by the benchmark to turn the short description into a scored
    discriminator once names converge across models. Normalised over 80.
    """

    physics_accuracy: int = Field(
        ge=0,
        le=20,
        description=(
            "No hallucinated physics; consistent with the DD source context "
            "provided (0-20)"
        ),
    )
    specificity: int = Field(
        ge=0,
        le=20,
        description=(
            "Says what the quantity IS — species, location, conditions — not "
            "generic filler (0-20)"
        ),
    )
    consistency: int = Field(
        ge=0,
        le=20,
        description=(
            "Description and name describe the SAME quantity; flag drift (0-20)"
        ),
    )
    concision: int = Field(
        ge=0,
        le=20,
        description=(
            "One-to-two sentences, no boilerplate, no units-in-prose restating "
            "the unit field (0-20)"
        ),
    )

    @property
    def total(self) -> int:
        return (
            self.physics_accuracy + self.specificity + self.consistency + self.concision
        )

    @property
    def score(self) -> float:
        """Normalized quality score (0-1). Sum of 4 dimensions / 80."""
        return self.total / 80.0

    @property
    def tier(self) -> str:
        s = self.score
        if s >= 0.85:
            return "outstanding"
        elif s >= 0.65:
            return "good"
        elif s >= 0.40:
            return "inadequate"
        return "poor"


class StandardNameQualityReviewDescription(BaseModel):
    """Review of one compose-time description using the 4-dimensional rubric."""

    source_id: str = Field(description="Source entity ID being reviewed")
    standard_name: str = Field(description="The standard name under review")
    scores: StandardNameQualityScoreDescription = Field(
        description="4-dimensional description quality scores"
    )
    reasoning: str = Field(
        description="One-line justification covering the four dimensions"
    )
    issues: list[str] = Field(default_factory=list, description="Specific issues found")


class StandardNameQualityReviewDescriptionBatch(BaseModel):
    """LLM response for compose-time description quality review of a batch."""

    reviews: list[StandardNameQualityReviewDescription]


# =============================================================================
# Refine-pipeline response models
# =============================================================================


class RefinedName(BaseModel):
    """LLM response model for a single refine_name call.

    Uses ``GrammarSegments`` sub-model (same as ``StandardNameCandidate``).
    The ``confidence`` field is intentionally absent: a self-reported
    score is not a review signal, and the numeric ``score`` from the
    reviewer quorum is the sole accept/refine gate.
    """

    segments: GrammarSegments = Field(description="ISN grammar segment fields")

    # --- Non-IR fields ---
    description: str = Field(
        ..., description="One-sentence physics definition (≤ 120 chars, no LaTeX)"
    )
    kind: EntryKind = Field(
        default="scalar",
        description=(
            "Structural entry kind: scalar | vector | tensor | complex | "
            "metadata (scalar for projected components and reductions)"
        ),
    )
    reason: str = Field(
        default="",
        description="Brief justification for how this addresses reviewer concerns",
    )

    model_config = {"extra": "ignore", "populate_by_name": True}

    @model_validator(mode="before")
    @classmethod
    def _wrap_flat_segments(cls, data: Any) -> Any:
        """Auto-wrap flat segment fields into ``segments`` sub-dict."""
        if not isinstance(data, dict):
            return data
        if "segments" in data:
            return data
        seg_keys = _GRAMMAR_SEGMENT_FIELDS & data.keys()
        if seg_keys:
            segments = {k: data.pop(k) for k in seg_keys}
            data["segments"] = segments
        return data

    # --- Convenience accessors delegating to segments ---

    @property
    def base_token(self) -> str:
        return self.segments.base_token

    @property
    def base_kind(self) -> str:
        return self.segments.base_kind

    @property
    def projection_axis(self) -> str | None:
        return self.segments.projection_axis

    @property
    def projection_shape(self) -> str | None:
        return self.segments.projection_shape

    @property
    def qualifiers(self) -> list[str]:
        return self.segments.qualifiers

    @property
    def locus_token(self) -> str | None:
        return self.segments.locus_token

    @property
    def locus_relation(self) -> str | None:
        return self.segments.locus_relation

    @property
    def locus_type(self) -> str | None:
        return self.segments.locus_type

    @property
    def process_token(self) -> str | None:
        return self.segments.process_token

    @property
    def operators(self) -> list[GrammarOperator]:
        return self.segments.operators

    def to_ir(self) -> Any:
        """Delegate to segments."""
        return self.segments.to_ir()

    def compose_name(self) -> str:
        """Delegate to segments."""
        return self.segments.compose_name()

    @property
    def name(self) -> str:
        """Backwards-compatible name property using IR compose."""
        return self.compose_name()


class RefinedDocs(BaseModel):
    """LLM response model for a single refine_docs call.

    Mirrors the ``StandardNameEnrichItem`` documentation fields but is
    targeted at single-name docs-refine calls rather than batched enrichment.
    """

    description: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description=(
            "1-3 sentence technical description of the physical quantity "
            "(American spelling, no LaTeX, ≤ 500 chars)."
        ),
    )
    documentation: str = Field(
        ...,
        description=(
            "Strict normative documentation with defining LaTeX, scope, "
            "exclusions, essential relationships, and necessary sign conventions"
        ),
    )
    links: list[str] = Field(
        default_factory=list,
        description="Related standard names (name:xxx or dd:path format)",
    )

    model_config = {"extra": "ignore"}


class GeneratedDocs(BaseModel):
    """LLM response model for a single generate_docs call.

    The model is constrained to produce ONLY documentation content
    (description + documentation).  It must NOT change the name, kind,
    unit, or any other identity field — those are fixed by the
    accepted name_stage.
    """

    description: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description=(
            "1-3 sentence technical description of the physical quantity "
            "(American spelling, no LaTeX, ≤ 500 chars)."
        ),
    )
    documentation: str = Field(
        ...,
        min_length=20,
        description=(
            "Strict normative markdown covering physical meaning, defining "
            "equations and symbols, scope/exclusions, essential relationships, "
            "and necessary sign conventions."
        ),
    )

    model_config = {"extra": "ignore"}


class EnrichedParentDescription(BaseModel):
    """LLM response model for a single enrich_parents call.

    A derived parent abstracts over its accepted ``HAS_PARENT`` children; this
    response carries ONLY a concise description GENERALISED over those
    children — the common physical quantity they share.  It must NOT invent
    physics beyond what the children attest, and must NOT alter the name, unit,
    kind, or any identity field (all fixed by the derived parent).  The full
    long-form documentation is produced later by generate_docs.
    """

    description: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description=(
            "1-2 sentence technical description of the common physical quantity "
            "the parent's children share — the generalised meaning, not any one "
            "child's specifics (American spelling, no LaTeX, no markdown links, "
            "<= 500 chars)."
        ),
    )

    model_config = {"extra": "ignore"}
