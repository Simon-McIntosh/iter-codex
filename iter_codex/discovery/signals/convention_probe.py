"""Read facility signs at reference shots and score a source's convention.

A convention verdict is only accepted once facility data have been read
against it. This module plans a batch of reads through a source's DataAccess
template, runs them on the facility through ``run_python_script``, turns the
measured signs into COCOS observations, scores the sixteen canonical
conventions, and persists the survivors, the confidence and the unanimity of
the source's class factor.

What each read can settle
-------------------------
The DD class of a source names the quantity, and the quantity decides which
relation its sign constrains:

- a raw flux loop's response to plasma current measures ``sigma_bp``;
- a safety factor's sign measures the product
  ``sigma_ip * sigma_b0 * sigma_rho_theta_phi``;
- a poloidal-flux gradient or a pressure gradient measures ``sigma_bp`` with
  the sign convention of its own relation (``psi_gradient``, ``dp_dpsi``).

An ``ip_like`` or ``b0_like`` source is different: its own sign *is* the
plasma-current or toroidal-field direction, so it cannot constrain a COCOS
coefficient. It is read as a reference and checked against the direction the
facility declares, which is how a mis-declared direction surfaces.

The 2*pi exponent ``e_bp`` and the toroidal handedness ``sigma_r_phi_z`` are
not determinable from array values. A facility prior may declare either, and
the declaration narrows the survivor set. The prior is never proof: when it
leaves no convention consistent with the data, the source keeps the survivors
its own data support and the contradiction is recorded.

A single current polarity cannot separate a convention error from a
current-sign error, so the scorer reports a one-polarity cohort as
``polarity-incomplete`` and lowers its confidence. A set no convention fits is
reported as ``not-cocos-expressible``, never rounded to the nearest.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from iter_codex.cocos import (
    COCOSSurvivorResult,
    SignObservation,
    cocos_to_parameters,
    score_cocos_survivors,
)
from iter_codex.discovery.base.facility import get_facility
from iter_codex.remote.tools import run_python_script

# Kinds whose measured sign constrains a COCOS coefficient.
CONSTRAINING_KINDS = frozenset({"flux_loop_response", "psi_gradient", "dp_dpsi", "q"})
# Kinds read as the facility's own direction rather than as a coefficient.
REFERENCE_KINDS = frozenset({"reference_ip", "reference_b0"})
READ_KINDS = CONSTRAINING_KINDS | REFERENCE_KINDS

# The relation a source class's own sign carries when it is measured.
CLASS_READ_KIND = {
    "psi_like": "flux_loop_response",
    "dodpsi_like": "dp_dpsi",
    "q_like": "q",
    "ip_like": "reference_ip",
    "b0_like": "reference_b0",
}


def default_read_kind(cocos_class: str) -> str | None:
    """Return the relation a class's measured sign constrains, if any."""
    return CLASS_READ_KIND.get(cocos_class)


@dataclass(frozen=True)
class ConventionPrior:
    """A facility's declared convention, read as a hint and checked on data.

    ``cocos`` is a predominant convention whose ``e_bp`` and handedness the
    facility declares. It is never proof: a source whose data disagree keeps
    its own survivors. ``positive_ip`` and ``positive_bt`` are the declared
    positive directions a reference read is checked against.
    """

    cocos: int | None = None
    e_bp: int | None = None
    sigma_r_phi_z: int | None = None
    positive_ip: int = 1
    positive_bt: int = 1

    def declarations(self) -> dict[str, int]:
        """Return the coefficient declarations this prior states."""
        declared: dict[str, int] = {}
        if self.cocos is not None:
            params = cocos_to_parameters(self.cocos)
            declared["e_bp"] = params.e_bp
            declared["sigma_r_phi_z"] = params.sigma_r_phi_z
        if self.e_bp is not None:
            declared["e_bp"] = self.e_bp
        if self.sigma_r_phi_z is not None:
            declared["sigma_r_phi_z"] = self.sigma_r_phi_z
        return declared

    @classmethod
    def from_facility_config(cls, facility: str) -> ConventionPrior | None:
        """Read the facility's declared conventions block when it has one."""
        block = get_facility(facility).get("conventions") or {}
        if not block:
            return None
        return cls(
            cocos=block.get("cocos"),
            e_bp=block.get("e_bp"),
            sigma_r_phi_z=block.get("sigma_r_phi_z"),
            positive_ip=int(block.get("positive_ip", 1)),
            positive_bt=int(block.get("positive_bt", 1)),
        )


@dataclass(frozen=True)
class ProbeRead:
    """One facility read: a shot, the quantity, and how its sign is sampled.

    ``shot`` is the integer pulse number for persistence; ``arguments`` holds
    the facility-native substitutions for the DataAccess template (a JT-60SA
    probe passes ``{"shot": "E101173", ...}`` while persisting ``101173``).
    ``plasma_current_sign`` is the shot's polarity as the planner knows it;
    a ``reference_ip`` read measures it for real. ``b0_sign`` is the shot's
    toroidal-field sign used by a q observation, or the declared direction a
    ``reference_b0`` read is checked against.
    """

    key: str
    shot: int
    kind: str
    plasma_current_sign: int
    selector: str = "flat_top"
    threshold: float = 0.0
    b0_sign: int = 1
    quantity: str = ""
    arguments: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in READ_KINDS:
            raise ValueError(
                f"Unknown read kind {self.kind!r}; expected one of {sorted(READ_KINDS)}"
            )
        if self.plasma_current_sign not in (-1, 1):
            raise ValueError("plasma_current_sign must be +/-1")
        if self.b0_sign not in (-1, 1):
            raise ValueError("b0_sign must be +/-1")
        if self.selector not in ("flat_top", "peak", "mean"):
            raise ValueError(f"Unknown selector {self.selector!r}")


@dataclass(frozen=True)
class ProbeRequest:
    """Everything one source's probe needs, derived from the graph."""

    facility: str
    source_id: str
    cocos_class: str
    data_access_id: str
    templates: Mapping[str, str]
    reads: Sequence[ProbeRead]
    prior: ConventionPrior | None = None
    cocos_out: int = 17
    data_system: str | None = None
    sys_path: Sequence[str] = ()
    timeout: int = 120

    def __post_init__(self) -> None:
        if not self.templates.get("data"):
            raise ValueError("A DataAccess data template is required")
        if not self.reads:
            raise ValueError("A probe needs at least one read")


@dataclass(frozen=True)
class ObservationRecord:
    """One read's outcome, whether it produced a sign or an error."""

    key: str
    shot: int
    quantity: str
    plasma_current_sign: int
    observed_sign: int | None
    error: str | None = None
    value: float | None = None


@dataclass(frozen=True)
class ProbeOutcome:
    """A scored convention identified from the sign observations.

    ``factor`` is the class's conversion factor to ``cocos_out``, and
    ``factor_unanimous`` records whether every survivor agrees on it — the
    property the map tests before it settles a slot in code.
    """

    source_id: str
    cocos_class: str
    status: str
    observations: tuple[ObservationRecord, ...]
    survivors: frozenset[int]
    confidence: float
    cocos: int | None
    factor: int | float | None
    factor_unanimous: bool
    coefficient_basis: Mapping[str, str]
    declarations: Mapping[str, int]
    prior_contradicted: bool
    direction_mismatches: tuple[str, ...]


def _remote_payload(request: ProbeRequest) -> dict[str, Any]:
    """Build the JSON the remote script reads from stdin."""
    return {
        "sys_path": list(request.sys_path),
        "templates": dict(request.templates),
        "reads": [
            {
                "key": read.key,
                "shot": read.arguments.get("shot", read.shot),
                "selector": read.selector,
                "threshold": read.threshold,
                "arguments": dict(read.arguments),
            }
            for read in request.reads
        ],
    }


def _parse_remote(output: str) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Return rows keyed by read key, and a reason when none are readable."""
    try:
        payload = json.loads(output)
    except (TypeError, ValueError) as exc:
        return {}, f"probe output was not JSON: {exc}"
    if not isinstance(payload, dict):
        return {}, "probe output was not an envelope"
    rows = {
        row["key"]: row
        for row in payload.get("reads", [])
        if isinstance(row, dict) and row.get("key")
    }
    reason = payload.get("error")
    return rows, reason if isinstance(reason, str) else None


def _read_records(
    request: ProbeRequest,
    rows: Mapping[str, Mapping[str, Any]],
    failure_reason: str | None,
) -> tuple[list[ObservationRecord], list[SignObservation], list[str]]:
    """Turn remote rows into records, observations and direction mismatches."""
    records: list[ObservationRecord] = []
    observations: list[SignObservation] = []
    mismatches: list[str] = []
    for read in request.reads:
        quantity = read.quantity or read.kind
        row = rows.get(read.key)
        if row is None:
            error = failure_reason or "no result returned for this read"
            records.append(
                ObservationRecord(
                    read.key,
                    read.shot,
                    quantity,
                    read.plasma_current_sign,
                    None,
                    error,
                )
            )
            continue
        sign = row.get("sign")
        if not row.get("ok") or sign not in (-1, 1):
            records.append(
                ObservationRecord(
                    read.key,
                    read.shot,
                    quantity,
                    read.plasma_current_sign,
                    None,
                    str(row.get("error") or "read returned no sign"),
                )
            )
            continue
        records.append(
            ObservationRecord(
                read.key,
                read.shot,
                quantity,
                read.plasma_current_sign,
                int(sign),
                None,
                row.get("value"),
            )
        )
        if read.kind == "reference_ip":
            if int(sign) != read.plasma_current_sign:
                mismatches.append(
                    f"{read.key}: measured plasma-current sign {int(sign):+d} "
                    f"disagrees with the declared "
                    f"{read.plasma_current_sign:+d}"
                )
        elif read.kind == "reference_b0":
            if int(sign) != read.b0_sign:
                mismatches.append(
                    f"{read.key}: measured toroidal-field sign {int(sign):+d} "
                    f"disagrees with the declared {read.b0_sign:+d}"
                )
        elif read.kind == "q":
            observations.append(
                SignObservation(
                    read.shot,
                    read.plasma_current_sign,
                    "q",
                    int(sign),
                    read.b0_sign,
                )
            )
        else:
            observations.append(
                SignObservation(
                    read.shot, read.plasma_current_sign, read.kind, int(sign)
                )
            )
    return records, observations, mismatches


def _score(
    observations: Sequence[SignObservation],
    prior: ConventionPrior | None,
) -> tuple[COCOSSurvivorResult, bool]:
    """Score the observations, keeping the source's own survivors on conflict.

    The prior narrows the set through the coefficients it declares. When its
    predominant convention is not among the survivors, the data disagree with
    the prior: the source keeps the survivors its own evidence supports and
    the disagreement is reported, so a wrong prior never overrides a measured
    verdict.
    """
    declarations = prior.declarations() if prior is not None else {}
    result = score_cocos_survivors(list(observations), **declarations)
    contradicted = bool(
        prior is not None
        and prior.cocos is not None
        and result.survivors
        and prior.cocos not in result.survivors
    )
    return result, contradicted


def probe_source(
    graph: Any,
    request: ProbeRequest,
    *,
    run: Callable[..., str] = run_python_script,
    now: datetime | None = None,
) -> ProbeOutcome:
    """Read the source's quantities and persist the scored convention.

    Every read produces one ``ConventionObservation``, including a read that
    failed: its ``error`` carries the failure and it carries no observed
    sign. The source's survivors, unique convention, confidence and probe
    timestamp are written to the source, and one ``data_validation``
    ``MappingEvidence`` row records the verdict, the class factor and its
    unanimity for every later reader.
    """
    failure_reason: str | None = None
    try:
        output = run(
            "convention_probe.py",
            _remote_payload(request),
            facility=request.facility,
            data_system=request.data_system,
            timeout=request.timeout,
        )
    except Exception as exc:  # a transport fault is a batch of failed reads
        rows, failure_reason = (
            {},
            f"probe transport failed: {type(exc).__name__}: {exc}",
        )
    else:
        rows, failure_reason = _parse_remote(output)

    records, observations, mismatches = _read_records(request, rows, failure_reason)
    result, contradicted = _score(observations, request.prior)
    factor = result.factor_for_class(request.cocos_class, cocos_out=request.cocos_out)
    confidence = result.confidence
    if contradicted:
        confidence = max(0.0, confidence - 0.2)
    if mismatches:
        confidence = max(0.0, confidence - 0.1 * len(mismatches))

    outcome = ProbeOutcome(
        source_id=request.source_id,
        cocos_class=request.cocos_class,
        status=result.status,
        observations=tuple(records),
        survivors=result.survivors,
        confidence=confidence,
        cocos=result.cocos,
        factor=factor,
        factor_unanimous=factor is not None,
        coefficient_basis=result.coefficient_basis,
        declarations=result.declarations,
        prior_contradicted=contradicted,
        direction_mismatches=tuple(mismatches),
    )
    _persist(graph, request, outcome, (now or datetime.now(UTC)).isoformat())
    return outcome


def _persist(
    graph: Any,
    request: ProbeRequest,
    outcome: ProbeOutcome,
    observed_at: str,
) -> None:
    """Write the observations, the source verdict and the summary evidence."""
    items = []
    for record in outcome.observations:
        item = {
            "id": (
                f"{request.facility}:convention:{request.source_id}:"
                f"{record.shot}:{record.quantity}"
            ),
            "facility_id": request.facility,
            "observed_for": request.source_id,
            "shot": record.shot,
            "quantity": record.quantity,
            "plasma_current_sign": record.plasma_current_sign,
            "data_access": request.data_access_id,
            "observed_at": observed_at,
        }
        if record.observed_sign is not None:
            item["observed_sign"] = record.observed_sign
        if record.error is not None:
            item["error"] = record.error
        items.append(item)
    graph.create_nodes("ConventionObservation", items)

    source_props: dict[str, Any] = {
        "id": request.source_id,
        "cocos_survivors": sorted(outcome.survivors),
        "cocos_confidence": outcome.confidence,
        "convention_status": "probed",
        "convention_probed_at": observed_at,
    }
    if outcome.cocos is not None:
        source_props["cocos"] = outcome.cocos
    graph.create_nodes("SignalSource", [source_props])

    summary = {
        "source": request.source_id,
        "class": request.cocos_class,
        "status": outcome.status,
        "cocos": outcome.cocos,
        "survivors": sorted(outcome.survivors),
        "cocos_confidence": outcome.confidence,
        "class_factor_to_cocos": request.cocos_out,
        "class_factor": outcome.factor,
        "class_factor_unanimous": outcome.factor_unanimous,
        "prior_declarations": dict(outcome.declarations),
        "prior_contradicted": outcome.prior_contradicted,
        "coefficient_basis": dict(outcome.coefficient_basis),
        "observations": len(outcome.observations),
        "read_failures": sum(1 for r in outcome.observations if r.error),
        "direction_mismatches": list(outcome.direction_mismatches),
    }
    graph.create_nodes(
        "MappingEvidence",
        [
            {
                "id": f"{request.source_id}:convention-probe",
                "evidence_type": "data_validation",
                "text": json.dumps(summary, sort_keys=True),
                "supports_mapping": outcome.status != "not-cocos-expressible",
                "confidence": outcome.confidence,
                "source_node_id": request.source_id,
                "created_at": observed_at,
            }
        ],
    )
