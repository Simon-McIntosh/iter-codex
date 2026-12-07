"""The facility probe reads signs and persists the convention they support."""

from __future__ import annotations

import json
import math

import pytest

from iter_codex.discovery.signals.convention_probe import (
    ConventionPrior,
    ProbeRead,
    ProbeRequest,
    probe_source,
)
from iter_codex.remote.scripts.convention_probe import probe as run_remote_probe

SOURCE = "jt-60sa:general/mdac_magflxlp7"
DATA_ACCESS = "jt-60sa:edas:eddb"
TEMPLATES = {"data": "data = arrays['{shot}']"}


class RecordingGraph:
    """A graph that records every write instead of reaching Neo4j."""

    def __init__(self) -> None:
        self.writes: list[tuple[str, list[dict]]] = []

    def create_nodes(self, label, items, **kwargs):  # noqa: ANN001, ANN003
        self.writes.append((label, [dict(item) for item in items]))
        return {"processed": len(items), "relationships": {}}

    def written(self, label: str) -> list[dict]:
        return [item for name, items in self.writes if name == label for item in items]


class RemoteStub:
    """Return canned remote rows and record the request the probe made."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.calls: list[dict] = []

    def __call__(self, script_name, payload, **kwargs):  # noqa: ANN001, ANN003
        self.calls.append(
            {"script": script_name, "payload": graphless(payload), **kwargs}
        )
        return json.dumps({"reads": self.rows})


def graphless(payload):
    """Copy the payload so a test can inspect it after the call."""
    return json.loads(json.dumps(payload))


def read(key, shot, kind, ip_sign, **kwargs):
    return ProbeRead(
        key=key,
        shot=shot,
        kind=kind,
        plasma_current_sign=ip_sign,
        arguments={"shot": str(shot)},
        **kwargs,
    )


def mast_rows():
    """Two polarities of a raw flux loop and a safety factor."""
    return [
        {"key": "101:flux", "ok": True, "sign": -1, "value": -1.083},
        {"key": "102:flux", "ok": True, "sign": 1, "value": 0.72},
        {"key": "101:q", "ok": True, "sign": -1, "value": 10.158},
        {"key": "102:q", "ok": True, "sign": 1, "value": 9.156},
    ]


def mast_reads():
    return [
        read(
            "101:flux", 101, "flux_loop_response", 1, quantity="flux", selector="peak"
        ),
        read(
            "102:flux", 102, "flux_loop_response", -1, quantity="flux", selector="peak"
        ),
        read("101:q", 101, "q", 1, quantity="q", b0_sign=1),
        read("102:q", 102, "q", -1, quantity="q", b0_sign=1),
    ]


def request(reads, *, cocos_class="psi_like", prior=None):
    return ProbeRequest(
        facility="jt-60sa",
        source_id=SOURCE,
        cocos_class=cocos_class,
        data_access_id=DATA_ACCESS,
        templates=TEMPLATES,
        reads=reads,
        prior=prior,
    )


def test_each_shot_writes_an_observation_and_the_source_carries_the_verdict():
    graph = RecordingGraph()
    stub = RemoteStub(mast_rows())

    outcome = probe_source(graph, request(mast_reads()), run=stub)

    assert stub.calls[0]["script"] == "convention_probe.py"
    assert stub.calls[0]["facility"] == "jt-60sa"
    assert len(stub.calls[0]["payload"]["reads"]) == 4

    observations = graph.written("ConventionObservation")
    assert len(observations) == 4
    assert {item["shot"] for item in observations} == {101, 102}
    assert all(item["observed_for"] == SOURCE for item in observations)
    assert all(item["data_access"] == DATA_ACCESS for item in observations)
    assert [item["observed_sign"] for item in observations] == [-1, 1, -1, 1]
    assert all("error" not in item for item in observations)

    source = graph.written("SignalSource")[0]
    assert source["id"] == SOURCE
    assert source["cocos_survivors"] == [3, 4, 13, 14]
    assert source["convention_status"] == "probed"
    assert source["cocos_confidence"] == pytest.approx(outcome.confidence)
    assert "cocos" not in source

    evidence = json.loads(graph.written("MappingEvidence")[0]["text"])
    assert evidence["observations"] == 4
    assert evidence["read_failures"] == 0


def test_prior_narrows_and_the_psi_class_factor_is_unanimous():
    graph = RecordingGraph()
    outcome = probe_source(
        graph,
        request(mast_reads(), prior=ConventionPrior(e_bp=0)),
        run=RemoteStub(mast_rows()),
    )

    assert outcome.survivors == frozenset({3, 4})
    assert outcome.prior_contradicted is False
    assert outcome.factor == pytest.approx(2 * math.pi)
    assert outcome.factor_unanimous is True

    evidence = json.loads(graph.written("MappingEvidence")[0]["text"])
    assert evidence["class_factor_unanimous"] is True
    assert evidence["class_factor"] == pytest.approx(2 * math.pi)
    assert evidence["survivors"] == [3, 4]
    assert evidence["prior_declarations"] == {"e_bp": 0}


def test_the_same_survivors_split_the_ip_class_factor():
    graph = RecordingGraph()
    outcome = probe_source(
        graph,
        request(mast_reads(), cocos_class="ip_like", prior=ConventionPrior(e_bp=0)),
        run=RemoteStub(mast_rows()),
    )

    assert outcome.survivors == frozenset({3, 4})
    assert outcome.factor is None
    assert outcome.factor_unanimous is False
    evidence = json.loads(graph.written("MappingEvidence")[0]["text"])
    assert evidence["class_factor_unanimous"] is False


def test_a_failed_read_is_an_observation_error_not_a_sign():
    graph = RecordingGraph()
    reads = [
        read("101:flux", 101, "flux_loop_response", 1, selector="peak"),
        read("101:q", 101, "q", 1),
    ]
    rows = [
        {"key": "101:flux", "ok": True, "sign": -1, "value": -998.6},
        {
            "key": "101:q",
            "ok": False,
            "sign": None,
            "error": "ok=False, irc=1013, ntime=0",
        },
    ]

    outcome = probe_source(graph, request(reads), run=RemoteStub(rows))

    observations = {
        item["quantity"]: item for item in graph.written("ConventionObservation")
    }
    assert observations["q"]["error"] == "ok=False, irc=1013, ntime=0"
    assert "observed_sign" not in observations["q"]
    assert observations["q"]["plasma_current_sign"] == 1
    assert observations["flux_loop_response"]["observed_sign"] == -1
    assert outcome.status == "polarity-incomplete"
    assert outcome.confidence < 0.65


def test_a_transport_failure_records_every_read_as_an_error():
    graph = RecordingGraph()

    def refuse(*args, **kwargs):
        raise RuntimeError("ssh: connect to host jt-60sa: refused")

    outcome = probe_source(graph, request(mast_reads()), run=refuse)

    assert all(record.observed_sign is None for record in outcome.observations)
    assert all(
        "transport failed" in (record.error or "") for record in outcome.observations
    )
    observations = graph.written("ConventionObservation")
    assert len(observations) == 4
    assert all("error" in item and "observed_sign" not in item for item in observations)
    assert outcome.status == "polarity-incomplete"


def test_data_contradicting_the_prior_keep_their_own_survivors():
    graph = RecordingGraph()
    outcome = probe_source(
        graph,
        request(mast_reads(), prior=ConventionPrior(cocos=1)),
        run=RemoteStub(mast_rows()),
    )

    assert outcome.prior_contradicted is True
    assert 1 not in outcome.survivors
    assert outcome.survivors == frozenset({3})
    assert outcome.cocos == 3

    source = graph.written("SignalSource")[0]
    assert source["cocos_survivors"] == [3]
    assert source["cocos"] == 3
    evidence = json.loads(graph.written("MappingEvidence")[0]["text"])
    assert evidence["prior_contradicted"] is True


def test_remote_script_reports_the_plateau_sign_and_every_failed_read():
    config = {
        "templates": {
            "imports": (
                "arrays = {'positive': [10.0, 600.0, 650.0], "
                "'negative': [-120.0, -400.0], "
                "'small': [1.0, 2.0], "
                "'empty': []}"
            ),
            "data": "data = arrays['{shot}']",
        },
        "reads": [
            {
                "key": "positive",
                "selector": "flat_top",
                "threshold": 50.0,
                "arguments": {"shot": "positive"},
            },
            {
                "key": "negative",
                "selector": "flat_top",
                "threshold": 50.0,
                "arguments": {"shot": "negative"},
            },
            {
                "key": "small",
                "selector": "flat_top",
                "threshold": 50.0,
                "arguments": {"shot": "small"},
            },
            {
                "key": "empty",
                "selector": "flat_top",
                "threshold": 50.0,
                "arguments": {"shot": "empty"},
            },
            {"key": "absent", "selector": "peak", "arguments": {"shot": "absent"}},
        ],
    }

    result = run_remote_probe(config)
    rows = {row["key"]: row for row in result["reads"]}

    assert rows["positive"]["ok"] is True
    assert rows["positive"]["sign"] == 1
    assert rows["positive"]["value"] == pytest.approx(625.0)
    assert rows["negative"]["sign"] == -1
    assert rows["small"]["ok"] is False
    assert rows["small"]["sign"] is None
    assert rows["empty"]["ok"] is False
    assert rows["empty"]["sign"] is None
    assert rows["absent"]["ok"] is False
    assert "KeyError" in rows["absent"]["error"]
