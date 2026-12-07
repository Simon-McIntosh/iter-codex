"""CLI decisions and scheduling for verified offsite pushes."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from subprocess import CompletedProcess

import click
from click.testing import CliRunner

from iter_codex.cli.graph.registry import graph_push
from iter_codex.graph.neo4j_ops import OffsiteCurrency
from iter_codex.graph.offsite import OffsitePushResult


def _stale_currency() -> OffsiteCurrency:
    return OffsiteCurrency(
        status="stale",
        offsite_ref="ghcr.io/example/iter-codex-graph:old",
        offsite_modified_at=datetime(2026, 7, 7, tzinfo=UTC),
        live_path=Path("/graph/data/store"),
        live_modified_at=datetime(2026, 9, 1, tzinfo=UTC),
        age_seconds=4_838_400.0,
    )


def _common(monkeypatch) -> None:
    monkeypatch.setattr(
        "iter_codex.graph.ghcr.get_git_info", lambda: {"commit_short": "abc1234"}
    )
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.get_git_info",
        lambda: {"is_fork": True, "remote_owner": "example"},
    )
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.get_offsite_currency",
        lambda registry, token: _stale_currency(),
    )
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.graph_archive_stamp", lambda: "dev-abc-stamp"
    )


def test_cycle_dry_run_prints_decision_without_export(monkeypatch):
    _common(monkeypatch)
    pushed = False

    def run_cycle(**kwargs):
        nonlocal pushed
        pushed = True
        raise AssertionError(kwargs)

    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.run_offsite_push_cycle", run_cycle
    )

    result = CliRunner().invoke(graph_push, ["--cycle", "--dry-run"])

    assert result.exit_code == 0
    assert "56.000 days stale" in result.output
    assert "No archive was exported or pushed" in result.output
    assert not pushed


def test_schedule_dry_run_prints_login_node_units(monkeypatch, tmp_path):
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    (project_dir / "pyproject.toml").write_text("[project]\nname='iter-codex'\n")
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry._push_schedule_project_dir",
        lambda: project_dir,
    )
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.shutil.which",
        lambda command: f"/usr/bin/{command}",
    )
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("socket.getfqdn", lambda: "login.example.org")

    result = CliRunner().invoke(graph_push, ["--schedule", "--dry-run"])

    assert result.exit_code == 0
    assert "[DRY RUN] systemd user service:" in result.output
    assert "ConditionHost=login.example.org" in result.output
    assert "iter-codex graph push --cycle" in result.output
    assert "[DRY RUN] systemd user timer:" in result.output
    assert "OnCalendar=daily" in result.output
    assert "No files were written and systemctl was not called" in result.output


def test_rejected_environment_token_falls_back_to_gh_credential(monkeypatch):
    _common(monkeypatch)
    calls: list[str | None] = []

    def read_currency(registry: str, token: str | None) -> OffsiteCurrency:
        calls.append(token)
        if token == "stale-token":
            raise RuntimeError("unexpected unwrapped error")
        return _stale_currency()

    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.get_offsite_currency",
        lambda registry, token: (
            (_ for _ in ()).throw(click.ClickException("HTTP 401"))
            if token == "stale-token"
            else read_currency(registry, token)
        ),
    )
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(args[0], 0, "gh-token\n", ""),
    )

    result = CliRunner().invoke(
        graph_push, ["--cycle", "--dry-run", "--token", "stale-token"]
    )

    assert result.exit_code == 0
    assert calls == ["gh-token"]


def test_cycle_reports_success_receipt(monkeypatch, tmp_path):
    _common(monkeypatch)
    receipt = tmp_path / "receipt.json"
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.run_offsite_push_cycle",
        lambda **kwargs: OffsitePushResult(
            outcome="pushed",
            receipt_path=receipt,
            archive_ref="ghcr.io/example/iter-codex-graph:stamp",
            archive_bytes=2_434_869_050,
            wall_time_seconds=91.25,
        ),
    )

    result = CliRunner().invoke(graph_push, ["--cycle"])

    assert result.exit_code == 0
    assert "2434869050 bytes in 91.250 s" in result.output
    assert f"Receipt: {receipt}" in result.output


def test_cycle_writes_a_failed_receipt_when_the_registry_answers_an_error(
    monkeypatch, tmp_path
):
    _common(monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "iter_codex.graph.offsite.OFFSITE_RECEIPTS_DIR", tmp_path / "receipts"
    )
    monkeypatch.setattr(
        "iter_codex.cli.graph.registry.get_offsite_currency",
        lambda registry, token: (_ for _ in ()).throw(
            click.ClickException("Failed to query package versions (HTTP 500): boom")
        ),
    )

    result = CliRunner().invoke(graph_push, ["--cycle"])

    assert result.exit_code != 0
    receipts = list((tmp_path / "receipts").glob("*.json"))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert receipt["outcome"] == "failed"
    assert receipt["error"] == (
        "ClickException: Failed to query package versions (HTTP 500): boom"
    )
    assert str(receipts[0]) in result.output
