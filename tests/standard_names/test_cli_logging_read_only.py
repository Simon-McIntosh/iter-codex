"""A command runs and logs when the home log directory cannot be written.

A sandboxed worker mounts the home directory read-only. The CLI opens its
per-command log when the command starts, so an unwritable home must not stop
the command: the log goes to a writable stand-in, which the run names.
"""

from __future__ import annotations

import os
import tempfile
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from iter_codex.cli.logging import get_log_dir
from iter_codex.cli.sn import sn
from iter_codex.standard_names.promote import ApprovalReport

MOCK_TARGET = "iter_codex.standard_names.promote.run_approval"


def _blocked_home(tmp_path, monkeypatch):
    """Point the log directory beneath a path no process can make a directory in.

    A regular file stands where a parent directory would have to be, so the
    path cannot be created by anyone, including a process running as root
    inside a user namespace, where the read-only mode bits of a chmod'd
    directory do not bind.
    """
    blocker = tmp_path / "home" / ".local"
    blocker.parent.mkdir(parents=True)
    blocker.write_text("not a directory\n", encoding="utf-8")
    home_logs = blocker / "share" / "iter-codex" / "logs"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("iter_codex.cli.logging.LOG_DIR", home_logs)
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    return home_logs, scratch


def test_a_command_succeeds_and_logs_to_the_named_fallback(tmp_path, monkeypatch):
    home_logs, scratch = _blocked_home(tmp_path, monkeypatch)
    fallback = scratch / "iter-codex" / "logs"

    report = ApprovalReport(dry_run=True, changes_seen=1, accepted=["a"])
    with patch(MOCK_TARGET, return_value=report):
        result = CliRunner().invoke(
            sn, ["approve", "--isnc", "/tmp/isnc", "--base", "main", "--dry-run"]
        )

    assert result.exit_code == 0, result.output
    # The location is named so a later reader can find the log.
    assert str(fallback) in result.output
    assert (fallback / "sn_sn-approve.log").is_file()
    assert not home_logs.exists()


def test_a_writable_home_keeps_the_usual_location(tmp_path, monkeypatch):
    home_logs = tmp_path / "home" / ".local" / "share" / "iter-codex" / "logs"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("iter_codex.cli.logging.LOG_DIR", home_logs)
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    assert get_log_dir() == home_logs
    assert home_logs.is_dir()
    assert not (scratch / "iter-codex").exists()


def test_a_reader_resolves_without_creating_anything_under_home(tmp_path, monkeypatch):
    from iter_codex.cli.logging import resolve_log_dir

    home_logs, scratch = _blocked_home(tmp_path, monkeypatch)

    assert resolve_log_dir() == scratch / "iter-codex" / "logs"
    assert not home_logs.exists()
    assert not (scratch / "iter-codex").exists()


def test_an_existing_directory_without_write_permission_is_also_avoided(
    tmp_path, monkeypatch
):
    """A directory whose mode bits forbid writing is not used either.

    A process with CAP_DAC_OVERRIDE — root in a user namespace — writes through
    those bits, so the case it cannot reproduce is skipped rather than asserted
    falsely; the suite arms exercise the read-only mount itself.
    """
    home_logs = tmp_path / "home" / ".local" / "share" / "iter-codex" / "logs"
    home_logs.mkdir(parents=True)
    home_logs.chmod(0o500)
    if os.access(home_logs, os.W_OK):
        pytest.skip("this process writes through the mode bits (CAP_DAC_OVERRIDE)")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("iter_codex.cli.logging.LOG_DIR", home_logs)
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))

    assert get_log_dir() == scratch / "iter-codex" / "logs"
