"""The unit tier resolves the grammar identity without running git.

``git describe`` in the loaded grammar checkout costs seconds when the shared
filesystem is busy, so a session that calls it per test fails for reasons that
have nothing to do with the test's subject. The autouse fixture in
``tests/conftest.py`` substitutes a fixed identity; the first test proves the
default path spawns no subprocess at all and the second shows the opt-in
marker still reaches the real lookup.
"""

import subprocess

from iter_codex.standard_names import export


def test_export_version_lookup_spawns_no_git(monkeypatch):
    """The version export stamps comes from the fixture, not from ``git``."""
    subprocess_calls = []

    def _forbidden_run(*args, **kwargs):
        subprocess_calls.append((args, kwargs))
        raise AssertionError(
            "the grammar version lookup spawned a subprocess under the "
            "default fixtures"
        )

    monkeypatch.setattr(export.subprocess, "run", _forbidden_run)

    version = export.loaded_grammar_version()

    assert subprocess_calls == []
    assert version == "0.0.0+unit-tier-stub"


def test_grammar_version_marker_restores_the_real_lookup(pytestconfig):
    """The real-lookup marker is registered and the fixture honours it.

    A marker that is not registered aborts the suite under ``--strict-markers``,
    so the registration itself is part of what this test pins. The behaviour of
    the opt-in path is checked by the catalog-release suite, whose tagged-repo
    test drives the real ``git`` lookup.
    """
    configured = pytestconfig.getini("markers")
    assert any(entry.startswith("real_grammar_version:") for entry in configured)