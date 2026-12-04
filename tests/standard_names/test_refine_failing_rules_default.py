"""Tests for the default and overrides for refine failure attribution."""


def test_refine_failing_rules_default_to_named(monkeypatch):
    from iter_codex import settings

    monkeypatch.delenv("ITER_CODEX_SN_NAME_REFINE_FAILING_RULES", raising=False)
    monkeypatch.setattr(settings, "_get_section", lambda name: {}, raising=False)

    assert settings.get_sn_name_refine_failing_rules() == "named"


def test_refine_failing_rules_can_be_set_to_bare_in_configuration(monkeypatch):
    from iter_codex import settings

    monkeypatch.delenv("ITER_CODEX_SN_NAME_REFINE_FAILING_RULES", raising=False)
    monkeypatch.setattr(
        settings,
        "_get_section",
        lambda name: {"name-refine-failing-rules": "bare"},
        raising=False,
    )

    assert settings.get_sn_name_refine_failing_rules() == "bare"


def test_refine_failing_rules_can_be_set_to_bare_in_environment(monkeypatch):
    from iter_codex import settings

    monkeypatch.setenv("ITER_CODEX_SN_NAME_REFINE_FAILING_RULES", "bare")
    monkeypatch.setattr(settings, "_get_section", lambda name: {}, raising=False)

    assert settings.get_sn_name_refine_failing_rules() == "bare"
