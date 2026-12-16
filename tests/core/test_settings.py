"""Tests for settings.py module."""

import hashlib
import json
from datetime import UTC, datetime

import pytest

from iter_codex import settings
from iter_codex.settings import _parse_bool


class TestSettingsFunctions:
    """Tests for settings module functions."""

    def test_get_embedding_model_env_override(self, monkeypatch):
        """Environment variable overrides embedding model setting."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.setenv("ITER_CODEX_EMBEDDING_MODEL", "test-model")
        result = settings.get_embedding_model()

        assert result == "test-model"

    def test_get_labeling_batch_size_env_override(self, monkeypatch):
        """Environment variable overrides labeling batch size."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.setenv("ITER_CODEX_LABELING_BATCH_SIZE", "100")
        result = settings.get_labeling_batch_size()

        assert result == 100

    def test_get_include_ggd_env_override(self, monkeypatch):
        """Environment variable overrides include_ggd setting."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.setenv("ITER_CODEX_INCLUDE_GGD", "false")
        result = settings.get_include_ggd()

        assert result is False

    def test_get_include_error_fields_env_override(self, monkeypatch):
        """Environment variable overrides include_error_fields setting."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.setenv("ITER_CODEX_INCLUDE_ERROR_FIELDS", "true")
        result = settings.get_include_error_fields()

        assert result is True

    def test_get_dd_version_env_override(self, monkeypatch):
        """Environment variable overrides DD version."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.setenv("IMAS_DD_VERSION", "3.99.0")
        result = settings.get_dd_version()

        assert result == "3.99.0"

    def test_get_embedding_model_default(self, monkeypatch):
        """get_embedding_model returns default when env not set."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.delenv("ITER_CODEX_EMBEDDING_MODEL", raising=False)
        result = settings.get_embedding_model()

        assert isinstance(result, str)
        assert len(result) > 0

    # Sections that intentionally use a LOCAL model (free, served on a
    # dedicated client) and are therefore EXEMPT from the openrouter/ prefix
    # guard: the locally routed compose and parent-enrichment seats, the
    # four text/vision discovery function seats, IDS mapping, the family
    # consistency check, plus the local embedding model.
    _LOCAL_MODEL_SECTIONS = frozenset(
        {
            "sn-compose",
            "sn-parent-enrich",
            "embedding",
            "discovery-triage",
            "discovery-score",
            "discovery-describe",
            "discovery-vision",
            "ids-mapping",
            "sn-family-consistency",
        }
    )

    # Sections billed outside OpenRouter, each with the route prefix its seat
    # is measured on: the review routes answer through the decisions endpoint,
    # the whole-rule reader through its own provider. The prefix is listed
    # rather than inferred, so a seat that moves to a different route falls
    # back under the openrouter/ guard below.
    _OFF_OPENROUTER_ROUTES = {
        "sn-cascade-docs": "typesafe/",
        "sn-cascade-name": "typesafe/",
        "sn-name-domain": "typesafe/",
        "sn-name-reading-whole-rule": "perplexity/",
    }

    @pytest.mark.parametrize(
        "section",
        sorted(
            (set(settings._MODEL_ENV_VARS) - _LOCAL_MODEL_SECTIONS)
            - set(_OFF_OPENROUTER_ROUTES)
        ),
    )
    def test_openrouter_prefix_present(self, monkeypatch, section):
        """OpenRouter-billed sections must carry the 'openrouter/' prefix.

        Derived from ``_MODEL_ENV_VARS`` minus local and decisions seats,
        so every provider-billed seat selects the client's OpenRouter adapter.
        """
        settings._load_pyproject_settings.cache_clear()
        env_var = settings._MODEL_ENV_VARS[section]
        monkeypatch.delenv(env_var, raising=False)

        result = settings.get_model(section)
        assert result.startswith("openrouter/"), (
            f"[{section}] model='{result}' missing openrouter/ prefix — "
            "the seat must explicitly select its provider route."
        )

    @pytest.mark.parametrize(
        "section, route",
        sorted(_OFF_OPENROUTER_ROUTES.items()),
    )
    def test_off_openrouter_seat_keeps_its_measured_route(
        self, monkeypatch, section, route
    ):
        """A seat billed outside OpenRouter keeps the route it was fitted on."""
        settings._load_pyproject_settings.cache_clear()
        env_var = settings._MODEL_ENV_VARS[section]
        monkeypatch.delenv(env_var, raising=False)

        result = settings.get_model(section)
        assert result.startswith(route), (
            f"[{section}] model='{result}' does not use the {route} route its "
            "bar was fitted on"
        )

    def test_get_labeling_batch_size_default(self, monkeypatch):
        """get_labeling_batch_size returns default when env not set."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.delenv("ITER_CODEX_LABELING_BATCH_SIZE", raising=False)
        result = settings.get_labeling_batch_size()

        assert isinstance(result, int)
        assert result > 0

    def test_get_include_ggd_default(self, monkeypatch):
        """get_include_ggd returns default when env not set."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.delenv("ITER_CODEX_INCLUDE_GGD", raising=False)
        result = settings.get_include_ggd()

        assert isinstance(result, bool)

    def test_get_include_error_fields_default(self, monkeypatch):
        """get_include_error_fields returns default when env not set."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.delenv("ITER_CODEX_INCLUDE_ERROR_FIELDS", raising=False)
        result = settings.get_include_error_fields()

        assert isinstance(result, bool)


class TestGetModel:
    """Tests for unified get_model(section) function."""

    def test_embedding_section_returns_model(self):
        """Embedding section returns a model string."""
        model = settings.get_model("embedding")
        assert isinstance(model, str)
        assert len(model) > 0

    def test_unknown_section_raises(self):
        """Unknown section raises ValueError."""
        with pytest.raises(ValueError, match="Unknown model section"):
            settings.get_model("nonexistent_section")


class TestParseBool:
    """Tests for the _parse_bool helper function."""

    def test_true_string_values(self):
        """True string values are parsed correctly."""
        assert _parse_bool("true") is True
        assert _parse_bool("True") is True
        assert _parse_bool("TRUE") is True
        assert _parse_bool("1") is True
        assert _parse_bool("yes") is True

    def test_false_string_values(self):
        """False string values are parsed correctly."""
        assert _parse_bool("false") is False
        assert _parse_bool("0") is False
        assert _parse_bool("no") is False

    def test_bool_values_pass_through(self):
        """Boolean values pass through unchanged."""
        assert _parse_bool(True) is True
        assert _parse_bool(False) is False


class TestModuleLevelConstants:
    """Tests for module-level constants."""

    def test_module_constants_exist(self):
        """Module-level constants are defined."""
        assert hasattr(settings, "LABELING_BATCH_SIZE")
        assert hasattr(settings, "INCLUDE_GGD")
        assert hasattr(settings, "INCLUDE_ERROR_FIELDS")
        assert hasattr(settings, "EMBEDDING_DIMENSION")

    def test_module_constants_have_correct_types(self):
        """Module-level constants have correct types."""
        assert isinstance(settings.LABELING_BATCH_SIZE, int)
        assert isinstance(settings.INCLUDE_GGD, bool)
        assert isinstance(settings.INCLUDE_ERROR_FIELDS, bool)
        assert isinstance(settings.EMBEDDING_DIMENSION, int)


def test_checked_in_pricing_zeroes_uncharged_dimensions_and_stays_inactive():
    """An undeclared per-request or per-image charge prices at zero.

    The arithmetic consumers multiply and sum these dimensions directly, so a
    route that charges neither must yield a number rather than ``None``.
    """
    model = "openrouter/openai/gpt-6-luna"

    pricing = settings.get_openrouter_pricing(model)

    assert pricing["request"] == 0.0
    assert pricing["image"] == 0.0


def test_model_sources_separate_route_seats_from_candidate_selection():
    fixed = settings.resolve_model_source("section:sn-compose")
    assert fixed.source_id == "section:sn-compose"
    assert fixed.model == settings.get_model("sn-compose")
    assert fixed.endpoint_class == "local-free"

    review_models = settings.get_model_source_models("sn-review:names")
    assert "local/deepseek-v4.1-flash" in review_models
    assert any(model.startswith("openrouter/") for model in review_models)
    with pytest.raises(ValueError, match="requires an explicit"):
        settings.resolve_model_source("sn-review:names")
    with pytest.raises(ValueError, match="outside source"):
        settings.resolve_model_source(
            "sn-review:names", candidate_model="openrouter/unregistered/model"
        )


def test_local_reviewer_source_binds_its_own_endpoint_contract():
    resolved = settings.resolve_model_source(
        "sn-review:names", candidate_model="local/deepseek-v4.1-flash"
    )

    assert resolved.api_key_env == "AMBIX_API_KEY"
    assert resolved.api_base
    assert resolved.endpoint_class == "local-free"


class TestGraphSettings:
    """Tests for graph (Neo4j) settings accessors."""

    def test_get_graph_uri_default(self, monkeypatch):
        """get_graph_uri returns pyproject value or default."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.delenv("NEO4J_URI", raising=False)
        result = settings.get_graph_uri()
        assert isinstance(result, str)
        assert result.startswith("bolt://")

    def test_get_graph_uri_env_override(self, monkeypatch):
        """NEO4J_URI env var overrides pyproject.toml."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.setenv("NEO4J_URI", "bolt://remote-host:7687")
        result = settings.get_graph_uri()
        assert result == "bolt://remote-host:7687"

    def test_get_graph_username_default(self, monkeypatch):
        """get_graph_username returns pyproject value or default."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.delenv("NEO4J_USERNAME", raising=False)
        result = settings.get_graph_username()
        assert isinstance(result, str)
        assert result == "neo4j"

    def test_get_graph_username_env_override(self, monkeypatch):
        """NEO4J_USERNAME env var overrides pyproject.toml."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.setenv("NEO4J_USERNAME", "custom-user")
        result = settings.get_graph_username()
        assert result == "custom-user"

    def test_get_graph_password_default(self, monkeypatch):
        """get_graph_password returns pyproject value or default."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
        result = settings.get_graph_password()
        assert isinstance(result, str)
        assert result == "iter-codex"

    def test_get_graph_password_env_override(self, monkeypatch):
        """NEO4J_PASSWORD env var overrides pyproject.toml."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.setenv("NEO4J_PASSWORD", "secret-pw")
        result = settings.get_graph_password()
        assert result == "secret-pw"

    def test_graph_settings_from_pyproject(self, monkeypatch):
        """Graph settings are read from pyproject.toml [tool.iter-codex.graph]."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.delenv("NEO4J_URI", raising=False)
        monkeypatch.delenv("NEO4J_USERNAME", raising=False)
        monkeypatch.delenv("NEO4J_PASSWORD", raising=False)

        # These should resolve from pyproject.toml which has the graph section
        uri = settings.get_graph_uri()
        username = settings.get_graph_username()
        password = settings.get_graph_password()

        assert "bolt://" in uri
        assert username == "neo4j"
        assert password == "iter-codex"

    def test_get_graph_name_default(self, monkeypatch):
        """get_graph_name returns active graph name."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.delenv("ITER_CODEX_GRAPH", raising=False)
        name = settings.get_graph_name()
        # In CI/local environments without an initialized graph symlink,
        # get_active_graph_name() returns "uninitialized".
        assert name in {"codex", "uninitialized"}

    def test_get_graph_profile_returns_profile(self, monkeypatch):
        """get_graph_profile returns a Neo4jProfile object."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.delenv("ITER_CODEX_GRAPH", raising=False)
        monkeypatch.delenv("NEO4J_URI", raising=False)
        monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
        profile = settings.get_graph_profile()
        assert profile.name in {"codex", "uninitialized"}
        assert profile.bolt_port == 7687


class TestDiscoveryFunctionSeats:
    """Discovery reads one model seat per function.

    The four text/vision seats and IDS mapping run on the local lane through
    the ambix router. Cluster labelling keeps the OpenRouter model — its
    labelling call is the ``dd-enrichment`` seat's, and this seat is only the
    label-cache match key and provenance — and the two Jev seats
    (discovery-relevance, mapping-candidates) stay on the OpenRouter decisions
    endpoint.
    """

    DISCOVERY_SEATS = (
        "discovery-triage",
        "discovery-score",
        "discovery-describe",
        "discovery-vision",
        "ids-mapping",
    )

    def test_seats_resolve_configured_models(self, monkeypatch):
        """Each seat resolves the model configured in pyproject.toml."""
        settings._load_pyproject_settings.cache_clear()

        for seat in self.DISCOVERY_SEATS:
            monkeypatch.delenv(settings._MODEL_ENV_VARS[seat], raising=False)
            assert settings.get_model(seat) == "local/deepseek-v4.1-flash"

    def test_seats_honour_environment_override(self, monkeypatch):
        """A seat's model is overridable through its environment variable."""
        settings._load_pyproject_settings.cache_clear()

        monkeypatch.setenv(
            "ITER_CODEX_DISCOVERY_SCORE_MODEL", "openrouter/test/score-model"
        )
        assert settings.get_model("discovery-score") == "openrouter/test/score-model"

    def test_standard_name_judge_seat_resolves_the_pinned_jev_model(self):
        """The standard-name judge seat resolves its configured model.

        Its own seat so the standard-names stage's model changes independently
        of the discovery and mapping seats; it pins the same Jev version they
        do, through the decisions endpoint rather than the chat-routing path.
        """
        settings._load_pyproject_settings.cache_clear()

        assert settings.get_model("sn-judge") == "typesafe/jev-1.14"

    def test_discovery_seats_register_local_endpoint(self):
        """The discovery seats bind their model to the ambix-local route."""
        settings._load_pyproject_settings.cache_clear()
        settings.register_model_endpoints()

        route_api_base = settings._get_section("model-routes")["ambix-local"][
            "api-base"
        ]
        for seat in self.DISCOVERY_SEATS:
            config = settings.get_model_config(seat)
            assert config["api_base"] == route_api_base, (
                f"{seat} is not routed to ambix-local"
            )
            assert config["api_key_env"] == "AMBIX_API_KEY"

            model = settings.get_model(seat)
            endpoint = settings.get_model_endpoint(model)
            assert endpoint is not None, f"{seat} registered no endpoint"
            assert endpoint["api_base"] == route_api_base
            assert endpoint["endpoint_class"] == "local-free"

    def test_provider_override_leaves_the_local_route(self, monkeypatch):
        """A seat moved to another provider drops its local route, key and class.

        The seat's route serves the model it names; an ``openrouter/`` model
        sent there is unknown to the router and refused with its key, and a
        ``local-free`` class would book the paid call as free.
        """
        settings._load_pyproject_settings.cache_clear()
        moved = "openrouter/deepseek/deepseek-v4.1-flash"
        monkeypatch.setenv("ITER_CODEX_IDS_MAPPING_MODEL", moved)
        monkeypatch.delenv("ITER_CODEX_IDS_MAPPING_API_BASE", raising=False)
        monkeypatch.setattr(settings, "_MODEL_ENDPOINTS", {})

        config = settings.get_model_config("ids-mapping")
        assert config == {
            "model": moved,
            "api_base": None,
            "api_key_env": None,
            "endpoint_class": None,
        }

        settings.register_model_endpoints()
        assert settings.get_model_endpoint(moved) is None

        source = settings.resolve_model_source("section:ids-mapping")
        assert source.api_base is None
        assert source.endpoint_class is None

    def test_same_provider_override_keeps_the_local_route(self, monkeypatch):
        """Another model on the same local provider stays on the seat's route."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.setenv("ITER_CODEX_IDS_MAPPING_MODEL", "local/another-model")
        monkeypatch.delenv("ITER_CODEX_IDS_MAPPING_API_BASE", raising=False)

        route_api_base = settings._get_section("model-routes")["ambix-local"][
            "api-base"
        ]
        config = settings.get_model_config("ids-mapping")
        assert config["api_base"] == route_api_base
        assert config["api_key_env"] == "AMBIX_API_KEY"
        assert config["endpoint_class"] == "local-free"

    def test_explicit_api_base_routes_a_moved_seat(self, monkeypatch):
        """An explicit API-base variable still names the endpoint for a moved seat."""
        settings._load_pyproject_settings.cache_clear()
        monkeypatch.setenv(
            "ITER_CODEX_IDS_MAPPING_MODEL", "openrouter/deepseek/deepseek-v4.1-flash"
        )
        monkeypatch.setenv(
            "ITER_CODEX_IDS_MAPPING_API_BASE", "http://router.example.test/v1"
        )

        config = settings.get_model_config("ids-mapping")
        assert config["api_base"] == "http://router.example.test/v1"
        assert config["api_key_env"] is None
        assert config["endpoint_class"] is None

    def test_ids_mapping_carries_high_reasoning_effort(self):
        """IDS mapping raises reasoning effort for the escalated choice."""
        settings._load_pyproject_settings.cache_clear()
        assert settings.get_reasoning_effort("ids-mapping") == "high"

    def test_cluster_labels_keeps_openrouter_seat(self):
        """Cluster labelling stays on the OpenRouter model.

        Its labelling call is the ``dd-enrichment`` seat's, and this seat is
        read only as the label-cache match key and provenance, so moving it
        local would miss the whole label cache on the next DD build.
        """
        settings._load_pyproject_settings.cache_clear()
        settings.register_model_endpoints()

        model = settings.get_model("cluster-labels")
        assert model == "openrouter/openai/gpt-6.1-sol"
        assert settings.get_model_endpoint(model) is None


class TestMapRunModelSeat:
    """The map run command's start-up model check probes the seat it calls.

    ``imas map run``'s LLM calls go through the ``ids-mapping`` seat, so its
    service monitor must probe that seat, not the unrelated ``reasoning``
    seat.
    """

    def test_map_run_model_check_names_ids_mapping(self, monkeypatch):
        from unittest.mock import MagicMock

        import iter_codex.cli.discover.common as common
        import iter_codex.cli.map as map_mod
        import iter_codex.discovery.base.facility as facility_mod
        import iter_codex.ids.progress as progress_mod

        captured: dict[str, object] = {}

        monkeypatch.setattr(
            facility_mod,
            "get_facility",
            lambda name: {"id": name, "wiki_sites": []},
        )
        monkeypatch.setattr(progress_mod, "MappingProgressDisplay", MagicMock())

        def _fake_run_discovery(config, async_main):
            captured["model_section"] = config.model_section
            captured["check_model"] = config.check_model
            return {}

        monkeypatch.setattr(common, "run_discovery", _fake_run_discovery)

        results = map_mod._run_rich_mode(
            facility="test",
            ids_names=["equilibrium"],
            targets=[{"ids_name": "equilibrium"}],
            model=None,
            dd_version=None,
            cost_limit=0.0,
            dry_run=True,
            clear=False,
            deadline=None,
            verbose=False,
            console=None,
            log_print=lambda *a, **k: None,
        )

        assert captured["check_model"] is True
        assert captured["model_section"] == "ids-mapping"
        assert results == []


class TestIdsMappingReasoningEffortForwarding:
    """The ids-mapping seat's reasoning effort reaches the LLM call layer.

    The seat's ``reasoning-effort`` is inert unless the mapping helpers pass
    it: the call layer only sets the field when a caller supplies it.
    """

    def test_acall_llm_forwards_seat_effort(self, monkeypatch):
        import asyncio

        import iter_codex.discovery.base.llm as llm_mod
        import iter_codex.ids.mapping as mapping

        captured: dict[str, object] = {}

        async def _fake(model, messages, response_model, **kwargs):
            captured["model"] = model
            captured["reasoning_effort"] = kwargs.get("reasoning_effort")
            return ("ok", 0.0, 0)

        monkeypatch.setattr(llm_mod, "acall_llm_structured", _fake)

        result = asyncio.run(
            mapping._acall_llm([{"role": "user", "content": "x"}], object)
        )

        assert result == "ok"
        assert captured["reasoning_effort"] == "high"

    def test_call_llm_forwards_seat_effort(self, monkeypatch):
        import iter_codex.discovery.base.llm as llm_mod
        import iter_codex.ids.mapping as mapping

        captured: dict[str, object] = {}

        def _fake(model, messages, response_model, **kwargs):
            captured["model"] = model
            captured["reasoning_effort"] = kwargs.get("reasoning_effort")
            return ("ok", 0.0, 0)

        monkeypatch.setattr(llm_mod, "call_llm_structured", _fake)

        result = mapping._call_llm([{"role": "user", "content": "x"}], object)

        assert result == "ok"
        assert captured["reasoning_effort"] == "high"


def test_fallback_slate_names_current_priced_models():
    """Benchmark defaults contain only the configured OpenAI tiers."""
    defaults = settings._SN_BENCHMARK_DEFAULTS
    slate = [
        *defaults["compose-models"],
        *defaults["candidate-models"],
        defaults["reviewer-model"],
        *defaults["reviewer-models"],
    ]
    assert not any(name.split("/")[-1].startswith("gpt-5.") for name in slate)
    assert any("gpt-6.1-terra" in name for name in slate)
    terra = settings.get_openrouter_pricing("openrouter/openai/gpt-6.1-terra")
    assert terra["prompt"] > 0
    assert terra["completion"] > 0
