"""A refinement is shown the rules its first draft was written with.

The documentation stage renders the house style and the description rules into
its system prompt, and so must the refine stage: a description judged against
those rules is otherwise repaired without them. Both stages read one versioned
file, so the version lines they render must be the same ones.

No LLM call and no graph read: the budget reserve returns no lease, so the
worker stops once it has rendered its prompts and written its record.
"""

from __future__ import annotations

import asyncio

from iter_codex.standard_names import prose_policy

_VERSION_PREFIXES = ("House-style version:", "Description rules version:")


def _version_lines(text: str) -> list[str]:
    """The policy versions a rendered prompt names."""
    return [line for line in text.splitlines() if line.startswith(_VERSION_PREFIXES)]


def _expected_version_lines() -> list[str]:
    version = prose_policy.house_style_version()
    return [
        f"House-style version: {version}",
        f"Description rules version: {version}",
    ]


def _renders_both_rules(prompt: str) -> bool:
    """The check both stages must satisfy: both rules, at the live version."""
    return (
        prose_policy.house_style_rules_text() in prompt
        and prose_policy.description_rules_text() in prompt
        and _version_lines(prompt) == _expected_version_lines()
    )


class _NoLeaseBudget:
    """A budget that always reports itself exhausted."""

    run_id = "test-run"

    def reserve(self, *_args, **_kwargs):
        return None


class _NoGraph:
    def __enter__(self):
        raise RuntimeError("no graph in this test")

    def __exit__(self, *_exc):
        return False


class _Conventions:
    concepts: list = []
    notation: list = []
    templates: list = []


def _dependencies(name: str):
    """The entrypoint's dependency resolver, stubbed to pure functions."""
    if name == "_documentation_with_registry_form":
        return lambda _sn_id, documentation, _conventions: documentation
    if name == "_is_refine_docs_failure":
        return lambda _exc: False
    if name == "bind_attempt_exposure":
        return lambda *_a, **_k: None
    if name == "charge_billable_exception":
        return lambda *_a, **_k: None
    if name == "model_provider_exposure":
        return lambda *_a, **_k: 0.01
    if name == "normalize_description_text":
        return lambda text, *a, **k: text
    raise AssertionError(f"unexpected worker dependency: none matches {name!r}")


def test_generation_and_refine_render_the_same_rule_version() -> None:
    generation = prose_policy.documentation_system_prompt({})
    refine = prose_policy.refine_documentation_system_prompt({})

    assert _renders_both_rules(generation)
    assert _renders_both_rules(refine)
    assert _version_lines(generation) == _version_lines(refine)


def test_refine_worker_sends_the_rules_and_records_their_version(monkeypatch):
    """The worker's own path renders both rules and records their version.

    Reverting the worker to the bare ``sn/refine_docs_system`` template leaves
    the shared renderer uncalled and the record without a version, so this
    fails rather than passing on a prompt the worker never rendered.
    """
    import iter_codex.standard_names.context as sn_context
    from iter_codex.graph import client as graph_client
    from iter_codex.standard_names import context_receipt
    from iter_codex.standard_names.worker_tasks import worker_refine_docs

    monkeypatch.setattr(
        sn_context, "conventions_context_for", lambda _sn_id: _Conventions()
    )
    monkeypatch.setattr(sn_context, "fetch_sibling_family", lambda _sn_id: None)
    monkeypatch.setattr(sn_context, "locus_context_for", lambda _sn_id: None)
    monkeypatch.setattr(graph_client, "GraphClient", _NoGraph)

    rendered: list[str] = []
    real_renderer = prose_policy.refine_documentation_system_prompt

    def _record(context):
        prompt = real_renderer(context)
        rendered.append(prompt)
        return prompt

    monkeypatch.setattr(prose_policy, "refine_documentation_system_prompt", _record)

    receipts: list[dict] = []

    def _capture(stage, name, context, **kwargs):
        receipts.append({"stage": stage, "name": name, "kwargs": kwargs})
        return None

    monkeypatch.setattr(context_receipt, "record_stage_receipt", _capture)

    asyncio.run(
        worker_refine_docs.process_refine_docs_batch(
            _dependencies,
            batch=[
                {
                    "id": "volume_averaged_oxygen_density",
                    "claim_token": "t",
                    "description": "Number density of oxygen ions.",
                    "documentation": "The oxygen ion density.",
                    "kind": "scalar",
                    "unit": "m^-3",
                    "physics_domain": "core_profiles",
                    "docs_chain_length": 1,
                }
            ],
            mgr=_NoLeaseBudget(),
            stop_event=asyncio.Event(),
        )
    )

    assert rendered, "the worker rendered no system prompt through the rules renderer"
    assert _renders_both_rules(rendered[-1])

    assert receipts, "the refine stage wrote no record"
    record = receipts[-1]
    assert record["stage"] == "documentation"
    kwargs = record["kwargs"]
    assert kwargs["rules_version"] == prose_policy.house_style_version()
    assert prose_policy.house_style_rules_text() in kwargs["prompt_text"]
    assert prose_policy.description_rules_text() in kwargs["prompt_text"]


def test_a_refine_prompt_with_rules_withheld_fails_the_same_check(monkeypatch):
    """The control: withhold either rule, or move the version, and it goes red.

    Each arm rewrites the shared rules text the renderer appends and asserts
    the predicate the two tests above rely on now fails."""
    withheld = (
        "",
        prose_policy.house_style_rules_text(),
        prose_policy.description_rules_text(),
    )
    for rules in withheld:
        monkeypatch.setattr(
            prose_policy, "docs_stage_rules_text", lambda rules=rules: rules
        )
        assert not _renders_both_rules(
            prose_policy.refine_documentation_system_prompt({})
        ), f"a prompt carrying only {rules[:20]!r} passed the check"

    live_version = prose_policy.house_style_version()

    def _stale_rules() -> str:
        house = prose_policy.description_rules_text().replace(
            f"Description rules version: {live_version}",
            "Description rules version: 0.0",
        )
        return prose_policy.house_style_rules_text() + "\n\n" + house

    monkeypatch.setattr(prose_policy, "docs_stage_rules_text", _stale_rules)
    assert not _renders_both_rules(prose_policy.refine_documentation_system_prompt({}))
