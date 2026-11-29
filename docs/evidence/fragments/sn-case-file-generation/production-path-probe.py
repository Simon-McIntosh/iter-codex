"""Probe the production receipt path for a derived parent.

Run twice, once against the revision that lacks the repair and once against the
tree that carries it. The context is the one record_stage_receipt receives: an
item that binds no DD source, whose only text sits on its child name.
"""

import os

from iter_codex.standard_names import context_receipt as cr

TREE = os.environ.get("PROBE_TREE", "?")
print(f"# tree {TREE}")

CHILD_SOURCE = {
    "id": "dd:equilibrium/time_slice/profiles_1d/elongation",
    "exists": True,
    "text": "Elongation of the flux surface.",
    "unit": "1",
    "coordinates": [],
    "enclosing": {
        "status": "ok",
        "statement": "1 enclosing statement(s)",
        "statements": [{"path": "equilibrium", "text": "Equilibrium IDS."}],
    },
}
CHILD = {"name": "inner_elongation", "sources": [CHILD_SOURCE]}

derived = {
    "item": {
        "id": "elongation_of_flux_surface",
        "name": "elongation_of_flux_surface",
        "kind": "scalar",
        "derived_children": [CHILD],
    },
}
plain = {
    "item": {
        "id": "elongation",
        "name": "elongation",
        "dd_description": "Elongation of the flux surface.",
        "source_paths": ["dd:equilibrium/time_slice/profiles_1d/elongation"],
    },
    "anc": [{"path": "equilibrium", "text": "Equilibrium IDS."}],
}
empty = {"item": {"id": "nothing", "name": "nothing"}}

for label, context in (("derived", derived), ("plain", plain), ("empty", empty)):
    content = cr.content_from_prompt_context(context, name=context["item"]["id"])
    receipt = cr.receipt_from_content("documentation", content["target"]["id"], content)
    members = (content.get("children") or {}).get("members") or []
    print(
        f"{label}: sources={len(content['sources'])} "
        f"child_sources={len(cr.child_sources(content))} "
        f"members_carry_sources={[bool(m.get('sources')) for m in members if isinstance(m, dict)]} "
        f"source_text={receipt.channels['source_text'].present} "
        f"enclosing={receipt.channels['enclosing_structure_text'].present} "
        f"missing={receipt.missing} "
        f"reason={receipt.channels['source_text'].reason!r}"
    )

# The prompt path: a stage context built from a case file whose child holds text.
context = cr._name_context(
    {
        "target": {
            "id": "elongation_of_flux_surface",
            "name": "elongation_of_flux_surface",
        },
        "sources": [],
        "children": {"status": "members", "members": [CHILD]},
        "anc": [{"path": "equilibrium", "text": "Equilibrium IDS."}],
        "family": {"status": "none", "members": []},
        "siblings": {"status": "none", "members": []},
        "assigned": {"status": "none", "members": []},
        "gram": {},
        "categories": [],
    }
)
content = cr.content_from_prompt_context(context, name="elongation_of_flux_surface")
prompt = cr.render_stage_prompt("documentation", content)
print(f"prompt_names_child: {'inner_elongation' in prompt}")
print(f"prompt_carries_child_text: {'Elongation of the flux surface.' in prompt}")
print(f"prompt_carries_enclosing: {'Equilibrium IDS.' in prompt}")
