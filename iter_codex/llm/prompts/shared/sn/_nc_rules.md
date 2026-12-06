### Naming Consistency

Rules version: {{ composition_rules_version }}

{% for rule in composition_rules %}
**{{ rule.id }} {{ rule.title }}{% if rule.severity == 'hard' %} — HARD PROHIBITION{% endif %}.** {{ rule.rule | trim }}
{% if rule.examples_good %}
✓ Good: {% for ex in rule.examples_good %}`{{ ex }}`{% if not loop.last %}, {% endif %}{% endfor %}
{% endif %}
{% if rule.examples_bad %}
✗ Bad: {% for ex in rule.examples_bad %}`{{ ex }}`{% if not loop.last %}, {% endif %}{% endfor %}
{% endif %}

{% endfor %}
{% if composition_edge_case_rulings %}
### Settled edge-case rulings

These rulings are part of the naming rules and are binding. Apply the one whose
case matches a quantity's definition.

{% for ruling in composition_edge_case_rulings %}
- **{{ ruling.rule }}** (settled {{ ruling.date }}, incumbent `{{ ruling.example }}`): {{ ruling.ruling | trim }}
{% endfor %}
{% endif %}