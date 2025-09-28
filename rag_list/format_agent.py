# format_agent.py
import json, os
from pathlib import Path
from jinja2 import Template

TEMPLATE = """
# {{title or doc_id}}

**Source file:** {{source}}

**Domain classification:** {{domain|tojson}}

---

## Research Summary (原文)
{{ summary.get("research_summary") or "N/A" }}

## Methods (原文)
{{ summary.get("methods") or "N/A" }}

## Innovations / Contributions (原文)
{% for it in summary.get("innovations") or [] %}
- {{ it }}
{% endfor %}

## Key Results
{% for r in summary.get("key_results") or [] %}
- {{ r }}
{% endfor %}

## Limitations
{% for l in summary.get("limitations") or [] %}
- {{ l }}
{% endfor %}

---

## 翻译（中文）
### Research Summary（译）
{{ translation.get("research_summary") or "N/A" }}

### Methods（译）
{{ translation.get("methods") or "N/A" }}

### Innovations（译）
{% for it in translation.get("innovations") or [] %}
- {{ it }}
{% endfor %}

---

## Evidence (sample)
{% if summary.get("evidence_map") %}
{% for field, items in summary.get("evidence_map").items() %}
### {{ field }}
{% for e in items %}
- Page {{ e.page }} — "{{ e.snippet }}" (chunk: {{ e.chunk_id }})
{% endfor %}
{% endfor %}
{% endif %}

## Raw agents output (JSON)


tpl = Template(TEMPLATE)
print(tpl)