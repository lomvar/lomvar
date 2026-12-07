"""JSON output."""

from __future__ import annotations

import json

from lomvar.schema import AuditResult


def to_json(result: AuditResult) -> str:
    """Serialize the audit result as indented JSON."""
    return json.dumps(result.to_dict(), indent=2)
