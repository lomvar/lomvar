"""Adapter for CSV logs: same column names as the Lomvar schema."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator
from typing import Any

_JSON_COLUMNS = ("system", "tools", "messages")


def _maybe_json(value: Any) -> Any:
    """Cells holding JSON (tools/messages) are parsed; plain text stays text."""
    if isinstance(value, str) and value[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def iter_csv_rows(
    lines: Iterable[str], parse_all_json: bool = False
) -> Iterator[tuple[int, dict[str, Any] | Exception]]:
    """Yield ``(line_number, row)`` for each CSV record; ``metadata`` stays a JSON string.

    The Lomvar adapter converts each row; the ``metadata`` column is parsed by
    ``sanitize_metadata`` (it accepts a JSON string). With ``parse_all_json`` (Langfuse
    exports) every cell that starts with ``{`` or ``[`` is parsed instead.
    """
    reader = csv.DictReader(lines)
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(max(previous_limit, 1 << 30))  # cells may hold long prompts
    try:
        for row in reader:
            clean = {k: v for k, v in row.items() if k is not None}
            for key in clean if parse_all_json else _JSON_COLUMNS:
                if key in clean:
                    clean[key] = _maybe_json(clean[key])
            yield reader.line_num, clean
    except csv.Error as exc:
        yield reader.line_num, exc
    finally:
        csv.field_size_limit(previous_limit)
