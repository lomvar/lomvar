"""Adapter for the native Lomvar JSONL format (one LLMCall per line, schema field names)."""

from __future__ import annotations

from typing import Any

from lomvar.ingest._common import (
    RowError,
    build_call,
    parse_timestamp,
    to_bool,
    to_float,
    to_int,
)
from lomvar.schema import LLMCall


def row_to_call(row: dict[str, Any]) -> LLMCall:
    """Convert one Lomvar-format row (already a dict) to an LLMCall."""
    if not isinstance(row, dict):
        raise RowError("row is not an object")
    timestamp = parse_timestamp(row.get("timestamp"))
    model = row.get("model")
    if not model or not isinstance(model, str):
        raise RowError("missing model")
    if row.get("input_tokens") in (None, "") and row.get("output_tokens") in (None, ""):
        raise RowError("missing token counts")
    input_tokens = to_int(row.get("input_tokens"))
    output_tokens = to_int(row.get("output_tokens"))
    assert input_tokens is not None and output_tokens is not None
    messages = row.get("messages")
    if messages is None:
        messages = row.get("prompt")
    if messages is None:
        messages = row.get("input")
    provider = str(row.get("provider") or "other")
    return build_call(
        row=row,
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=to_int(row.get("cache_read_tokens")) or 0,
        cache_write_tokens=to_int(row.get("cache_write_tokens")) or 0,
        timestamp=timestamp,
        system=row.get("system"),
        tools=row.get("tools"),
        messages=messages,
        temperature=to_float(row.get("temperature")),
        max_tokens=to_int(row.get("max_tokens"), None),
        stream=to_bool(row.get("stream")),
        status=str(row.get("status") or "ok").lower(),
    )


def parse_jsonl_line(obj: Any) -> LLMCall:
    """Convert one decoded JSON object."""
    return row_to_call(obj)
