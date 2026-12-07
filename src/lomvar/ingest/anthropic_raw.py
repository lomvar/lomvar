"""Adapter for raw Anthropic Messages API exchanges wrapped in a small envelope."""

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


def _cache_creation(usage: dict[str, Any]) -> int:
    value = usage.get("cache_creation_input_tokens")
    if value is None and isinstance(usage.get("cache_creation"), dict):
        return sum(to_int(v) or 0 for v in usage["cache_creation"].values())
    return to_int(value) or 0


def row_to_call(row: dict[str, Any]) -> LLMCall:
    """Convert ``{"timestamp", "call_site"?, "request", "response"}`` to an LLMCall.

    Total input = input_tokens + cache_creation_input_tokens + cache_read_input_tokens;
    cache_write = cache_creation; cache_read = cache_read.
    """
    if not isinstance(row, dict):
        raise RowError("row is not an object")
    request = row.get("request") if isinstance(row.get("request"), dict) else {}
    response = row.get("response") if isinstance(row.get("response"), dict) else {}
    timestamp = parse_timestamp(row.get("timestamp"))
    model = request.get("model") or response.get("model") or row.get("model")
    if not model or not isinstance(model, str):
        raise RowError("missing model")
    is_error = row.get("status") == "error" or response.get("type") == "error"
    usage = response.get("usage")
    if not isinstance(usage, dict):
        if not is_error:
            raise RowError("response has no usage")
        usage = {}
    uncached = to_int(usage.get("input_tokens")) or 0
    write = _cache_creation(usage)
    read = to_int(usage.get("cache_read_input_tokens")) or 0
    envelope = dict(row)
    if envelope.get("id") in (None, ""):
        envelope["id"] = response.get("id")
    return build_call(
        row=envelope,
        provider="anthropic",
        model=model,
        input_tokens=uncached + write + read,
        output_tokens=to_int(usage.get("output_tokens")) or 0,
        cache_read_tokens=read,
        cache_write_tokens=write,
        timestamp=timestamp,
        system=request.get("system"),
        tools=request.get("tools"),
        messages=request.get("messages"),
        temperature=to_float(request.get("temperature")),
        max_tokens=to_int(request.get("max_tokens"), None),
        stream=to_bool(request.get("stream")),
        status="error" if is_error else str(row.get("status") or "ok").lower(),
    )
