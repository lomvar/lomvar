"""Adapter for raw OpenAI exchanges (Chat Completions or Responses API) in an envelope."""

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

_SYSTEM_ROLES = ("system", "developer")


def _split_system(request: dict[str, Any]) -> tuple[Any, Any]:
    """Return ``(system, messages)``: leading system/developer messages become the system."""
    system = request.get("system")
    if system is None:
        system = request.get("instructions")
    messages = request.get("messages")
    if messages is None:
        messages = request.get("input")
    if messages is None:
        messages = request.get("prompt")
    if system is None and isinstance(messages, list):
        lead: list[Any] = []
        rest = list(messages)
        while rest and isinstance(rest[0], dict) and rest[0].get("role") in _SYSTEM_ROLES:
            lead.append(rest.pop(0).get("content"))
        if lead:
            system = lead
            messages = rest
    return system, messages


def row_to_call(row: dict[str, Any]) -> LLMCall:
    """Convert an OpenAI envelope row to an LLMCall.

    Total input = prompt_tokens (or input_tokens); cached tokens are already included in it,
    so cache_read = cached_tokens and cache_write = 0.
    """
    if not isinstance(row, dict):
        raise RowError("row is not an object")
    request = row.get("request") if isinstance(row.get("request"), dict) else {}
    response = row.get("response") if isinstance(row.get("response"), dict) else {}
    timestamp = parse_timestamp(row.get("timestamp"))
    model = request.get("model") or response.get("model") or row.get("model")
    if not model or not isinstance(model, str):
        raise RowError("missing model")
    is_error = row.get("status") == "error" or isinstance(response.get("error"), dict)
    usage = response.get("usage")
    if not isinstance(usage, dict):
        if not is_error:
            raise RowError("response has no usage")
        usage = {}
    if "prompt_tokens" in usage or "completion_tokens" in usage:
        input_tokens = to_int(usage.get("prompt_tokens")) or 0
        output_tokens = to_int(usage.get("completion_tokens")) or 0
        details = usage.get("prompt_tokens_details")
    else:
        input_tokens = to_int(usage.get("input_tokens")) or 0
        output_tokens = to_int(usage.get("output_tokens")) or 0
        details = usage.get("input_tokens_details")
    cached = to_int(details.get("cached_tokens")) if isinstance(details, dict) else 0
    system, messages = _split_system(request)
    max_tokens = request.get("max_tokens")
    for key in ("max_completion_tokens", "max_output_tokens"):
        if max_tokens is None:
            max_tokens = request.get(key)
    envelope = dict(row)
    if envelope.get("id") in (None, ""):
        envelope["id"] = response.get("id")
    return build_call(
        row=envelope,
        provider="openai",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached or 0,
        cache_write_tokens=0,
        timestamp=timestamp,
        system=system,
        tools=request.get("tools"),
        messages=messages,
        temperature=to_float(request.get("temperature")),
        max_tokens=to_int(max_tokens, None),
        stream=to_bool(request.get("stream")),
        status="error" if is_error else str(row.get("status") or "ok").lower(),
    )
