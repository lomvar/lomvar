"""Adapter for Langfuse observation exports (API v1/v2 JSON, blob-storage JSONL, UI CSV).

Only GENERATION observations become calls; spans, events and other types return ``None``
(deliberately skipped, not a bad row). camelCase (API) and snake_case (blob export) field
names are both accepted.

Token convention: Langfuse stores usage keys *exclusively* (each token is counted once and
``total`` is the sum), e.g. an OpenAI call with 17,903 prompt tokens is stored as
``input=86, input_cached_tokens=17817``. Lomvar's ``input_tokens`` includes cache reads
and writes, so the input side is rebuilt as ``total - output`` when ``total`` is present,
otherwise as ``input`` plus every ``input_*`` and ``cache_*`` key.

``cost_usd`` is intentionally never set: Langfuse's own cost figures can come from a
different price table, and Lomvar prices every call from its packaged table so that all
formats are priced consistently.

Prompt and response text is hashed through ``build_call`` and dropped; ``output`` is never
read.
"""

from __future__ import annotations

import json
from typing import Any

from lomvar.ingest._common import (
    RowError,
    build_call,
    parse_timestamp,
    to_float,
    to_int,
)
from lomvar.ingest.openai_raw import _split_system
from lomvar.schema import LLMCall

# Call names that integrations assign by default; they say nothing about the call site.
_GENERIC_NAMES = {
    "openai-generation",
    "chatopenai",
    "chatanthropic",
    "litellm-completion",
    "anthropic-generation",
    "generation",
    "llm",
}
_MAX_TOKEN_KEYS = (
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "maxTokens",
    "maxOutputTokens",
    "maxCompletionTokens",
)
_REQUEST_KEYS = ("messages", "system", "instructions", "input", "prompt")


def _pick(row: dict[str, Any], *names: str) -> Any:
    """First value among ``names`` that is present and not an empty string/None."""
    for name in names:
        value = row.get(name)
        if value is not None and value != "":
            return value
    return None


def _as_dict(value: Any) -> dict[str, Any]:
    """An object, or a JSON string holding one; anything else gives ``{}``."""
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def _as_json(value: Any) -> Any:
    """Parse a JSON string cell (CSV exports); other values pass through."""
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def infer_provider(model: str) -> str:
    """Guess the provider from a model id (``provider/model`` prefixes are understood)."""
    lowered = model.lower()
    prefix, _, rest = lowered.rpartition("/")
    base = rest or lowered
    if prefix.split("/")[-1] == "anthropic":
        return "anthropic"
    if prefix.split("/")[-1] in ("openai", "azure"):
        return "openai"
    if prefix.split("/")[-1] in ("google", "gemini", "vertex_ai"):
        return "google"
    if base.startswith("claude") or "claude" in base:
        return "anthropic"
    if base.startswith(("gpt-", "o1", "o3", "o4", "chatgpt", "text-embedding", "davinci")):
        return "openai"
    if base.startswith("gemini"):
        return "google"
    return "other"


def _numeric_usage(details: dict[str, Any]) -> dict[str, int]:
    """Keep only numeric usage values (ints), dropping junk."""
    clean: dict[str, int] = {}
    for key, value in details.items():
        number = to_int(value, None)
        if number is not None:
            clean[str(key)] = number
    return clean


def _tokens(row: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """``(input, output, cache_read, cache_write)`` or ``None`` when the row has no usage."""
    details = _numeric_usage(_as_dict(_pick(row, "usageDetails", "usage_details")))
    if details:
        output = details.get("output", 0) + sum(
            v for k, v in details.items() if k.startswith("output_")
        )
        total = details.get("total")
        if total and total >= output:
            input_tokens = total - output
        else:
            input_tokens = details.get("input", 0) + sum(
                v for k, v in details.items() if k.startswith(("input_", "cache_"))
            )
        read = (
            details.get("input_cached_tokens", 0)
            + details.get("cache_read_input_tokens", 0)
            + details.get("input_cache_read", 0)
        )
        write = (
            details.get("cache_creation_input_tokens", 0)
            + details.get("input_cache_creation", 0)
            + details.get("input_cache_write_tokens", 0)
        )
        read = min(read, input_tokens)
        write = min(write, input_tokens - read)
        return input_tokens, output, read, write
    legacy = _as_dict(row.get("usage"))
    unit = str(legacy.get("unit") or "TOKENS").upper()
    if legacy and unit == "TOKENS":
        inp = to_int(legacy.get("input"), None)
        out = to_int(legacy.get("output"), None)
        if inp is not None or out is not None:
            return inp or 0, out or 0, 0, 0
    inp = to_int(_pick(row, "promptTokens", "prompt_tokens"), None)
    out = to_int(_pick(row, "completionTokens", "completion_tokens"), None)
    if inp is not None or out is not None:
        return inp or 0, out or 0, 0, 0
    return None


def _call_site(row: dict[str, Any]) -> str:
    """Name of the call, or the prompt/trace name when the name is an integration default."""
    name = _pick(row, "name")
    if name is not None and str(name).strip().lower() not in _GENERIC_NAMES:
        return str(name)
    for fallback in (
        _pick(row, "promptName", "prompt_name"),
        _pick(row, "traceName", "trace_name"),
        name,
    ):
        if fallback is not None:
            return str(fallback)
    return "unknown"


def _request_parts(value: Any) -> tuple[Any, Any, Any]:
    """``(system, tools, messages)`` from a Langfuse ``input`` (list, dict or string)."""
    if value is None or value == "":
        return None, None, None
    if isinstance(value, list):
        system, messages = _split_system({"messages": value})
        return system, None, messages
    if isinstance(value, dict):
        request = {k: value[k] for k in _REQUEST_KEYS if k in value}
        if not request:
            request = {"messages": value}  # opaque dict: still hashed, never stored
        system, messages = _split_system(request)
        return system, value.get("tools"), messages
    return None, None, value


def _latency_ms(row: dict[str, Any], start: Any) -> int | None:
    """Latency in ms: the ``latency`` field (seconds) or end minus start."""
    seconds = to_float(row.get("latency"))
    if seconds is not None:
        return max(0, int(seconds * 1000))
    end_raw = _pick(row, "endTime", "end_time")
    if end_raw is None:
        return None
    try:
        end = parse_timestamp(end_raw)
    except RowError:
        return None
    return max(0, int((end - start).total_seconds() * 1000))


def row_to_call(row: dict[str, Any]) -> LLMCall | None:
    """Convert a Langfuse observation to an LLMCall; ``None`` for non-generation rows."""
    if not isinstance(row, dict):
        raise RowError("row is not an object")
    kind = _pick(row, "type")
    if kind is not None and str(kind).strip().upper() != "GENERATION":
        return None
    model = _pick(row, "model", "providedModelName", "provided_model_name")
    if not model or not isinstance(model, str):
        raise RowError("missing model")
    is_error = str(row.get("level") or "").upper() == "ERROR"
    tokens = _tokens(row)
    if tokens is None:
        if not is_error:
            raise RowError("no usage")
        tokens = (0, 0, 0, 0)
    input_tokens, output_tokens, cache_read, cache_write = tokens

    timestamp = parse_timestamp(_pick(row, "startTime", "start_time", "createdAt", "timestamp"))
    params = _as_dict(_pick(row, "modelParameters", "model_parameters"))
    max_tokens = None
    for key in _MAX_TOKEN_KEYS:
        max_tokens = to_int(params.get(key), None)
        if max_tokens:
            break
    max_tokens = max_tokens or None
    system, tools, messages = _request_parts(_as_json(row.get("input")))

    envelope = {
        "id": _pick(row, "id"),
        "trace_id": _pick(row, "traceId", "trace_id"),
        "call_site": _call_site(row),
        "latency_ms": _latency_ms(row, timestamp),
        "metadata": _as_json(row.get("metadata")),
    }
    return build_call(
        row=envelope,
        provider=infer_provider(model),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        timestamp=timestamp,
        system=system,
        tools=tools,
        messages=messages,
        temperature=to_float(params.get("temperature")),
        max_tokens=max_tokens,
        stream=None,
        status="error" if is_error else "ok",
        extra_metadata={"source": "langfuse"},
    )
