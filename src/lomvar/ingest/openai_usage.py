"""Adapter for the OpenAI Usage API (``GET /v1/organization/usage/completions``) output.

One input row may be a page (``{"object": "page", "data": [buckets]}``), a bucket
(``{"object": "bucket", "start_time", "end_time", "results": [...]}``) or a single result
that carries its own ``start_time``/``end_time``. Each result becomes one *aggregated*
``LLMCall`` (``requests`` = ``num_model_requests``, ``bucket_seconds`` = bucket length).

Token convention: the API's ``input_tokens`` already includes cached and cache-write tokens
(docs example: 1000 = 400 cached + 100 cache-write + 500 uncached), which matches
Lomvar's convention, so no summing is needed.

Error handling for many-calls-per-row: ``row_to_call`` returns a list whose items are either
``LLMCall`` or an ``Exception`` (a ``RowError`` for that one result). The loader counts the
exceptions as bad rows and keeps every other result of the same bucket. A bucket whose
timestamps are unusable raises ``RowError`` for the whole bucket. Prompt text does not exist
in this export, so the hashes stay ``None``.
"""

from __future__ import annotations

from typing import Any

from lomvar.ingest._common import RowError, build_call, parse_timestamp, to_bool, to_int
from lomvar.schema import LLMCall

_MAX_LABEL = 32


def _call_site(result: dict[str, Any]) -> str:
    """``project:<id>[/key:<id>]``, ``key:<id>``, or ``all`` for ungrouped exports."""
    project = result.get("project_id")
    key = result.get("api_key_id")
    if project:
        return f"project:{project}" + (f"/key:{key}" if key else "")
    if key:
        return f"key:{key}"
    return "all"


def _cache_write(result: dict[str, Any]) -> int:
    """Cache-write tokens: the plain field, else the sum of the per-duration fields."""
    direct = to_int(result.get("input_cache_write_tokens"), None)
    if direct is not None:
        return direct
    return (to_int(result.get("input_cache_write_30m_tokens")) or 0) + (
        to_int(result.get("input_cache_write_12h_tokens")) or 0
    )


def _result_to_call(result: Any, start: Any, end: Any) -> LLMCall | None:
    """One result of a bucket -> aggregated call, or ``None`` when it is entirely empty."""
    if not isinstance(result, dict):
        raise RowError("result is not an object")
    timestamp = parse_timestamp(start)
    seconds = (to_int(end, None) or 0) - (to_int(start, None) or 0)
    if seconds <= 0:
        raise RowError("bucket end_time must be after start_time")
    requests = to_int(result.get("num_model_requests")) or 0
    input_tokens = to_int(result.get("input_tokens")) or 0
    output_tokens = to_int(result.get("output_tokens")) or 0
    if requests == 0 and input_tokens == 0 and output_tokens == 0:
        return None
    model = result.get("model")
    if not model or not isinstance(model, str):
        raise RowError("usage not grouped by model; export with group_by=model")
    cached = to_int(result.get("input_cached_tokens")) or 0
    write = _cache_write(result)
    cached = min(cached, input_tokens)
    write = min(write, input_tokens - cached)
    extra: dict[str, Any] = {"source": "openai-usage"}
    tier = result.get("service_tier")
    if isinstance(tier, str) and 0 < len(tier) <= _MAX_LABEL and not any(c.isspace() for c in tier):
        extra["service_tier"] = tier
    call = build_call(
        row={"call_site": _call_site(result), "batch": bool(to_bool(result.get("batch")))},
        provider="openai",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached,
        cache_write_tokens=write,
        timestamp=timestamp,
        system=None,
        tools=None,
        messages=None,
        temperature=None,
        max_tokens=None,
        stream=None,
        status="ok",
        extra_metadata=extra,
    )
    call.requests = requests
    call.bucket_seconds = seconds
    return call


def _bucket_items(bucket: dict[str, Any]) -> list[LLMCall | Exception]:
    """Calls (or per-result errors) for one bucket."""
    start, end = bucket.get("start_time"), bucket.get("end_time")
    items: list[LLMCall | Exception] = []
    for index, result in enumerate(bucket["results"], start=1):
        try:
            call = _result_to_call(result, start, end)
        except RowError as exc:
            items.append(RowError(f"result {index}: {exc}"))
            continue
        if call is not None:
            items.append(call)
    return items


def row_to_call(row: dict[str, Any]) -> list[LLMCall | Exception]:
    """Convert a page, bucket or single result to aggregated calls (see module docstring)."""
    if not isinstance(row, dict):
        raise RowError("row is not an object")
    if isinstance(row.get("data"), list):  # a page
        items: list[LLMCall | Exception] = []
        for bucket in row["data"]:
            if not isinstance(bucket, dict):
                items.append(RowError("bucket is not an object"))
            elif isinstance(bucket.get("results"), list):
                items.extend(_bucket_items(bucket))
            else:
                items.extend(row_to_call(bucket))
        return items
    if isinstance(row.get("results"), list):  # a bucket
        return _bucket_items(row)
    # a single result carrying its own time range
    try:
        call = _result_to_call(row, row.get("start_time"), row.get("end_time"))
    except RowError as exc:
        return [exc]
    return [call] if call is not None else []
