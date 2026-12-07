"""Format auto-detection for ingest."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

FORMATS = ("lomvar", "csv", "anthropic-raw", "openai-raw", "langfuse", "openai-usage")

_LANGFUSE_USAGE_KEYS = ("usageDetails", "usage_details", "usage")
_LANGFUSE_CSV_ID = {"usage_details", "usagedetails", "trace_id", "traceid"}
_LANGFUSE_CSV_KIND = {"type", "start_time", "starttime"}
_OPENAI_USAGE_OBJECTS = ("page", "bucket", "organization.usage.completions.result")


def _is_envelope(obj: dict[str, Any]) -> bool:
    return isinstance(obj.get("request"), dict) or isinstance(obj.get("response"), dict)


def _is_langfuse(obj: dict[str, Any]) -> bool:
    """Langfuse observation: has a trace id, and a type or a usage block; no envelope."""
    if _is_envelope(obj):
        return False
    if not ("traceId" in obj or "trace_id" in obj):
        return False
    return "type" in obj or any(key in obj for key in _LANGFUSE_USAGE_KEYS)


def _is_openai_usage(obj: dict[str, Any]) -> bool:
    """OpenAI Usage API page, bucket or result."""
    if _is_envelope(obj):
        return False
    if obj.get("object") in _OPENAI_USAGE_OBJECTS:
        return True
    if isinstance(obj.get("results"), list) and "start_time" in obj:
        return True
    return "num_model_requests" in obj


def is_langfuse_header(columns: Iterable[str]) -> bool:
    """True when a CSV header looks like a Langfuse observations export."""
    names = {str(c).strip().lower() for c in columns}
    return bool(names & _LANGFUSE_CSV_ID) and bool(names & _LANGFUSE_CSV_KIND)


def sniff_object(obj: Any) -> str:
    """Guess the format of one decoded row."""
    if not isinstance(obj, dict):
        return "lomvar"
    if _is_envelope(obj):
        response = obj.get("response") if isinstance(obj.get("response"), dict) else {}
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        if (
            "prompt_tokens" in usage
            or "completion_tokens" in usage
            or "input_tokens_details" in usage
            or "prompt_tokens_details" in usage
            or response.get("object") in ("chat.completion", "response")
            or isinstance(response.get("choices"), list)
        ):
            return "openai-raw"
        return "anthropic-raw"
    if _is_langfuse(obj):
        return "langfuse"
    if _is_openai_usage(obj):
        return "openai-usage"
    return "lomvar"


def _decisive(obj: Any, guess: str) -> bool:
    """True when a decoded row shows its format beyond doubt (it has a usage block)."""
    if not isinstance(obj, dict):
        return False
    if guess == "langfuse":
        kind = str(obj.get("type") or "GENERATION").upper()
        has_usage = any(obj.get(key) for key in _LANGFUSE_USAGE_KEYS)
        return kind == "GENERATION" and has_usage
    if guess == "openai-usage":
        return True
    response = obj.get("response")
    if not isinstance(response, dict) and not isinstance(obj.get("request"), dict):
        return True  # a flat lomvar row
    return isinstance(response, dict) and isinstance(response.get("usage"), dict)


def sniff_rows(rows: Iterable[Any]) -> str:
    """Detect the format from the first decoded rows of a file.

    Uses the first row that shows its usage block, so a log that starts with an error row
    (no usage) or a Langfuse span is not mistaken for another format. Falls back to the
    first row.
    """
    first: str | None = None
    for obj in rows:
        guess = sniff_object(obj)
        if first is None:
            first = guess
        if _decisive(obj, guess):
            return guess
    return first or "lomvar"


def sniff_lines(lines: list[str]) -> str:
    """Detect the format from the first lines of a JSONL file."""
    decoded = []
    for line in lines:
        try:
            decoded.append(json.loads(line))
        except ValueError:
            continue
    return sniff_rows(decoded)


def sniff_first_line(first_line: str) -> str:
    """Detect the format from the first non-empty line of a file."""
    try:
        return sniff_object(json.loads(first_line))
    except ValueError:
        return "lomvar"
