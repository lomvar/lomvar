"""Shared helpers for ingest adapters: coercion, hashing and privacy scrubbing."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from datetime import datetime, timezone
from typing import Any

from lomvar.schema import LLMCall

# Keys whose values may hold prompt or response text. They are hashed (when they are
# part of the request) and then dropped; they are never stored on an LLMCall.
TEXT_KEYS = ("system", "tools", "messages", "prompt", "input", "instructions")
# Metadata keys that may hold text; removed from LLMCall.metadata.
METADATA_BLOCKLIST = {
    "system",
    "tools",
    "messages",
    "prompt",
    "input",
    "instructions",
    "request",
    "response",
    "output",
    "completion",
    "content",
    "text",
    "choices",
}
MAX_METADATA_STRING = 64
# Metadata keys whose name suggests a credential (matched per alphanumeric token of the key).
SECRET_KEY_TOKENS = {
    "key", "apikey", "secret", "password", "passwd", "pwd", "authorization", "auth",
    "cookie", "bearer", "credential", "credentials", "token", "jwt", "signature",
}
# Values that look like credentials, whatever the key is called.
_SECRET_VALUE = re.compile(
    r"(?i)(?:\bsk-[a-z0-9_-]{8,}|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[a-z0-9]{20,}|\bxox[abprs]-"
    r"|\bAIza[0-9a-z_-]{20,}|\bbearer\s|\beyJ[a-z0-9_-]{10,}\.)"
)
_KEY_SPLIT = re.compile(r"[^a-z0-9]+")


class RowError(ValueError):
    """A row that cannot be turned into an LLMCall (reported as a warning, then skipped)."""


def parse_timestamp(value: Any) -> datetime:
    """ISO 8601 (``Z`` allowed) or epoch seconds/milliseconds -> aware UTC datetime."""
    if value is None or value == "":
        raise RowError("missing timestamp")
    if isinstance(value, bool):
        raise RowError("bad timestamp")
    if isinstance(value, (int, float)) or (
        isinstance(value, str) and value.strip().replace(".", "", 1).isdigit()
    ):
        number = float(value)
        if number > 1e11:  # milliseconds
            number /= 1000.0
        try:
            return datetime.fromtimestamp(number, tz=timezone.utc)
        except (OverflowError, OSError, ValueError) as exc:
            raise RowError("bad timestamp") from exc
    text = str(value).strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise RowError(f"bad timestamp {str(value)[:30]!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def to_int(value: Any, default: int | None = 0) -> int | None:
    """Tolerant int: None, '' and junk give ``default``; floats and '12.0' are truncated."""
    if value is None or value == "" or isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(number) or math.isinf(number):
        return default
    return max(0, int(number))


def to_float(value: Any) -> float | None:
    """Tolerant float; ``None`` for missing or junk."""
    if value is None or value == "" or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def to_bool(value: Any) -> bool | None:
    """Tolerant bool; ``None`` for missing or unrecognized."""
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "t"):
        return True
    if text in ("false", "0", "no", "n", "f"):
        return False
    return None


def text_of(value: Any) -> str:
    """Plain text of a prompt field: a string, or the ``text`` of a list of blocks."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return ""


def _digest(payload: Any) -> str:
    blob = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()


def compute_hashes(
    *,
    model: str,
    system: Any = None,
    tools: Any = None,
    messages: Any = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(prefix_hash, prompt_hash)`` (first 16 hex chars of sha256 each).

    ``prefix_hash`` hashes system + tools JSON and is ``None`` when both are absent.
    ``prompt_hash`` hashes model, system, tools, messages, temperature and max_tokens and
    is ``None`` when the request carried no prompt content at all.
    """
    has_prefix = bool(system) or bool(tools)
    has_content = has_prefix or bool(messages)
    prefix_hash = _digest([system, tools])[:16] if has_prefix else None
    prompt_hash = None
    if has_content:
        prompt_hash = _digest([model, system, tools, messages, temperature, max_tokens])[:16]
    return prefix_hash, prompt_hash


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ``ceil(len(text) / 4)``."""
    return math.ceil(len(text) / 4)


def _secret_key(key: str) -> bool:
    return any(t in SECRET_KEY_TOKENS for t in _KEY_SPLIT.split(key.lower()) if t)


def sanitize_metadata(value: Any) -> dict[str, Any]:
    """Keep only label-like metadata: numbers, booleans, and short strings without spaces.

    Drops text-bearing keys (prompt, messages, ...), keys that name a credential (api_key,
    token, ...), values that look like a credential (sk-..., Bearer ...), and any string
    longer than 64 characters or containing whitespace, which may be free text.
    """
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else {}
        except ValueError:
            return {}
    if not isinstance(value, dict):
        return {}
    clean: dict[str, Any] = {}
    for key, item in value.items():
        key = str(key)
        if key.lower() in METADATA_BLOCKLIST or _secret_key(key):
            continue
        if isinstance(item, (bool, int, float)) or item is None:
            clean[key] = item
        elif (
            isinstance(item, str)
            and len(item) <= MAX_METADATA_STRING
            and not any(ch.isspace() for ch in item)
            and not _SECRET_VALUE.search(item)
        ):
            clean[key] = item
    return clean


def build_call(
    *,
    row: dict[str, Any],
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int,
    timestamp: datetime,
    system: Any,
    tools: Any,
    messages: Any,
    temperature: float | None,
    max_tokens: int | None,
    stream: bool | None,
    status: str,
    extra_metadata: dict[str, Any] | None = None,
) -> LLMCall:
    """Assemble an LLMCall from normalized pieces plus passthrough envelope fields.

    Hashes the prompt content, estimates prefix tokens when needed, then discards all text.
    """
    prefix_hash, prompt_hash = compute_hashes(
        model=model,
        system=system,
        tools=tools,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    metadata = sanitize_metadata(row.get("metadata"))
    if extra_metadata:
        metadata.update(extra_metadata)

    prefix_tokens = to_int(row.get("prefix_tokens"), None)
    system_text = text_of(system)
    if prefix_tokens is None and system_text:
        prefix_tokens = estimate_tokens(system_text)
        metadata["prefix_tokens_estimated"] = True
    prefix_hash = row.get("prefix_hash") or prefix_hash
    prompt_hash = row.get("prompt_hash") or prompt_hash

    step = to_int(row.get("step"), None)
    trace_id = row.get("trace_id")
    call_site = row.get("call_site")
    call_id = row.get("id")
    latency = to_int(row.get("latency_ms"), None)
    return LLMCall(
        timestamp=timestamp,
        provider=sys.intern(provider),
        model=sys.intern(model),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=min(cache_read_tokens, input_tokens),
        cache_write_tokens=cache_write_tokens,
        call_site=sys.intern(str(call_site)) if call_site not in (None, "") else "unknown",
        id=str(call_id) if call_id not in (None, "") else None,
        latency_ms=latency,
        status="error" if status == "error" else "ok",
        stream=stream,
        max_tokens=max_tokens,
        temperature=temperature,
        prefix_hash=str(prefix_hash) if prefix_hash else None,
        prefix_tokens=prefix_tokens,
        prompt_hash=str(prompt_hash) if prompt_hash else None,
        trace_id=sys.intern(str(trace_id)) if trace_id not in (None, "") else None,
        step=step,
        batch=bool(to_bool(row.get("batch"))),
        user_facing=to_bool(row.get("user_facing")),
        cost_usd=to_float(row.get("cost_usd")),
        metadata=metadata,
    )
