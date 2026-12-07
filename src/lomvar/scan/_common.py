"""Shared helpers for the static scanner (no source text is ever kept beyond model ids)."""

from __future__ import annotations

import re
from collections.abc import Sequence

SKIP_DIRS = frozenset(
    {
        "node_modules",
        ".git",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        # extras beyond the contract: vendored or generated trees that are never the user's code
        "site-packages",
        ".tox",
        ".next",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
    }
)
MAX_FILE_BYTES = 1_000_000
LANGUAGES = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
}

# Parameter names that cap output length (snake and camel case).
MAX_TOKEN_KEYS = (
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "maxOutputTokens",
    "maxTokens",
    "maxCompletionTokens",
)

_MODEL_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@\-]{0,99}$")

# (attribute-name suffix, provider, canonical api). Longest suffixes first.
API_SUFFIXES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (("messages", "batches", "create"), "anthropic", "messages.batches.create"),
    (("chat", "completions", "create"), "openai", "chat.completions.create"),
    (("models", "generate_content"), "google", "models.generate_content"),
    (("models", "generateContent"), "google", "models.generate_content"),
    (("messages", "create"), "anthropic", "messages.create"),
    (("messages", "stream"), "anthropic", "messages.stream"),
    (("responses", "create"), "openai", "responses.create"),
    (("batches", "create"), "openai", "batches.create"),
    (("generate_content",), "google", "generate_content"),
    (("generateContent",), "google", "generate_content"),
)

_GOOGLE_HINTS = ("google", "genai", "gemini", "vertexai")


def clean_model(value: object) -> str | None:
    """Return ``value`` only if it looks like a model id (no spaces, short); else None.

    This also guarantees that a misparsed argument can never leak prompt text.
    """
    if isinstance(value, str) and _MODEL_OK.match(value):
        return value
    return None


# Loops whose header names a retry: the call repeats only on failure, so it is not one call
# per item and must not get the in-loop flag (most in-loop flags in a 30-repo study were these).
# Prompt-caching markers: Anthropic SDK (cache_control) and the AI SDK's providerOptions
# (cacheControl). Not "Cache-Control": that is an HTTP header and says nothing about prompts.
CACHE_MARKERS = ("cache_control", "cacheControl")


def has_cache_marker(text: str) -> bool:
    """True if the source text sets up Anthropic prompt caching in a form we recognize."""
    return any(marker in text for marker in CACHE_MARKERS)


RETRY_RE = re.compile(r"retr(?:y|ies|ying)|attempt|tries|backoff", re.IGNORECASE)


def match_api(names: Sequence[str]) -> tuple[str, str] | None:
    """Match the tail of an attribute chain to a known (provider, api)."""
    for suffix, provider, api in API_SUFFIXES:
        if len(names) >= len(suffix) and tuple(names[-len(suffix) :]) == suffix:
            return provider, api
    return None


def passes_guard(provider: str, api: str, lower_text: str, has_model_kw: bool) -> bool:
    """Reduce false positives: generic method names need a provider hint in the file."""
    if provider == "anthropic":
        return "anthropic" in lower_text or has_model_kw
    if provider == "openai":
        if api == "chat.completions.create":
            return True
        if api == "responses.create":
            return "openai" in lower_text or has_model_kw
        return "openai" in lower_text
    if provider == "google":
        return any(h in lower_text for h in _GOOGLE_HINTS)
    return True


def build_flags(
    provider: str,
    api: str,
    *,
    in_loop: bool,
    has_max_tokens: bool,
    stream: bool,
    file_has_cache_control: bool,
) -> list[str]:
    """Flags that do not need pricing (``large-model`` is added by the caller)."""
    is_batch = api.endswith("batches.create")
    flags: list[str] = []
    if in_loop:
        flags.append("in-loop")
    if provider in ("openai", "litellm") and not is_batch and not has_max_tokens:
        flags.append("no-max-tokens")
    if provider == "anthropic" and not is_batch and not file_has_cache_control:
        flags.append("no-cache-control")
    if stream or api == "messages.stream":
        flags.append("streaming")
    if is_batch:
        flags.append("uses-batch")
    return flags
