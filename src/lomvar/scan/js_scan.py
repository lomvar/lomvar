"""TypeScript / JavaScript call-site scanner (regex based, comments and strings masked)."""

from __future__ import annotations

from lomvar.schema import CodeCallSite

from ._regex import scan_regex


def scan_js_source(text: str, rel: str, language: str = "javascript") -> list[CodeCallSite]:
    """Return LLM call-sites in one .ts/.tsx/.js/.mjs/.cjs file.

    Loops are detected for ``for`` and ``while`` statements only (not ``.map``/``.forEach``).
    """
    return scan_regex(text, rel, language)
