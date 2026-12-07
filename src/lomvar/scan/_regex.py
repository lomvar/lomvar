"""Regex call-site finder, used for TypeScript/JavaScript and as the Python fallback."""

from __future__ import annotations

import bisect
import re

from lomvar.schema import CodeCallSite

from ._common import (
    MAX_TOKEN_KEYS,
    RETRY_RE,
    build_flags,
    clean_model,
    has_cache_marker,
    match_api,
    passes_guard,
)

_API_RE = re.compile(
    r"\.\s*(?P<api>(?:models\s*\.\s*)?(?:generate_content|generateContent)"
    r"|messages\s*\.\s*batches\s*\.\s*create"
    r"|messages\s*\.\s*(?:create|stream)"
    r"|chat\s*\.\s*completions\s*\.\s*create"
    r"|responses\s*\.\s*create"
    r"|batches\s*\.\s*create)\s*\("
)
_LITELLM_RE = re.compile(r"(?<![\w.$])(?P<mod>litellm\s*\.\s*)?(?P<fn>acompletion|completion)\s*\(")
_DEF_BEFORE = re.compile(r"(?:def|function|class)\s+$")
_FROM_LITELLM = re.compile(r"from\s+litellm\s+import[^\n]*\b(?:acompletion|completion)\b")
_MAX_RE = re.compile(r"(?<![\w$.])(?:" + "|".join(MAX_TOKEN_KEYS) + r")\b")
_SPREAD_RE = re.compile(r"(?:\*\*|\.\.\.)\s*[\w(]")
_STREAM_RE = re.compile(r"(?<![\w$.])stream\s*[:=]\s*(?:True|true)\b")
_LOOP_JS = re.compile(r"\b(?:for|while)\s*(?:await\s*)?\(")
_LOOP_PY = re.compile(r"^\s*(?:async\s+)?(?:for|while)\b.*:\s*$")
_DEF_PY = re.compile(r"^\s*(?:async\s+def|def|class)\b")


def mask_code(text: str, py: bool) -> str:
    """Blank out comments and string contents (same length, newlines kept)."""
    out = list(text)
    n = len(text)
    i = 0

    def blank(a: int, b: int) -> None:
        for k in range(a, min(b, n)):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if py and c == "#":
            j = text.find("\n", i)
            j = n if j == -1 else j
            blank(i, j)
            i = j
        elif not py and c == "/" and nxt == "/":
            j = text.find("\n", i)
            j = n if j == -1 else j
            blank(i, j)
            i = j
        elif not py and c == "/" and nxt == "*":
            j = text.find("*/", i + 2)
            j = n if j == -1 else j + 2
            blank(i, j)
            i = j
        elif c in "\"'" or (not py and c == "`"):
            if py and text.startswith(c * 3, i):
                j = text.find(c * 3, i + 3)
                j = n if j == -1 else j
                blank(i + 3, j)
                i = min(n, j + 3)
                continue
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == c:
                    break
                if text[j] == "\n" and c != "`":
                    break
                j += 1
            blank(i + 1, j)
            i = j + 1
        else:
            i += 1
    return "".join(out)


def match_close(masked: str, start: int, open_ch: str, close_ch: str) -> int:
    """Index of the bracket closing the one at ``start``; len(masked) if unbalanced."""
    depth = 0
    for k in range(start, len(masked)):
        ch = masked[k]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return k
    return len(masked)


def js_loop_ranges(masked: str) -> list[tuple[int, int]]:
    """Character ranges that are bodies of for/while statements."""
    ranges: list[tuple[int, int]] = []
    for m in _LOOP_JS.finditer(masked):
        p_end = match_close(masked, m.end() - 1, "(", ")")
        if RETRY_RE.search(masked[m.end() : p_end]):
            continue  # a retry loop repeats one call on failure; not one call per item
        k = p_end + 1
        while k < len(masked) and masked[k].isspace():
            k += 1
        if k >= len(masked):
            continue
        if masked[k] == "{":
            ranges.append((k, match_close(masked, k, "{", "}")))
        else:
            depth = 0
            e = k
            while e < len(masked):
                ch = masked[e]
                if ch in "({[":
                    depth += 1
                elif ch in ")}]":
                    depth -= 1
                    if depth < 0:
                        break
                elif ch == ";" and depth == 0:
                    break
                e += 1
            ranges.append((k, e))
    return ranges


def py_in_loop(lines: list[str], lineno: int) -> bool:
    """Indentation-based loop test for the Python regex fallback (1-based lineno)."""
    if not 1 <= lineno <= len(lines):
        return False
    threshold = len(lines[lineno - 1]) - len(lines[lineno - 1].lstrip())
    for idx in range(lineno - 2, -1, -1):
        line = lines[idx]
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        if indent >= threshold:
            continue
        if _DEF_PY.match(line):
            return False
        if _LOOP_PY.match(line):
            return True
        threshold = indent
        if indent == 0:
            break
    return False


def _consts(text: str, masked: str, py: bool) -> dict[str, str]:
    if py:
        rx = re.compile(r"(?m)^(?P<n>[A-Za-z_]\w*)\s*(?::[^=\n]+)?=\s*(?P<q>[\"'])")
    else:
        rx = re.compile(
            r"(?m)^(?:export\s+)?(?:const|let|var)\s+(?P<n>[A-Za-z_$][\w$]*)"
            r"\s*(?::[^=\n]+)?=\s*(?P<q>[\"'`])"
        )
    found: dict[str, str] = {}
    for m in rx.finditer(masked):
        end = masked.find(m.group("q"), m.end())
        nl = masked.find("\n", m.end())
        if end != -1 and (nl == -1 or end < nl):
            value = clean_model(text[m.end() : end])
            if value:
                found[m.group("n")] = value
    return found


def _find_model(masked_args: str, orig_args: str, consts: dict[str, str], py: bool) -> str | None:
    sep = "=" if py else ":"
    quoted = re.search(r"(?<![\w$.])model\s*" + sep + r"\s*(?P<q>[\"'`])", masked_args)
    if quoted:
        start = quoted.end()
        end = masked_args.find(quoted.group("q"), start)
        return clean_model(orig_args[start:end]) if end != -1 else None
    ident = re.search(
        r"(?<![\w$.])model\s*" + sep + r"\s*(?P<id>[A-Za-z_$][\w$]*)(?![\w$.(\[])", masked_args
    )
    if ident:
        return consts.get(ident.group("id"))
    if not py and re.search(r"[{,]\s*model\s*[,}]", masked_args):
        return consts.get("model")
    return None


def scan_regex(text: str, rel: str, language: str) -> list[CodeCallSite]:
    """Find LLM call-sites with regexes over comment- and string-masked source."""
    py = language == "python"
    masked = mask_code(text, py)
    lower = text.lower()
    has_cc = has_cache_marker(text)
    consts = _consts(text, masked, py)
    newlines = [i for i, ch in enumerate(text) if ch == "\n"]
    lines = masked.split("\n")
    loops = [] if py else js_loop_ranges(masked)
    has_from_litellm = py and bool(_FROM_LITELLM.search(masked))
    sites: list[CodeCallSite] = []

    def line_of(offset: int) -> int:
        return bisect.bisect_left(newlines, offset) + 1

    def add(provider: str, api: str, paren: int, end_offset: int) -> None:
        close = match_close(masked, paren, "(", ")")
        margs, oargs = masked[paren + 1 : close], text[paren + 1 : close]
        lineno = line_of(end_offset)
        in_loop = py_in_loop(lines, lineno) if py else any(a <= paren <= b for a, b in loops)
        has_max = bool(_MAX_RE.search(margs) or _SPREAD_RE.search(margs))
        flags = build_flags(
            provider,
            api,
            in_loop=in_loop,
            has_max_tokens=has_max,
            stream=bool(_STREAM_RE.search(margs)),
            file_has_cache_control=has_cc,
        )
        model = _find_model(margs, oargs, consts, py)
        sites.append(CodeCallSite(rel, lineno, language, provider, api, model, flags))

    for m in _API_RE.finditer(masked):
        api_raw = re.sub(r"\s+", "", m.group("api"))
        names = api_raw.split(".")
        hit = match_api(names)
        if hit is None:
            continue
        provider, api = hit
        close = match_close(masked, m.end() - 1, "(", ")")
        has_model = (
            _find_model(masked[m.end() : close], text[m.end() : close], consts, py) is not None
        )
        if not passes_guard(provider, api, lower, has_model):
            continue
        add(provider, api, m.end() - 1, m.end("api"))

    if py:
        for m in _LITELLM_RE.finditer(masked):
            if _DEF_BEFORE.search(masked[max(0, m.start() - 12) : m.start()]):
                continue
            if not m.group("mod") and not has_from_litellm:
                continue
            api = m.group("fn")
            add("litellm", api, m.end() - 1, m.end("fn"))

    sites.sort(key=lambda s: (s.line, s.api))
    return sites
