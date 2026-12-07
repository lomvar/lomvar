"""Read LLM usage logs in several formats and normalize them to ``LLMCall`` objects.

Prompt and response text is hashed and then dropped here; nothing downstream sees it.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from lomvar.ingest import (
    anthropic_raw,
    csv_format,
    langfuse,
    lomvar_format,
    openai_raw,
    openai_usage,
)
from lomvar.ingest._common import RowError
from lomvar.ingest.detect_format import FORMATS, is_langfuse_header, sniff_lines, sniff_rows
from lomvar.schema import LLMCall

__all__ = ["FORMATS", "load_calls"]

# An adapter returns one call, a list of calls (a list may also hold per-item exceptions),
# or None for a row that is skipped on purpose (e.g. a Langfuse span).
_Adapter = Callable[[dict[str, Any]], "LLMCall | list[LLMCall | Exception] | None"]
_ADAPTERS: dict[str, _Adapter] = {
    "lomvar": lomvar_format.row_to_call,
    "anthropic-raw": anthropic_raw.row_to_call,
    "openai-raw": openai_raw.row_to_call,
    "langfuse": langfuse.row_to_call,
    "openai-usage": openai_usage.row_to_call,
}
_SNIFF_ROWS = 50
_BAD = (RowError, ValueError, TypeError, AttributeError, KeyError)
# What the file iterators yield per input row: (position, call | exception | None).
_Item = tuple[int, "LLMCall | Exception | None"]


def _expand(paths: list[str], warnings: list[str]) -> list[str]:
    files: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            for name in sorted(os.listdir(path)):
                if name.lower().endswith((".jsonl", ".ndjson", ".json", ".csv")):
                    files.append(os.path.join(path, name))
        elif os.path.isfile(path):
            files.append(path)
        else:
            warnings.append(f"{path}: file not found, skipped")
    return files


def _first_nonempty(path: str, limit: int = 50) -> list[str]:
    """Up to ``limit`` non-empty lines from the start of the file (for format sniffing)."""
    found: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                found.append(line)
                if len(found) >= limit:
                    break
    return found


def _convert(adapter: _Adapter, position: int, row: Any) -> Iterator[_Item]:
    """Run an adapter on one decoded row, flattening its result into ``_Item``s."""
    try:
        result = adapter(row)
    except _BAD as exc:
        yield position, exc
        return
    if isinstance(result, list):
        for item in result:
            yield position, item
    else:
        yield position, result


def _iter_json_lines(path: str, adapter: _Adapter) -> Iterator[_Item]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line_no, line in enumerate(fh, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except ValueError as exc:
                yield line_no, exc
                continue
            yield from _convert(adapter, line_no, row)


_LEADING = "\ufeff \t\r\n"  # BOM and whitespace before the first JSON token
_SKIP = frozenset(" \t\r\n,")  # whitespace and commas between array items
_CHUNK = 1 << 20  # characters read at a time when streaming a top-level JSON array


def _stream_array(fh: Any, buf: str) -> Iterator[Any]:
    """Yield the items of a top-level JSON array one by one, without loading the file.

    ``buf`` starts just after the opening ``[``. Parsing works by offset into the current
    buffer, which is compacted only when more text is read, so each item costs one parse.
    A malformed item is yielded as a ``ValueError`` and ends the stream (there is no safe
    way to resynchronize).
    """
    decoder = json.JSONDecoder()
    pos = 0
    eof = False

    def refill() -> None:
        nonlocal buf, pos, eof
        more = fh.read(_CHUNK)
        eof = not more
        buf = buf[pos:] + more
        pos = 0

    while True:
        while pos < len(buf) and buf[pos] in _SKIP:
            pos += 1
        if pos >= len(buf):
            if eof:
                return
            refill()
            continue
        if buf[pos] == "]":
            return
        try:
            item, end = decoder.raw_decode(buf, pos)
        except ValueError as exc:
            if eof:
                yield ValueError(f"malformed JSON array item ({exc.msg})")
                return
            refill()
            continue
        if end == len(buf) and not eof:  # a bare number may continue in the next chunk
            refill()
            continue
        yield item
        pos = end


def _read_json_rows(path: str) -> Iterator[Any]:
    """Rows of a ``.json`` file: a top-level list, a page's ``data`` list, or the object.

    A top-level array (the usual shape of large Langfuse exports) is streamed item by item,
    so memory stays flat; a top-level object (an API page) is small and parsed whole.
    Invalid JSON raises ``ValueError`` on the first ``next()``.
    """
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.read(_CHUNK)
        stripped = head.lstrip(_LEADING)
        if stripped.startswith("["):
            yield from _stream_array(fh, stripped[1:])
            return
        obj = json.loads(head + fh.read())
    if isinstance(obj, list):
        yield from obj
    elif isinstance(obj, dict) and isinstance(obj.get("data"), list):
        yield from obj["data"]
    else:
        yield obj


def _iter_rows(rows: Iterable[Any], adapter: _Adapter) -> Iterator[_Item]:
    for index, row in enumerate(rows, start=1):
        if isinstance(row, Exception):  # a malformed item from the streaming reader
            yield index, row
            continue
        yield from _convert(adapter, index, row)


def _iter_csv(path: str, fmt: str) -> Iterator[_Item]:
    """CSV in the Lomvar schema, or a Langfuse export when ``fmt`` is ``langfuse``."""
    is_langfuse = fmt == "langfuse"
    encoding = "utf-8-sig" if is_langfuse else "utf-8"
    adapter = langfuse.row_to_call if is_langfuse else lomvar_format.row_to_call
    with open(path, encoding=encoding, errors="replace", newline="") as fh:
        for line_no, row in csv_format.iter_csv_rows(fh, parse_all_json=is_langfuse):
            if isinstance(row, Exception):
                yield line_no, row
                continue
            yield from _convert(adapter, line_no, row)


def _csv_header(path: str) -> list[str]:
    """Column names of a CSV file (empty list when the file has no header)."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
        try:
            return next(csv.reader(fh), [])
        except csv.Error:
            return []


def _clear_singleton_traces(calls: list[LLMCall]) -> None:
    """Langfuse gives every call a traceId; a trace with one generation is not an agent run.

    Such calls get ``trace_id=None`` (in place) so the rightsizing check does not treat
    them as multi-step runs and exclude them.
    """
    counts = Counter(c.trace_id for c in calls if c.trace_id)
    for call in calls:
        if call.trace_id and counts[call.trace_id] == 1:
            call.trace_id = None


def load_calls(paths: list[str], fmt: str = "auto") -> tuple[list[LLMCall], list[str]]:
    """Load calls from files; returns ``(calls sorted by timestamp, warnings)``.

    ``fmt`` is one of ``auto`` or any of ``FORMATS``. ``.jsonl``/``.ndjson`` files are read
    line by line, ``.json`` files as one document, ``.csv`` files as CSV.
    Bad lines are skipped and counted in one warning per file; rows an adapter skips on
    purpose (Langfuse spans) get a separate warning; a bad row or file never raises.
    """
    warnings: list[str] = []
    if fmt != "auto" and fmt not in FORMATS:
        warnings.append(f"unknown format {fmt!r}, using auto-detect")
        fmt = "auto"
    calls: list[LLMCall] = []
    for path in _expand(list(paths), warnings):
        try:
            lower = path.lower()
            unit = "line"
            file_fmt = fmt
            rows: Iterator[_Item]
            if fmt == "openai-usage" and lower.endswith(".csv"):
                warnings.append(f"{path}: CSV is not supported for openai-usage; use JSON")
                continue
            if fmt == "csv" or (lower.endswith(".csv") and fmt in ("auto", "langfuse")):
                if file_fmt == "auto":
                    file_fmt = "langfuse" if is_langfuse_header(_csv_header(path)) else "csv"
                rows = _iter_csv(path, file_fmt)
            elif lower.endswith(".json"):
                json_rows = _read_json_rows(path)
                try:
                    head_rows = list(itertools.islice(json_rows, _SNIFF_ROWS))
                except ValueError as exc:
                    warnings.append(
                        f"{path}: not valid JSON ({exc.__class__.__name__}), file skipped"
                    )
                    continue
                if not head_rows:
                    warnings.append(f"{path}: file is empty")
                    continue
                if file_fmt == "auto":
                    file_fmt = sniff_rows([r for r in head_rows if not isinstance(r, Exception)])
                if file_fmt == "csv":
                    file_fmt = "lomvar"
                unit = "row"
                rows = _iter_rows(itertools.chain(head_rows, json_rows), _ADAPTERS[file_fmt])
            else:
                if file_fmt == "auto":
                    head = _first_nonempty(path)
                    if not head:
                        warnings.append(f"{path}: file is empty")
                        continue
                    file_fmt = sniff_lines(head)
                rows = _iter_json_lines(path, _ADAPTERS[file_fmt])
            bad = 0
            skipped = 0
            first_reason = ""
            file_calls: list[LLMCall] = []
            for position, item in rows:
                if isinstance(item, Exception):
                    bad += 1
                    if not first_reason:
                        first_reason = f"{unit} {position}: {item}"
                elif item is None:
                    skipped += 1
                else:
                    file_calls.append(item)
            if file_fmt == "langfuse":
                _clear_singleton_traces(file_calls)
            calls.extend(file_calls)
            if bad:
                warnings.append(
                    f"{path}: skipped {bad} bad {unit}(s) (first: {first_reason}); "
                    f"parsed {len(file_calls)} as {file_fmt}"
                )
            if skipped:
                warnings.append(f"{path}: skipped {skipped} non-generation row(s)")
        except OSError as exc:
            warnings.append(f"{path}: cannot read file ({exc.__class__.__name__})")
    calls.sort(key=lambda c: c.timestamp)
    return calls, warnings
