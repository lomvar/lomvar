"""Static scan of a code repository for LLM call-sites and risky patterns.

Local only: reads source files, never executes them, never makes network calls and never
returns source lines (only file, line and metadata).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from lomvar import __version__
from lomvar.schema import CodeCallSite, ScanResult

from ._common import LANGUAGES, MAX_FILE_BYTES, SKIP_DIRS, has_cache_marker
from .js_scan import scan_js_source
from .python_scan import scan_python_source
from .rules import build_findings, lookup_price

__all__ = ["scan_path"]


# Every call-site pattern the scanner knows contains one of these words (see _regex._API_RE,
# _common.API_SUFFIXES and the litellm patterns). A file without any of them cannot hold a
# call-site, so it skips parsing: on a 25,000-file repo this is most of the scan time.
_CALL_HINTS = ("generate_content", "generateContent", "messages", "completion", "responses",
               "batches")


def _is_test_path(rel: str) -> bool:
    """True for test and example code, which does not show how production calls are made."""
    parts = rel.lower().split("/")
    name = parts[-1]
    return (
        any(p in ("test", "tests", "__tests__", "spec", "e2e", "examples") for p in parts[:-1])
        or name.startswith("test_")
        or ".test." in name
        or ".spec." in name
    )


def _iter_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix in LANGUAGES and not name.endswith((".d.ts", ".min.js")):
                found.append(p)
    return found


def scan_path(path: str, pricing: Any = None) -> ScanResult:
    """Scan a directory (or a single file) for LLM call-sites.

    ``pricing`` is an optional ``PricingTable``; with it, calls to top-tier models get the
    ``large-model`` flag. Raises FileNotFoundError if ``path`` does not exist.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"scan path not found: {path}")
    base = root.parent if root.is_file() else root
    sites: list[CodeCallSite] = []
    warnings: list[str] = []
    if root.is_file():
        files = [root] if root.suffix in LANGUAGES else []
        if not files:
            warnings.append(
                f"{root.name}: not a supported source file "
                f"({', '.join(sorted(LANGUAGES))}); nothing scanned"
            )
    else:
        files = _iter_files(root)
    scanned = 0
    too_big = 0
    caching_files = 0  # non-test files that set up prompt caching
    for f in files:
        try:
            if f.is_symlink():
                continue
            if f.stat().st_size > MAX_FILE_BYTES:
                too_big += 1
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            warnings.append(f"{f.name}: could not be read ({type(exc).__name__})")
            continue
        rel = f.relative_to(base).as_posix()
        language = LANGUAGES[f.suffix]
        if has_cache_marker(text) and not _is_test_path(rel):
            caching_files += 1
        scanned += 1
        if not any(hint in text for hint in _CALL_HINTS):
            continue
        if language == "python":
            file_sites, file_warnings = scan_python_source(text, rel)
            warnings.extend(file_warnings)
        else:
            file_sites = scan_js_source(text, rel, language)
        sites.extend(file_sites)
    if too_big:
        warnings.append(f"{too_big} file(s) over 1 MB were skipped")

    # Caching is usually set up in one shared place (a client wrapper, a prompt builder), not
    # in the file that makes the call. If the project caches anywhere, a file without the marker
    # is not evidence of no caching: report it as a note, not a finding.
    if caching_files:
        unmarked = [c for c in sites if "no-cache-control" in c.flags]
        for c in unmarked:
            c.flags.remove("no-cache-control")
        if unmarked:
            warnings.append(
                f"{len(unmarked)} Anthropic call-site(s) are in files without cache_control, but "
                f"{caching_files} file(s) in this project set up prompt caching, so they were not "
                "flagged. Check those call paths pass through the cached prefix."
            )

    for c in sites:
        price = lookup_price(pricing, c.model)
        if price is not None and getattr(price, "tier", None) == "large":
            c.flags.insert(0, "large-model")
    sites.sort(key=lambda c: (c.file, c.line, c.api))

    models_seen: dict[str, int] = {}
    for c in sites:
        if c.model:
            models_seen[c.model] = models_seen.get(c.model, 0) + 1

    return ScanResult(
        root=str(path),
        files_scanned=scanned,
        call_sites=sites,
        findings=build_findings(sites, pricing),
        models_seen=dict(sorted(models_seen.items())),
        warnings=warnings,
        tool_version=__version__,
    )
