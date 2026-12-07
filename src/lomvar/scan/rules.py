"""Turn call-sites into findings. Messages carry file:line and metadata only, never source."""

from __future__ import annotations

from typing import Any

from lomvar.schema import CodeCallSite, ScanFinding


def lookup_price(pricing: Any, model: str | None) -> Any:
    """Find a ModelPrice (priced or not) for ``model``; None if pricing is missing or no match."""
    if pricing is None or not model:
        return None
    price = pricing.get(model)
    if price is not None:
        return price
    key = model.lower()
    best, best_len = None, -1
    for mp in pricing.models.values():
        for ident in (mp.model, *mp.aliases):
            low = ident.lower()
            if (key == low or key.startswith(low)) and len(low) > best_len:
                best, best_len = mp, len(low)
    return best


def is_priced(price: Any) -> bool:
    """True if both the input and output price are known."""
    return (
        price is not None and price.input_per_mtok is not None and price.output_per_mtok is not None
    )


def build_findings(call_sites: list[CodeCallSite], pricing: Any = None) -> list[ScanFinding]:
    """Apply the scan rules; sorted by file, line, rule."""
    findings: list[ScanFinding] = []
    anthropic_sites = [c for c in call_sites if c.provider == "anthropic"]

    for c in call_sites:
        if "large-model" in c.flags:
            price = lookup_price(pricing, c.model)
            down = getattr(price, "downshift_to", None)
            hint = f"Test {down} on real examples" if down else "Test a smaller model"
            findings.append(
                ScanFinding(
                    "large-model-call",
                    "Top-tier model in use",
                    c.file,
                    c.line,
                    "info",
                    f"{c.api} uses {c.model}, a top-tier model.",
                    f"{hint}; if quality holds on this task, the cost per call drops a lot.",
                )
            )
        if "in-loop" in c.flags and "uses-batch" not in c.flags:
            findings.append(
                ScanFinding(
                    "llm-call-in-loop",
                    "LLM call inside a loop",
                    c.file,
                    c.line,
                    "warn",
                    f"{c.api} runs inside a for/while loop, so cost scales with the loop size.",
                    "Use a batch API if nobody waits for the result, or cap concurrency, "
                    "cache repeated prefixes and set a maximum number of iterations.",
                )
            )
        if "no-max-tokens" in c.flags:
            findings.append(
                ScanFinding(
                    "unbounded-output",
                    "No output length limit",
                    c.file,
                    c.line,
                    "info",
                    f"{c.api} sets no max_tokens, max_completion_tokens or max_output_tokens.",
                    "Set an output cap that fits the task so one long answer cannot spike cost.",
                )
            )

    if anthropic_sites:
        by_file: dict[str, list[CodeCallSite]] = {}
        for c in anthropic_sites:
            if "no-cache-control" in c.flags:
                by_file.setdefault(c.file, []).append(c)
        for file, sites in by_file.items():
            first = min(sites, key=lambda s: s.line)
            findings.append(
                ScanFinding(
                    "no-prompt-caching",
                    "No prompt caching in this file",
                    file,
                    first.line,
                    "info",
                    f"{len(sites)} Anthropic call(s) and no cache_control in this file.",
                    "If the system prompt or tools repeat across calls, add a cache_control "
                    "breakpoint after the stable part (check the minimum cacheable size).",
                )
            )

    looped = sorted(
        (c for c in call_sites if "in-loop" in c.flags and "uses-batch" not in c.flags),
        key=lambda c: (c.file, c.line),
    )
    if looped and not any("uses-batch" in c.flags for c in call_sites):
        first = looped[0]
        findings.append(
            ScanFinding(
                "no-batch-usage",
                "No batch API usage in this repo",
                first.file,
                first.line,
                "info",
                f"{len(looped)} call(s) run in loops and no batch API call exists in this repo.",
                "If these jobs are not user-facing, a batch API usually costs about half as much "
                "(check the current discount) in exchange for slower results.",
            )
        )

    findings.sort(key=lambda f: (f.file, f.line, f.rule))
    return findings
