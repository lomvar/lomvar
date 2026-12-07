"""Detector: repeated prompt prefixes that are not served from the prompt cache."""

from __future__ import annotations

from dataclasses import dataclass

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import by_time, group_by, percentile
from lomvar.pricing import ModelPrice, PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "caching"


def _recommendation(provider: str, prefix_tokens: int, ttl: int) -> str:
    window = f"{ttl // 60} minutes" if ttl >= 120 else f"{ttl} seconds"
    if provider == "anthropic":
        return (
            f"Add a cache_control breakpoint on the last block of the stable prefix (the "
            f"~{prefix_tokens:,}-token system prompt and tools), before the per-request "
            f"messages. Calls within {window} of each other then read it at the cache price."
        )
    if provider == "openai":
        return (
            f"Keep the stable ~{prefix_tokens:,}-token prefix (instructions and tools) first in "
            "the request and byte-identical between calls, with per-request content after it, "
            "so automatic prompt caching applies."
        )
    return (
        f"Enable prompt caching for the stable ~{prefix_tokens:,}-token prefix: put it first "
        "in the request and keep it identical between calls."
    )


@dataclass
class _Replay:
    prefix_sent: int = 0
    existing_reads: int = 0
    hits: int = 0
    writes: int = 0
    current_usd: float = 0.0  # prefix cost as billed today
    cached_usd: float = 0.0  # prefix cost with the cache replayed
    long_prompt_calls: int = 0


def _replay(ordered: list[LLMCall], prefix: int, price: ModelPrice, ttl: float) -> _Replay:
    """Replay a cache over time-ordered calls sharing a ``prefix``-token stable prefix.

    A call is a hit if the previous call was at most ``ttl`` seconds earlier, else a write.
    Rates are per call, so long-prompt pricing applies to calls over the threshold.
    """
    assert price.input_per_mtok is not None
    r = _Replay()
    previous = None
    for call in ordered:
        eff = price.at(call.input_tokens)
        if eff is not price:
            r.long_prompt_calls += 1
        c_in = eff.input_per_mtok if eff.input_per_mtok is not None else price.input_per_mtok
        c_read = eff.cache_read_per_mtok if eff.cache_read_per_mtok is not None else c_in
        c_write = eff.cache_write_per_mtok if eff.cache_write_per_mtok is not None else c_in
        p = min(prefix, call.input_tokens)
        read = min(call.cache_read_tokens, p)
        r.prefix_sent += p
        r.existing_reads += read
        r.current_usd += ((p - read) * c_in + read * c_read) / 1e6
        if previous is not None and (call.timestamp - previous).total_seconds() <= ttl:
            r.hits += 1
            r.cached_usd += p * c_read / 1e6
        else:
            r.writes += 1
            r.cached_usd += p * c_write / 1e6
        previous = call.timestamp
    return r


def _rates(price: ModelPrice) -> dict[str, float | None]:
    rate_in = price.input_per_mtok
    write = price.cache_write_per_mtok if price.cache_write_per_mtok is not None else rate_in
    return {
        "input_per_mtok": rate_in,
        "cache_read_per_mtok": price.cache_read_per_mtok,
        "cache_write_per_mtok": write,
    }


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Exact replay for calls with a prefix hash, plus a low-confidence check for call-sites
    whose logs carry no prefix hash (``_likely_uncached``)."""
    return _exact(calls, pricing, ctx) + _likely_uncached(calls, pricing, ctx)


def _exact(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Replay the cache over each (call_site, model, prefix_hash) group in time order."""
    min_calls = ctx.get(NAME, "min_calls")
    default_min_tokens = ctx.get(NAME, "default_min_cacheable_tokens")
    default_ttl = ctx.get(NAME, "default_ttl_seconds")
    max_ratio = ctx.get(NAME, "max_existing_read_ratio")
    candidates = (c for c in calls if c.prefix_hash and not c.batch)
    groups = group_by(candidates, lambda c: (c.call_site, c.model, c.prefix_hash))
    findings: list[Finding] = []
    for (call_site, model, prefix_hash), group in groups.items():
        if len(group) < min_calls:
            continue
        price = pricing.get(model)
        if price is None or price.cache_read_per_mtok is None:
            continue
        known = sorted(c.prefix_tokens for c in group if c.prefix_tokens)
        if not known:
            continue
        group_prefix = known[len(known) // 2]  # median (upper median for even counts)
        min_tokens = (
            price.min_cacheable_tokens
            if price.min_cacheable_tokens is not None
            else default_min_tokens
        )
        if group_prefix < min_tokens:
            continue
        ttl = price.cache_ttl_seconds if price.cache_ttl_seconds is not None else default_ttl
        r = _replay(by_time(group), group_prefix, price, ttl)
        if r.prefix_sent == 0 or r.existing_reads / r.prefix_sent >= max_ratio:
            continue
        saving = max(0.0, r.current_usd - r.cached_usd)
        if saving <= 0:
            continue
        estimated = any(c.metadata.get("prefix_tokens_estimated") for c in group)
        findings.append(
            Finding(
                detector=NAME,
                title="Long prompt not cached",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=saving * ctx.monthly_factor,
                confidence="medium" if estimated else "high",
                risk="low",
                summary=(
                    f"{len(group):,} calls resend the same ~{group_prefix:,}-token prompt "
                    "prefix, and "
                    + (
                        "none of it is read from the prompt cache."
                        if r.existing_reads == 0
                        else f"only {r.existing_reads / r.prefix_sent:.0%} of it comes from "
                        "the prompt cache."
                    )
                ),
                recommendation=_recommendation(price.provider, group_prefix, ttl),
                evidence={
                    "prefix_hash": prefix_hash,
                    "calls": len(group),
                    "prefix_tokens": group_prefix,
                    "prefix_tokens_estimated": estimated,
                    "prefix_tokens_sent": r.prefix_sent,
                    "existing_cache_read_tokens": r.existing_reads,
                    "existing_read_ratio": r.existing_reads / r.prefix_sent,
                    "ttl_seconds": ttl,
                    "replayed_hits": r.hits,
                    "replayed_writes": r.writes,
                    **_rates(price),
                    "long_prompt_priced_calls": r.long_prompt_calls,
                    "current_prefix_cost_usd": r.current_usd,
                    "cached_prefix_cost_usd": r.cached_usd,
                    "period_savings_usd": saving,
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": (
                        "A call is a cache hit if the previous call in the group was within "
                        "the TTL; batch calls are excluded."
                    ),
                },
                needs_replay=False,
            )
        )
    return findings


def _likely_uncached(
    calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext
) -> list[Finding]:
    """Low-confidence check for logs without a prefix hash.

    A (call_site, model) group of calls with no prefix hash qualifies when: it has at least
    ``min_calls`` calls, its median input is at least the model's minimum cacheable size,
    it has zero cache reads, and the median gap between calls is within the cache TTL.
    Savings assume ``assumed_prefix_share`` (default half) of the median input is a stable
    prefix, replayed like the exact check.
    """
    min_calls = ctx.get(NAME, "min_calls")
    default_min_tokens = ctx.get(NAME, "default_min_cacheable_tokens")
    default_ttl = ctx.get(NAME, "default_ttl_seconds")
    share = ctx.get(NAME, "assumed_prefix_share")
    candidates = (c for c in calls if not c.prefix_hash and not c.batch)
    groups = group_by(candidates, lambda c: (c.call_site, c.model))
    findings: list[Finding] = []
    for (call_site, model), group in groups.items():
        if len(group) < min_calls:
            continue
        price = pricing.get(model)
        if price is None or price.cache_read_per_mtok is None:
            continue
        if any(c.cache_read_tokens > 0 for c in group):
            continue  # the team already caches something here
        min_tokens = (
            price.min_cacheable_tokens
            if price.min_cacheable_tokens is not None
            else default_min_tokens
        )
        median_input = percentile([c.input_tokens for c in group], 50)
        prefix = int(median_input * share)
        if median_input < min_tokens or prefix < min_tokens:
            continue
        ttl = price.cache_ttl_seconds if price.cache_ttl_seconds is not None else default_ttl
        ordered = by_time(group)
        gaps = [
            (b.timestamp - a.timestamp).total_seconds()
            for a, b in zip(ordered, ordered[1:], strict=False)
        ]
        median_gap = percentile(gaps, 50)
        if median_gap > ttl:
            continue
        r = _replay(ordered, prefix, price, ttl)
        saving = max(0.0, r.current_usd - r.cached_usd)
        if saving <= 0:
            continue
        findings.append(
            Finding(
                detector=NAME,
                title="Prompt likely not cached",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=saving * ctx.monthly_factor,
                confidence="low",
                risk="low",
                summary=(
                    f"{len(group):,} calls of ~{median_input:,.0f} input tokens arrive every "
                    f"~{median_gap:,.0f} seconds with no cache reads; the logs carry no prefix "
                    "hash, so the stable part of the prompt is assumed."
                ),
                recommendation=(
                    "Check whether these requests start with a stable system prompt or tools; "
                    "if so, "
                    + _recommendation(price.provider, prefix, ttl)[0].lower()
                    + _recommendation(price.provider, prefix, ttl)[1:]
                    + " Log prefix_hash and prefix_tokens for an exact estimate."
                ),
                evidence={
                    "calls": len(group),
                    "median_input_tokens": median_input,
                    "median_gap_seconds": median_gap,
                    "assumed_stable_prefix_share": share,
                    "assumed_prefix_tokens": prefix,
                    "existing_cache_read_tokens": 0,
                    "ttl_seconds": ttl,
                    "replayed_hits": r.hits,
                    "replayed_writes": r.writes,
                    **_rates(price),
                    "long_prompt_priced_calls": r.long_prompt_calls,
                    "current_prefix_cost_usd": r.current_usd,
                    "cached_prefix_cost_usd": r.cached_usd,
                    "period_savings_usd": saving,
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": (
                        "The logs carry no prefix hash, so this assumes "
                        f"{share:.0%} of the median input is a stable prefix (system prompt "
                        "and tools) that caching could serve; a call is a cache hit if the "
                        "previous call came within the TTL."
                    ),
                },
                needs_replay=False,
            )
        )
    return findings
