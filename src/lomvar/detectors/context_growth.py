"""Detector: agent runs that resend an ever-growing context without caching it."""

from __future__ import annotations

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import group_by, trace_order
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "context_growth"


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Savings = re-sent tokens * (input - cache read price) * assumed hit rate.

    Per trace and per step i >= 2: re-sent_i = max(0, min(input_i, input_{i-1}) - cache_read_i).
    A trace qualifies if it has >= min_steps steps, the last input >= min_growth_ratio times
    the first, and the input rose in >= min_rising_share of its step-to-step transitions
    (steps 2..n compared with the step before). Long-prompt prices apply per step.
    """
    min_steps = ctx.get(NAME, "min_steps")
    min_ratio = ctx.get(NAME, "min_growth_ratio")
    min_rising = ctx.get(NAME, "min_rising_share")
    hit_rate = ctx.get(NAME, "assumed_hit_rate")
    traces = group_by((c for c in calls if c.trace_id), lambda c: c.trace_id)

    agg: dict[tuple[str, str], dict] = {}
    for trace in traces.values():
        if len(trace) < min_steps:
            continue
        steps = trace_order(trace)
        first, last = steps[0], steps[-1]
        if first.input_tokens <= 0 or last.input_tokens < min_ratio * first.input_tokens:
            continue
        rises = sum(
            1 for a, b in zip(steps, steps[1:], strict=False) if b.input_tokens > a.input_tokens
        )
        if rises / (len(steps) - 1) < min_rising:
            continue
        first_price = pricing.get(first.model)
        if first_price is None or first_price.cache_read_per_mtok is None:
            continue
        resent = 0
        saving = 0.0
        for prev, cur in zip(steps, steps[1:], strict=False):
            price = pricing.price_for(cur)
            if price is None or price.cache_read_per_mtok is None:
                continue
            assert price.input_per_mtok is not None
            tokens = max(0, min(cur.input_tokens, prev.input_tokens) - cur.cache_read_tokens)
            resent += tokens
            gap = max(0.0, price.input_per_mtok - price.cache_read_per_mtok)
            saving += tokens * gap / 1e6 * hit_rate
        if saving <= 0:
            continue
        key = (first.call_site, first.model)
        slot = agg.setdefault(
            key,
            {
                "traces": 0,
                "steps": 0,
                "resent": 0,
                "saving": 0.0,
                "ratios": [],
                "price": first_price,
            },
        )
        slot["traces"] += 1
        slot["steps"] += len(steps)
        slot["resent"] += resent
        slot["saving"] += saving
        slot["ratios"].append(last.input_tokens / first.input_tokens)

    findings: list[Finding] = []
    for (call_site, model), slot in agg.items():
        price = slot["price"]
        ratios = slot["ratios"]
        findings.append(
            Finding(
                detector=NAME,
                title="Agent context re-sent without caching",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=slot["saving"] * ctx.monthly_factor,
                confidence="low",
                risk="low",
                summary=(
                    f"{slot['traces']:,} agent runs re-send their whole history at every step; "
                    f"the input grows {sum(ratios) / len(ratios):,.1f}x on average from the "
                    "first step to the last."
                ),
                recommendation=(
                    "Move the cache_control breakpoint to the end of the latest message at "
                    "each step so the history is read from the cache, and trim or summarize "
                    "old tool results."
                    if price.provider == "anthropic"
                    else "Keep the history append-only and byte-identical between steps so "
                    "prompt caching applies, and trim or summarize old tool results."
                ),
                evidence={
                    "traces": slot["traces"],
                    "steps": slot["steps"],
                    "resent_uncached_tokens": slot["resent"],
                    "mean_growth_ratio": sum(ratios) / len(ratios),
                    "input_per_mtok": price.input_per_mtok,
                    "cache_read_per_mtok": price.cache_read_per_mtok,
                    "assumed_hit_rate": hit_rate,
                    "period_savings_usd": slot["saving"],
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": (
                        "Each step re-sends the previous step's whole input; caching would "
                        "serve the assumed share of it at the cache-read price."
                    ),
                },
                needs_replay=False,
            )
        )
    return findings
