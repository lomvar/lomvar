"""Detector: unbounded outputs with a long tail of very large responses."""

from __future__ import annotations

import math

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import group_by, percentile
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "output_cap"


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Savings = output tokens above the p95 of the group, priced at the output rate."""
    min_calls = ctx.get(NAME, "min_calls")
    min_uncapped = ctx.get(NAME, "min_uncapped_share")
    min_ratio = ctx.get(NAME, "min_p99_to_p50_ratio")
    cap_pct = ctx.get(NAME, "cap_percentile")
    findings: list[Finding] = []
    for (call_site, model), group in group_by(calls, lambda c: (c.call_site, c.model)).items():
        n = len(group)
        if n < min_calls:
            continue
        price = pricing.get(model)
        if price is None:
            continue
        assert price.output_per_mtok is not None
        uncapped = sum(1 for c in group if c.max_tokens is None) / n
        if uncapped < min_uncapped:
            continue
        outputs = [c.output_tokens for c in group]
        p50 = percentile(outputs, 50)
        p99 = percentile(outputs, 99)
        if p50 <= 0 or p99 < min_ratio * p50:
            continue
        cap = percentile(outputs, cap_pct)
        excess_tokens = 0.0
        saving = 0.0
        for call in group:
            over = max(0.0, call.output_tokens - cap)
            if over <= 0:
                continue
            excess_tokens += over
            factor = 1.0
            if call.batch and price.batch_discount is not None:
                factor = 1 - price.batch_discount
            rate_out = price.at(call.input_tokens).output_per_mtok  # long-prompt aware
            assert rate_out is not None
            saving += over * rate_out / 1e6 * factor
        if saving <= 0:
            continue
        cap_value = int(math.ceil(cap / 50.0) * 50)  # suggested max_tokens, rounded up
        findings.append(
            Finding(
                detector=NAME,
                title="No output length cap",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=saving * ctx.monthly_factor,
                confidence="low",
                risk="medium",
                summary=(
                    f"{uncapped:.0%} of calls set no max_tokens, and the longest responses "
                    f"(99th percentile) are {p99 / p50:,.1f}x the typical one."
                ),
                recommendation=(
                    f"Set max_tokens to {cap_value:,} (the {cap_pct:g}th-percentile output is "
                    f"{cap:,.0f} tokens) and ask for concise answers; replay a sample to check "
                    "that truncation does not hurt."
                ),
                evidence={
                    "calls": n,
                    "uncapped_share": uncapped,
                    "p50_output_tokens": p50,
                    "p99_output_tokens": p99,
                    "p99_to_p50_ratio": p99 / p50,
                    f"p{cap_pct:g}_output_tokens": cap,
                    "suggested_max_tokens": cap_value,
                    "excess_output_tokens": excess_tokens,
                    "output_per_mtok": price.output_per_mtok,
                    "period_savings_usd": saving,
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": (
                        "Every output token above the cap would not have been generated."
                    ),
                },
                needs_replay=True,
            )
        )
    return findings
