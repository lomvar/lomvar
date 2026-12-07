"""Detector: latency-tolerant calls that could use the provider's batch API discount."""

from __future__ import annotations

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import current_cost, group_by, name_matches
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "batch"
_BATCH_API = {"anthropic": "Anthropic Message Batches API", "openai": "OpenAI Batch API"}


def _is_job(call: LLMCall) -> bool:
    return call.metadata.get("job") is True


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Savings = current cost of non-batch calls * the model's batch discount."""
    min_calls = ctx.get(NAME, "min_calls")
    max_batch = ctx.get(NAME, "max_batch_share")
    min_offline = ctx.get(NAME, "min_non_user_facing_share")
    max_user_facing = ctx.get(NAME, "max_user_facing_share_for_name_match")
    keywords = ctx.get(NAME, "name_keywords")
    findings: list[Finding] = []
    for (call_site, model), group in group_by(calls, lambda c: (c.call_site, c.model)).items():
        n = sum(c.requests for c in group)  # API requests (an aggregated row stands for many)
        if n < min_calls:
            continue
        price = pricing.get(model)
        if price is None or price.batch_discount is None or price.batch_discount <= 0:
            continue
        if sum(c.requests for c in group if c.batch) / n >= max_batch:
            continue
        if any(c.stream for c in group):
            continue
        not_user_facing = sum(c.requests for c in group if c.user_facing is False) / n
        user_facing = sum(c.requests for c in group if c.user_facing is True) / n
        job_share = sum(c.requests for c in group if _is_job(c)) / n
        explicit = not_user_facing >= min_offline
        by_name = name_matches(call_site, keywords) and user_facing < max_user_facing
        by_job = job_share >= min_offline
        if not (explicit or by_name or by_job):
            continue
        base = 0.0
        for call in group:
            if call.batch:
                continue
            cost = current_cost(call, pricing)
            if cost is not None:
                base += cost
        saving = base * price.batch_discount
        if saving <= 0:
            continue
        findings.append(
            Finding(
                detector=NAME,
                title="Background work at full price",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=saving * ctx.monthly_factor,
                confidence="high" if explicit else "medium",
                risk="low",
                summary=(
                    f"{n:,} calls look like background work nobody waits on, yet they pay "
                    f"live prices; batch requests are {price.batch_discount:.0%} cheaper."
                ),
                recommendation=(
                    f"Send these calls through the {_BATCH_API.get(price.provider, 'batch API')} "
                    f"({price.batch_discount:.0%} off). Results come back asynchronously, "
                    "within the provider's batch window, so keep it to work nobody waits on."
                ),
                evidence={
                    "calls": n,
                    "non_user_facing_share": not_user_facing,
                    "user_facing_share": user_facing,
                    "job_share": job_share,
                    "matched_by": "user_facing=false"
                    if explicit
                    else ("call-site name" if by_name else "metadata.job"),
                    "non_batch_cost_usd": base,
                    "batch_discount": price.batch_discount,
                    "period_savings_usd": saving,
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": "Batch pricing applies to the whole current cost of the calls.",
                },
                needs_replay=False,
            )
        )
    return findings
