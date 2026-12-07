"""Detector: simple, short-output work running on a model with a cheaper tier available."""

from __future__ import annotations

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import group_by, name_matches, percentile
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "rightsizing"


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Price the same token counts on the downshift model and report the difference."""
    min_calls = ctx.get(NAME, "min_calls")
    max_p90 = ctx.get(NAME, "max_p90_output_tokens")
    simple_types = {t.lower() for t in ctx.get(NAME, "simple_task_types")}
    keywords = ctx.get(NAME, "name_keywords")
    min_share = ctx.get(NAME, "min_simple_task_share")
    findings: list[Finding] = []

    def simple(c: LLMCall) -> bool:
        return str(c.metadata.get("task_type", "")).lower() in simple_types

    # Agent steps (trace_id or step set) often have short outputs (tool calls, verdicts) but
    # are not simple tasks: they count only when labelled with a simple task_type.
    eligible = (c for c in calls if (c.trace_id is None and c.step is None) or simple(c))
    for (call_site, model), group in group_by(eligible, lambda c: (c.call_site, c.model)).items():
        n = sum(c.requests for c in group)  # API requests (an aggregated row stands for many)
        if n < min_calls:
            continue
        totals = any(c.aggregated for c in group)
        price = pricing.get(model)
        target = pricing.downshift(model)
        if price is None or target is None:
            continue
        # On usage totals this is the 90th percentile of each bucket's average output per
        # request: a proxy that understates the real tail, so those findings stay low confidence.
        p90 = percentile([c.output_tokens / max(c.requests, 1) for c in group], 90)
        simple_count = sum(c.requests for c in group if simple(c))
        simple_task = simple_count / n >= min_share
        if not (p90 <= max_p90 or simple_task):
            continue
        current = 0.0
        shifted = 0.0
        for call in group:
            a = pricing.cost(call)
            b = pricing.cost(call, target.model)
            if a is None or b is None:
                continue
            current += a
            shifted += b
        saving = current - shifted
        if saving <= 0:
            continue
        name_match = name_matches(call_site, keywords)
        confident = (simple_task or name_match) and not totals
        short = p90 <= max_p90
        if short and totals:
            why = f"average short outputs (at most {p90:,.0f} tokens per request in 90% of buckets)"
        elif short:
            why = f"have short outputs (90% are at most {p90:,.0f} tokens)"
        else:
            why = "are labelled as a simple task type"
        findings.append(
            Finding(
                detector=NAME,
                title="Large model on a short task" if short else "Large model on a simple task",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=saving * ctx.monthly_factor,
                confidence="medium" if confident else "low",
                risk="medium",
                summary=(
                    f"{n:,} calls on {model} {why}, work a cheaper model often "
                    "handles."
                ),
                recommendation=(
                    f"Replay a sample of these calls on {target.model} and compare quality; "
                    f"if it holds, switch this call-site from {model} to {target.model}."
                ),
                evidence={
                    "calls": n,
                    "p90_output_tokens": p90,
                    "task_type_simple_share": simple_count / n,
                    "task_type_simple": simple_task,
                    "name_matches_simple_keyword": name_match,
                    "downshift_model": target.model,
                    "current_cost_usd": current,
                    "downshift_cost_usd": shifted,
                    "period_savings_usd": saving,
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": "Same token counts on the cheaper model; quality is untested."
                    + (
                        " Based on usage totals: output length is a per-bucket average."
                        if totals
                        else ""
                    ),
                },
                needs_replay=True,
            )
        )
    return findings
