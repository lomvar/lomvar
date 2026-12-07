"""Detector: agent runs with a very large number of steps."""

from __future__ import annotations

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import current_cost, group_by, trace_order
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "loops"


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Savings = cost of every step beyond ``max_steps`` in traces longer than that."""
    max_steps = ctx.get(NAME, "max_steps")
    traces = group_by((c for c in calls if c.trace_id), lambda c: c.trace_id)
    agg: dict[tuple[str, str], dict] = {}
    for trace in traces.values():
        if len(trace) <= max_steps:
            continue
        steps = trace_order(trace)
        extra = steps[max_steps:]
        cost = 0.0
        for call in extra:
            c = current_cost(call, pricing)
            if c is not None:
                cost += c
        if cost <= 0:
            continue
        slot = agg.setdefault(
            (steps[0].call_site, steps[0].model),
            {"traces": 0, "steps": 0, "extra": 0, "cost": 0.0, "longest": 0},
        )
        slot["traces"] += 1
        slot["steps"] += len(steps)
        slot["extra"] += len(extra)
        slot["cost"] += cost
        slot["longest"] = max(slot["longest"], len(steps))

    findings: list[Finding] = []
    for (call_site, model), slot in agg.items():
        findings.append(
            Finding(
                detector=NAME,
                title="Agent runs too many steps",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=slot["cost"] * ctx.monthly_factor,
                confidence="low",
                risk="medium",
                summary=(
                    f"{slot['traces']:,} agent runs went beyond {max_steps} steps "
                    f"(longest {slot['longest']})."
                ),
                recommendation=(
                    f"Stop agent runs at {max_steps} steps (the longest ran {slot['longest']}), "
                    "add a stop condition that detects no progress, and review the longest "
                    "runs for stuck loops."
                ),
                evidence={
                    "traces_over_limit": slot["traces"],
                    "step_limit": max_steps,
                    "steps_in_those_traces": slot["steps"],
                    "steps_beyond_limit": slot["extra"],
                    "longest_trace_steps": slot["longest"],
                    "period_savings_usd": slot["cost"],
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": "All steps beyond the limit are avoidable.",
                },
                needs_replay=False,
            )
        )
    return findings
