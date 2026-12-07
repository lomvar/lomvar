"""Detector: the same request sent again and again, minutes or hours apart."""

from __future__ import annotations

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import by_time, current_cost, group_by
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "duplicates"


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Savings = cost of each repeat of a (model, prompt_hash) key.

    Within one key, a 24 h window starts at its first call. A later call inside that window
    is a repeat if it is more than ``min_gap_seconds`` after the previous call of the key
    (quicker repeats are retries, handled by the retries detector). The first call after
    the window ends opens a new window. A key counts only if it has >= min_repeats repeats.
    """
    gap = ctx.get(NAME, "min_gap_seconds")
    horizon = ctx.get(NAME, "horizon_seconds")
    min_repeats = ctx.get(NAME, "min_repeats")
    keyed = group_by((c for c in calls if c.prompt_hash), lambda c: (c.model, c.prompt_hash))
    agg: dict[tuple[str, str], dict] = {}
    for group in keyed.values():
        if len(group) <= min_repeats:
            continue
        ordered = by_time(group)
        repeats: list[LLMCall] = []
        window_start = ordered[0].timestamp
        prev = ordered[0].timestamp
        for call in ordered[1:]:
            if (call.timestamp - window_start).total_seconds() >= horizon:
                window_start = call.timestamp
            elif (call.timestamp - prev).total_seconds() > gap:
                repeats.append(call)
            prev = call.timestamp
        if len(repeats) < min_repeats:
            continue
        for call in repeats:
            cost = current_cost(call, pricing)
            if cost is None:
                continue
            slot = agg.setdefault(
                (call.call_site, call.model),
                {"cost": 0.0, "repeats": 0, "keys": set(), "temp0": 0},
            )
            slot["cost"] += cost
            slot["repeats"] += 1
            slot["keys"].add(call.prompt_hash)
            slot["temp0"] += call.temperature == 0

    findings: list[Finding] = []
    for (call_site, model), slot in agg.items():
        if slot["cost"] <= 0:
            continue
        deterministic = slot["temp0"] == slot["repeats"]
        findings.append(
            Finding(
                detector=NAME,
                title="Identical requests paid again",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=slot["cost"] * ctx.monthly_factor,
                confidence="medium" if deterministic else "low",
                risk="low" if deterministic else "medium",
                summary=(
                    f"{slot['repeats']:,} calls repeat an identical request already answered "
                    f"({len(slot['keys']):,} distinct requests)."
                ),
                recommendation=(
                    "Cache responses keyed on a hash of the full request, with an expiry of up "
                    "to 24 hours that suits how often the answer can change"
                    + (
                        "."
                        if deterministic
                        else "; these requests use a non-zero temperature, so check that a "
                        "reused answer is acceptable."
                    )
                ),
                evidence={
                    "repeat_calls": slot["repeats"],
                    "distinct_requests": len(slot["keys"]),
                    "repeats_at_temperature_0": slot["temp0"],
                    "min_gap_seconds": gap,
                    "window_seconds": horizon,
                    "period_savings_usd": slot["cost"],
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": (
                        "Every repeat after the first in a 24 h window could be served from a "
                        "response cache."
                    ),
                },
                needs_replay=False,
            )
        )
    return findings
