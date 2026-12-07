"""Detector: quick repeats of the same request, and failed calls that still billed tokens."""

from __future__ import annotations

from lomvar.detectors._base import DetectorContext
from lomvar.detectors._util import by_time, current_cost, group_by
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

NAME = "retries"


def _billed(call: LLMCall) -> bool:
    if call.cost_usd is not None:
        return call.cost_usd > 0
    return call.input_tokens > 0 or call.output_tokens > 0


def detect(calls: list[LLMCall], pricing: PricingTable, ctx: DetectorContext) -> list[Finding]:
    """Savings = cost of repeats (within the window of the previous identical call, after an
    earlier success) plus cost of billed error calls, counting each call once."""
    window = ctx.get(NAME, "window_seconds")
    min_events = ctx.get(NAME, "min_events")

    waste: dict[int, LLMCall] = {}
    repeats: set[int] = set()
    errors: set[int] = set()
    hashed = group_by(
        (c for c in calls if c.prompt_hash), lambda c: (c.call_site, c.model, c.prompt_hash)
    )
    for group in hashed.values():
        if len(group) < 2:
            continue
        ordered = by_time(group)
        # A chain is a run of identical calls each within ``window`` of the previous one.
        # A call in a chain is a wasted repeat only if an earlier call in the same chain
        # succeeded; a retry after a failure is needed (the failure itself is counted below
        # if it billed tokens).
        chain_has_ok = ordered[0].status == "ok"
        for prev, cur in zip(ordered, ordered[1:], strict=False):
            if (cur.timestamp - prev.timestamp).total_seconds() <= window:
                if chain_has_ok:
                    waste[id(cur)] = cur
                    repeats.add(id(cur))
            else:
                chain_has_ok = False
            chain_has_ok = chain_has_ok or cur.status == "ok"
    for call in calls:
        if call.status == "error" and _billed(call):
            waste[id(call)] = call
            errors.add(id(call))

    per_site: dict[tuple[str, str], dict] = {}
    for key, call in waste.items():
        cost = current_cost(call, pricing)
        if cost is None:
            continue
        slot = per_site.setdefault(
            (call.call_site, call.model),
            {"cost": 0.0, "repeats": 0, "errors": 0, "both": 0},
        )
        slot["cost"] += cost
        slot["repeats"] += key in repeats
        slot["errors"] += key in errors
        slot["both"] += key in repeats and key in errors

    findings: list[Finding] = []
    for (call_site, model), slot in per_site.items():
        events = slot["repeats"] + slot["errors"] - slot["both"]
        if events < min_events or slot["cost"] <= 0:
            continue
        findings.append(
            Finding(
                detector=NAME,
                title="Retries and failed calls billed",
                call_site=call_site,
                model=model,
                est_monthly_savings_usd=slot["cost"] * ctx.monthly_factor,
                confidence="medium",
                risk="low",
                summary=(
                    f"{slot['repeats'] - slot['both']:,} calls repeated a request that had "
                    f"already succeeded within {window:g} seconds, and {slot['errors']:,} "
                    "failed calls still billed tokens."
                ),
                recommendation=(
                    "Stop re-sending requests that already succeeded (check client timeouts "
                    "and duplicate submits), retry failures with exponential backoff and a "
                    "cap of 2 to 3 attempts, and fix the most common error."
                ),
                evidence={
                    "repeat_calls": slot["repeats"],
                    "billed_error_calls": slot["errors"],
                    "counted_in_both": slot["both"],
                    "window_seconds": window,
                    "period_savings_usd": slot["cost"],
                    "monthly_factor": ctx.monthly_factor,
                    "assumption": (
                        "Every repeat within the window and every billed error is avoidable."
                    ),
                },
                needs_replay=False,
            )
        )
    return findings
