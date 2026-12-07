"""Run every detector over a list of calls and assemble an ``AuditResult``."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from lomvar import __version__
from lomvar.detectors import ALL_DETECTORS, DetectorContext
from lomvar.detectors._util import percentile
from lomvar.pricing import PricingTable
from lomvar.schema import AuditResult, CallSiteStats, Finding, LLMCall

OPTIMISTIC_COST_CAP = 0.9
SHORT_SAMPLE_DAYS = 7.0
# Detectors that still work on aggregated usage exports (token totals per bucket, no
# per-request rows): the others need prompt hashes, traces or per-call output lengths.
TOTALS_DETECTORS = ("rightsizing", "batch")
TOTALS_WARNING = (
    "These logs are usage totals, not per-call logs: only the smaller-model and batch "
    "checks ran. Caching, retries, duplicate requests, output caps, agent loops and context "
    "growth need per-call logs (for example a Langfuse export)."
)


class MixedGranularityError(ValueError):
    """Per-call logs and usage totals in one audit (they would double-count the same spend)."""

# Fields the detectors depend on: (label, what a missing field hides).
COMPLETENESS_FIELDS: dict[str, tuple[str, str]] = {
    "call_site": (
        "call_site",
        "Without it every call pools into 'unknown', so findings cannot point at a feature.",
    ),
    "prefix": (
        "prefix_hash or prefix_tokens",
        "Exact prompt-caching replay needs it on calls that reuse a stable system prompt; "
        "elsewhere only the low-confidence 'prompt likely not cached' check runs.",
    ),
    "trace_id": (
        "trace_id",
        "Needed on agent steps only: without it, growing agent context and runaway agent "
        "loops cannot be checked.",
    ),
    "user_facing": (
        "user_facing",
        "The batch check falls back to call-site names (cron, nightly, job...) and "
        "metadata.job.",
    ),
    "max_tokens": (
        "max_tokens",
        "The output-cap check counts calls without it as uncapped; if your logs drop the "
        "field, treat that finding with care.",
    ),
    "prompt_hash": (
        "prompt_hash",
        "Retries and duplicate requests cannot be checked without it (or the prompt text, "
        "which is hashed on read).",
    ),
}


def _span_days_shown(start: datetime, end: datetime) -> float:
    """Span between the first and last call in days, rounded to one decimal as displayed.

    Logs that cover 7 calendar days span slightly less than 7.0 days from first to last
    call (e.g. 6.98), so the short-sample check uses the rounded value it prints.
    """
    return math.floor((end - start).total_seconds() / 86400.0 * 10 + 0.5) / 10


def _call_cost(call: LLMCall, pricing: PricingTable) -> float | None:
    if call.cost_usd is not None:
        return call.cost_usd
    return pricing.cost(call)


def _site_stats(
    calls: list[LLMCall], pricing: PricingTable, monthly_factor: float
) -> tuple[list[CallSiteStats], float, list[str]]:
    sites: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "models": set(),
            "calls": 0,
            "errors": 0,
            "in": 0,
            "out": 0,
            "read": 0,
            "cost": 0.0,
            "outputs": [],
        }
    )
    unpriced: set[str] = set()
    total = 0.0
    for call in calls:
        s = sites[call.call_site]
        s["models"].add(call.model)
        s["calls"] += call.requests
        s["errors"] += call.requests if call.status == "error" else 0
        s["in"] += call.input_tokens
        s["out"] += call.output_tokens
        s["read"] += call.cache_read_tokens
        # For an aggregated row this is the average output per request in the bucket.
        s["outputs"].append(call.output_tokens / max(call.requests, 1))
        cost = _call_cost(call, pricing)
        if cost is None:
            unpriced.add(call.model)
        else:
            s["cost"] += cost
            total += cost
    stats = [
        CallSiteStats(
            call_site=name,
            models=sorted(s["models"]),
            calls=s["calls"],
            errors=s["errors"],
            input_tokens=s["in"],
            output_tokens=s["out"],
            cache_read_tokens=s["read"],
            cost_usd=s["cost"],
            monthly_cost_usd=s["cost"] * monthly_factor,
            p50_output_tokens=percentile(s["outputs"], 50),
            p95_output_tokens=percentile(s["outputs"], 95),
        )
        for name, s in sites.items()
    ]
    stats.sort(key=lambda x: (-x.monthly_cost_usd, x.call_site))
    return stats, total, sorted(unpriced)


def is_billing_only(finding: Finding) -> bool:
    """True when the fix changes billing, not outputs: no replay needed and low risk."""
    return not finding.needs_replay and finding.risk == "low"


def data_completeness(calls: list[LLMCall]) -> dict[str, float]:
    """Share of calls (0..1) that carry each field in ``COMPLETENESS_FIELDS``."""
    n = len(calls)
    if not n:
        return {key: 0.0 for key in COMPLETENESS_FIELDS}
    counts = dict.fromkeys(COMPLETENESS_FIELDS, 0)
    for c in calls:
        counts["call_site"] += c.call_site not in ("", "unknown")
        counts["prefix"] += bool(c.prefix_hash) or c.prefix_tokens is not None
        counts["trace_id"] += c.trace_id is not None
        counts["user_facing"] += c.user_facing is not None
        counts["max_tokens"] += c.max_tokens is not None
        counts["prompt_hash"] += bool(c.prompt_hash)
    return {key: counts[key] / n for key in COMPLETENESS_FIELDS}


def _split_ranges(
    findings: list[Finding], stats: list[CallSiteStats]
) -> tuple[float, float, float, float]:
    """(billing conservative, billing optimistic, quality conservative, quality optimistic).

    Per call-site, billing-only findings use the usual rules (largest single finding; sum
    capped at 90% of spend). Quality findings get the headroom left after the billing
    optimistic, so the two optimistic figures add up to the total optimistic figure.
    """
    monthly = {s.call_site: s.monthly_cost_usd for s in stats}
    bill: dict[str, list[float]] = defaultdict(list)
    qual: dict[str, list[float]] = defaultdict(list)
    for f in findings:
        (bill if is_billing_only(f) else qual)[f.call_site].append(f.est_monthly_savings_usd)
    b_lo = b_hi = q_lo = q_hi = 0.0
    for site in set(bill) | set(qual):
        cap = OPTIMISTIC_COST_CAP * monthly.get(site, 0.0)
        b_opt = min(cap, sum(bill[site])) if bill[site] else 0.0
        q_opt = min(cap - b_opt, sum(qual[site])) if qual[site] else 0.0
        b_hi += b_opt
        q_hi += q_opt
        b_lo += min(max(bill[site]), b_opt) if bill[site] else 0.0
        q_lo += min(max(qual[site]), q_opt) if qual[site] else 0.0
    return b_lo, b_hi, q_lo, q_hi


def _savings_range(findings: list[Finding], stats: list[CallSiteStats]) -> tuple[float, float]:
    """Per call-site: conservative = largest single finding; optimistic = min(0.9 * monthly
    cost, sum of findings). Conservative is capped at the optimistic value. Totals are sums."""
    monthly = {s.call_site: s.monthly_cost_usd for s in stats}
    by_site: dict[str, list[float]] = defaultdict(list)
    for f in findings:
        by_site[f.call_site].append(f.est_monthly_savings_usd)
    conservative = 0.0
    optimistic = 0.0
    for site, values in by_site.items():
        opt = min(OPTIMISTIC_COST_CAP * monthly.get(site, 0.0), sum(values))
        conservative += min(max(values), opt)
        optimistic += opt
    return conservative, optimistic


def run_audit(
    calls: list[LLMCall],
    pricing: PricingTable,
    thresholds: dict[str, dict[str, Any]] | None = None,
    now: datetime | None = None,
) -> AuditResult:
    """Audit ``calls``: per-call-site stats, findings (highest savings first) and a savings range.

    Detector failures never abort the audit; they become warnings. Aggregated rows (usage
    totals) run only ``TOTALS_DETECTORS``; mixing them with per-call rows raises
    ``MixedGranularityError``.
    """
    generated = now or datetime.now(timezone.utc)
    warnings: list[str] = []
    totals = any(c.aggregated for c in calls)
    if totals and not all(c.aggregated for c in calls):
        raise MixedGranularityError(
            "the input mixes per-call logs with usage totals; audit them separately so the "
            "same spend is not counted twice"
        )
    if not calls:
        return AuditResult(
            generated_at=generated,
            period_start=generated,
            period_end=generated,
            period_days=1.0,
            total_calls=0,
            total_cost_usd=0.0,
            monthly_cost_usd=0.0,
            call_sites=[],
            findings=[],
            savings_conservative_monthly_usd=0.0,
            savings_optimistic_monthly_usd=0.0,
            unpriced_models=[],
            warnings=["No calls to analyze."],
            pricing_as_of=pricing.as_of,
            tool_version=__version__,
            data_completeness=data_completeness(calls),
        )
    start = min(c.timestamp for c in calls)
    end = max(
        c.timestamp + timedelta(seconds=c.bucket_seconds or 0) if totals else c.timestamp
        for c in calls
    )
    period_days = max((end - start).total_seconds() / 86400.0, 1.0)
    monthly_factor = 30.0 / period_days
    ctx = DetectorContext.for_period(period_days, thresholds)

    stats, total_cost, unpriced = _site_stats(calls, pricing, monthly_factor)
    findings: list[Finding] = []
    if totals:
        warnings.append(TOTALS_WARNING)
    for name, detect in ALL_DETECTORS:
        if totals and name not in TOTALS_DETECTORS:
            continue
        try:
            findings.extend(detect(calls, pricing, ctx))
        except Exception as exc:  # a bad row must never take the audit down
            warnings.append(f"Detector {name} failed and was skipped ({exc.__class__.__name__}).")
    findings = [f for f in findings if f.est_monthly_savings_usd > 0]
    findings.sort(key=lambda f: (-f.est_monthly_savings_usd, f.call_site, f.detector))
    conservative, optimistic = _savings_range(findings, stats)
    b_lo, b_hi, q_lo, q_hi = _split_ranges(findings, stats)
    span = _span_days_shown(start, end)
    if span < SHORT_SAMPLE_DAYS:
        warnings.append(
            f"Short sample: the logs span {span:.1f} days (under {SHORT_SAMPLE_DAYS:g}); "
            "monthly figures are extrapolated and may be unreliable."
        )
    is_sample = any(c.metadata.get("sample") is True for c in calls)
    return AuditResult(
        generated_at=generated,
        period_start=start,
        period_end=end,
        period_days=period_days,
        total_calls=sum(c.requests for c in calls),
        total_cost_usd=total_cost,
        monthly_cost_usd=total_cost * monthly_factor,
        call_sites=stats,
        findings=findings,
        savings_conservative_monthly_usd=conservative,
        savings_optimistic_monthly_usd=optimistic,
        unpriced_models=unpriced,
        warnings=warnings,
        pricing_as_of=pricing.as_of,
        tool_version=__version__,
        data_label="sample" if is_sample else None,
        savings_billing_conservative_monthly_usd=b_lo,
        savings_billing_optimistic_monthly_usd=b_hi,
        savings_quality_conservative_monthly_usd=q_lo,
        savings_quality_optimistic_monthly_usd=q_hi,
        # Field-level completeness describes per-call logs; it is meaningless for totals.
        data_completeness={} if totals else data_completeness(calls),
        granularity="totals" if totals else "per_call",
    )
