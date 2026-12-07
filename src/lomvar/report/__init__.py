"""Report renderers (HTML, Markdown, JSON, terminal) for an AuditResult.

Shared formatting helpers live here. No renderer ever prints prompt or response text:
the data types do not carry any, and evidence values are length-capped as a second guard.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from lomvar.schema import AuditResult, Finding

TAGLINE = "Generated locally. No prompts or responses included."
DISCLAIMER = "Estimates, not guarantees."
SAMPLE_BANNER = "Sample data, not a real audit."
SAMPLE_DETAIL = (
    "These logs come from `lomvar sample`: a fictional company with synthetic traffic."
)
TOTALS_BANNER = "Usage totals, not per-call logs: only 2 of 8 checks ran."
TOTALS_DETAIL = (
    "This input holds token totals per time bucket (for example an OpenAI usage export), so "
    "only the smaller-model and batch checks could run, and smaller-model findings stay low "
    "confidence. Prompt caching, retries, duplicate requests, output caps, agent loops and "
    "context growth need per-call logs, such as a Langfuse export."
)
BILLING_LABEL = "Billing-only"
QUALITY_LABEL = "Needs a quality test"
BILLING_NOTE = "No change to outputs: caching, batch, retries, duplicate requests."
QUALITY_NOTE = "Smaller models, output caps, step limits: test quality before shipping."

DETECTOR_NOTES: dict[str, tuple[str, str]] = {
    "caching": (
        "Prompt caching",
        "Replays calls in time order. A call is a cache hit if the previous call with the same "
        "stable prefix came within the cache lifetime. Savings = current prefix cost minus cost "
        "with caching.",
    ),
    "rightsizing": (
        "Smaller model",
        "Flags call-sites with short outputs or simple task types that run on a large model. "
        "Savings = cost on the current model minus the same tokens on the next model down.",
    ),
    "batch": (
        "Batch discount",
        "Flags high-volume, non-interactive call-sites not using a batch API. "
        "Savings = current cost times the batch discount.",
    ),
    "output_cap": (
        "Output cap",
        "Flags call-sites with no max_tokens and a long tail of very long outputs. "
        "Savings = cost of output tokens above the 95th percentile.",
    ),
    "context_growth": (
        "Growing context",
        "Flags agent runs that re-send a growing context. Assumes caching would hit on 80% of "
        "re-sent tokens.",
    ),
    "retries": (
        "Retries",
        "Counts repeat calls within 60 seconds with identical requests, plus failed calls that "
        "still billed tokens.",
    ),
    "loops": (
        "Runaway loops",
        "Counts the cost of agent steps beyond step 25 in a single trace.",
    ),
    "duplicates": (
        "Duplicate calls",
        "Counts identical requests repeated more than 60 seconds apart within 24 hours; a cache "
        "of results would avoid them.",
    ),
}

_EVIDENCE_CAP = 300

# Evidence keys -> human labels. Values get units from the key's suffix (see evidence_rows).
EVIDENCE_LABELS: dict[str, str] = {
    "calls": "Calls",
    "prefix_hash": "Prefix hash",
    "prefix_tokens": "Stable prefix",
    "prefix_tokens_estimated": "Prefix size estimated from text",
    "prefix_tokens_sent": "Prefix tokens sent",
    "existing_cache_read_tokens": "Already read from cache",
    "existing_read_ratio": "Cache hit rate today",
    "ttl_seconds": "Cache lifetime",
    "replayed_hits": "Replayed cache hits",
    "replayed_writes": "Replayed cache writes",
    "input_per_mtok": "Input price",
    "output_per_mtok": "Output price",
    "cache_read_per_mtok": "Cache read price",
    "cache_write_per_mtok": "Cache write price",
    "long_prompt_priced_calls": "Calls at long-prompt prices",
    "current_prefix_cost_usd": "Prefix cost today",
    "cached_prefix_cost_usd": "Prefix cost with caching",
    "period_savings_usd": "Savings in the analyzed period",
    "monthly_factor": "Monthly factor (30 days / period)",
    "assumption": "Assumption",
    "median_input_tokens": "Input, median",
    "median_gap_seconds": "Time between calls, median",
    "assumed_stable_prefix_share": "Assumed stable share of input",
    "assumed_prefix_tokens": "Assumed stable prefix",
    "p90_output_tokens": "Output, 90th percentile",
    "task_type_simple_share": "Calls labelled as a simple task",
    "task_type_simple": "Labelled as a simple task",
    "name_matches_simple_keyword": "Call-site name suggests a simple task",
    "downshift_model": "Cheaper model to test",
    "current_cost_usd": "Cost today",
    "downshift_cost_usd": "Cost on the cheaper model",
    "non_user_facing_share": "Calls marked not user-facing",
    "user_facing_share": "Calls marked user-facing",
    "job_share": "Calls marked as jobs",
    "matched_by": "Recognized as background work by",
    "non_batch_cost_usd": "Cost of non-batch calls",
    "batch_discount": "Batch discount",
    "uncapped_share": "Calls without max_tokens",
    "p50_output_tokens": "Output, median",
    "p95_output_tokens": "Output, 95th percentile",
    "p99_output_tokens": "Output, 99th percentile",
    "p99_to_p50_ratio": "Longest vs typical output",
    "suggested_max_tokens": "Suggested max_tokens",
    "excess_output_tokens": "Output tokens above the cap",
    "traces": "Agent runs",
    "steps": "Steps in those runs",
    "resent_uncached_tokens": "Re-sent uncached tokens",
    "mean_growth_ratio": "Input growth, first to last step",
    "assumed_hit_rate": "Assumed cache hit rate",
    "repeat_calls": "Repeated calls",
    "billed_error_calls": "Failed calls that billed",
    "counted_in_both": "Counted in both",
    "window_seconds": "Window",
    "traces_over_limit": "Runs over the step limit",
    "step_limit": "Step limit",
    "steps_in_those_traces": "Steps in those runs",
    "steps_beyond_limit": "Steps beyond the limit",
    "longest_trace_steps": "Longest run",
    "distinct_requests": "Distinct requests",
    "repeats_at_temperature_0": "Repeats at temperature 0",
    "min_gap_seconds": "Minimum gap between repeats",
}
_SHARE_KEYS = {"assumed_stable_prefix_share", "assumed_hit_rate", "batch_discount"}


def money(value: float) -> str:
    """Format USD: ``$12,345`` for 100 and up, ``$12.34`` below, ``<$0.01`` for dust."""
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 100:
        return f"{sign}${v:,.0f}"
    if 0 < v < 0.005:
        return "<$0.01"
    return f"{sign}${v:,.2f}"


def money_range(lo: float, hi: float) -> str:
    """'$1,200 to $1,500', or one figure when the two round to (nearly) the same amount."""
    if money(lo) == money(hi) or hi - lo <= 0.01 * abs(hi):
        return money(hi)
    return f"{money(lo)} to {money(hi)}"


def pct_range(lo: float, hi: float, whole: float) -> str:
    """'12% to 15%', or one figure when both round to the same percentage."""
    a, b = pct(lo, whole), pct(hi, whole)
    return a if a == b else f"{a} to {b}"


def pct(part: float, whole: float) -> str:
    """Percentage of whole as ``12%`` (``0%`` when whole is zero)."""
    if whole <= 0:
        return "0%"
    p = 100.0 * part / whole
    return f"{p:.0f}%" if p >= 1 or p == 0 else "<1%"


def num(value: float) -> str:
    """Integer with thousands separators."""
    return f"{value:,.0f}"


def when(value: datetime) -> str:
    """Compact UTC timestamp."""
    return value.strftime("%Y-%m-%d %H:%M UTC")


def day(value: datetime) -> str:
    return value.strftime("%Y-%m-%d")


def period_label(result: AuditResult) -> str:
    """Audit period as text, e.g. ``2026-11-01 to 2026-11-14 (14.0 days)``."""
    return f"{day(result.period_start)} to {day(result.period_end)} ({result.period_days:.1f} days)"


def evidence_text(value: Any) -> str:
    """Scalar or JSON text for an evidence value, capped in length."""
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, default=str, sort_keys=True)
    elif isinstance(value, float):
        text = f"{value:,.4g}" if abs(value) < 1000 else f"{value:,.0f}"
    else:
        text = str(value)
    return text if len(text) <= _EVIDENCE_CAP else text[: _EVIDENCE_CAP - 1] + "..."


def evidence_value(key: str, value: Any) -> str:
    """Evidence value with a unit chosen from its key (tokens, $, %, seconds, x)."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if not isinstance(value, (int, float)):
        return evidence_text(value)
    if key.endswith("_per_mtok"):
        return f"${value:,.4g} per million tokens"
    if key.endswith("_usd"):
        return money(value)
    if key.endswith(("_share", "_read_ratio")) or key in _SHARE_KEYS:
        return f"{100 * value:.0f}%"
    if key.endswith("_seconds"):
        return f"{value:,.0f} s"
    if key == "monthly_factor":
        return f"{value:,.2f}x"
    if key.endswith("_ratio"):
        return f"{value:,.1f}x"
    if key.endswith("_tokens") or key in ("prefix_tokens", "suggested_max_tokens"):
        return f"{value:,.0f} tokens"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}"


def evidence_rows(finding: Finding) -> list[tuple[str, str]]:
    """(label, value with unit) pairs for display; raw keys stay in the JSON output."""
    rows = []
    for key, value in finding.evidence.items():
        label = EVIDENCE_LABELS.get(key) or key.replace("_", " ").capitalize()
        rows.append((label, evidence_value(key, value)))
    return rows


def days_text(result: AuditResult) -> str:
    """Span of the logs in days for prose ('14', '3.5', '0.3'); not the clamped period."""
    span = (result.period_end - result.period_start).total_seconds() / 86400.0
    d = round(span, 1)
    return f"{d:.0f}" if d.is_integer() else f"{d:.1f}"


def basis_line(result: AuditResult) -> str:
    """The line shown under the savings headline."""
    d = days_text(result)
    return f"Based on {d} day{'s' if d != '1' else ''} of data. {DISCLAIMER}"


def split_ranges(result: AuditResult) -> tuple[float, float, float, float]:
    """(billing lo, billing hi, quality lo, quality hi); recomputed for old results."""
    values = (
        result.savings_billing_conservative_monthly_usd,
        result.savings_billing_optimistic_monthly_usd,
        result.savings_quality_conservative_monthly_usd,
        result.savings_quality_optimistic_monthly_usd,
    )
    if any(values) or not result.findings:
        return values
    from lomvar.analyze import _split_ranges

    return _split_ranges(result.findings, result.call_sites)


def billing_only(finding: Finding) -> bool:
    """Same rule as the analysis: no replay needed and low risk."""
    from lomvar.analyze import is_billing_only

    return is_billing_only(finding)


def kind_label(finding: Finding) -> str:
    return BILLING_LABEL if billing_only(finding) else QUALITY_LABEL


def unpriced_sites(result: AuditResult) -> set[str]:
    """Call-sites whose every model has no price (their $0 is unknown, not free)."""
    unpriced = set(result.unpriced_models)
    return {
        c.call_site
        for c in result.call_sites
        if c.monthly_cost_usd == 0 and c.models and set(c.models) <= unpriced
    }


def partly_priced_sites(result: AuditResult) -> set[str]:
    """Call-sites with some calls on unpriced models (spend shown is a lower bound)."""
    unpriced = set(result.unpriced_models)
    full = unpriced_sites(result)
    return {
        c.call_site
        for c in result.call_sites
        if c.call_site not in full and unpriced & set(c.models)
    }


def site_cost_text(result: AuditResult, call_site: str, monthly: float) -> str:
    """'$1,234', 'Not priced', or '$1,234 (partly priced)'."""
    if call_site in unpriced_sites(result):
        return "Not priced"
    if call_site in partly_priced_sites(result):
        return f"{money(monthly)} (partly priced)"
    return money(monthly)


def completeness_rows(result: AuditResult) -> list[tuple[str, float, str]]:
    """(field label, share of calls, what a gap hides or '') for the method section."""
    from lomvar.analyze import COMPLETENESS_FIELDS

    rows = []
    for key, (label, hides) in COMPLETENESS_FIELDS.items():
        if key not in result.data_completeness:
            continue
        share = result.data_completeness[key]
        rows.append((label, share, hides if share < 0.9 else ""))
    return rows


def top_actions(result: AuditResult, n: int = 3) -> list[Finding]:
    """The n findings with the highest savings."""
    return sorted(result.findings, key=lambda f: f.est_monthly_savings_usd, reverse=True)[:n]


def savings_by_site(result: AuditResult) -> dict[str, float]:
    """Optimistic monthly savings per call-site, capped at 90% of that site's spend."""
    sums: dict[str, float] = {}
    for f in result.findings:
        sums[f.call_site] = sums.get(f.call_site, 0.0) + f.est_monthly_savings_usd
    caps = {c.call_site: 0.9 * c.monthly_cost_usd for c in result.call_sites}
    return {k: min(v, caps.get(k, v)) for k, v in sums.items()}


def detectors_in_use(result: AuditResult) -> list[str]:
    """Detector ids to document: all known ones, plus any unknown id found in findings."""
    ids = list(DETECTOR_NOTES)
    if result.granularity == "totals":
        from lomvar.analyze import TOTALS_DETECTORS

        ids = [i for i in ids if i in TOTALS_DETECTORS]
    ids += sorted({f.detector for f in result.findings if f.detector not in DETECTOR_NOTES})
    return ids
