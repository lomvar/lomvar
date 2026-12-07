"""Markdown report."""

from __future__ import annotations

from lomvar.report import (
    BILLING_LABEL,
    BILLING_NOTE,
    DETECTOR_NOTES,
    DISCLAIMER,
    QUALITY_LABEL,
    QUALITY_NOTE,
    SAMPLE_BANNER,
    SAMPLE_DETAIL,
    TAGLINE,
    TOTALS_BANNER,
    TOTALS_DETAIL,
    basis_line,
    completeness_rows,
    detectors_in_use,
    evidence_rows,
    kind_label,
    money,
    money_range,
    num,
    pct,
    pct_range,
    period_label,
    site_cost_text,
    split_ranges,
    when,
)
from lomvar.schema import AuditResult


def _cell(text: str) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(result: AuditResult) -> str:
    """Render the audit as Markdown (tables and bullets, no prompt or response text)."""
    r = result
    out: list[str] = []
    if r.data_label == "sample":
        out += [f"> **{SAMPLE_BANNER}** {SAMPLE_DETAIL}", ""]
    if r.granularity == "totals":
        out += [f"> **{TOTALS_BANNER}** {TOTALS_DETAIL}", ""]
    out += ["# Lomvar audit", ""]
    out.append(f"Period: {period_label(r)}. Generated {when(r.generated_at)}. {TAGLINE}")
    out += ["", "## Headline", ""]
    spend = r.monthly_cost_usd
    b_lo, b_hi, q_lo, q_hi = split_ranges(r)
    out.append(f"- Monthly AI spend (normalized to 30 days): **{money(spend)}**")
    out.append(
        f"- {BILLING_LABEL} savings: **{money_range(b_lo, b_hi)}** a month "
        f"({pct_range(b_lo, b_hi, spend)} of spend). {BILLING_NOTE}"
    )
    out.append(
        f"- {QUALITY_LABEL}: **{money_range(q_lo, q_hi)}** a month "
        f"({pct_range(q_lo, q_hi, spend)} of spend). {QUALITY_NOTE}"
    )
    out.append(
        f"- Together: {money(r.savings_conservative_monthly_usd)} to "
        f"{money(r.savings_optimistic_monthly_usd)} a month "
        f"({pct(r.savings_conservative_monthly_usd, spend)} to "
        f"{pct(r.savings_optimistic_monthly_usd, spend)} of spend), conservative to optimistic"
    )
    out.append(f"- Findings: **{len(r.findings)}** across {r.total_calls:,} calls")
    out += ["", f"_{basis_line(r)}_"]
    out += ["", "## Top actions", ""]
    top = sorted(r.findings, key=lambda f: f.est_monthly_savings_usd, reverse=True)[:3]
    if not top:
        out.append("No savings found.")
    for i, f in enumerate(top, 1):
        tag = " Test quality before shipping." if f.needs_replay else ""
        out.append(
            f"{i}. **{f.title}** (`{f.call_site}`): {money(f.est_monthly_savings_usd)}/month. "
            f"{kind_label(f)}. Confidence: {f.confidence}. Risk: {f.risk}. "
            f"{f.recommendation}{tag}"
        )
    out += ["", "## All findings", ""]
    if r.findings:
        out.append("| Call-site | Issue | Kind | $/month | Confidence | Risk | Change |")
        out.append("| --- | --- | --- | ---: | --- | --- | --- |")
        for f in r.findings:
            out.append(
                f"| `{_cell(f.call_site)}` | {_cell(f.title)} | {kind_label(f)} "
                f"| {money(f.est_monthly_savings_usd)} "
                f"| {f.confidence} | {f.risk} | {_cell(f.recommendation)} |"
            )
        out.append("")
        for f in r.findings:
            if not f.evidence:
                continue
            out.append(f"<details><summary>Evidence: {_cell(f.title)} ({_cell(f.call_site)})"
                       "</summary>\n")
            for label, value in evidence_rows(f):
                out.append(f"- {_cell(label)}: {_cell(value)}")
            out += ["", "</details>", ""]
    else:
        out.append("No findings.")
    out += ["", "## Call-sites", ""]
    out.append("| Call-site | Calls | Models | $/month | Cache hit | p50 out | p95 out | Errors |")
    out.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for c in r.call_sites:
        out.append(
            f"| `{_cell(c.call_site)}` | {c.calls:,} | {_cell(', '.join(c.models))} "
            f"| {site_cost_text(r, c.call_site, c.monthly_cost_usd)} "
            f"| {c.cache_hit_ratio * 100:.0f}% "
            f"| {num(c.p50_output_tokens)} | {num(c.p95_output_tokens)} | {c.errors:,} |"
        )
    out += ["", "## Method and assumptions", ""]
    for d in detectors_in_use(r):
        label, text = DETECTOR_NOTES.get(d, (d, "Custom detector."))
        out.append(f"- **{label}** (`{d}`): {text}")
    out.append(f"- Pricing table as of {r.pricing_as_of}. Run `lomvar pricing` for sources.")
    if r.unpriced_models:
        out.append(
            "- Unpriced models (shown as Not priced; excluded from spend, savings and "
            "percentages): " + ", ".join(r.unpriced_models)
        )
    for w in r.warnings:
        out.append(f"- Warning: {w}")
    rows = completeness_rows(r)
    if rows:
        out += ["", "### What your logs let us check", ""]
        for label, share, hides in rows:
            out.append(f"- **{label}**: on {share:.0%} of calls." + (f" {hides}" if hides else ""))
    footer = f"Lomvar {r.tool_version}. {DISCLAIMER}"
    if r.data_label == "sample":
        footer += f" {SAMPLE_BANNER}"
    out += ["", footer, ""]
    return "\n".join(out)
