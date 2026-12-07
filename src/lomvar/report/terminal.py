"""Terminal summary."""

from __future__ import annotations

from lomvar.report import (
    BILLING_LABEL,
    QUALITY_LABEL,
    SAMPLE_BANNER,
    TOTALS_BANNER,
    basis_line,
    completeness_rows,
    kind_label,
    money,
    money_range,
    pct_range,
    period_label,
    site_cost_text,
    split_ranges,
)
from lomvar.schema import AuditResult


def render_terminal(result: AuditResult, color: bool) -> str:
    """Short plain-text summary; ANSI styling only when ``color`` is true."""

    def style(text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if color else text

    r = result
    spend = r.monthly_cost_usd
    b_lo, b_hi, q_lo, q_hi = split_ranges(r)

    def rng(lo: float, hi: float) -> str:
        return f"{money_range(lo, hi)} per month ({pct_range(lo, hi, spend)} of spend)"

    lines = []
    if r.data_label == "sample":
        lines += [style(f"*** {SAMPLE_BANNER.upper().rstrip('.')} ***", "1;35"), ""]
    if r.granularity == "totals":
        lines += [style(TOTALS_BANNER, "1;33"), ""]
    lines += [
        style("Lomvar audit", "1"),
        f"Period: {period_label(r)}; {r.total_calls:,} calls",
        "",
        f"Monthly AI spend:      {money(spend)}",
        f"{BILLING_LABEL + ' savings:':<23}" + style(rng(b_lo, b_hi), "32")
        + "; no change to outputs",
        f"{QUALITY_LABEL + ':':<23}{rng(q_lo, q_hi)}; test quality before shipping",
        f"{'Together:':<23}"
        + rng(r.savings_conservative_monthly_usd, r.savings_optimistic_monthly_usd),
        f"Findings:              {len(r.findings)}",
        basis_line(r),
    ]
    if r.findings:
        lines += ["", style("Top findings", "1")]
        for f in sorted(r.findings, key=lambda x: x.est_monthly_savings_usd, reverse=True)[:5]:
            lines.append(
                f"  {money(f.est_monthly_savings_usd):>9}/mo  {f.call_site}: {f.title} "
                f"[{kind_label(f).lower()}; confidence {f.confidence}, risk {f.risk}]"
            )
    if r.call_sites:
        lines += ["", style("Biggest call-sites", "1")]
        for c in r.call_sites[:5]:
            cost = site_cost_text(r, c.call_site, c.monthly_cost_usd)
            unit = "" if cost == "Not priced" else "/mo"
            lines.append(f"  {cost + unit:>12}  {c.call_site} ({c.calls:,} calls)")
    if r.unpriced_models:
        lines += ["", style("Unpriced models: " + ", ".join(r.unpriced_models), "33")]
    gaps = [(label, share) for label, share, hides in completeness_rows(r) if hides]
    if gaps:
        lines.append(
            "Fields on fewer than 90% of calls: "
            + ", ".join(f"{label} ({share:.0%})" for label, share in gaps)
            + ". See 'What your logs let us check' in the report."
        )
    for w in r.warnings:
        lines.append(style(f"Warning: {w}", "33"))
    lines += ["", f"Pricing as of {r.pricing_as_of}."]
    return "\n".join(lines) + "\n"
