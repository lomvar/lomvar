"""Self-contained HTML report: inline CSS, inline SVG, no JavaScript, nothing loaded."""

from __future__ import annotations

import re
from html import escape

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
    billing_only,
    completeness_rows,
    detectors_in_use,
    evidence_rows,
    money,
    money_range,
    num,
    pct,
    pct_range,
    period_label,
    savings_by_site,
    site_cost_text,
    split_ranges,
    top_actions,
    unpriced_sites,
    when,
)
from lomvar.schema import AuditResult, Finding

CSS = """
:root{color-scheme:light dark;--bg:#f6f8fa;--card:#fff;--text:#16202e;--muted:#4a5565;
--line:#d5dbe3;--save:#0b6b4a;--save-bg:#e3f4ec;--bar:#52627a;--accent:#1a4fb4;
--warn-bg:#fff4d6;--warn-text:#6b4600;--warn-line:#d9a400;--replay-line:#8a6100;
--banner-bg:#3a2a7a;--banner-text:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#0e1520;--card:#161f2d;--text:#e7ecf3;
--muted:#a6b2c3;--line:#2c3a4f;--save:#5fd8a6;--save-bg:#12392c;--bar:#7f90aa;--accent:#8db4ff;
--warn-bg:#3a2e0a;--warn-text:#ffd978;--warn-line:#a98200;--replay-line:#d9a400;
--banner-bg:#4b3a99;--banner-text:#fff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);line-height:1.5;font-size:16px;
font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:0 auto;padding:24px 16px 48px}
header h1{margin:0 0 4px;font-size:1.6rem}
header p{margin:2px 0;color:var(--muted)}
.brand{font-weight:700;letter-spacing:.02em;color:var(--accent)}
section{margin-top:36px}
h2{font-size:1.2rem;margin:0 0 4px}
.lead{margin:0 0 14px;color:var(--muted)}
.lead strong{color:var(--text)}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.kpi .label{color:var(--muted);font-size:.85rem;text-transform:uppercase;letter-spacing:.05em}
.kpi .value{font-size:1.9rem;font-weight:700;margin-top:4px}
.kpi .sub{color:var(--muted);font-size:.9rem}
.kpi.save .value{color:var(--save)}
.notice{margin-top:16px;padding:10px 14px;border-radius:8px;background:var(--warn-bg);
color:var(--warn-text);border:1px solid var(--warn-line)}
.notice a{color:inherit;font-weight:600}
.actions{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.action h3{margin:0 0 6px;font-size:1rem}
.action .amt{font-size:1.5rem;font-weight:700;color:var(--save)}
.action .site{color:var(--muted);font-size:.85rem;overflow-wrap:anywhere}
.action .site code{color:var(--text)}
.badge{display:inline-block;padding:1px 8px;margin:6px 6px 0 0;border:1px solid var(--line);
border-radius:999px;font-size:.78rem;font-weight:600;color:var(--text);background:var(--card)}
.badge.replay{border:2px dashed var(--replay-line)}
.badge.bill{border:2px solid var(--save)}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:.85rem;color:var(--muted);margin:0 0 8px}
.legend i{display:inline-block;width:14px;height:10px;margin-right:6px;vertical-align:baseline}
.legend .s{background:var(--bar)}
.legend .v{background:var(--save-bg);border:2px solid var(--save)}
svg.bars{width:100%;height:auto;display:block}
svg.bars text{fill:var(--text);font-size:12px;font-family:inherit}
svg.bars .m{fill:var(--muted)}
.b-spend{fill:var(--bar)}.b-save{fill:var(--save-bg);stroke:var(--save);stroke-width:2}
.tablewrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);
font-size:.92rem}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:.78rem;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
td.n,th.n{text-align:right;white-space:nowrap}
th[scope=row]{font-size:inherit;text-transform:none;letter-spacing:0;color:var(--text);
font-weight:600}
.site{overflow-wrap:anywhere;min-width:13rem}
.nw{white-space:nowrap}
.sr{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;
clip:rect(0 0 0 0);white-space:nowrap;border:0}
.basis{margin:10px 0 0;color:var(--muted);font-size:.92rem}
.basis strong{color:var(--text)}
.sample-banner{position:sticky;top:0;z-index:10;margin:0;padding:10px 16px;text-align:center;
background:var(--banner-bg);color:var(--banner-text);font-size:.95rem}
.sample-banner strong{letter-spacing:.02em}
.totals-note{margin:0;padding:10px 16px;border-left:4px solid var(--warn-line);
background:var(--warn-bg);color:var(--warn-text)}
ul.complete{padding-left:20px;margin:8px 0}
details{margin-top:6px}
summary{cursor:pointer;color:var(--accent);font-size:.85rem}
dl.ev{display:grid;grid-template-columns:max-content 1fr;gap:2px 12px;margin:6px 0 0;
font-size:.82rem}
dl.ev dt{color:var(--muted)}dl.ev dd{margin:0;word-break:break-word}
ul.method{padding-left:20px;margin:8px 0}
footer{margin-top:40px;color:var(--muted);font-size:.85rem;border-top:1px solid var(--line);
padding-top:12px}
a:focus,summary:focus{outline:2px solid var(--accent);outline-offset:2px}
@media (max-width:700px){
.grid3,.actions{grid-template-columns:1fr}
.sample-banner .detail{display:none}
.tablewrap{overflow-x:visible}
table.stack thead{position:absolute;left:-9999px}
table.stack,table.stack tbody,table.stack tr,table.stack td,table.stack th[scope=row]{
display:block;width:100%}
table.stack .site{min-width:0}
table.stack tr{padding:8px 4px;border-bottom:2px solid var(--line)}
table.stack td,table.stack th[scope=row]{border:0;padding:3px 10px;text-align:left!important;
white-space:normal}
table.stack td::before,table.stack th[scope=row]::before{content:attr(data-label) ": ";
color:var(--muted);font-weight:600}
}
@media print{
:root{--bg:#fff;--card:#fff;--text:#000;--muted:#333;--line:#999}
body{background:#fff;font-size:11pt}.card,table{break-inside:avoid}
details:not([open])>*:not(summary){display:block}
.sample-banner{position:static;background:#fff;color:#000;border:2px solid #000}
section{margin-top:20px}a{color:inherit}
}
"""


REPLAY_TAG = '<br><span class="badge replay">Test quality before shipping</span>'


def _e(value: object) -> str:
    return escape(str(value), quote=True)


_SITE_BREAKS = re.compile(r"([._/:-])")


def _site(name: str) -> str:
    """Escaped call-site name that wraps after '.', '_', '/', ':' or '-' before mid-word."""
    return "".join(
        _e(part) + ("<wbr>" if _SITE_BREAKS.fullmatch(part) else "")
        for part in _SITE_BREAKS.split(name)
    )


def _models(models: list[str]) -> str:
    return ", ".join(f'<span class="nw">{_e(m)}</span>' for m in models)


def _badges(f: Finding, levels: bool = True) -> str:
    """Kind badge, then confidence and risk (skipped where the table has columns for them),
    then the replay tag."""
    out = (
        f'<span class="badge bill">{BILLING_LABEL}</span>'
        if billing_only(f)
        else f'<span class="badge">{QUALITY_LABEL}</span>'
    )
    if levels:
        out += (
            f'<span class="badge">Confidence: {_e(f.confidence)}</span>'
            f'<span class="badge">Risk: {_e(f.risk)}</span>'
        )
    if f.needs_replay:
        out += '<span class="badge replay">Test quality before shipping</span>'
    return out


def _evidence(f: Finding) -> str:
    if not f.evidence:
        return ""
    rows = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in evidence_rows(f))
    return (
        f"<details><summary>Evidence ({len(f.evidence)})</summary>"
        f'<dl class="ev">{rows}</dl></details>'
    )


def _trunc(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def _bars_svg(result: AuditResult) -> str:
    hidden = unpriced_sites(result)
    sites = [c for c in result.call_sites if c.call_site not in hidden][:10]
    if not sites:
        return "<p>No priced call-sites.</p>"
    sav = savings_by_site(result)
    width, label_w, right_pad, row_h = 760, 210, 190, 30
    plot_w = width - label_w - right_pad
    top = max(c.monthly_cost_usd for c in sites) or 1.0
    height = row_h * len(sites) + 8
    rows: list[str] = []
    for i, c in enumerate(sites):
        y = 4 + i * row_h
        w = max(2.0, plot_w * c.monthly_cost_usd / top) if c.monthly_cost_usd > 0 else 0.0
        s = min(sav.get(c.call_site, 0.0), c.monthly_cost_usd)
        sw = plot_w * s / top if s > 0 else 0.0
        sw = max(sw, 3.0) if s > 0 else 0.0
        sw = min(sw, w)
        name = _e(_trunc(c.call_site, 32))
        label = f"{_e(c.call_site)}: spend {money(c.monthly_cost_usd)}/month"
        if s > 0:
            label += f", estimated savings {money(s)}/month"
        rows.append(
            f"<g><title>{label}</title>"
            f'<text x="{label_w - 8}" y="{y + 17}" text-anchor="end">{name}</text>'
            f'<rect class="b-spend" x="{label_w}" y="{y + 4}" width="{w:.1f}" height="18" rx="2"/>'
            + (
                f'<rect class="b-save" x="{label_w + w - sw:.1f}" y="{y + 4}" width="{sw:.1f}" '
                f'height="18" rx="2"/>'
                if sw > 0
                else ""
            )
            + f'<text class="m" x="{label_w + w + 8:.1f}" y="{y + 17}">{money(c.monthly_cost_usd)}'
            + (f" · save {money(s)}" if s > 0 else "")
            + "</text></g>"
        )
    desc = (
        f"Horizontal bars for the {len(sites)} priced call-sites with the highest monthly "
        f"spend, largest first: {sites[0].call_site} at {money(sites[0].monthly_cost_usd)} a "
        "month. The outlined part of each bar is the estimated savings. Every figure is also "
        "in the Call-sites table below."
    )
    note = ""
    if hidden:
        note = (
            f'<p class="lead">{len(hidden)} call-site{"s" if len(hidden) != 1 else ""} not '
            f"priced and not drawn: {_e(', '.join(sorted(hidden)))}. Add prices with "
            "<code>--pricing</code>.</p>"
        )
    return (
        f'<svg class="bars" viewBox="0 0 {width} {height}" role="img" '
        'aria-labelledby="chart-title chart-desc">'
        '<title id="chart-title">Monthly spend by call-site, with estimated savings</title>'
        f'<desc id="chart-desc">{_e(desc)}</desc>' + "".join(rows) + "</svg>" + note
    )


def _kpis(r: AuditResult) -> str:
    b_lo, b_hi, q_lo, q_hi = split_ranges(r)
    spend = r.monthly_cost_usd
    rng = money_range

    def share(lo: float, hi: float) -> str:
        return pct_range(lo, hi, spend)

    n_sites = len(r.call_sites)
    lo, hi = r.savings_conservative_monthly_usd, r.savings_optimistic_monthly_usd
    return f"""
<div class="grid3">
<div class="card kpi"><div class="label">Monthly AI spend</div>
<div class="value">{money(spend)}</div>
<div class="sub">Normalized to 30 days from {r.total_calls:,} calls</div></div>
<div class="card kpi save"><div class="label">{BILLING_LABEL} savings</div>
<div class="value">{rng(b_lo, b_hi)}</div>
<div class="sub">{share(b_lo, b_hi)} of spend. {_e(BILLING_NOTE)}</div></div>
<div class="card kpi"><div class="label">{QUALITY_LABEL}</div>
<div class="value">{rng(q_lo, q_hi)}</div>
<div class="sub">{share(q_lo, q_hi)} of spend. {_e(QUALITY_NOTE)}</div></div>
</div>
<p class="basis"><strong>{_e(basis_line(r))}</strong> {len(r.findings)} finding{
        "s" if len(r.findings) != 1 else ""} across {n_sites} call-site{
        "s" if n_sites != 1 else ""}; together {money(lo)} to {money(hi)} a month
({pct(lo, spend)} to {pct(hi, spend)} of spend, conservative to optimistic).</p>"""


def _actions(r: AuditResult) -> str:
    top = top_actions(r)
    if not top:
        return '<p class="lead">No savings found in this sample. Nothing to change.</p>'
    total = sum(f.est_monthly_savings_usd for f in top)
    cards = "".join(
        f'<div class="card action"><h3>{_e(f.title)}</h3>'
        f'<div class="amt">{money(f.est_monthly_savings_usd)}/month</div>'
        f'<div class="site">Call-site <code>{_site(f.call_site)}</code> on '
        f'<span class="nw">{_e(f.model)}</span></div>'
        f"<div>{_badges(f)}</div>"
        f"<p>{_e(f.recommendation)}</p></div>"
        for f in top
    )
    return (
        f'<p class="lead">These {len(top)} changes are worth about <strong>{money(total)}'
        f"/month</strong> before overlap.</p>"
        f'<div class="actions">{cards}</div>'
    )


def _th(*names: tuple[str, str]) -> str:
    return "".join(
        f'<th scope="col"{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}>{name}</th>'
        for name, cls in names
    )


def _findings_table(r: AuditResult) -> str:
    if not r.findings:
        return "<p>No findings.</p>"
    rows = "".join(
        "<tr>"
        f'<th scope="row" data-label="Call-site" class="site">{_site(f.call_site)}</th>'
        f'<td data-label="Issue"><strong>{_e(f.title)}</strong><br>{_e(f.summary)}'
        f"<br>{_badges(f, levels=False)}{_evidence(f)}</td>"
        f'<td data-label="$/month" class="n">{money(f.est_monthly_savings_usd)}</td>'
        f'<td data-label="Confidence">{_e(f.confidence)}</td>'
        f'<td data-label="Risk">{_e(f.risk)}</td>'
        f'<td data-label="Change">{_e(f.recommendation)}</td></tr>'
        for f in r.findings
    )
    head = _th(("Call-site", "site"), ("Issue", ""), ("$/month", "n"), ("Confidence", ""),
               ("Risk", ""), ("Change", ""))
    return (
        '<div class="tablewrap"><table class="stack">'
        '<caption class="sr">All findings, highest monthly savings first</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _sites_table(r: AuditResult) -> str:
    rows = "".join(
        "<tr>"
        f'<th scope="row" data-label="Call-site" class="site">{_site(c.call_site)}</th>'
        f'<td data-label="Calls" class="n">{c.calls:,}</td>'
        f'<td data-label="Models">{_models(c.models)}</td>'
        f'<td data-label="$/month" class="n">'
        f"{_e(site_cost_text(r, c.call_site, c.monthly_cost_usd))}</td>"
        f'<td data-label="Cache hit" class="n">{c.cache_hit_ratio * 100:.0f}%</td>'
        f'<td data-label="p50 output" class="n">{num(c.p50_output_tokens)}</td>'
        f'<td data-label="p95 output" class="n">{num(c.p95_output_tokens)}</td>'
        f'<td data-label="Errors" class="n">{c.errors:,}</td></tr>'
        for c in r.call_sites
    )
    head = _th(("Call-site", "site"), ("Calls", "n"), ("Models", ""), ("$/month", "n"),
               ("Cache hit", "n"), ("p50 output tokens", "n"), ("p95 output tokens", "n"),
               ("Errors", "n"))
    return (
        '<div class="tablewrap"><table class="stack">'
        '<caption class="sr">Every call-site, most expensive first</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"
    )


def _completeness(r: AuditResult) -> str:
    rows = completeness_rows(r)
    if not rows:
        return ""
    items = "".join(
        f"<li><strong>{_e(label)}</strong>: on {share:.0%} of calls."
        + (f" {_e(hides)}" if hides else "")
        + "</li>"
        for label, share, hides in rows
    )
    return (
        '<h3 id="completeness">What your logs let us check</h3>'
        f'<ul class="complete">{items}</ul>'
    )


def _method(r: AuditResult) -> str:
    items = "".join(
        f"<li><strong>{_e(DETECTOR_NOTES.get(d, (d, ''))[0])}</strong> "
        f"(<code>{_e(d)}</code>): {_e(DETECTOR_NOTES.get(d, ('', 'Custom detector.'))[1])}</li>"
        for d in detectors_in_use(r)
    )
    extra = (
        f"<li>Prices come from the pricing table dated {_e(r.pricing_as_of)}. "
        "Run <code>lomvar pricing</code> to see each model's price and source.</li>"
        "<li>The conservative figure is the largest single finding per call-site; the optimistic "
        "figure is the sum of findings, capped at 90% of that call-site's spend. "
        f"{BILLING_LABEL} findings (no replay needed, low risk) are counted first; findings that "
        "need a quality test get the headroom left after them.</li>"
    )
    if r.unpriced_models:
        extra += (
            "<li><strong>Unpriced models</strong> (no price and no reported cost; their "
            "call-sites show “Not priced” and are left out of spend, savings and percentages): "
            f"{_e(', '.join(r.unpriced_models))}</li>"
        )
    for w in r.warnings:
        extra += f"<li><strong>Warning:</strong> {_e(w)}</li>"
    return f'<ul class="method">{items}{extra}</ul>{_completeness(r)}'


def render_html(result: AuditResult, title: str = "Lomvar audit") -> str:
    """Render the full report as one self-contained HTML document (no JavaScript)."""
    r = result
    n_warn = len(r.warnings) + (1 if r.unpriced_models else 0)
    notice = (
        f'<p class="notice" role="note"><strong>Read first:</strong> {n_warn} '
        f'warning{"s" if n_warn != 1 else ""} affect these numbers. '
        '<a href="#method">See method and assumptions</a>.</p>'
        if n_warn
        else ""
    )
    banner = ""
    if r.data_label == "sample":
        banner = (
            f'<p class="sample-banner" role="note"><strong>{_e(SAMPLE_BANNER)}</strong> '
            f"<span class=\"detail\">{_e(SAMPLE_DETAIL.replace('`', ''))}</span></p>"
        )
    if r.granularity == "totals":
        banner += (
            f'<p class="totals-note" role="note"><strong>{_e(TOTALS_BANNER)}</strong> '
            f"{_e(TOTALS_DETAIL)}</p>"
        )
    site_lead = ""
    priced = [c for c in r.call_sites if c.call_site not in unpriced_sites(r)]
    if priced:
        top_site = priced[0]
        site_lead = (
            f'<p class="lead">Your largest call-site, <strong>{_e(top_site.call_site)}</strong>, '
            f"costs <strong>{money(top_site.monthly_cost_usd)}/month</strong> "
            f"({pct(top_site.monthly_cost_usd, r.monthly_cost_usd)} of priced spend). "
            "Bars show spend; the outlined segment is estimated savings.</p>"
        )
    total_found = sum(f.est_monthly_savings_usd for f in r.findings)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(title)}</title>
<style>{CSS}</style></head>
<body>{banner}<main>
<header><p class="brand">Lomvar</p><h1>{_e(title)}</h1>
<p>Audit period: {_e(period_label(r))}. Generated {_e(when(r.generated_at))}.</p>
<p>{_e(TAGLINE)}</p></header>
{_kpis(r)}
{notice}
<section><h2>Top 3 actions</h2>{_actions(r)}</section>
<section><h2>Spend by call-site</h2>{site_lead}
<p class="legend"><span><i class="s"></i>Monthly spend</span>
<span><i class="v"></i>Estimated savings</span></p>
{_bars_svg(r)}</section>
<section><h2>All findings</h2>
<p class="lead">{len(r.findings)} findings add up to <strong>{money(total_found)}/month</strong>
before overlap; the headline range accounts for overlap. Open Evidence for the numbers.</p>
{_findings_table(r)}</section>
<section><h2>Call-sites</h2>
<p class="lead">Every call-site, most expensive first:
<strong>{money(r.monthly_cost_usd)}/month</strong> in total.</p>
{_sites_table(r)}</section>
<section id="method"><h2>Method and assumptions</h2>
<p class="lead">How each number was worked out, and what to double-check.</p>
{_method(r)}</section>
<footer>Lomvar {_e(r.tool_version)}. {_e(DISCLAIMER)}{
        " " + _e(SAMPLE_BANNER) if r.data_label == "sample" else ""}</footer>
</main></body></html>
"""
