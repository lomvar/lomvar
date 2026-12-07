"""Report renderer tests, built from hand-made result objects."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser

from lomvar.report import money, pct
from lomvar.report.html import render_html
from lomvar.report.json_out import to_json
from lomvar.report.markdown import render_markdown
from lomvar.report.terminal import render_terminal
from lomvar.schema import AuditResult, CallSiteStats, Finding

START = datetime(2026, 11, 1, tzinfo=timezone.utc)


def _site(name, models, calls, monthly, hit=0.0, errors=0, p50=120.0, p95=600.0):
    inp = calls * 2000
    return CallSiteStats(
        call_site=name, models=models, calls=calls, errors=errors, input_tokens=inp,
        output_tokens=int(calls * p50), cache_read_tokens=int(inp * hit),
        cost_usd=monthly / 2, monthly_cost_usd=monthly, p50_output_tokens=p50,
        p95_output_tokens=p95,
    )


TITLES = {
    "rightsizing": "Large model on a short task", "caching": "Long prompt not cached",
    "batch": "Background work at full price", "output_cap": "No output length cap",
    "context_growth": "Agent context re-sent without caching", "loops": "Agent runs too many steps",
    "retries": "Retries and failed calls billed", "duplicates": "Identical requests paid again",
}


def _finding(detector, site, model, usd, conf="medium", risk="low", replay=False, **ev):
    return Finding(
        detector=detector, title=TITLES[detector], call_site=site, model=model,
        est_monthly_savings_usd=usd, confidence=conf, risk=risk,
        summary=f"Plain English summary for {site}.",
        recommendation=f"Change {site} to fix {detector}.", evidence=ev or {"calls": 100},
        needs_replay=replay,
    )


def sample_result(**overrides) -> AuditResult:
    """A realistic fake result: 6 call-sites, 8 findings, short sample, one unpriced model."""
    sites = [
        _site("demo.triage_tickets", ["fake-large-1"], 41000, 9800.0, hit=0.0, p50=40, p95=90),
        _site("demo.draft_reply", ["fake-medium-1"], 22000, 6400.0, hit=0.05, p50=300, p95=900),
        _site("demo.nightly_digest", ["fake-medium-1"], 9000, 3100.0, p50=800, p95=1400),
        _site("demo.explain_invoice", ["fake-medium-1"], 7000, 2200.0, p50=500, p95=4000),
        _site("demo.research_agent", ["fake-medium-1"], 5000, 1800.0, hit=0.2, errors=12),
        _site("demo.rerank", ["mystery-model-x"], 30000, 0.0, errors=300, p50=5, p95=8),
    ]
    findings = [
        _finding("rightsizing", "demo.triage_tickets", "fake-large-1", 6100, "medium", "medium",
                 True, calls=41000, p90_output_tokens=60),
        _finding("caching", "demo.draft_reply", "fake-medium-1", 3900, "high", "low",
                 prefix_tokens=3000, hit_rate=0.05),
        _finding("batch", "demo.nightly_digest", "fake-medium-1", 1500, "high", "low",
                 batch_discount=0.5),
        _finding("output_cap", "demo.explain_invoice", "fake-medium-1", 640, "low", "medium", True),
        _finding("context_growth", "demo.research_agent", "fake-medium-1", 420, "low", "low"),
        _finding("loops", "demo.research_agent", "fake-medium-1", 180, "low", "medium"),
        _finding("retries", "demo.rerank", "mystery-model-x", 75.5, "medium", "low"),
        _finding("duplicates", "demo.rerank", "mystery-model-x", 12.25, "medium", "low"),
    ]
    fields = dict(
        generated_at=START + timedelta(days=4, hours=3), period_start=START,
        period_end=START + timedelta(days=4), period_days=4.0, total_calls=114000,
        total_cost_usd=3000.0, monthly_cost_usd=23300.0, call_sites=sites, findings=findings,
        savings_conservative_monthly_usd=9100.0, savings_optimistic_monthly_usd=12800.0,
        unpriced_models=["mystery-model-x"],
        warnings=["Short sample: only 4.0 days of data; monthly figures are extrapolated."],
        pricing_as_of="test", tool_version="0.1.0",
    )
    fields.update(overrides)
    return AuditResult(**fields)


class _Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.attrs = [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend(attrs)


def test_money_format():
    assert money(12345.4) == "$12,345"
    assert money(12.5) == "$12.50"
    assert money(0.001) == "<$0.01"
    assert pct(1, 0) == "0%"
    assert pct(25, 100) == "25%"


def test_html_self_contained_and_no_js():
    html = render_html(sample_result())
    p = _Scan()
    p.feed(html)
    assert "script" not in p.tags
    assert not any(k.startswith("on") for k, _ in p.attrs)
    for tag in ("img", "link", "iframe", "object", "embed"):
        assert tag not in p.tags
    assert not re.search(r"https?://", html)
    assert "url(" not in html and "@import" not in html
    assert "prefers-color-scheme:dark" in html and "@media print" in html
    assert "max-width:700px" in html


def test_html_layout_order_and_content():
    html = render_html(sample_result())
    order = ["Based on 4 days of data. Estimates, not guarantees.", "<h2>Top 3 actions",
             "<h2>Spend by call-site", "<h2>All findings", "<h2>Call-sites",
             "<h2>Method and assumptions"]
    pos = [html.index(s) for s in order]
    assert pos == sorted(pos)
    assert html.rindex("Estimates, not guarantees.") > html.index("<footer>")
    assert "Generated locally. No prompts or responses included." in html
    assert "$23,300" in html and "$9,100 to $12,800" in html
    assert "Short sample" in html and "mystery-model-x" in html
    assert "Test quality before shipping" in html
    assert "Confidence: high" in html and "Risk: medium" in html
    assert html.count("<details>") == 8
    assert "<svg" in html and "<title>" in html


def test_html_escapes_everything():
    evil = '<script>alert(1)</script>"&'
    res = sample_result()
    res.call_sites[0].call_site = evil
    res.findings[0].call_site = evil
    res.findings[0].title = evil
    res.findings[0].evidence = {evil: evil}
    res.warnings = [evil]
    html = render_html(res, title=evil)
    assert "<script" not in html
    assert "&lt;script&gt;" in html


def test_html_empty_findings_and_zero_spend():
    res = sample_result(findings=[], call_sites=[], unpriced_models=[], warnings=[],
                        monthly_cost_usd=0.0, total_cost_usd=0.0,
                        savings_conservative_monthly_usd=0.0, savings_optimistic_monthly_usd=0.0)
    html = render_html(res)
    assert "No savings found" in html
    assert "Read first" not in html


def test_html_bars_top_ten_only():
    res = sample_result()
    res.call_sites = [_site(f"s{i}", ["m"], 10, 100.0 - i) for i in range(15)]
    html = render_html(res)
    assert html.count('class="b-spend"') == 10


def test_markdown():
    md = render_markdown(sample_result())
    assert "# Lomvar audit" in md
    assert "$9,100 to $12,800" in md
    assert "| `demo.draft_reply` |" in md
    assert "Test quality before shipping" in md
    assert "Warning: Short sample" in md
    assert "Estimates, not guarantees." in md


def test_json_roundtrip():
    data = json.loads(to_json(sample_result()))
    assert data["total_calls"] == 114000
    assert len(data["findings"]) == 8
    assert data["generated_at"].startswith("2026-11-05")


def test_terminal_color_toggle():
    res = sample_result()
    plain = render_terminal(res, color=False)
    colored = render_terminal(res, color=True)
    assert "\033[" not in plain
    assert "\033[" in colored
    assert "$9,100 to $12,800" in plain
    assert "Unpriced models: mystery-model-x" in plain


# ---- reviewer: report UX requirements --------------------------------------------------


def test_html_unpriced_call_site_says_not_priced():
    html = render_html(sample_result())
    row = html[html.rindex('class="site">demo.<wbr>rerank</th>'):]
    row = row[: row.index("</tr>")]
    assert "Not priced" in row and "$0" not in row
    # not drawn in the spend chart, and named under it
    svg = html[html.index("<svg"): html.index("</svg>")]
    assert "demo.rerank" not in svg
    assert "not priced and not drawn: demo.rerank" in html
    md = render_markdown(sample_result())
    assert "| `demo.rerank` | 30,000 | mystery-model-x | Not priced |" in md
    few = sample_result()
    few.call_sites = few.call_sites[:2] + few.call_sites[-1:]  # rerank within the top 5
    assert "Not priced  demo.rerank" in render_terminal(few, color=False)


def test_html_call_site_wrapping_and_accessibility():
    html = render_html(sample_result())
    assert "word-break:break-all" not in html and "overflow-wrap:anywhere" in html
    assert ".site{overflow-wrap:anywhere;min-width:13rem}" in html
    assert "demo.<wbr>draft_<wbr>reply" in html  # wraps at separators before mid-word
    assert html.count("<caption") == 2
    assert '<th scope="col"' in html and "<th>" not in html
    assert html.count('<th scope="row" data-label="Call-site" class="site">') == 8 + 6
    assert '<desc id="chart-desc">' in html and "Call-sites table below" in html
    assert 'aria-labelledby="chart-title chart-desc"' in html
    assert "--replay-line:#8a6100" in html  # 5.6:1 against white, above the 3:1 minimum


def test_html_titles_are_human_and_evidence_is_labelled():
    res = sample_result()
    res.findings[1].evidence = {"existing_read_ratio": 0.05, "p95_output_tokens": 410.0,
                                "batch_discount": 0.5, "input_per_mtok": 2.0}
    html = render_html(res)
    assert " issue on " not in html
    assert "<dt>Cache hit rate today</dt><dd>5%</dd>" in html
    assert "<dt>Output, 95th percentile</dt><dd>410 tokens</dd>" in html
    assert "<dt>Batch discount</dt><dd>50%</dd>" in html
    assert "<dt>Input price</dt><dd>$2 per million tokens</dd>" in html
    assert "existing_read_ratio" not in html  # raw keys stay in JSON only
    assert '"existing_read_ratio": 0.05' in to_json(res)


def test_headline_split_billing_first():
    res = sample_result(
        savings_billing_conservative_monthly_usd=5400.0,
        savings_billing_optimistic_monthly_usd=6000.0,
        savings_quality_conservative_monthly_usd=3700.0,
        savings_quality_optimistic_monthly_usd=6800.0,
    )
    html = render_html(res)
    assert html.index("Billing-only savings") < html.index("Needs a quality test")
    assert "$5,400 to $6,000" in html and "$3,700 to $6,800" in html
    md = render_markdown(res)
    assert md.index("Billing-only savings: **$5,400 to $6,000**") < md.index("Needs a quality")
    term = render_terminal(res, color=False)
    assert term.index("Billing-only savings") < term.index("Needs a quality test")
    assert "Based on 4 days of data. Estimates, not guarantees." in term


def test_sample_banner_everywhere_only_for_sample_data():
    plain = sample_result()
    assert "Sample data, not a real audit" not in render_html(plain)
    assert "Sample data, not a real audit" not in render_markdown(plain)
    res = sample_result(data_label="sample")
    html = render_html(res)
    assert html.index('class="sample-banner"') < html.index("<main>")
    assert ".sample-banner{position:sticky" in html
    assert ".sample-banner{position:static;background:#fff" in html  # printed too
    assert render_markdown(res).startswith("> **Sample data, not a real audit.**")
    assert render_terminal(res, color=False).startswith("*** SAMPLE DATA, NOT A REAL AUDIT ***")
    assert json.loads(to_json(res))["data_label"] == "sample"


def test_completeness_section_names_what_is_hidden():
    res = sample_result(data_completeness={
        "call_site": 1.0, "prefix": 0.15, "trace_id": 0.0, "user_facing": 1.0,
        "max_tokens": 0.97, "prompt_hash": 1.0})
    html = render_html(res)
    assert "What your logs let us check" in html
    assert "<strong>trace_id</strong>: on 0% of calls. Needed on agent steps only" in html
    assert "<strong>call_site</strong>: on 100% of calls.</li>" in html
    md = render_markdown(res)
    assert "- **prefix_hash or prefix_tokens**: on 15% of calls. Exact prompt-caching" in md
    term = render_terminal(res, color=False)
    assert "Fields on fewer than 90% of calls: prefix_hash or prefix_tokens (15%), trace_id" in term
