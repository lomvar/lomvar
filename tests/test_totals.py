"""Usage totals (aggregated rows): detector gating, period, counts, pricing tier, reports."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from lomvar.analyze import TOTALS_DETECTORS, MixedGranularityError, run_audit
from lomvar.pricing import PricingTable
from lomvar.report import TOTALS_BANNER
from lomvar.report.html import render_html
from lomvar.report.markdown import render_markdown
from lomvar.report.terminal import render_terminal

DAY = 86400


def _bucket(make_call, day, **overrides):
    """One daily usage bucket: 1,000 requests of ~2,000 input and ~100 output tokens."""
    fields = {
        "minutes": day * 24 * 60,
        "provider": "openai",
        "model": "test-large",
        "call_site": "project:proj_a",
        "input_tokens": 2_000_000,
        "output_tokens": 100_000,
        "requests": 1000,
        "bucket_seconds": DAY,
    }
    fields.update(overrides)
    return make_call(**fields)


def test_only_totals_detectors_run(pricing, make_call):
    calls = [_bucket(make_call, d) for d in range(14)]
    result = run_audit(calls, pricing)
    assert result.granularity == "totals"
    assert result.findings, "short average outputs on a large model should be flagged"
    assert {f.detector for f in result.findings} <= set(TOTALS_DETECTORS)
    assert any("usage totals" in w for w in result.warnings)
    assert result.data_completeness == {}


def test_period_runs_to_end_of_last_bucket(pricing, make_call):
    calls = [_bucket(make_call, d) for d in range(14)]
    result = run_audit(calls, pricing)
    assert result.period_days == pytest.approx(14.0)
    assert result.period_end - result.period_start == timedelta(days=14)


def test_counts_are_requests_not_rows(pricing, make_call):
    calls = [_bucket(make_call, d) for d in range(3)]
    result = run_audit(calls, pricing)
    assert result.total_calls == 3000
    assert result.call_sites[0].calls == 3000
    # p50 output is the per-request average of each bucket, not the bucket total.
    assert result.call_sites[0].p50_output_tokens == pytest.approx(100)


def test_rightsizing_counts_requests_and_stays_low_confidence(pricing, make_call):
    # Two buckets = 2 rows but 2,000 requests: over min_calls (50) only when weighted.
    calls = [_bucket(make_call, d, call_site="project:classify") for d in range(2)]
    result = run_audit(calls, pricing)
    found = [f for f in result.findings if f.detector == "rightsizing"]
    assert len(found) == 1
    assert found[0].evidence["calls"] == 2000
    assert found[0].confidence == "low"  # a name match would give medium on per-call logs
    assert "per-bucket average" in found[0].evidence["assumption"]


def test_batch_on_named_background_project(pricing, make_call):
    calls = [_bucket(make_call, d, call_site="project:nightly-etl") for d in range(7)]
    result = run_audit(calls, pricing)
    batch = [f for f in result.findings if f.detector == "batch"]
    assert len(batch) == 1 and batch[0].evidence["calls"] == 7000


def test_already_batched_share_is_weighted(pricing, make_call):
    calls = [
        _bucket(make_call, 0, call_site="nightly", requests=1000, batch=True),
        _bucket(make_call, 1, call_site="nightly", requests=10, batch=False),
    ]
    result = run_audit(calls, pricing)
    assert not [f for f in result.findings if f.detector == "batch"]


def test_mixed_inputs_are_refused(pricing, make_call):
    with pytest.raises(MixedGranularityError):
        run_audit([_bucket(make_call, 0), make_call()], pricing)


def test_long_prompt_tier_uses_average_per_request(make_call):
    table = PricingTable.load()
    # 1,000 requests of 2,000 tokens: 2M total input, far over Haiku's 100k threshold,
    # but each request is short, so base prices apply.
    short = _bucket(make_call, 0, model="claude-haiku-5-5", provider="anthropic")
    assert table.price_for(short).input_per_mtok == pytest.approx(0.10)
    long = _bucket(
        make_call,
        0,
        model="claude-haiku-5-5",
        provider="anthropic",
        input_tokens=150_000_000,
        requests=1000,
    )
    assert table.price_for(long).input_per_mtok == pytest.approx(0.5)


def test_reports_carry_the_totals_banner(pricing, make_call):
    result = run_audit([_bucket(make_call, d) for d in range(7)], pricing)
    assert TOTALS_BANNER in render_markdown(result)
    assert TOTALS_BANNER in render_terminal(result, color=False)
    html = render_html(result)
    assert TOTALS_BANNER in html
    assert "Prompt caching" not in html.split('id="method"', 1)[-1]
    assert json.loads(json.dumps(result.to_dict()))["granularity"] == "totals"


def test_per_call_logs_unchanged(pricing, make_call):
    result = run_audit([make_call(minutes=i) for i in range(10)], pricing)
    assert result.granularity == "per_call"
    assert TOTALS_BANNER not in render_markdown(result)
