"""run_audit: stats, normalization, warnings and the savings range (fake prices)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from lomvar import __version__, analyze
from lomvar.analyze import _savings_range, run_audit
from lomvar.schema import CallSiteStats, Finding

NOW = datetime(2026, 12, 4, tzinfo=timezone.utc)


def _finding(site, savings, detector="batch"):
    return Finding(
        detector=detector,
        title="t",
        call_site=site,
        model="test-medium",
        est_monthly_savings_usd=savings,
        confidence="low",
        risk="low",
        summary="s",
        recommendation="r",
    )


def test_empty_input(pricing):
    result = run_audit([], pricing, now=NOW)
    assert result.total_calls == 0 and result.findings == [] and result.call_sites == []
    assert result.warnings and result.pricing_as_of == "test"


def test_stats_cost_and_monthly_normalization(pricing, make_call):
    calls = [
        make_call(0, call_site="a", output_tokens=100),
        make_call(1, call_site="a", output_tokens=200, status="error"),
        make_call(2, call_site="a", output_tokens=300),
        make_call(3, call_site="b", model="test-large", cost_usd=1.0),
    ]
    result = run_audit(calls, pricing, now=NOW)
    # period is 3 minutes -> clamped to 1.0 day, monthly factor 30
    assert result.period_days == 1.0
    a = next(s for s in result.call_sites if s.call_site == "a")
    b = next(s for s in result.call_sites if s.call_site == "b")
    # a costs (1000*2 + out*10)/1e6 = 0.003 + 0.004 + 0.005 = 0.012 ; monthly 0.36
    assert a.cost_usd == pytest.approx(0.012) and a.monthly_cost_usd == pytest.approx(0.36)
    assert a.calls == 3 and a.errors == 1 and a.input_tokens == 3000 and a.output_tokens == 600
    # outputs 100,200,300: p50 = 200 ; p95 = position 1.9 -> 200 + 0.9*100 = 290
    assert a.p50_output_tokens == pytest.approx(200) and a.p95_output_tokens == pytest.approx(290)
    # b uses the reported cost 1.0 (not the computed one) ; monthly 30
    assert b.cost_usd == 1.0 and b.monthly_cost_usd == pytest.approx(30.0)
    assert [s.call_site for s in result.call_sites] == ["b", "a"]  # by monthly cost
    assert result.total_cost_usd == pytest.approx(1.012)
    assert result.monthly_cost_usd == pytest.approx(30.36)
    assert result.total_calls == 4 and result.tool_version == __version__
    assert result.generated_at == NOW
    assert result.period_end - result.period_start == timedelta(minutes=3)


def test_unpriced_models(pricing, make_call):
    calls = [
        make_call(0, model="mystery"),
        make_call(1, model="reported", cost_usd=0.5),
        make_call(2),
    ]
    result = run_audit(calls, pricing, now=NOW)
    assert result.unpriced_models == ["mystery"]
    assert result.total_cost_usd == pytest.approx(0.5 + 0.003)


def test_short_sample_warning(pricing, make_call):
    short = run_audit([make_call(0), make_call(60 * 24 * 3)], pricing, now=NOW)  # 3 days
    assert any("Short sample" in w for w in short.warnings)
    assert short.period_days == pytest.approx(3.0)
    long = run_audit([make_call(0), make_call(60 * 24 * 8)], pricing, now=NOW)  # 8 days
    assert not any("Short sample" in w for w in long.warnings)


def test_monthly_factor_for_longer_period(pricing, make_call):
    calls = [make_call(0), make_call(60 * 24 * 15)]  # 15 days -> factor 2
    result = run_audit(calls, pricing, now=NOW)
    assert result.monthly_cost_usd == pytest.approx(result.total_cost_usd * 2)


def test_end_to_end_batch_finding_and_range(pricing, make_call):
    calls = [
        make_call(i, call_site="cron.digest", user_facing=False, output_tokens=1000)
        for i in range(50)
    ]
    result = run_audit(calls, pricing, now=NOW)
    # each call (1000*2 + 1000*10)/1e6 = 0.012 -> 0.6 total ; factor 30 -> 18.0 monthly
    assert result.monthly_cost_usd == pytest.approx(18.0)
    (finding,) = result.findings
    # batch: 0.6 * 0.5 = 0.3 ; x 30 = 9.0
    assert finding.detector == "batch" and finding.est_monthly_savings_usd == pytest.approx(9.0)
    # conservative = 9.0 ; optimistic = min(0.9*18 = 16.2, 9.0) = 9.0
    assert result.savings_conservative_monthly_usd == pytest.approx(9.0)
    assert result.savings_optimistic_monthly_usd == pytest.approx(9.0)


def test_savings_range_rules():
    def stats(name, monthly):
        return CallSiteStats(name, ["m"], 1, 0, 1, 1, 0, monthly, monthly, 1.0, 1.0)

    findings = [
        _finding("A", 30.0),
        _finding("A", 20.0, "caching"),
        _finding("B", 8.0),
        _finding("B", 5.0, "caching"),
        _finding("C", 12.0),
    ]
    sites = [stats("A", 100.0), stats("B", 10.0), stats("C", 10.0)]
    conservative, optimistic = _savings_range(findings, sites)
    # A: conservative 30 ; optimistic min(0.9*100 = 90, 50) = 50
    # B: conservative 8 ; optimistic min(9, 13) = 9
    # C: optimistic min(9, 12) = 9 ; conservative = min(12, 9) = 9 (capped at optimistic)
    assert conservative == pytest.approx(30 + 8 + 9)
    assert optimistic == pytest.approx(50 + 9 + 9)


def test_findings_sorted_and_nonpositive_dropped(pricing, make_call, monkeypatch):
    def fake(calls, pricing, ctx):
        return [_finding("x", 1.0), _finding("x", 5.0, "caching"), _finding("x", 0.0, "loops")]

    monkeypatch.setattr(analyze, "ALL_DETECTORS", [("fake", fake)])
    result = run_audit([make_call(0, call_site="x")], pricing, now=NOW)
    assert [f.est_monthly_savings_usd for f in result.findings] == [5.0, 1.0]


def test_failing_detector_becomes_warning(pricing, make_call, monkeypatch):
    def boom(calls, pricing, ctx):
        raise RuntimeError("bad row")

    monkeypatch.setattr(analyze, "ALL_DETECTORS", [("boom", boom)])
    result = run_audit([make_call(0)], pricing, now=NOW)
    assert result.findings == []
    assert any("boom" in w and "RuntimeError" in w for w in result.warnings)
    assert "bad row" not in " ".join(result.warnings)


def test_threshold_override(pricing, make_call):
    calls = [
        make_call(i, call_site="cron.digest", user_facing=False, output_tokens=1000)
        for i in range(50)
    ]
    result = run_audit(calls, pricing, thresholds={"batch": {"min_calls": 100}}, now=NOW)
    assert result.findings == []


def test_to_dict_is_json_friendly(pricing, make_call):
    import json

    result = run_audit([make_call(0)], pricing, now=NOW)
    json.dumps(result.to_dict())
