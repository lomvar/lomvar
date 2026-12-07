"""Reviewer's independent checks: every expected number below was computed by hand.

Fake prices (tests/fixtures/pricing_test.json), USD per MTok:
  test-large : in 10,  out 50,  cache read 1,    write 12.5,  batch 0.5
  test-medium: in 2,   out 10,  cache read 0.2,  write 2.5,   batch 0.5, min cache 1024, TTL 300
  test-small : in 0.5, out 2.5, cache read 0.05, write 0.625, batch 0.5, min cache 2048
  test-oai   : in 1,   out 4,   cache read 0.25, write 1.0,   batch 0.5, TTL 600
"""

from __future__ import annotations

import json
import random
from datetime import timedelta

import pytest

from lomvar.analyze import run_audit
from lomvar.detectors import (
    DetectorContext,
    batch,
    caching,
    context_growth,
    duplicates,
    loops,
    output_cap,
    retries,
    rightsizing,
)
from lomvar.ingest import load_calls
from lomvar.pricing import LongPromptPrices, ModelPrice, PricingTable

# A model priced by prompt length (threshold 10,000 input tokens), with round numbers.
LP = ModelPrice(
    model="lp",
    provider="anthropic",
    tier="small",
    input_per_mtok=1.0,
    output_per_mtok=5.0,
    cache_read_per_mtok=0.1,
    cache_write_per_mtok=1.25,
    batch_discount=0.5,
    min_cacheable_tokens=1024,
    cache_ttl_seconds=300,
    long_prompt_threshold_tokens=10_000,
    long_prompt_prices=LongPromptPrices(2.0, 10.0, 0.2, 2.5),
)


@pytest.fixture
def ctx1():
    return DetectorContext()  # monthly factor 1


# ---- pricing: cost formula and long-prompt pricing ---------------------------------------


def test_long_prompt_cost_fake_model(make_call):
    table = PricingTable({"lp": LP})
    # 12,000 input = 4,000 uncached + 6,000 read + 2,000 write; over 10,000 -> long prices:
    # 4,000*2.0 + 2,000*2.5 + 6,000*0.2 + 500*10 = 8,000 + 5,000 + 1,200 + 5,000 = 19,200
    call = make_call(
        model="lp", input_tokens=12_000, cache_read_tokens=6_000, cache_write_tokens=2_000,
        output_tokens=500,
    )
    assert table.cost(call) == pytest.approx(0.0192)
    # exactly at the threshold: base prices. 10,000*1.0 + 500*5.0 = 12,500
    at = make_call(model="lp", input_tokens=10_000, output_tokens=500)
    assert table.cost(at) == pytest.approx(0.0125)
    # one token over: long prices. 10,001*2.0 + 500*10 = 25,002 ; batch halves it
    over = make_call(model="lp", input_tokens=10_001, output_tokens=500)
    assert table.cost(over) == pytest.approx(0.025002)
    over.batch = True
    assert table.cost(over) == pytest.approx(0.012501)


def test_long_prompt_missing_price_keeps_base_price(make_call):
    partial = ModelPrice(
        model="p", input_per_mtok=1.0, output_per_mtok=5.0, long_prompt_threshold_tokens=10_000,
        long_prompt_prices=LongPromptPrices(input_per_mtok=2.0),
    )
    table = PricingTable({"p": partial})
    # 12,000*2.0 (long input) + 500*5.0 (base output kept) = 24,000 + 2,500 = 26,500
    assert table.cost(make_call(model="p", input_tokens=12_000, output_tokens=500)) == (
        pytest.approx(0.0265)
    )


def test_packaged_haiku_long_prompt_prices(make_call):
    table = PricingTable.load()
    haiku = table.models["claude-haiku-5-5"]
    assert haiku.long_prompt_threshold_tokens == 100_000
    assert haiku.long_prompt_prices == LongPromptPrices(0.5, 2.5, 0.05, 0.625)
    # 150,000 input (50,000 uncached, 80,000 read, 20,000 write), 1,000 output, long prices:
    # 50,000*0.5 + 20,000*0.625 + 80,000*0.05 + 1,000*2.5 = 25,000+12,500+4,000+2,500 = 44,000
    long = make_call(
        model="claude-haiku-5-5", input_tokens=150_000, cache_read_tokens=80_000,
        cache_write_tokens=20_000, output_tokens=1_000,
    )
    assert table.cost(long) == pytest.approx(0.044)
    # 100,000 is not over the threshold: 100,000*0.1 + 1,000*0.5 = 10,500
    short = make_call(model="claude-haiku-5-5", input_tokens=100_000, output_tokens=1_000)
    assert table.cost(short) == pytest.approx(0.0105)


def test_rightsizing_into_a_long_prompt_model_uses_long_prices(make_call, ctx1):
    table = PricingTable.load()
    calls = [
        make_call(i, model="claude-sonnet-5-5", call_site="docs.qa", input_tokens=150_000,
                  output_tokens=100)
        for i in range(50)
    ]
    (f,) = rightsizing.detect(calls, table, ctx1)
    # sonnet: 150,000*2 + 100*10 = 301,000 -> 0.301 ; haiku long: 150,000*0.5 + 100*2.5
    # = 75,250 -> 0.07525 ; difference 0.22575 * 50 = 11.2875 (base haiku would give 14.2975)
    assert f.est_monthly_savings_usd == pytest.approx(11.2875)
    assert "claude-haiku-5-5" in f.recommendation


def test_user_pricing_file_with_unknown_keys_loads(tmp_path, make_call):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({
        "as_of": "2026-12-01", "vendor_comment": {"nested": [1, 2]}, "models": [{
            "model": "lp", "provider": "anthropic", "input_per_mtok": 1, "output_per_mtok": 5,
            "discount_code": "ABC", "notes": ["x"],
            "long_prompt_threshold_tokens": 10_000,
            "long_prompt_prices": {"input_per_mtok": 2, "output_per_mtok": 10, "tier": "?"},
        }],
    }))
    table = PricingTable.load(str(path))
    # 12,000*2 + 100*10 = 25,000
    assert table.cost(make_call(model="lp", input_tokens=12_000, output_tokens=100)) == (
        pytest.approx(0.025)
    )


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ([{"input_per_mtok": 1}], 'no "model" id'),
        ([{"model": "m", "input_per_mtok": "abc"}], "must be a number"),
        ([{"model": "m", "input_per_mtok": -1}], "non-negative"),
        ([{"model": "m", "long_prompt_prices": [1, 2]}], "must be a JSON object"),
        ("not a list", '"models" list'),
    ],
)
def test_malformed_pricing_file_raises_value_error(tmp_path, models, message):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"as_of": "x", "models": models}))
    with pytest.raises(ValueError, match=message):
        PricingTable.load(str(path))


# ---- ingest: token conventions priced end to end -----------------------------------------


def test_each_format_converts_tokens_and_prices_them(tmp_path, pricing):
    usage_a = {"input_tokens": 1000, "cache_creation_input_tokens": 2000,
               "cache_read_input_tokens": 5000, "output_tokens": 300}
    rows = [
        {"timestamp": "2026-11-01T00:00:00Z", "call_site": "a",
         "request": {"model": "test-medium", "messages": []},
         "response": {"type": "message", "usage": usage_a}},
        {"timestamp": "2026-11-01T00:01:00Z", "call_site": "chat",
         "request": {"model": "test-oai", "messages": []},
         "response": {"object": "chat.completion", "usage": {
             "prompt_tokens": 8000, "completion_tokens": 300,
             "prompt_tokens_details": {"cached_tokens": 5000}}}},
        {"timestamp": "2026-11-01T00:02:00Z", "call_site": "resp",
         "request": {"model": "test-oai", "input": "x"},
         "response": {"object": "response", "usage": {
             "input_tokens": 8000, "output_tokens": 300,
             "input_tokens_details": {"cached_tokens": 5000}}}},
    ]
    paths = []
    formats = ["anthropic-raw", "openai-raw", "openai-raw"]
    for i, (row, fmt) in enumerate(zip(rows, formats, strict=True)):
        p = tmp_path / f"{i}.jsonl"
        p.write_text(json.dumps(row) + "\n")
        calls, warnings = load_calls([str(p)], fmt)
        assert warnings == []
        paths.append(calls[0])
    a, chat, resp = paths
    # Anthropic: total input = 1,000 + 2,000 + 5,000 = 8,000 ; write 2,000 ; read 5,000
    assert (a.input_tokens, a.cache_write_tokens, a.cache_read_tokens) == (8000, 2000, 5000)
    # 1,000*2 + 2,000*2.5 + 5,000*0.2 + 300*10 = 2,000 + 5,000 + 1,000 + 3,000 = 11,000
    assert pricing.cost(a) == pytest.approx(0.011)
    # OpenAI: cached tokens are inside prompt/input tokens; no write premium
    for c in (chat, resp):
        assert (c.input_tokens, c.cache_write_tokens, c.cache_read_tokens) == (8000, 0, 5000)
        # 3,000*1.0 + 5,000*0.25 + 300*4 = 3,000 + 1,250 + 1,200 = 5,450
        assert pricing.cost(c) == pytest.approx(0.00545)


# ---- analyze: monthly factor, range, short-sample boundary -------------------------------


def test_monthly_factor_and_savings_range_with_real_detectors(pricing, make_call):
    # 50 calls spread over exactly 10 days -> monthly factor 30/10 = 3
    calls = [
        make_call(i * 10 * 24 * 60 / 49, model="test-large", call_site="nightly.job",
                  user_facing=False, input_tokens=1000, output_tokens=100)
        for i in range(50)
    ]
    result = run_audit(calls, pricing)
    assert result.period_days == pytest.approx(10.0)
    # per call (1000*10 + 100*50)/1e6 = 0.015 ; 50 calls 0.75 ; monthly 2.25
    assert result.monthly_cost_usd == pytest.approx(2.25)
    found = {f.detector: f.est_monthly_savings_usd for f in result.findings}
    # batch 0.75*0.5*3 = 1.125 ; rightsizing (0.015-0.003)*50*3 = 1.8
    assert found == pytest.approx({"batch": 1.125, "rightsizing": 1.8})
    # conservative = largest = 1.8 ; optimistic = min(0.9*2.25 = 2.025, 2.925) = 2.025
    assert result.savings_conservative_monthly_usd == pytest.approx(1.8)
    assert result.savings_optimistic_monthly_usd == pytest.approx(2.025)
    assert not any("Short sample" in w for w in result.warnings)


@pytest.mark.parametrize(
    ("days", "warns"),
    [(7.0, False), (6.96, False), (8.0, False), (6.94, True), (3.0, True)],
)
def test_short_sample_warning_only_under_seven_days(pricing, make_call, days, warns):
    result = run_audit([make_call(0), make_call(days * 24 * 60)], pricing)
    assert any("Short sample" in w for w in result.warnings) is warns
    if warns:
        # the message never claims "7.0 days (under 7)"
        assert "7.0 days" not in " ".join(result.warnings)


def test_sample_marker_sets_data_label(pricing, make_call):
    assert run_audit([make_call(0)], pricing).data_label is None
    marked = run_audit([make_call(0, metadata={"sample": True})], pricing)
    assert marked.data_label == "sample"


# ---- detectors: one independent hand-computed case each -----------------------------------


def test_caching_ttl_expiry_existing_reads_and_monthly_factor(pricing, make_call):
    minutes = [2 * i for i in range(10)] + [30 + 4 * i for i in range(15)]
    calls = [
        make_call(m, call_site="support.reply", input_tokens=5000, prefix_hash="p",
                  prefix_tokens=4000, cache_read_tokens=1000 if i < 5 else 0)
        for i, m in enumerate(minutes)
    ]
    calls.append(make_call(1, call_site="support.reply", prefix_hash="p", prefix_tokens=4000,
                           input_tokens=5000, batch=True))  # batch calls are excluded
    calls.append(make_call(1, call_site="other", prefix_hash="p", prefix_tokens=4000))
    (f,) = caching.detect(calls, pricing, DetectorContext.for_period(10))
    # prefix sent 25*4,000 = 100,000 ; existing reads 5*1,000 = 5,000 (5%)
    # current = 95,000*2.0 + 5,000*0.2 = 191,000 -> 0.191
    # replay (TTL 300 s): write at 0, 9 hits (2-min gaps), write at 30 (12-min gap),
    # 14 hits (4-min gaps): new = 23*4,000*0.2 + 2*4,000*2.5 = 18,400 + 20,000 = 38,400
    # saving 0.191 - 0.0384 = 0.1526 ; x monthly factor 3 = 0.4578
    assert f.est_monthly_savings_usd == pytest.approx(0.4578)
    assert (f.evidence["replayed_hits"], f.evidence["replayed_writes"]) == (23, 2)
    assert f.title == "Long prompt not cached" and "4,000-token" in f.recommendation


def test_caching_prices_long_prompt_calls_at_long_rates(make_call, ctx1):
    table = PricingTable({"lp": LP})
    calls = [
        make_call(i, model="lp", call_site="s", prefix_hash="p", prefix_tokens=3000,
                  input_tokens=6000 if i < 10 else 12_000)
        for i in range(20)
    ]
    (f,) = caching.detect(calls, table, ctx1)
    # current = 10*3,000*1.0 + 10*3,000*2.0 = 90,000 -> 0.09
    # new = write 3,000*1.25 + 9 short hits*3,000*0.1 + 10 long hits*3,000*0.2
    #     = 3,750 + 2,700 + 6,000 = 12,450 -> 0.01245 ; saving 0.07755
    assert f.est_monthly_savings_usd == pytest.approx(0.07755)
    assert f.evidence["long_prompt_priced_calls"] == 10


def test_rightsizing_with_cache_tokens_and_batch_calls(pricing, make_call, ctx1):
    calls = [
        make_call(i, model="test-large", call_site="foo.summarize", input_tokens=5000,
                  cache_read_tokens=3000, cache_write_tokens=1000, output_tokens=200,
                  batch=i < 10)
        for i in range(60)
    ]
    (f,) = rightsizing.detect(calls, pricing, ctx1)
    # large: 1,000*10 + 1,000*12.5 + 3,000*1 + 200*50 = 35,500 ; medium: 1,000*2 + 1,000*2.5
    # + 3,000*0.2 + 200*10 = 7,100 ; difference 0.0284 per call, half for batch calls:
    # 50*0.0284 + 10*0.0142 = 1.42 + 0.142 = 1.562
    assert f.est_monthly_savings_usd == pytest.approx(1.562)
    assert f.confidence == "low" and f.title == "Large model on a short task"
    assert "from test-large to test-medium" in f.recommendation


def test_batch_mixes_reported_and_computed_costs(pricing, make_call, ctx1):
    calls = []
    for i in range(60):
        over = {"batch": True} if i < 4 else ({"cost_usd": 0.01} if i < 24 else {})
        calls.append(make_call(i, call_site="reports.weekly", user_facing=False,
                               input_tokens=2000, output_tokens=500, **over))
    (f,) = batch.detect(calls, pricing, ctx1)
    # 4 of 60 already batch (6.7%, excluded from the base); 20 reported at 0.01;
    # 36 computed at 2,000*2 + 500*10 = 9,000 -> 0.009. base = 0.2 + 0.324 = 0.524 ; x 0.5
    assert f.est_monthly_savings_usd == pytest.approx(0.262)
    assert f.confidence == "high" and f.evidence["matched_by"] == "user_facing=false"
    assert "Message Batches API" in f.recommendation


def test_output_cap_interpolated_p95_and_batch_tail(pricing, make_call, ctx1):
    calls = [
        make_call(i, model="test-oai", call_site="billing.explain",
                  output_tokens=100 + i if i < 97 else 2000,
                  max_tokens=4096 if i < 30 else None, batch=i == 99)
        for i in range(100)
    ]
    (f,) = output_cap.detect(calls, pricing, ctx1)
    # sorted outputs 100..196 then 2000 x3 ; p50 = 149.5 ; p99 = 2000 (13.4x)
    # p95 at position 94.05 = 194 + 0.05 = 194.05 ; excess: 0.95 + 1.95 + 3*1805.95
    # saving = ((0.95 + 1.95 + 2*1805.95)*4.0 + 1805.95*4.0*0.5)/1e6 = 18,071.1/1e6
    assert f.est_monthly_savings_usd == pytest.approx(0.0180711)
    assert f.evidence["excess_output_tokens"] == pytest.approx(5420.75)
    assert f.evidence["suggested_max_tokens"] == 200
    assert "max_tokens to 200" in f.recommendation


def test_context_growth_uneven_trace_and_openai_trace(pricing, make_call, ctx1):
    a = [
        make_call(i, call_site="agent.run", trace_id="a", step=i + 1, input_tokens=tokens,
                  cache_read_tokens=1000 if i == 4 else 0)
        for i, tokens in enumerate([2000, 4000, 3500, 6000, 8000, 10000, 12000])
    ]
    b = [
        make_call(i, call_site="agent.oai", model="test-oai", trace_id="b", step=i + 1,
                  input_tokens=1000 * (i + 1))
        for i in range(6)
    ]
    found = {f.call_site: f for f in context_growth.detect(a + b, pricing, ctx1)}
    # a: rose in 5 of 6 transitions (0.83). re-sent = 2,000 + 3,500 + 3,500 + (6,000-1,000)
    # + 8,000 + 10,000 = 32,000 ; saving = 32,000*(2.0-0.2)*0.8/1e6 = 0.04608
    assert found["agent.run"].est_monthly_savings_usd == pytest.approx(0.04608)
    assert found["agent.run"].evidence["resent_uncached_tokens"] == 32000
    # b: re-sent 15,000 ; (1.0-0.25)*0.8 = 0.6 per token-MTok -> 0.009
    assert found["agent.oai"].est_monthly_savings_usd == pytest.approx(0.009)
    assert "cache_control" not in found["agent.oai"].recommendation


def test_retries_count_the_failure_not_the_needed_retry(pricing, make_call, ctx1):
    def at(seconds, **over):
        fields = {"call_site": "s", "prompt_hash": "h", "input_tokens": 2000, "output_tokens": 100}
        fields.update(over)
        return make_call(seconds / 60, **fields)

    calls = [
        at(0, status="error", output_tokens=0),  # billed failure: waste 0.004
        at(20),  # needed retry: not waste
        at(600),  # first of a new chain
        at(605),  # duplicate send after a success: waste 0.005
        at(1200, status="error", output_tokens=0),  # billed failure: waste 0.004
        at(1210),  # needed retry
    ]
    (f,) = retries.detect(calls, pricing, ctx1)
    assert f.est_monthly_savings_usd == pytest.approx(0.013)
    ev = f.evidence
    assert (ev["repeat_calls"], ev["billed_error_calls"], ev["counted_in_both"]) == (1, 2, 0)


def test_loops_with_reported_costs_and_time_ordered_trace(pricing, make_call, ctx1):
    a = [make_call(i, call_site="agent.run", trace_id="t1", step=i + 1, cost_usd=0.02)
         for i in range(30)]
    b = [make_call(100 + i, call_site="agent.run", trace_id="t2",
                   output_tokens=600 if i >= 25 else 100) for i in range(27)]
    random.Random(3).shuffle(b)  # no step numbers: order comes from timestamps
    (f,) = loops.detect(a + b, pricing, ctx1)
    # t1: 5 steps beyond 25 at 0.02 = 0.10 ; t2: last 2 by time at
    # (1,000*2 + 600*10)/1e6 = 0.008 each = 0.016 ; total 0.116
    assert f.est_monthly_savings_usd == pytest.approx(0.116)
    ev = f.evidence
    assert (ev["traces_over_limit"], ev["steps_beyond_limit"], ev["longest_trace_steps"]) == (
        2, 7, 30,
    )


def test_duplicates_two_windows_and_a_quick_retry(pricing, make_call, ctx1):
    def dup(minutes, key="k"):
        return make_call(minutes, model="test-small", call_site="search.rerank", prompt_hash=key,
                         input_tokens=4000, output_tokens=200, temperature=0.0)

    calls = [dup(10 * i) for i in range(16)]  # window 1: 15 repeats
    calls.append(dup(150.5))  # 30 s after the previous call: a retry, not a duplicate
    calls += [dup(1500 + 10 * i) for i in range(11)]  # 25 h: opens window 2, then 10 repeats
    calls += [dup(5 * i, key="j") for i in range(6)]  # too few repeats for its own key
    (f,) = duplicates.detect(calls, pricing, ctx1)
    # each repeat costs 4,000*0.5 + 200*2.5 = 2,500 -> 0.0025 ; 25 repeats = 0.0625
    assert f.est_monthly_savings_usd == pytest.approx(0.0625)
    assert f.evidence["repeat_calls"] == 25 and f.evidence["distinct_requests"] == 1
    assert (f.confidence, f.risk) == ("medium", "low")


def test_detector_context_monthly_factor():
    assert DetectorContext.for_period(10).monthly_factor == pytest.approx(3.0)
    assert DetectorContext.for_period(0.25).monthly_factor == pytest.approx(30.0)
    assert DetectorContext.for_period(45).monthly_factor == pytest.approx(30 / 45)


def test_detector_titles_are_human(pricing, make_call):
    """Titles describe the problem in plain words; the call-site is never in the title."""
    from lomvar import sample

    path_rows = sample.generate(days=2)
    calls = []
    for row in path_rows:
        row = dict(row)
        row["model"] = {"claude-opus-5-5": "test-large", "claude-sonnet-5-5": "test-medium",
                        "claude-haiku-5-5": "test-small"}[row["model"]]
        calls.append(row)
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
        for row in calls:
            fh.write(json.dumps(row) + "\n")
    loaded, _ = load_calls([fh.name])
    result = run_audit(loaded, pricing)
    assert result.findings
    for f in result.findings:
        assert f.call_site not in f.title and f.detector not in f.title
        assert " issue on " not in f.title and len(f.title) <= 40
        assert f.title[0].isupper()


def test_period_days_uses_first_and_last_call(pricing, make_call):
    calls = [make_call(0), make_call(60 * 24 * 14)]
    result = run_audit(calls, pricing)
    assert result.period_end - result.period_start == timedelta(days=14)
    assert result.monthly_cost_usd == pytest.approx(result.total_cost_usd * 30 / 14)


# ---- critic C6: billing-only vs needs-a-quality-test split --------------------------------


def test_savings_split_billing_first_then_quality_headroom(pricing, make_call):
    calls = [
        make_call(i * 10 * 24 * 60 / 49, model="test-large", call_site="nightly.job",
                  user_facing=False, input_tokens=1000, output_tokens=100)
        for i in range(50)
    ]
    r = run_audit(calls, pricing)
    # batch (billing-only) 1.125 ; rightsizing (quality) 1.8 ; cap 0.9*2.25 = 2.025
    # billing: 1.125 to 1.125 ; quality gets the headroom: min(2.025-1.125, 1.8) = 0.9,
    # which is also what rightsizing saves once the calls are batched (0.6*3*0.5 = 0.9)
    assert r.savings_billing_conservative_monthly_usd == pytest.approx(1.125)
    assert r.savings_billing_optimistic_monthly_usd == pytest.approx(1.125)
    assert r.savings_quality_conservative_monthly_usd == pytest.approx(0.9)
    assert r.savings_quality_optimistic_monthly_usd == pytest.approx(0.9)
    assert (
        r.savings_billing_optimistic_monthly_usd + r.savings_quality_optimistic_monthly_usd
        == pytest.approx(r.savings_optimistic_monthly_usd)
    )


def test_split_classification_rule():
    from lomvar.analyze import is_billing_only
    from lomvar.schema import Finding

    def f(risk, replay):
        return Finding("x", "t", "s", "m", 1.0, "low", risk, "s", "r", needs_replay=replay)

    assert is_billing_only(f("low", False))
    assert not is_billing_only(f("medium", False))  # e.g. loops, non-zero-temp duplicates
    assert not is_billing_only(f("medium", True))  # rightsizing, output cap


def test_rightsizing_skips_agent_steps_unless_labelled_simple(pricing, make_call, ctx1):
    steps = [make_call(i, model="test-large", call_site="agent.run", trace_id=f"t{i // 10}",
                       step=i % 10 + 1, output_tokens=80) for i in range(60)]
    assert rightsizing.detect(steps, pricing, ctx1) == []
    labelled = [make_call(i, model="test-large", call_site="agent.run", trace_id="t", step=i + 1,
                          output_tokens=80, metadata={"task_type": "routing"}) for i in range(60)]
    (f,) = rightsizing.detect(labelled, pricing, ctx1)
    # (1000*10 + 80*50) - (1000*2 + 80*10) = 14,000 - 2,800 = 11,200 -> 0.0112 * 60 = 0.672
    assert f.est_monthly_savings_usd == pytest.approx(0.672)


# ---- critic C2: data completeness and the no-hash caching heuristic -----------------------


def test_data_completeness_shares(pricing, make_call):
    calls = [
        make_call(0, call_site="a", prefix_hash="p", trace_id="t", step=1, user_facing=False,
                  max_tokens=100, prompt_hash="h"),
        make_call(1, call_site="unknown", prefix_tokens=50),
        make_call(2, call_site="b"),
        make_call(3, call_site="b", prompt_hash="x", user_facing=True),
    ]
    r = run_audit(calls, pricing)
    assert r.data_completeness == {
        "call_site": 0.75, "prefix": 0.5, "trace_id": 0.25, "user_facing": 0.5,
        "max_tokens": 0.25, "prompt_hash": 0.5,
    }


def test_likely_uncached_heuristic_hand_computed(pricing, make_call, ctx1):
    calls = [make_call(i, call_site="support.reply", input_tokens=3000, output_tokens=100)
             for i in range(20)]
    (f,) = caching.detect(calls, pricing, ctx1)
    # no prefix hash: assumed prefix = 0.5 * median input 3,000 = 1,500 (>= 1,024 minimum)
    # current = 20*1,500*2.0 = 60,000 -> 0.06 ; replay (1-min gaps, TTL 300 s): 1 write +
    # 19 hits = 1,500*2.5 + 19*1,500*0.2 = 3,750 + 5,700 = 9,450 -> 0.00945
    # saving = 0.05055
    assert f.est_monthly_savings_usd == pytest.approx(0.05055)
    assert (f.title, f.confidence, f.risk, f.needs_replay) == (
        "Prompt likely not cached", "low", "low", False,
    )
    assert f.evidence["assumed_stable_prefix_share"] == 0.5
    assert f.evidence["assumed_prefix_tokens"] == 1500
    assert "assumes 50%" in f.evidence["assumption"]


def test_likely_uncached_heuristic_negative_cases(pricing, make_call, ctx1):
    def calls(**over):
        fields = {"call_site": "s", "input_tokens": 3000, "output_tokens": 100}
        fields.update(over)
        step = fields.pop("step_minutes", 1)
        return [make_call(i * step, **fields) for i in range(20)]

    assert caching.detect(calls(cache_read_tokens=100), pricing, ctx1) == []  # already caches
    assert caching.detect(calls(step_minutes=10), pricing, ctx1) == []  # sparse: gap > TTL
    assert caching.detect(calls(input_tokens=1500), pricing, ctx1) == []  # 750-token prefix
    assert caching.detect(calls()[:19], pricing, ctx1) == []  # fewer than 20 calls
    exact = caching.detect(calls(prefix_hash="p", prefix_tokens=2000), pricing, ctx1)
    assert [f.title for f in exact] == ["Long prompt not cached"]  # exact path only


# ---- ingest robustness ------------------------------------------------------------------


def test_auto_detect_skips_a_leading_error_row(tmp_path):
    rows = [
        {"timestamp": "2026-11-01T00:00:00Z", "status": "error",
         "request": {"model": "test-oai", "messages": []}, "response": {}},
        {"timestamp": "2026-11-01T00:01:00Z", "request": {"model": "test-oai", "messages": []},
         "response": {"usage": {"prompt_tokens": 900, "completion_tokens": 10}}},
    ]
    path = tmp_path / "oai.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    calls, warnings = load_calls([str(path)])
    assert warnings == []
    # read as openai-raw (not anthropic-raw, which would see 0 input tokens)
    assert [c.input_tokens for c in calls] == [0, 900] and calls[1].provider == "openai"


def test_csv_with_a_very_long_cell_keeps_later_rows(tmp_path):
    long_text = "x" * 200_000  # over the csv module's default 131,072-character limit
    path = tmp_path / "log.csv"
    path.write_text(
        "timestamp,model,input_tokens,output_tokens,messages\n"
        f"2026-11-01T00:00:00Z,test-medium,100,10,{long_text}\n"
        "2026-11-01T00:01:00Z,test-medium,200,20,short\n"
    )
    calls, warnings = load_calls([str(path)])
    assert warnings == [] and [c.input_tokens for c in calls] == [100, 200]
