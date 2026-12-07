"""Detectors: each has positive tests with hand-computed savings and negative tests.

Fake prices (tests/fixtures/pricing_test.json), USD per MTok:
  test-large : in 10,  out 50,  cache read 1,    write 12.5,  batch discount 0.5
  test-medium: in 2,   out 10,  cache read 0.2,  write 2.5,   batch 0.5, min cacheable 1024, TTL 300
  test-small : in 0.5, out 2.5, cache read 0.05, write 0.625, batch 0.5, min cacheable 2048
  test-oai   : in 1,   out 4,   cache read 0.25, write 1.0,   TTL 600, min cacheable 1024
The default DetectorContext has monthly_factor 1, so savings equal period savings.
"""

from __future__ import annotations

import pytest

from lomvar.detectors import (
    ALL_DETECTORS,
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


@pytest.fixture
def ctx():
    return DetectorContext()


# ---- plumbing -------------------------------------------------------------------------


def test_all_detectors_registered():
    names = [name for name, _ in ALL_DETECTORS]
    assert names == [
        "caching",
        "rightsizing",
        "batch",
        "output_cap",
        "context_growth",
        "retries",
        "loops",
        "duplicates",
    ]


def test_context_for_period_and_partial_thresholds():
    ctx = DetectorContext.for_period(15, {"batch": {"min_calls": 5}})
    assert ctx.period_days == 15 and ctx.monthly_factor == pytest.approx(2.0)
    assert ctx.get("batch", "min_calls") == 5
    assert ctx.get("batch", "max_batch_share") == 0.10  # default kept
    short = DetectorContext.for_period(0.2)
    assert short.period_days == 1.0 and short.monthly_factor == pytest.approx(30.0)
    partial = DetectorContext(thresholds={"batch": {}})
    assert partial.get("batch", "min_calls") == 50


def test_unpriced_models_are_skipped_silently(pricing, ctx, make_call):
    calls = [
        make_call(
            i,
            model="mystery",
            call_site="cron.x",
            input_tokens=1000,
            output_tokens=10,
            user_facing=False,
            prefix_hash="p",
            prefix_tokens=2000,
            prompt_hash="h",
            trace_id="t",
            step=i + 1,
        )
        for i in range(60)
    ]
    for name, detect in ALL_DETECTORS:
        # loops/duplicates/retries use cost_usd when present; none is present here
        assert detect(calls, pricing, ctx) == [], name


def test_evidence_shows_numbers(pricing, ctx, make_call):
    calls = [
        make_call(i, call_site="cron.x", user_facing=False, output_tokens=1000) for i in range(50)
    ]
    (finding,) = batch.detect(calls, pricing, ctx)
    assert finding.evidence["batch_discount"] == 0.5
    assert finding.evidence["monthly_factor"] == 1.0
    assert "period_savings_usd" in finding.evidence and "assumption" in finding.evidence


# ---- caching --------------------------------------------------------------------------


def _prefix_calls(make_call, n=20, step=1.0, **over):
    fields = {
        "call_site": "support.reply",
        "input_tokens": 3000,
        "output_tokens": 100,
        "prefix_hash": "pfx",
        "prefix_tokens": 2000,
    }
    fields.update(over)
    return [make_call(i * step, **fields) for i in range(n)]


def test_caching_positive_anthropic(pricing, ctx, make_call):
    calls = _prefix_calls(make_call)
    (f,) = caching.detect(calls, pricing, ctx)
    # prefix sent = 20 * 2000 = 40,000 tokens, no existing reads.
    # current = 40,000 * 2.0 / 1e6 = 0.08
    # calls 1 minute apart (<= 300 s): 1 write + 19 hits.
    # new = 19*2000*0.2 + 1*2000*2.5 = 7,600 + 5,000 = 12,600 -> 0.0126
    # savings = 0.08 - 0.0126 = 0.0674
    assert f.est_monthly_savings_usd == pytest.approx(0.0674)
    assert (f.detector, f.call_site, f.model) == ("caching", "support.reply", "test-medium")
    assert f.confidence == "high" and f.risk == "low" and f.needs_replay is False
    assert "cache_control" in f.recommendation
    ev = f.evidence
    assert ev["replayed_hits"] == 19 and ev["replayed_writes"] == 1
    assert ev["prefix_tokens_sent"] == 40000 and ev["existing_cache_read_tokens"] == 0


def test_caching_positive_openai_text_and_monthly_factor(pricing, make_call):
    calls = _prefix_calls(make_call, model="test-oai", provider="openai")
    ctx = DetectorContext.for_period(15)  # monthly factor 2
    (f,) = caching.detect(calls, pricing, ctx)
    # current = 40,000 * 1.0 / 1e6 = 0.04 ; TTL 600 s so all gaps are hits (19 hits, 1 write)
    # new = 19*2000*0.25 + 1*2000*1.0 = 9,500 + 2,000 = 11,500 -> 0.0115
    # savings = 0.0285 ; x monthly factor 2 = 0.057
    assert f.est_monthly_savings_usd == pytest.approx(0.057)
    assert "byte-identical" in f.recommendation and "cache_control" not in f.recommendation


def test_caching_estimated_prefix_lowers_confidence(pricing, ctx, make_call):
    calls = _prefix_calls(make_call, metadata={"prefix_tokens_estimated": True})
    (f,) = caching.detect(calls, pricing, ctx)
    assert f.confidence == "medium" and f.evidence["prefix_tokens_estimated"] is True


def test_caching_existing_reads_reduce_current_cost(pricing, ctx, make_call):
    # 20 calls, 600 of the 2000 prefix tokens already read from cache each time (30% < 50%).
    calls = _prefix_calls(make_call, cache_read_tokens=600)
    (f,) = caching.detect(calls, pricing, ctx)
    # reads = 20*600 = 12,000 ; current = (40,000-12,000)*2.0 + 12,000*0.2 = 56,000 + 2,400
    # = 58,400 -> 0.0584 ; new = 0.0126 (as in the first test) ; savings = 0.0458
    assert f.est_monthly_savings_usd == pytest.approx(0.0458)


def test_caching_negative_cases(pricing, ctx, make_call):
    assert caching.detect(_prefix_calls(make_call, n=19), pricing, ctx) == []  # < 20 calls
    assert caching.detect(_prefix_calls(make_call, prefix_tokens=500), pricing, ctx) == []
    # test-small needs 2048 tokens; prefix is 2000
    assert caching.detect(_prefix_calls(make_call, model="test-small"), pricing, ctx) == []
    # 75% of the prefix is already read from cache
    assert caching.detect(_prefix_calls(make_call, cache_read_tokens=1500), pricing, ctx) == []
    # calls 10 minutes apart: every call is a write (2.5 > 2.0), so caching would cost more
    assert caching.detect(_prefix_calls(make_call, step=10.0), pricing, ctx) == []
    # no prefix hash at all: the exact check cannot run; only the low-confidence
    # "likely not cached" heuristic reports it (see test_review_math for the numbers)
    (likely,) = caching.detect(_prefix_calls(make_call, prefix_hash=None), pricing, ctx)
    assert likely.title == "Prompt likely not cached" and likely.confidence == "low"


# ---- rightsizing ----------------------------------------------------------------------


def _short_calls(make_call, n=50, **over):
    fields = {"model": "test-large", "input_tokens": 1000, "output_tokens": 100}
    fields.update(over)
    return [make_call(i, **fields) for i in range(n)]


def test_rightsizing_positive_with_name_match(pricing, ctx, make_call):
    calls = _short_calls(make_call, call_site="support.classify_ticket")
    (f,) = rightsizing.detect(calls, pricing, ctx)
    # per call on large: (1000*10 + 100*50)/1e6 = 0.015 ; on medium: (1000*2 + 100*10)/1e6 = 0.003
    # difference 0.012 * 50 calls = 0.6
    assert f.est_monthly_savings_usd == pytest.approx(0.6)
    assert f.confidence == "medium" and f.risk == "medium" and f.needs_replay is True
    assert f.evidence["downshift_model"] == "test-medium"
    assert f.evidence["name_matches_simple_keyword"] is True


def test_rightsizing_low_confidence_without_hint(pricing, ctx, make_call):
    calls = _short_calls(make_call, call_site="foo.bar")
    (f,) = rightsizing.detect(calls, pricing, ctx)
    assert f.confidence == "low" and f.est_monthly_savings_usd == pytest.approx(0.6)


def test_rightsizing_positive_via_task_type_with_long_outputs(pricing, ctx, make_call):
    calls = _short_calls(
        make_call, output_tokens=1000, metadata={"task_type": "extraction"}, call_site="foo.bar"
    )
    (f,) = rightsizing.detect(calls, pricing, ctx)
    # large: (1000*10 + 1000*50)/1e6 = 0.06 ; medium: (1000*2 + 1000*10)/1e6 = 0.012
    # difference 0.048 * 50 = 2.4
    assert f.est_monthly_savings_usd == pytest.approx(2.4)
    assert f.confidence == "medium"


def test_rightsizing_negative_cases(pricing, ctx, make_call):
    assert rightsizing.detect(_short_calls(make_call, n=49), pricing, ctx) == []
    # lowest tier has no downshift
    assert rightsizing.detect(_short_calls(make_call, model="test-small"), pricing, ctx) == []
    # 10 of 50 calls produce 1000 tokens -> p90 = 1000 > 300 and no simple task type
    calls = [
        make_call(i, model="test-large", output_tokens=1000 if i >= 40 else 100) for i in range(50)
    ]
    assert rightsizing.detect(calls, pricing, ctx) == []
    # unlabeled long outputs
    assert rightsizing.detect(_short_calls(make_call, output_tokens=1000), pricing, ctx) == []


# ---- batch ----------------------------------------------------------------------------


def _batch_calls(make_call, n=50, **over):
    fields = {"call_site": "foo.bar", "input_tokens": 1000, "output_tokens": 100}
    fields.update(over)
    return [make_call(i, **fields) for i in range(n)]


def test_batch_positive_user_facing_false(pricing, ctx, make_call):
    calls = _batch_calls(make_call, user_facing=False)
    (f,) = batch.detect(calls, pricing, ctx)
    # each call 0.003 -> 50 calls 0.15 ; x batch discount 0.5 = 0.075
    assert f.est_monthly_savings_usd == pytest.approx(0.075)
    assert f.confidence == "high" and f.risk == "low" and f.needs_replay is False
    assert "batch window" in f.recommendation


def test_batch_positive_by_name_and_job_flag_medium_confidence(pricing, ctx, make_call):
    (f,) = batch.detect(_batch_calls(make_call, call_site="etl.load"), pricing, ctx)
    assert f.est_monthly_savings_usd == pytest.approx(0.075) and f.confidence == "medium"
    (g,) = batch.detect(_batch_calls(make_call, metadata={"job": True}), pricing, ctx)
    assert g.est_monthly_savings_usd == pytest.approx(0.075) and g.confidence == "medium"


def test_batch_excludes_already_batched_calls_from_the_base(pricing, ctx, make_call):
    calls = [
        make_call(
            i, call_site="foo", user_facing=False, batch=i < 3, input_tokens=1000, output_tokens=100
        )
        for i in range(50)
    ]  # 3 of 50 = 6% already batch (< 10%)
    (f,) = batch.detect(calls, pricing, ctx)
    # 47 non-batch calls * 0.003 = 0.141 ; x 0.5 = 0.0705
    assert f.est_monthly_savings_usd == pytest.approx(0.0705)


def test_batch_negative_cases(pricing, ctx, make_call):
    assert batch.detect(_batch_calls(make_call, n=49, user_facing=False), pricing, ctx) == []
    # nobody labelled it and the name is neutral
    assert batch.detect(_batch_calls(make_call), pricing, ctx) == []
    # users wait on it, even though the name looks like a job
    assert (
        batch.detect(_batch_calls(make_call, call_site="nightly.x", user_facing=True), pricing, ctx)
        == []
    )
    # streaming
    assert batch.detect(_batch_calls(make_call, user_facing=False, stream=True), pricing, ctx) == []
    # 5 of 50 = 10% already batch
    calls = [make_call(i, user_facing=False, batch=i < 5) for i in range(50)]
    assert batch.detect(calls, pricing, ctx) == []


# ---- output_cap -----------------------------------------------------------------------


def _tail_calls(make_call, n_tail=4, **over):
    fields = {"call_site": "billing.explain", "input_tokens": 500}
    fields.update(over)
    return [
        make_call(i, output_tokens=1100 if i >= 100 - n_tail else 100, **fields) for i in range(100)
    ]


def test_output_cap_positive(pricing, ctx, make_call):
    (f,) = output_cap.detect(_tail_calls(make_call), pricing, ctx)
    # 100 calls: 96 outputs of 100 and 4 of 1100 (sorted: last 4 are 1100).
    # p50 = 100 ; p99 = position 0.99*99 = 98.01 -> 1100 ; ratio 11 >= 4
    # p95 = position 94.05 -> 100 ; excess = 4 * (1100 - 100) = 4000 tokens
    # savings = 4000 * 10.0 / 1e6 = 0.04
    assert f.est_monthly_savings_usd == pytest.approx(0.04)
    assert f.confidence == "low" and f.risk == "medium" and f.needs_replay is True
    assert f.evidence["p99_to_p50_ratio"] == pytest.approx(11.0)
    assert f.evidence["excess_output_tokens"] == 4000


def test_output_cap_negative_cases(pricing, ctx, make_call):
    assert output_cap.detect(_tail_calls(make_call)[:49], pricing, ctx) == []  # < 50 calls
    assert output_cap.detect(_tail_calls(make_call, max_tokens=2048), pricing, ctx) == []
    # 40% uncapped only
    calls = [
        make_call(i, output_tokens=1100 if i >= 96 else 100, max_tokens=None if i < 40 else 2048)
        for i in range(100)
    ]
    assert output_cap.detect(calls, pricing, ctx) == []
    # uniform outputs: p99 == p50
    flat = [make_call(i, output_tokens=100) for i in range(100)]
    assert output_cap.detect(flat, pricing, ctx) == []
    # p99 only 3x p50
    mild = [make_call(i, output_tokens=300 if i >= 96 else 100) for i in range(100)]
    assert output_cap.detect(mild, pricing, ctx) == []


# ---- context_growth -------------------------------------------------------------------


def _trace(make_call, inputs, trace_id="t1", cache_reads=None, **over):
    return [
        make_call(
            i,
            call_site="agent.run",
            input_tokens=tokens,
            output_tokens=50,
            trace_id=trace_id,
            step=i + 1,
            cache_read_tokens=(cache_reads or {}).get(i, 0),
            **over,
        )
        for i, tokens in enumerate(inputs)
    ]


def test_context_growth_positive(pricing, ctx, make_call):
    calls = _trace(make_call, [1000, 2000, 3000, 4000, 5000, 6000])
    (f,) = context_growth.detect(calls, pricing, ctx)
    # 6 steps, last 6x first, 5 of 6 steps rose (0.833 >= 0.8).
    # re-sent = min(in_i, in_{i-1}) for steps 2..6 = 1000+2000+3000+4000+5000 = 15,000
    # savings = 15,000 * (2.0 - 0.2) / 1e6 * 0.8 = 0.027 * 0.8 = 0.0216
    assert f.est_monthly_savings_usd == pytest.approx(0.0216)
    assert f.confidence == "low" and f.risk == "low" and f.needs_replay is False
    assert f.evidence["resent_uncached_tokens"] == 15000 and f.evidence["traces"] == 1


def test_context_growth_subtracts_existing_cache_reads(pricing, ctx, make_call):
    calls = _trace(make_call, [1000, 2000, 3000, 4000, 5000, 6000], cache_reads={2: 500})
    (f,) = context_growth.detect(calls, pricing, ctx)
    # step 3 already read 500 tokens: re-sent = 15,000 - 500 = 14,500
    # savings = 14,500 * 1.8 / 1e6 * 0.8 = 0.02088
    assert f.est_monthly_savings_usd == pytest.approx(0.02088)


def test_context_growth_groups_traces_by_call_site(pricing, ctx, make_call):
    calls = _trace(make_call, [1000, 2000, 3000, 4000, 5000, 6000], trace_id="a")
    calls += _trace(make_call, [1000, 2000, 3000, 4000, 5000, 6000], trace_id="b")
    (f,) = context_growth.detect(calls, pricing, ctx)
    assert f.evidence["traces"] == 2 and f.est_monthly_savings_usd == pytest.approx(0.0432)


def test_context_growth_negative_cases(pricing, ctx, make_call):
    assert (
        context_growth.detect(_trace(make_call, [1000, 2000, 3000, 4000, 5000]), pricing, ctx) == []
    )
    # growth only 2.5x
    assert (
        context_growth.detect(_trace(make_call, [1000, 1200, 1500, 1800, 2200, 2500]), pricing, ctx)
        == []
    )
    # last is 6x first but inputs rise in only 2 of 6 steps
    flat = _trace(make_call, [1000, 1000, 1000, 1000, 5000, 6000])
    assert context_growth.detect(flat, pricing, ctx) == []
    # no trace id
    assert (
        context_growth.detect(
            [make_call(i, input_tokens=1000 * (i + 1)) for i in range(6)], pricing, ctx
        )
        == []
    )


# ---- retries --------------------------------------------------------------------------


def test_retries_positive_repeats_and_billed_errors(pricing, ctx, make_call):
    repeats = [
        make_call(i * 0.5, call_site="s", prompt_hash="h", input_tokens=1000, output_tokens=100)
        for i in range(4)
    ]  # 30 s apart: calls 2-4 are repeats
    errors = [
        make_call(100 + i, call_site="s", status="error", input_tokens=500, output_tokens=0)
        for i in range(2)
    ]
    (f,) = retries.detect(repeats + errors, pricing, ctx)
    # 3 repeats * 0.003 = 0.009 ; 2 billed errors * (500*2.0/1e6 = 0.001) = 0.002 ; total 0.011
    assert f.est_monthly_savings_usd == pytest.approx(0.011)
    assert f.confidence == "medium" and f.risk == "low" and f.needs_replay is False
    assert f.evidence["repeat_calls"] == 3 and f.evidence["billed_error_calls"] == 2


def test_retries_counts_a_call_once_when_error_and_repeat(pricing, ctx, make_call):
    calls = [
        make_call(0, prompt_hash="h", input_tokens=1000, output_tokens=100),
        make_call(1 / 6, prompt_hash="h", status="error", input_tokens=1000, output_tokens=0),
        make_call(2 / 6, prompt_hash="h", input_tokens=1000, output_tokens=100),
        make_call(3 / 6, prompt_hash="h", input_tokens=1000, output_tokens=100),
    ]
    (f,) = retries.detect(calls, pricing, ctx)
    # repeats = calls 2,3,4 ; call 2 is also a billed error (counted once):
    # 1000*2.0/1e6 = 0.002 + 0.003 + 0.003 = 0.008
    assert f.est_monthly_savings_usd == pytest.approx(0.008)
    assert f.evidence["counted_in_both"] == 1


def test_retries_uses_reported_cost(pricing, ctx, make_call):
    calls = [make_call(i * 0.5, prompt_hash="h", cost_usd=1.0) for i in range(4)]
    (f,) = retries.detect(calls, pricing, ctx)
    assert f.est_monthly_savings_usd == pytest.approx(3.0)  # 3 repeats * reported 1.0


def test_retries_negative_cases(pricing, ctx, make_call):
    slow = [make_call(i * 2, prompt_hash="h") for i in range(10)]  # 120 s apart
    assert retries.detect(slow, pricing, ctx) == []
    free_errors = [make_call(i, status="error", input_tokens=0, output_tokens=0) for i in range(5)]
    assert retries.detect(free_errors, pricing, ctx) == []
    two = [make_call(i * 0.5, prompt_hash="h") for i in range(3)]  # only 2 repeats (< 3 events)
    assert retries.detect(two, pricing, ctx) == []
    other_sites = [make_call(i * 0.5, prompt_hash="h", call_site=f"s{i}") for i in range(6)]
    assert retries.detect(other_sites, pricing, ctx) == []  # different call-sites


# ---- loops ----------------------------------------------------------------------------


def _loop_trace(make_call, n, **over):
    fields = {"call_site": "agent.run", "trace_id": "t", "input_tokens": 1000, "output_tokens": 100}
    fields.update(over)
    return [make_call(i, step=i + 1, **fields) for i in range(n)]


def test_loops_positive(pricing, ctx, make_call):
    (f,) = loops.detect(_loop_trace(make_call, 30), pricing, ctx)
    # steps 26..30 are beyond the limit of 25: 5 * 0.003 = 0.015
    assert f.est_monthly_savings_usd == pytest.approx(0.015)
    assert f.confidence == "low" and f.risk == "medium" and f.needs_replay is False
    assert f.evidence["steps_beyond_limit"] == 5


def test_loops_orders_by_step_not_arrival(pricing, ctx, make_call):
    calls = _loop_trace(make_call, 26)
    # the expensive call is step 26 even if it arrives first in the list
    calls[-1].output_tokens = 1100  # (1000*2 + 1100*10)/1e6 = 0.013
    calls.reverse()
    (f,) = loops.detect(calls, pricing, ctx)
    assert f.est_monthly_savings_usd == pytest.approx(0.013)


def test_loops_negative_cases(pricing, ctx, make_call):
    assert loops.detect(_loop_trace(make_call, 25), pricing, ctx) == []
    assert loops.detect([make_call(i, step=i) for i in range(40)], pricing, ctx) == []  # no trace


# ---- duplicates -----------------------------------------------------------------------


def _dup_calls(make_call, n=12, step=10.0, **over):
    fields = {
        "call_site": "search.rerank",
        "prompt_hash": "h",
        "input_tokens": 1000,
        "output_tokens": 100,
    }
    fields.update(over)
    return [make_call(i * step, **fields) for i in range(n)]


def test_duplicates_positive_temperature_zero(pricing, ctx, make_call):
    calls = _dup_calls(make_call, temperature=0.0)
    (f,) = duplicates.detect(calls, pricing, ctx)
    # 12 identical calls 10 minutes apart: 11 repeats * 0.003 = 0.033
    assert f.est_monthly_savings_usd == pytest.approx(0.033)
    assert f.confidence == "medium" and f.risk == "low" and f.needs_replay is False
    assert f.evidence["repeat_calls"] == 11


def test_duplicates_nonzero_temperature_is_lower_confidence(pricing, ctx, make_call):
    (f,) = duplicates.detect(_dup_calls(make_call, temperature=0.7), pricing, ctx)
    assert f.confidence == "low" and f.risk == "medium"
    assert f.est_monthly_savings_usd == pytest.approx(0.033)


def test_duplicates_first_call_of_each_24h_window_is_not_a_repeat(pricing, ctx, make_call):
    calls = _dup_calls(make_call)  # window 1: minutes 0..110 -> 11 repeats
    calls.append(make_call(25 * 60, call_site="search.rerank", prompt_hash="h"))  # opens window 2
    (f,) = duplicates.detect(calls, pricing, ctx)
    assert f.evidence["repeat_calls"] == 11 and f.est_monthly_savings_usd == pytest.approx(0.033)


def test_duplicates_negative_cases(pricing, ctx, make_call):
    assert duplicates.detect(_dup_calls(make_call, n=10), pricing, ctx) == []  # 9 repeats
    # repeats within 60 s are retries, not duplicates
    assert duplicates.detect(_dup_calls(make_call, step=0.5), pricing, ctx) == []
    # each call is more than 24 h after the previous: every call opens a window
    assert duplicates.detect(_dup_calls(make_call, step=25 * 60), pricing, ctx) == []
    # all prompts differ
    distinct = [make_call(i * 10, prompt_hash=f"h{i}") for i in range(30)]
    assert duplicates.detect(distinct, pricing, ctx) == []
    assert duplicates.detect([make_call(i * 10) for i in range(30)], pricing, ctx) == []  # no hash


def test_monthly_factor_scales_savings(pricing, make_call):
    ctx = DetectorContext.for_period(15)
    calls = [make_call(i, call_site="cron.x", user_facing=False) for i in range(50)]
    (f,) = batch.detect(calls, pricing, ctx)
    assert f.est_monthly_savings_usd == pytest.approx(0.15)  # 0.075 * 2
