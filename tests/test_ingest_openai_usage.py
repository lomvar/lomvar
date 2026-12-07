"""OpenAI Usage API ingest: pages, buckets, inclusive token math, per-result errors."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from lomvar.ingest import load_calls
from lomvar.ingest._common import RowError
from lomvar.ingest.openai_usage import row_to_call

FIX = Path(__file__).parent / "fixtures" / "openai_usage"


def _result(**over):
    row = {
        "object": "organization.usage.completions.result",
        "input_tokens": 100,
        "output_tokens": 10,
        "num_model_requests": 2,
        "model": "gpt-5",
    }
    row.update(over)
    return row


def _bucket(results, start=1730419200, end=1730505600):
    return {"object": "bucket", "start_time": start, "end_time": end, "results": results}


def test_page_two_buckets_with_one_unmodeled_result():
    calls, warnings = load_calls([str(FIX / "page.json")])
    assert len(calls) == 3  # the 4th result has no model
    assert len(warnings) == 1
    assert "skipped 1 bad row(s)" in warnings[0] and "group_by=model" in warnings[0]
    assert "parsed 3 as openai-usage" in warnings[0]
    first, second, third = calls
    assert first.timestamp == datetime(2024, 11, 1, tzinfo=timezone.utc)
    assert (first.requests, first.bucket_seconds, first.aggregated) == (5, 86400, True)
    # input_tokens already includes the cached and cache-write tokens
    assert (first.input_tokens, first.cache_read_tokens, first.cache_write_tokens) == (
        1000,
        400,
        100,
    )
    assert first.uncached_input_tokens == 500
    assert first.call_site == "project:proj_a" and first.provider == "openai"
    assert first.prompt_hash is None and first.prefix_hash is None and not first.batch
    assert first.metadata == {"source": "openai-usage", "service_tier": "default"}
    assert second.call_site == "project:proj_b/key:key_1" and second.batch is True
    assert second.cache_write_tokens == 30  # 30m + 12h fields
    assert third.timestamp > first.timestamp


def test_bucket_and_single_result_inputs():
    items = row_to_call(_bucket([_result(), _result(model="gpt-5-mini")]))
    assert len(items) == 2 and all(not isinstance(i, Exception) for i in items)
    single = row_to_call({**_result(), "start_time": 1730419200, "end_time": 1730422800})
    assert single[0].bucket_seconds == 3600


def test_call_site_variants():
    assert row_to_call(_bucket([_result()]))[0].call_site == "all"
    assert row_to_call(_bucket([_result(api_key_id="k1")]))[0].call_site == "key:k1"
    assert (
        row_to_call(_bucket([_result(project_id="p", api_key_id="k")]))[0].call_site
        == "project:p/key:k"
    )


def test_empty_results_and_zero_rows_yield_nothing():
    assert row_to_call(_bucket([])) == []
    zero = _result(input_tokens=0, output_tokens=0, num_model_requests=0)
    assert row_to_call(_bucket([zero])) == []


def test_bad_bucket_times_are_errors():
    items = row_to_call(_bucket([_result()], start=100, end=100))
    assert isinstance(items[0], RowError) and "end_time" in str(items[0])
    with pytest.raises(RowError):
        row_to_call("nope")  # type: ignore[arg-type]


def test_missing_model_error_keeps_siblings():
    items = row_to_call(_bucket([_result(model=None), _result(), _result(project_id="x")]))
    assert isinstance(items[0], RowError) and "group_by=model" in str(items[0])
    assert [type(i).__name__ for i in items[1:]] == ["LLMCall", "LLMCall"]


def test_autodetect_each_shape_and_empty_bucket(tmp_path):
    shapes = {
        "page": {"object": "page", "data": [_bucket([_result()])]},
        "bucket": _bucket([_result()]),
        "empty": {"object": "page", "data": [_bucket([])]},
    }
    for name, obj in shapes.items():
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps(obj) + "\n")
        calls, warnings = load_calls([str(path)])
        assert len(calls) == (0 if name == "empty" else 1), name
        assert warnings == [], name
    top = tmp_path / "list.json"
    top.write_text(json.dumps([_bucket([_result()])]))
    calls, warnings = load_calls([str(top)])
    assert len(calls) == 1 and calls[0].aggregated


def test_csv_not_supported_warns(tmp_path):
    path = tmp_path / "u.csv"
    path.write_text("a,b\n1,2\n")
    calls, warnings = load_calls([str(path)], "openai-usage")
    assert calls == [] and "not supported" in warnings[0]


def test_negative_and_inflated_cache_fields_are_clamped():
    call = row_to_call(_bucket([_result(input_cached_tokens=500, input_cache_write_tokens=500)]))[0]
    assert call.cache_read_tokens == 100 and call.cache_write_tokens == 0
