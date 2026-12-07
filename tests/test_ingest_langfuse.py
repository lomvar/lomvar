"""Langfuse ingest: API/blob/CSV/JSON shapes, token math, skipping, privacy."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest

from lomvar.ingest import FORMATS, load_calls
from lomvar.ingest._common import RowError
from lomvar.ingest.langfuse import row_to_call

FIX = Path(__file__).parent / "fixtures" / "langfuse"
MARKER = "PRIVATE-CANARY-LF-51c2"
API_KEY = "sk-ant-api03-FAKEKEYFAKEKEYFAKEKEY0123456789"


def _row(**over):
    row = {
        "id": "o1",
        "traceId": "t1",
        "type": "GENERATION",
        "name": "classify",
        "startTime": "2026-11-01T10:00:00Z",
        "model": "gpt-5-mini",
        "usageDetails": {"input": 10, "output": 5},
    }
    row.update(over)
    return row


def test_formats_include_new_adapters():
    assert FORMATS[-2:] == ("langfuse", "openai-usage")


def test_camelcase_jsonl_autodetect():
    calls, warnings = load_calls([str(FIX / "api_v2.jsonl")])
    assert len(calls) == 2
    assert warnings == ["%s: skipped 1 non-generation row(s)" % (FIX / "api_v2.jsonl")]
    openai, anth = calls
    assert openai.provider == "openai" and openai.call_site == "classify-ticket"
    assert openai.input_tokens == 17903 and openai.cache_read_tokens == 17817
    assert openai.output_tokens == 40 and openai.max_tokens == 256
    assert openai.temperature == 0.2 and openai.latency_ms == 2500
    assert openai.prefix_hash and openai.prompt_hash
    assert openai.metadata["source"] == "langfuse" and openai.metadata["team"] == "support"
    assert anth.provider == "anthropic"
    assert anth.call_site == "summarize"  # generic ChatAnthropic name -> promptName
    assert (anth.input_tokens, anth.cache_read_tokens, anth.cache_write_tokens) == (600, 300, 200)


def test_snake_case_blob_jsonl_and_error():
    calls, warnings = load_calls([str(FIX / "blob.jsonl")])
    assert warnings == []
    ok, err = calls
    assert ok.provider == "google" and ok.max_tokens == 128
    assert (ok.input_tokens, ok.output_tokens) == (10, 5) and ok.status == "ok"
    assert err.status == "error" and err.input_tokens == 20
    # both generations share trace t9 -> trace id kept
    assert ok.trace_id == err.trace_id == "t9"


def test_csv_with_json_cells():
    calls, warnings = load_calls([str(FIX / "export.csv")])
    assert len(warnings) == 1 and "non-generation" in warnings[0]
    first, second = calls
    assert first.model == "claude-haiku-5-5" and first.provider == "anthropic"
    assert first.max_tokens == 100 and first.temperature == 0.5
    assert first.input_tokens == 30 - 20 and first.output_tokens == 20  # total-based
    assert first.metadata.get("env") == "prod" and first.prompt_hash
    assert second.input_tokens == 11 and first.latency_ms == 3000
    assert first.trace_id == second.trace_id == "k1"


def test_json_api_page_autodetect():
    calls, warnings = load_calls([str(FIX / "page.json")])
    assert warnings == [] and len(calls) == 1
    assert calls[0].model == "openai/gpt-5" and calls[0].provider == "openai"
    assert calls[0].trace_id is None  # single-generation trace


def test_json_top_level_list_and_dir_listing(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps([_row(), _row(id="o2")]))
    calls, warnings = load_calls([str(tmp_path)])
    assert len(calls) == 2 and warnings == []


def test_malformed_json_file_warns_and_never_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    calls, warnings = load_calls([str(bad)])
    assert calls == [] and len(warnings) == 1 and "not valid JSON" in warnings[0]


def test_leading_span_does_not_break_sniffing(tmp_path):
    span = {"id": "s", "traceId": "t", "type": "SPAN", "startTime": "2026-11-01T10:00:00Z"}
    path = tmp_path / "x.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [span, _row()]) + "\n")
    calls, warnings = load_calls([str(path)])
    assert len(calls) == 1 and warnings == [f"{path}: skipped 1 non-generation row(s)"]


def test_non_generation_returns_none():
    assert row_to_call(_row(type="SPAN")) is None
    assert row_to_call(_row(type="EVENT")) is None


def test_missing_model_and_no_usage_are_row_errors():
    with pytest.raises(RowError, match="model"):
        row_to_call(_row(model=None))
    with pytest.raises(RowError, match="no usage"):
        row_to_call(_row(usageDetails=None))
    errored = row_to_call(_row(usageDetails=None, level="ERROR"))
    assert errored.status == "error" and errored.input_tokens == 0


def test_token_math_exclusive_keys():
    call = row_to_call(_row(usageDetails={"input": 86, "input_cached_tokens": 17817, "output": 3}))
    assert (call.input_tokens, call.cache_read_tokens, call.output_tokens) == (17903, 17817, 3)


def test_token_math_total_path_and_output_subkeys():
    details = {"input": 50, "output": 10, "output_reasoning_tokens": 90, "total": 300}
    call = row_to_call(_row(usageDetails=details))
    assert call.output_tokens == 100 and call.input_tokens == 200


def test_token_math_anthropic_cache_keys():
    details = {
        "input": 100,
        "cache_read_input_tokens": 300,
        "cache_creation_input_tokens": 200,
        "output": 50,
    }
    call = row_to_call(_row(model="claude-opus-5-5", usageDetails=details))
    assert call.input_tokens == 600
    assert (call.cache_read_tokens, call.cache_write_tokens) == (300, 200)
    assert call.uncached_input_tokens == 100


def test_token_math_ignores_junk_and_clamps_cache():
    call = row_to_call(
        _row(usageDetails={"input": "abc", "input_cached_tokens": 999, "output": 1, "total": 21})
    )
    assert call.input_tokens == 20 and call.cache_read_tokens == 20
    assert call.cache_read_tokens + call.cache_write_tokens <= call.input_tokens


def test_legacy_usage_and_prompt_tokens_fallback():
    legacy = row_to_call(_row(usageDetails=None, usage={"input": 7, "output": 3, "unit": "TOKENS"}))
    assert (legacy.input_tokens, legacy.output_tokens) == (7, 3)
    flat = row_to_call(_row(usageDetails=None, promptTokens=8, completionTokens=2))
    assert (flat.input_tokens, flat.output_tokens) == (8, 2)


def test_usage_details_as_json_string():
    call = row_to_call(_row(usageDetails='{"input": 4, "output": 2}'))
    assert (call.input_tokens, call.output_tokens) == (4, 2)


def test_singleton_trace_cleared_multi_kept(tmp_path):
    rows = [
        _row(id="a", traceId="solo"),
        _row(id="b", traceId="multi", startTime="2026-11-01T10:00:01Z"),
        _row(id="c", traceId="multi", startTime="2026-11-01T10:00:02Z"),
    ]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    calls, _ = load_calls([str(path)])
    by_id = {c.id: c for c in calls}
    assert by_id["a"].trace_id is None
    assert by_id["b"].trace_id == by_id["c"].trace_id == "multi"


@pytest.mark.parametrize(
    "name",
    ["openai-generation", "ChatOpenAI", "LLM", "litellm-completion", "Generation"],
)
def test_generic_name_falls_back(name):
    assert row_to_call(_row(name=name, promptName="pn", traceName="tn")).call_site == "pn"
    assert row_to_call(_row(name=name, traceName="tn")).call_site == "tn"
    assert row_to_call(_row(name=name)).call_site == name
    assert row_to_call(_row(name=None)).call_site == "unknown"
    assert row_to_call(_row(name="my-step", promptName="pn")).call_site == "my-step"


@pytest.mark.parametrize(
    "model,provider",
    [
        ("claude-sonnet-5-5", "anthropic"),
        ("anthropic/claude-opus-5-5", "anthropic"),
        ("gpt-5", "openai"),
        ("o3-mini", "openai"),
        ("openai/gpt-5-mini", "openai"),
        ("text-embedding-3-small", "openai"),
        ("gemini-2.5-pro", "google"),
        ("mistral-large", "other"),
    ],
)
def test_provider_inference(model, provider):
    call = row_to_call(_row(model=model))
    assert call.provider == provider and call.model == model


def test_max_tokens_from_string_model_parameters():
    call = row_to_call(_row(modelParameters={"max_completion_tokens": "512", "temperature": "0"}))
    assert call.max_tokens == 512 and call.temperature == 0.0
    call = row_to_call(_row(modelParameters='{"maxTokens": 64}'))
    assert call.max_tokens == 64


def test_latency_prefers_latency_seconds_field():
    assert row_to_call(_row(latency=1.5)).latency_ms == 1500
    assert row_to_call(_row(endTime="2026-11-01T10:00:03Z")).latency_ms == 3000


def test_cost_never_set():
    assert row_to_call(_row(calculatedTotalCost=1.23, cost_details={"total": 1})).cost_usd is None


def test_privacy_no_text_or_secrets_in_calls(tmp_path):
    rows = []
    for i in range(3):
        rows.append(
            _row(
                id=f"p{i}",
                traceId="trace-p",
                startTime=f"2026-11-01T10:00:0{i}Z",
                input=[
                    {"role": "system", "content": f"system {MARKER} {API_KEY}"},
                    {"role": "user", "content": f"user {MARKER} {API_KEY}"},
                ],
                output=f"answer {MARKER} {API_KEY}",
                statusMessage=f"failed {MARKER}",
                metadata={
                    "team": "ok",
                    "note": f"said {MARKER}",
                    "ref": API_KEY,
                    "api_key": API_KEY,
                    "input": MARKER,
                    "output": MARKER,
                },
                name=f"step-{i}",
            )
        )
    path = tmp_path / "p.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    calls, warnings = load_calls([str(path)])
    assert len(calls) == 3 and warnings == []
    for call in calls:
        for field in dataclasses.fields(call):
            text = repr(getattr(call, field.name))
            assert MARKER not in text and API_KEY not in text, field.name
        assert call.prompt_hash and call.prefix_hash
        assert call.metadata == {
            "team": "ok",
            "source": "langfuse",
            "prefix_tokens_estimated": True,
        }


def test_explicit_format_flag_and_csv_not_confused_with_lomvar_csv(tmp_path):
    csv_path = tmp_path / "plain.csv"
    csv_path.write_text(
        "timestamp,provider,model,input_tokens,output_tokens,trace_id\n"
        "2026-11-01T10:00:00Z,openai,gpt-5,10,5,t1\n"
    )
    calls, warnings = load_calls([str(csv_path)])
    assert len(calls) == 1 and warnings == [] and calls[0].trace_id == "t1"
    copy = tmp_path / "lf.csv"
    shutil.copy(FIX / "export.csv", copy)
    calls, _ = load_calls([str(copy)], "langfuse")
    assert len(calls) == 2
