"""Ingest: every format, token conventions, bad lines, and privacy."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone

from lomvar.ingest import load_calls


def _write(path, lines):
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _jl(path, rows):
    return _write(path, [json.dumps(r) for r in rows])


def _anthropic_row(**over):
    row = {
        "timestamp": "2026-11-01T10:00:00Z",
        "call_site": "support.reply",
        "request": {
            "model": "claude-sonnet-5-5",
            "max_tokens": 512,
            "temperature": 0.2,
            "system": "x" * 4000,
            "messages": [{"role": "user", "content": "SECRET customer text"}],
        },
        "response": {
            "id": "msg_1",
            "type": "message",
            "model": "claude-sonnet-5-5-20261001",
            "usage": {
                "input_tokens": 100,
                "cache_creation_input_tokens": 200,
                "cache_read_input_tokens": 300,
                "output_tokens": 50,
            },
        },
    }
    row.update(over)
    return row


def test_lomvar_jsonl_sorted_and_parsed(tmp_path):
    rows = [
        {
            "timestamp": "2026-11-01T12:00:00Z",
            "provider": "openai",
            "model": "b",
            "input_tokens": 10,
            "output_tokens": 5,
            "call_site": "s2",
        },
        {
            "timestamp": "2026-11-01T10:00:00+00:00",
            "provider": "anthropic",
            "model": "a",
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_tokens": 40,
            "cache_write_tokens": 10,
            "call_site": "s1",
            "id": "c1",
            "status": "error",
            "max_tokens": 64,
            "temperature": 0,
            "trace_id": "t",
            "step": 2,
            "batch": True,
            "user_facing": False,
            "cost_usd": 0.5,
            "prefix_hash": "abc",
            "prefix_tokens": 77,
            "metadata": {"task_type": "classification"},
        },
    ]
    calls, warnings = load_calls([_jl(tmp_path / "a.jsonl", rows)])
    assert warnings == []
    assert [c.model for c in calls] == ["a", "b"]  # sorted by timestamp
    first = calls[0]
    assert first.timestamp == datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
    assert (first.input_tokens, first.output_tokens) == (100, 50)
    assert (first.cache_read_tokens, first.cache_write_tokens) == (40, 10)
    assert first.status == "error" and first.batch is True and first.user_facing is False
    assert first.cost_usd == 0.5 and first.prefix_hash == "abc" and first.prefix_tokens == 77
    assert first.metadata == {"task_type": "classification"}
    assert calls[1].call_site == "s2" and calls[1].provider == "openai"


def test_bad_lines_skipped_with_counted_warning(tmp_path):
    good = {
        "timestamp": "2026-11-01T10:00:00Z",
        "model": "m",
        "input_tokens": 1,
        "output_tokens": 1,
    }
    path = tmp_path / "bad.jsonl"
    _write(
        path,
        [
            json.dumps(good),
            "this is not json",
            json.dumps({"model": "m", "input_tokens": 1, "output_tokens": 1}),  # no timestamp
            json.dumps({**good, "model": None}),
            json.dumps([1, 2, 3]),
            "",
            json.dumps({**good, "timestamp": "yesterday-ish"}),
            json.dumps({"timestamp": "2026-11-01T10:00:00Z", "model": "m"}),  # no tokens
            json.dumps(good),
        ],
    )
    calls, warnings = load_calls([str(path)])
    assert len(calls) == 2
    assert len(warnings) == 1
    assert "skipped 6 bad line(s)" in warnings[0]
    assert "parsed 2" in warnings[0]


def test_messy_values_do_not_crash(tmp_path):
    rows = [
        {
            "timestamp": 1793527200,  # epoch seconds
            "model": "m",
            "input_tokens": "120",
            "output_tokens": 7.9,
            "cache_read_tokens": 999999,  # more than input: clamped
            "max_tokens": "",
            "temperature": "abc",
            "metadata": "not json",
            "user_facing": "no",
        }
    ]
    calls, warnings = load_calls([_jl(tmp_path / "m.jsonl", rows)])
    assert warnings == []
    call = calls[0]
    assert call.input_tokens == 120 and call.output_tokens == 7
    assert call.cache_read_tokens == 120
    assert call.max_tokens is None and call.temperature is None
    assert call.user_facing is False and call.metadata == {}
    assert call.timestamp.tzinfo is not None


def test_csv_format(tmp_path):
    path = tmp_path / "log.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "timestamp",
                "provider",
                "model",
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "call_site",
                "max_tokens",
                "batch",
                "user_facing",
                "metadata",
            ]
        )
        writer.writerow(
            [
                "2026-11-01T10:00:00Z",
                "anthropic",
                "m",
                "500",
                "20",
                "100",
                "s",
                "",
                "true",
                "false",
                '{"task_type": "classification"}',
            ]
        )
        writer.writerow(["", "anthropic", "m", "1", "1", "", "s", "", "", "", ""])  # bad
    calls, warnings = load_calls([str(path)])  # auto: .csv extension
    assert len(calls) == 1
    call = calls[0]
    assert call.input_tokens == 500 and call.cache_read_tokens == 100
    assert call.max_tokens is None and call.batch is True and call.user_facing is False
    assert call.metadata == {"task_type": "classification"}
    assert len(warnings) == 1 and "skipped 1" in warnings[0]


def test_anthropic_raw_token_convention_and_privacy(tmp_path):
    path = _jl(tmp_path / "raw.jsonl", [_anthropic_row()])
    calls, warnings = load_calls([path], fmt="anthropic-raw")
    assert warnings == []
    call = calls[0]
    # total input = 100 + 200 (cache write) + 300 (cache read)
    assert call.input_tokens == 600
    assert call.cache_write_tokens == 200 and call.cache_read_tokens == 300
    assert call.uncached_input_tokens == 100
    assert call.output_tokens == 50 and call.provider == "anthropic"
    assert call.model == "claude-sonnet-5-5"
    assert call.max_tokens == 512 and call.temperature == 0.2
    assert call.call_site == "support.reply" and call.id == "msg_1"
    assert call.prefix_tokens == 1000  # ceil(4000 / 4)
    assert call.metadata["prefix_tokens_estimated"] is True
    assert len(call.prefix_hash) == 16 and len(call.prompt_hash) == 16
    assert "SECRET" not in repr(call) and "xxxx" not in repr(call)


def test_anthropic_error_without_usage_kept_as_error(tmp_path):
    row = _anthropic_row(response={"type": "error", "error": {"type": "overloaded_error"}})
    calls, warnings = load_calls([_jl(tmp_path / "e.jsonl", [row])])
    assert warnings == []
    assert calls[0].status == "error" and calls[0].input_tokens == 0


def test_anthropic_missing_usage_skipped(tmp_path):
    row = _anthropic_row(response={"type": "message"})
    calls, warnings = load_calls([_jl(tmp_path / "e.jsonl", [row])])
    assert calls == [] and "skipped 1" in warnings[0]


def test_openai_chat_completions(tmp_path):
    row = {
        "timestamp": "2026-11-01T10:00:00Z",
        "call_site": "chat",
        "request": {
            "model": "gpt-test",
            "max_completion_tokens": 300,
            "messages": [
                {"role": "system", "content": "You are SECRET-SYSTEM."},
                {"role": "user", "content": "SECRET-USER"},
            ],
        },
        "response": {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 400},
            },
        },
    }
    calls, warnings = load_calls([_jl(tmp_path / "o.jsonl", [row])], fmt="openai-raw")
    assert warnings == []
    call = calls[0]
    # prompt_tokens already include cached tokens: no addition
    assert call.input_tokens == 1000 and call.cache_read_tokens == 400
    assert call.cache_write_tokens == 0 and call.output_tokens == 200
    assert call.provider == "openai" and call.max_tokens == 300
    assert call.prefix_hash is not None  # leading system message
    assert call.prefix_tokens == 6  # ceil(len("You are SECRET-SYSTEM.") / 4) = ceil(22/4)
    assert "SECRET" not in repr(call)


def test_openai_responses_api(tmp_path):
    row = {
        "timestamp": "2026-11-01T10:00:00Z",
        "request": {
            "model": "gpt-test",
            "instructions": "Be brief.",
            "input": "SECRET",
            "stream": True,
        },
        "response": {
            "object": "response",
            "usage": {
                "input_tokens": 800,
                "output_tokens": 90,
                "input_tokens_details": {"cached_tokens": 256},
            },
        },
    }
    calls, _ = load_calls([_jl(tmp_path / "r.jsonl", [row])])  # auto-detect
    call = calls[0]
    assert (call.input_tokens, call.cache_read_tokens, call.output_tokens) == (800, 256, 90)
    assert call.provider == "openai" and call.stream is True
    assert "SECRET" not in repr(call)


def test_auto_detect_each_format(tmp_path):
    a = _jl(tmp_path / "a.log", [_anthropic_row()])
    o = _jl(
        tmp_path / "o.log",
        [
            {
                "timestamp": "2026-11-01T10:00:00Z",
                "request": {"model": "g"},
                "response": {"usage": {"prompt_tokens": 5, "completion_tokens": 1}},
            }
        ],
    )
    r = _jl(
        tmp_path / "r.log",
        [
            {
                "timestamp": "2026-11-01T10:00:00Z",
                "model": "m",
                "input_tokens": 3,
                "output_tokens": 1,
            }
        ],
    )
    calls, warnings = load_calls([a, o, r])
    assert warnings == []
    assert sorted(c.provider for c in calls) == ["anthropic", "openai", "other"]
    by_provider = {c.provider: c for c in calls}
    assert by_provider["anthropic"].input_tokens == 600
    assert by_provider["openai"].input_tokens == 5
    assert by_provider["other"].input_tokens == 3


def test_hashes_are_deterministic_and_sensitive(tmp_path):
    base = _anthropic_row()
    other_msg = _anthropic_row()
    other_msg["request"] = {**base["request"], "messages": [{"role": "user", "content": "other"}]}
    other_temp = _anthropic_row()
    other_temp["request"] = {**base["request"], "temperature": 0.9}
    calls, _ = load_calls([_jl(tmp_path / "h.jsonl", [base, base, other_msg, other_temp])])
    c0, c1, c2, c3 = calls  # all same timestamp: stable order
    assert c0.prompt_hash == c1.prompt_hash and c0.prefix_hash == c1.prefix_hash
    assert c0.prefix_hash == c2.prefix_hash and c0.prompt_hash != c2.prompt_hash
    assert c0.prefix_hash == c3.prefix_hash and c0.prompt_hash != c3.prompt_hash


def test_explicit_prefix_tokens_are_not_marked_estimated(tmp_path):
    row = {
        "timestamp": "2026-11-01T10:00:00Z",
        "model": "m",
        "input_tokens": 100,
        "output_tokens": 1,
        "system": "S" * 40,
        "prefix_tokens": 25,
    }
    calls, _ = load_calls([_jl(tmp_path / "p.jsonl", [row])])
    assert calls[0].prefix_tokens == 25
    assert "prefix_tokens_estimated" not in calls[0].metadata


def test_lomvar_rows_with_text_drop_it_including_metadata(tmp_path):
    row = {
        "timestamp": "2026-11-01T10:00:00Z",
        "model": "m",
        "input_tokens": 100,
        "output_tokens": 1,
        "system": "SECRET-SYSTEM-PROMPT",
        "messages": [{"role": "user", "content": "SECRET-MESSAGE"}],
        "prompt": "SECRET-PROMPT",
        "tools": [{"name": "SECRET-TOOL"}],
        "metadata": {
            "task_type": "extraction",
            "prompt": "SECRET-META-PROMPT",
            "response": "SECRET-META-RESPONSE",
            "messages": ["SECRET"],
            "note": "y" * 500,
            "nested": {"a": "SECRET-NESTED"},
        },
    }
    calls, _ = load_calls([_jl(tmp_path / "t.jsonl", [row])])
    call = calls[0]
    assert "SECRET" not in repr(call)
    assert call.metadata == {"task_type": "extraction", "prefix_tokens_estimated": True}
    assert call.prefix_hash and call.prompt_hash


def test_missing_and_empty_files_warn(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n")
    calls, warnings = load_calls([str(tmp_path / "nope.jsonl"), str(empty)])
    assert calls == []
    assert any("not found" in w for w in warnings)
    assert any("empty" in w for w in warnings)


def test_directory_input(tmp_path):
    row = {"timestamp": "2026-11-01T10:00:00Z", "model": "m", "input_tokens": 1, "output_tokens": 1}
    _jl(tmp_path / "one.jsonl", [row])
    _jl(tmp_path / "two.jsonl", [row])
    (tmp_path / "ignore.txt").write_text("x")
    calls, _ = load_calls([str(tmp_path)])
    assert len(calls) == 2
