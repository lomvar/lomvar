"""Streaming read of top-level JSON arrays: same results as a whole-file parse, flat memory."""

from __future__ import annotations

import json

import pytest

from lomvar import ingest
from lomvar.ingest import _read_json_rows, load_calls


def _gen(i: int, trace: str | None = None) -> dict:
    return {
        "id": f"g{i}",
        "traceId": trace or f"t{i}",
        "type": "GENERATION",
        "name": "classify",
        "startTime": f"2026-11-01T00:{i // 60 % 60:02d}:{i % 60:02d}Z",
        "model": "claude-sonnet-5-5",
        "input": [{"role": "user", "content": "x" * (50 + i % 7)}],
        "usageDetails": {"input": 100 + i, "output": 10},
    }


@pytest.fixture
def tiny_chunks(monkeypatch):
    """Force items to straddle read boundaries."""
    monkeypatch.setattr(ingest, "_CHUNK", 7)


def test_streamed_array_matches_whole_parse(tmp_path, tiny_chunks):
    rows = [_gen(i) for i in range(40)] + [{"type": "SPAN", "traceId": "t0", "id": "s"}]
    path = tmp_path / "export.json"
    path.write_text(" \n" + json.dumps(rows, indent=2), encoding="utf-8")
    assert list(_read_json_rows(str(path))) == rows
    calls, warnings = load_calls([str(path)])
    assert len(calls) == 40
    assert warnings == [f"{path}: skipped 1 non-generation row(s)"]


def test_bom_and_empty_array(tmp_path, tiny_chunks):
    path = tmp_path / "bom.json"
    path.write_text("﻿[" + json.dumps(_gen(1)) + "]", encoding="utf-8")
    assert len(load_calls([str(path)])[0]) == 1
    empty = tmp_path / "empty.json"
    empty.write_text("[ ]", encoding="utf-8")
    calls, warnings = load_calls([str(empty)])
    assert calls == [] and warnings == [f"{empty}: file is empty"]


def test_malformed_item_keeps_earlier_rows(tmp_path, tiny_chunks):
    good = ",".join(json.dumps(_gen(i)) for i in range(3))
    path = tmp_path / "broken.json"
    path.write_text(f"[{good}, {{\"id\": oops}}, {json.dumps(_gen(9))}]", encoding="utf-8")
    calls, warnings = load_calls([str(path)])
    assert len(calls) == 3
    assert "skipped 1 bad row(s)" in warnings[0] and "malformed JSON array item" in warnings[0]


def test_invalid_document_is_skipped_with_warning(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"data": [', encoding="utf-8")
    calls, warnings = load_calls([str(path)])
    assert calls == [] and "not valid JSON" in warnings[0]


def test_page_object_still_read_whole(tmp_path, tiny_chunks):
    path = tmp_path / "page.json"
    path.write_text(json.dumps({"data": [_gen(1), _gen(2)], "meta": {}}), encoding="utf-8")
    assert len(load_calls([str(path)])[0]) == 2


def test_singleton_traces_cleared_in_place(tmp_path):
    rows = [_gen(1), _gen(2, trace="agent"), _gen(3, trace="agent")]
    path = tmp_path / "t.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    calls, _ = load_calls([str(path)])
    by_id = {c.id: c.trace_id for c in calls}
    assert by_id == {"g1": None, "g2": "agent", "g3": "agent"}
