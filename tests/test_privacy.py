"""Privacy end to end: prompt text and secrets never reach any output or any LLMCall field."""

from __future__ import annotations

import csv
import dataclasses
import io
import json
from contextlib import redirect_stdout

from lomvar.analyze import run_audit
from lomvar.cli import main
from lomvar.ingest import load_calls
from lomvar.report.html import render_html
from lomvar.report.json_out import to_json
from lomvar.report.markdown import render_markdown
from lomvar.report.terminal import render_terminal

MARKER = "PRIVATE-CANARY-7f3a9c"
API_KEY = "sk-ant-api03-FAKEKEYFAKEKEYFAKEKEY0123456789"
SECRETS = (MARKER, API_KEY)


def _text(tag: str) -> str:
    return f"{tag} {MARKER} key={API_KEY}"


def _rows(fmt: str, n: int = 60) -> list[dict]:
    rows = []
    for i in range(n):
        ts = f"2026-11-01T{i // 60:02d}:{i % 60:02d}:00Z"
        system = [{"type": "text", "text": _text("system")}]
        messages = [{"role": "user", "content": _text("user")}]
        if fmt == "anthropic-raw":
            rows.append({
                "timestamp": ts, "call_site": "support.reply",
                "request": {"model": "test-medium", "system": system, "messages": messages,
                            "max_tokens": 64, "metadata": {"user_id": MARKER}},
                "response": {"type": "message", "id": f"msg_{i}",
                             "content": [{"type": "text", "text": _text("answer")}],
                             "usage": {"input_tokens": 3000, "output_tokens": 20}},
            })
        elif fmt == "openai-raw":
            rows.append({
                "timestamp": ts, "call_site": "support.reply",
                "request": {"model": "test-oai", "messages": [
                    {"role": "system", "content": _text("system")}, *messages]},
                "response": {"object": "chat.completion",
                             "choices": [{"message": {"content": _text("answer")}}],
                             "usage": {"prompt_tokens": 3000, "completion_tokens": 20}},
            })
        else:  # lomvar / csv
            rows.append({
                "timestamp": ts, "provider": "anthropic", "model": "test-medium",
                "call_site": "support.reply", "input_tokens": 3000, "output_tokens": 20,
                "system": _text("system"), "messages": messages, "prompt": _text("prompt"),
                "input": _text("input"), "response": _text("response"),
                "metadata": {"task_type": "extraction", "note": f"customer said {MARKER}",
                             "api_key": API_KEY, "ref": API_KEY, "Authorization": "x"},
            })
    return rows


def _write(tmp_path, fmt: str) -> str:
    rows = _rows(fmt)
    if fmt == "csv":
        path = tmp_path / "log.csv"
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                             for k, v in row.items()})
        path.write_text(buf.getvalue())
    else:
        path = tmp_path / "log.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def _assert_clean(text: str, where: str) -> None:
    for secret in SECRETS:
        assert secret not in text, f"{secret[:12]}... leaked into {where}"


def test_no_prompt_text_or_key_in_calls_or_outputs(tmp_path, pricing, pricing_path):
    for fmt in ("lomvar", "csv", "anthropic-raw", "openai-raw"):
        (tmp_path / fmt).mkdir()
        path = _write(tmp_path / fmt, fmt)
        calls, warnings = load_calls([path], "auto")
        assert len(calls) == 60 and warnings == [], (fmt, warnings)
        for call in calls:
            for field in dataclasses.fields(call):
                _assert_clean(repr(getattr(call, field.name)), f"{fmt} LLMCall.{field.name}")
        result = run_audit(calls, pricing)
        assert result.findings, fmt  # the rows are rich enough to produce findings
        _assert_clean(render_html(result), f"{fmt} HTML")
        _assert_clean(render_markdown(result), f"{fmt} Markdown")
        _assert_clean(to_json(result), f"{fmt} JSON")
        _assert_clean(render_terminal(result, color=True), f"{fmt} terminal")

        # and through the CLI, with every output file and stdout/stderr
        out = tmp_path / fmt / "out"
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(["audit", path, "--pricing", pricing_path, "--out", str(out / "r.html"),
                         "--json", str(out / "r.json"), "--md", str(out / "r.md"), "--no-color",
                         "--min-savings", "0"])
        assert code == 0
        _assert_clean(buf.getvalue(), f"{fmt} CLI stdout")
        for name in ("r.html", "r.json", "r.md"):
            _assert_clean((out / name).read_text(encoding="utf-8"), f"{fmt} {name}")


def test_scan_never_prints_source_lines(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "import anthropic\n"
        f"SYSTEM = '{_text('system')}'\n"
        "client = anthropic.Anthropic()\n"
        "for t in range(3):\n"
        f"    client.messages.create(model='claude-opus-5-5', system=SYSTEM, "
        f"messages=[{{'role': 'user', 'content': '{MARKER}'}}], max_tokens=10)\n"
    )
    (repo / "app.ts").write_text(
        f"const key = '{API_KEY}';\n"
        f"await openai.chat.completions.create({{model: 'gpt-6.2-sol', messages: "
        f"[{{role: 'user', content: '{MARKER}'}}]}});\n"
    )
    md, js = tmp_path / "s.md", tmp_path / "s.json"
    assert main(["scan", str(repo), "--md", str(md), "--json", str(js), "--no-color"]) == 0
    captured = capsys.readouterr()
    _assert_clean(captured.out + captured.err, "scan terminal")
    _assert_clean(md.read_text(), "scan Markdown")
    _assert_clean(js.read_text(), "scan JSON")
    assert "app.py:5" in captured.out  # file:line only


def test_metadata_keeps_labels_and_drops_secrets_and_free_text():
    from lomvar.ingest._common import sanitize_metadata

    meta = sanitize_metadata({
        "task_type": "classification", "job": True, "tier": 2, "customer": "acme-corp",
        "api_key": "abc", "x-auth-token": "abc", "ref": API_KEY, "bearer": "abc",
        "note": "a sentence with spaces", "long": "x" * 65, "prompt": "p",
    })
    assert meta == {"task_type": "classification", "job": True, "tier": 2, "customer": "acme-corp"}
