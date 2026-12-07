"""CLI tests. Tests needing coder-core modules skip until those modules exist."""

from __future__ import annotations

import json

import pytest

from lomvar import __version__
from lomvar.cli import main


def _need_core():
    for m in ("lomvar.sample", "lomvar.ingest", "lomvar.analyze", "lomvar.pricing"):
        pytest.importorskip(m)


def test_version(capsys):
    assert main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_no_command_and_bad_usage(capsys):
    assert main([]) == 1
    assert main(["audit"]) == 1
    assert main(["bogus"]) == 1
    assert main(["audit", "x", "--format", "nope"]) == 1
    capsys.readouterr()


def test_missing_file_exit_1(tmp_path, capsys):
    assert main(["audit", str(tmp_path / "nope.jsonl")]) == 1
    assert "file not found" in capsys.readouterr().err


def test_scan_missing_path_exit_1(tmp_path, capsys):
    assert main(["scan", str(tmp_path / "nope")]) == 1
    assert "not found" in capsys.readouterr().err


def test_scan_file_not_found_from_scan_path_is_caught(tmp_path, capsys, monkeypatch):
    """scan_path raises FileNotFoundError (e.g. the path vanished after the check): exit 1."""
    import lomvar.scan as scan_mod

    def vanish(path, pricing=None):
        raise FileNotFoundError(f"scan path not found: {path}")

    monkeypatch.setattr(scan_mod, "scan_path", vanish)
    assert main(["scan", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "path not found" in err and "Traceback" not in err


def test_scan_unsupported_single_file_does_not_crash(tmp_path, capsys):
    readme = tmp_path / "README.md"
    readme.write_text("# hi\n")
    assert main(["scan", str(readme), "--no-color"]) == 0
    assert "not a supported source file" in capsys.readouterr().out


def test_bad_pricing_file_exit_1_with_message(tmp_path, capsys):
    bad = tmp_path / "p.json"
    bad.write_text('{"models": [{"input_per_mtok": 1}]}')
    assert main(["pricing", "--pricing", str(bad)]) == 1
    log = tmp_path / "s.jsonl"
    log.write_text("")
    assert main(["audit", str(log), "--pricing", str(bad)]) == 1
    err = capsys.readouterr().err
    assert 'no "model" id' in err and "Traceback" not in err


def test_audit_accepts_a_folder(tmp_path, capsys):
    _need_core()
    folder = tmp_path / "logs"
    folder.mkdir()
    main(["sample", "--out", str(folder / "a.jsonl"), "--days", "1"])
    assert main(["audit", str(folder), "--out", str(tmp_path / "r.html"), "--quiet"]) == 0


def test_pricing_command_shows_long_prompt_prices(capsys):
    assert main(["pricing"]) == 0
    out = capsys.readouterr().out
    assert "claude-haiku-5-5: prompts over 100,000 input tokens" in out


def test_zero_calls_exit_2(tmp_path, capsys):
    _need_core()
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    assert main(["audit", str(empty), "--out", str(tmp_path / "r.html")]) == 2
    assert "no calls" in capsys.readouterr().err


def test_sample_then_audit_outputs(tmp_path, capsys):
    _need_core()
    log = tmp_path / "s.jsonl"
    assert main(["sample", "--out", str(log), "--days", "3"]) == 0
    out, js, md = tmp_path / "r.html", tmp_path / "r.json", tmp_path / "r.md"
    code = main(["audit", str(log), "--out", str(out), "--json", str(js), "--md", str(md)])
    assert code == 0
    assert "<svg" in out.read_text(encoding="utf-8")
    assert "findings" in json.loads(js.read_text())
    text = md.read_text()
    assert text.startswith("> **Sample data, not a real audit.**")  # sample banner first
    assert "\n# Lomvar audit\n" in text
    assert "HTML report:" in capsys.readouterr().out


def test_quiet_and_no_color(tmp_path, capsys, monkeypatch):
    _need_core()
    log = tmp_path / "s.jsonl"
    main(["sample", "--out", str(log), "--days", "2"])
    capsys.readouterr()
    assert main(["audit", str(log), "--out", str(tmp_path / "r.html"), "--quiet"]) == 0
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("NO_COLOR", "1")
    assert main(["audit", str(log), "--out", str(tmp_path / "r.html")]) == 0
    assert "\033[" not in capsys.readouterr().out


def test_fail_over_and_min_savings(tmp_path, capsys):
    _need_core()
    log = tmp_path / "s.jsonl"
    main(["sample", "--out", str(log), "--days", "7"])
    out = tmp_path / "r.html"
    capsys.readouterr()
    assert main(["audit", str(log), "--out", str(out), "--fail-over", "0.0001"]) == 3
    assert main(["audit", str(log), "--out", str(out), "--fail-over", "1e12"]) == 0
    assert main(["audit", str(log), "--out", str(out), "--min-savings", "1e12"]) == 0
    assert "hidden" in out.read_text(encoding="utf-8")


def test_pricing_command(capsys, pricing_path):
    pytest.importorskip("lomvar.pricing")
    assert main(["pricing", "--pricing", pricing_path]) == 0
    assert "test-large" in capsys.readouterr().out
