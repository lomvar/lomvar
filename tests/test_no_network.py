"""End-to-end runs with all network access blocked."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from lomvar.cli import main


@pytest.fixture
def no_network(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)


def test_package_source_has_no_network_imports():
    src = Path(__file__).parent.parent / "src" / "lomvar"
    banned = ("urllib.request", "http.client", "import socket", "import requests", "httpx",
              "urllib3", "aiohttp")
    for py in src.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        for b in banned:
            assert b not in text, f"{b} found in {py}"


def test_sample_audit_scan_offline(no_network, tmp_path, capsys):
    pytest.importorskip("lomvar.sample")
    pytest.importorskip("lomvar.ingest")
    pytest.importorskip("lomvar.analyze")
    pytest.importorskip("lomvar.scan")
    log = tmp_path / "s.jsonl"
    assert main(["sample", "--out", str(log), "--days", "2"]) == 0
    out = tmp_path / "r.html"
    assert main(["audit", str(log), "--out", str(out), "--no-color"]) == 0
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("import anthropic\nc = anthropic.Anthropic()\n"
                                 "c.messages.create(model='x', messages=[])\n")
    assert main(["scan", str(repo), "--no-color"]) == 0
    capsys.readouterr()
