"""Retry loops repeat one call on failure; they must not get the in-loop flag."""

from __future__ import annotations

from lomvar.scan._regex import scan_regex
from lomvar.scan.python_scan import scan_python_source


def _flags(src: str) -> list[str]:
    sites, _ = scan_python_source(src, "app.py")
    assert len(sites) == 1
    return sites[0].flags


def test_python_retry_loops_not_flagged():
    cases = [
        # for attempt in range(n) with try that returns on success
        """
async def f(c, kw):
    for attempt in range(3):
        try:
            return await c.chat.completions.create(model="gpt-6.2-sol", max_tokens=5, **kw)
        except Exception:
            pass
""",
        # range(n) with an unnamed variable, try that breaks
        """
def f(c):
    for _ in range(5):
        try:
            r = c.chat.completions.create(model="gpt-6.2-sol", max_tokens=5)
            break
        except Exception:
            continue
""",
        # while answer is None: try ...
        """
def f(c):
    answer = None
    while answer is None:
        try:
            answer = c.chat.completions.create(model="gpt-6.2-sol", max_tokens=5)
        except Exception:
            pass
""",
        # tenacity-style
        """
async def f(c):
    async for attempt in AsyncRetrying(stop=stop_after_attempt(5)):
        with attempt:
            return await c.chat.completions.create(model="gpt-6.2-sol", max_tokens=5)
""",
    ]
    for src in cases:
        assert "in-loop" not in _flags(src), src


def test_python_per_item_loops_still_flagged():
    per_item = """
def f(c, tickets):
    for t in tickets:
        try:
            c.chat.completions.create(model="gpt-6.2-sol", max_tokens=5, messages=[t])
        except Exception:
            pass
"""
    assert "in-loop" in _flags(per_item)
    comp = """
def f(c, tickets):
    return [c.chat.completions.create(model="gpt-6.2-sol", max_tokens=5) for t in tickets]
"""
    assert "in-loop" in _flags(comp)


def test_js_retry_loop_not_flagged_but_item_loop_is():
    retry = """
for (let attempt = 0; attempt < 3; attempt++) {
  try { return await client.chat.completions.create({ model: "gpt-6.2-sol", max_tokens: 5 }); }
  catch (e) {}
}
"""
    items = """
for (const t of tickets) {
  await client.chat.completions.create({ model: "gpt-6.2-sol", max_tokens: 5 });
}
"""
    (r,) = scan_regex(retry, "a.ts", "typescript")
    (i,) = scan_regex(items, "b.ts", "typescript")
    assert "in-loop" not in r.flags
    assert "in-loop" in i.flags


def test_project_level_caching(tmp_path):
    """A wrapper file without cache_control is not flagged when the project caches elsewhere."""
    from lomvar.scan import scan_path

    call = (
        "import anthropic\n"
        "c = anthropic.Anthropic()\n"
        "def ask(p):\n"
        "    return c.messages.create(model='claude-sonnet-5-5', max_tokens=5, **p)\n"
    )
    (tmp_path / "client.py").write_text(call, encoding="utf-8")
    alone = scan_path(str(tmp_path))
    assert any(f.rule == "no-prompt-caching" for f in alone.findings)

    (tmp_path / "prompts.py").write_text(
        "SYSTEM = [{'type': 'text', 'text': 'x', 'cache_control': {'type': 'ephemeral'}}]\n",
        encoding="utf-8",
    )
    cached = scan_path(str(tmp_path))
    assert not any(f.rule == "no-prompt-caching" for f in cached.findings)
    assert any("set up prompt caching" in w for w in cached.warnings)


def test_ai_sdk_cache_control_and_test_files(tmp_path):
    """The AI SDK spelling counts; caching only in tests does not."""
    from lomvar.scan import scan_path

    call = (
        "import anthropic\n"
        "c = anthropic.Anthropic()\n"
        "c.messages.create(model='claude-sonnet-5-5', max_tokens=5)\n"
    )
    (tmp_path / "app.py").write_text(call, encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_x.py").write_text("cache_control = 1\n", encoding="utf-8")
    assert any(f.rule == "no-prompt-caching" for f in scan_path(str(tmp_path)).findings)
    (tmp_path / "opts.ts").write_text(
        "export const o = { anthropic: { cacheControl: { type: 'ephemeral' } } };\n",
        encoding="utf-8",
    )
    assert not any(f.rule == "no-prompt-caching" for f in scan_path(str(tmp_path)).findings)
