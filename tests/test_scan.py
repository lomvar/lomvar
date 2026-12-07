"""Tests for the static scan (lomvar.scan)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from lomvar.pricing import PricingTable
from lomvar.scan import scan_path
from lomvar.scan.render import cost_per_1000, render_scan_markdown, render_scan_terminal

REPO = Path(__file__).parent / "fixtures" / "scan_repo"
SENTINEL = "ZEBRA-SENTINEL"


def mark(file: str, name: str) -> int:
    """Line number of the ``MARK:name`` comment in a fixture file."""
    for i, line in enumerate((REPO / file).read_text().splitlines(), start=1):
        if f"MARK:{name}" in line:
            return i
    raise AssertionError(f"marker {name} not found in {file}")


def _load(path: str):
    return PricingTable.load(path)


@pytest.fixture
def table(pricing_path):
    return _load(pricing_path)


@pytest.fixture
def result(table):
    return scan_path(str(REPO), table)


def find(result, file: str, name: str):
    line = mark(file, name)
    hits = [c for c in result.call_sites if c.file == file and c.line == line]
    assert len(hits) == 1, (file, name, line, [(c.file, c.line) for c in result.call_sites])
    return hits[0]


# ---- call-site detection ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("file", "name", "language", "provider", "api", "model", "flags"),
    [
        (
            "py_anthropic.py",
            "anth_const",
            "python",
            "anthropic",
            "messages.create",
            "test-large",
            ["large-model"],
        ),
        (
            "py_anthropic.py",
            "anth_loop",
            "python",
            "anthropic",
            "messages.create",
            "test-medium",
            ["in-loop"],
        ),
        (
            "py_anthropic.py",
            "anth_stream",
            "python",
            "anthropic",
            "messages.stream",
            "test-medium",
            ["streaming"],
        ),
        (
            "py_anthropic.py",
            "anth_dynamic",
            "python",
            "anthropic",
            "messages.create",
            None,
            [],
        ),
        (
            "py_anthropic_cached.py",
            "cached",
            "python",
            "anthropic",
            "messages.create",
            "claude-opus-5-5",
            [],
        ),
        (
            "py_openai.py",
            "oai_chat",
            "python",
            "openai",
            "chat.completions.create",
            "test-oai",
            ["no-max-tokens"],
        ),
        (
            "py_openai.py",
            "oai_chat_bounded",
            "python",
            "openai",
            "chat.completions.create",
            "gpt-5-mini",
            [],
        ),
        (
            "py_openai.py",
            "oai_resp",
            "python",
            "openai",
            "responses.create",
            "test-oai",
            ["no-max-tokens"],
        ),
        (
            "py_openai.py",
            "oai_resp_loop",
            "python",
            "openai",
            "responses.create",
            "test-oai",
            ["in-loop"],
        ),
        (
            "py_openai.py",
            "oai_spread",
            "python",
            "openai",
            "chat.completions.create",
            "test-oai",
            [],
        ),
        (
            "py_gemini.py",
            "gem_new",
            "python",
            "google",
            "models.generate_content",
            "gemini-2.5-flash",
            [],
        ),
        ("py_gemini.py", "gem_old", "python", "google", "generate_content", "gemini-2.5-pro", []),
        (
            "py_litellm.py",
            "lit_one",
            "python",
            "litellm",
            "completion",
            "test-oai",
            ["no-max-tokens"],
        ),
        (
            "py_litellm.py",
            "lit_loop",
            "python",
            "litellm",
            "acompletion",
            "test-medium",
            ["in-loop"],
        ),
        (
            "batch_job.py",
            "batch_anth",
            "python",
            "anthropic",
            "messages.batches.create",
            None,
            ["uses-batch"],
        ),
        ("batch_job.py", "batch_oai", "python", "openai", "batches.create", None, ["uses-batch"]),
        (
            "ts_anthropic.ts",
            "ts_anth_one",
            "typescript",
            "anthropic",
            "messages.create",
            "test-large",
            ["large-model"],
        ),
        (
            "ts_anthropic.ts",
            "ts_anth_loop",
            "typescript",
            "anthropic",
            "messages.create",
            "test-medium",
            ["in-loop"],
        ),
        (
            "ts_openai.ts",
            "ts_oai_chat",
            "typescript",
            "openai",
            "chat.completions.create",
            "test-oai",
            ["no-max-tokens", "streaming"],
        ),
        (
            "ts_openai.ts",
            "ts_oai_resp",
            "typescript",
            "openai",
            "responses.create",
            "gpt-5-mini",
            [],
        ),
        (
            "action.tsx",
            "tsx_oai",
            "typescript",
            "openai",
            "chat.completions.create",
            "test-oai",
            [],
        ),
        (
            "js_gemini.js",
            "js_gem",
            "javascript",
            "google",
            "models.generate_content",
            "gemini-2.5-flash",
            [],
        ),
        (
            "js_gemini.js",
            "js_gem_loop",
            "javascript",
            "google",
            "models.generate_content",
            "gemini-2.5-flash",
            ["in-loop"],
        ),
    ],
)
def test_call_sites(result, file, name, language, provider, api, model, flags):
    c = find(result, file, name)
    assert (c.language, c.provider, c.api, c.model) == (language, provider, api, model)
    assert c.flags == flags


def test_total_call_sites_and_files(result):
    assert len(result.call_sites) == 23
    assert result.files_scanned == 12
    # The fixture caches in py_anthropic_cached.py, so uncached call-sites are a note only.
    assert len(result.warnings) == 1
    assert "set up prompt caching" in result.warnings[0]


def test_clean_files_have_no_call_sites(result):
    assert [c for c in result.call_sites if c.file in ("clean.py", "clean.ts")] == []


def test_models_seen_counts_call_sites(result):
    assert result.models_seen["test-oai"] == 7
    assert result.models_seen["test-large"] == 2
    assert result.models_seen["claude-opus-5-5"] == 1
    assert None not in result.models_seen


def test_call_sites_sorted_and_paths_relative(result):
    keys = [(c.file, c.line) for c in result.call_sites]
    assert keys == sorted(keys)
    assert all(not c.file.startswith("/") and "\\" not in c.file for c in result.call_sites)


# ---- rules ------------------------------------------------------------------------------


def _rule(result, rule):
    return {(f.file, f.line) for f in result.findings if f.rule == rule}


def test_rule_large_model_call(result):
    assert _rule(result, "large-model-call") == {
        ("py_anthropic.py", mark("py_anthropic.py", "anth_const")),
        ("ts_anthropic.ts", mark("ts_anthropic.ts", "ts_anth_one")),
    }
    msg = next(f for f in result.findings if f.rule == "large-model-call")
    assert msg.severity == "info"
    assert "test-medium" in msg.recommendation


def test_rule_llm_call_in_loop(result):
    assert _rule(result, "llm-call-in-loop") == {
        ("py_anthropic.py", mark("py_anthropic.py", "anth_loop")),
        ("py_openai.py", mark("py_openai.py", "oai_resp_loop")),
        ("py_litellm.py", mark("py_litellm.py", "lit_loop")),
        ("ts_anthropic.ts", mark("ts_anthropic.ts", "ts_anth_loop")),
        ("js_gemini.js", mark("js_gemini.js", "js_gem_loop")),
    }
    assert all(f.severity == "warn" for f in result.findings if f.rule == "llm-call-in-loop")


def test_rule_unbounded_output(result):
    assert _rule(result, "unbounded-output") == {
        ("py_openai.py", mark("py_openai.py", "oai_chat")),
        ("py_openai.py", mark("py_openai.py", "oai_resp")),
        ("py_litellm.py", mark("py_litellm.py", "lit_one")),
        ("ts_openai.ts", mark("ts_openai.ts", "ts_oai_chat")),
    }


def test_no_prompt_caching_silent_when_project_caches(result):
    assert _rule(result, "no-prompt-caching") == set()


def test_rule_no_prompt_caching_once_per_file_without_project_caching(tmp_path, table):
    shutil.copytree(
        REPO, tmp_path / "repo", ignore=shutil.ignore_patterns("py_anthropic_cached.py")
    )
    res = scan_path(str(tmp_path / "repo"), table)
    assert _rule(res, "no-prompt-caching") == {
        ("py_anthropic.py", mark("py_anthropic.py", "anth_const")),
        ("ts_anthropic.ts", mark("ts_anthropic.ts", "ts_anth_one")),
    }


def test_no_batch_rule_silent_when_repo_uses_batch(result):
    assert _rule(result, "no-batch-usage") == set()


def test_no_batch_rule_fires_without_batch_usage(tmp_path, table):
    shutil.copytree(REPO, tmp_path / "repo", ignore=shutil.ignore_patterns("batch_job.py"))
    res = scan_path(str(tmp_path / "repo"), table)
    hits = [f for f in res.findings if f.rule == "no-batch-usage"]
    assert len(hits) == 1
    assert hits[0].severity == "info"


def test_no_prompt_caching_needs_an_anthropic_call(tmp_path):
    (tmp_path / "a.py").write_text("from openai import OpenAI\nc = OpenAI()\n")
    res = scan_path(str(tmp_path))
    assert not [f for f in res.findings if f.rule == "no-prompt-caching"]


def test_clean_repo_triggers_nothing(tmp_path, table):
    shutil.copy(REPO / "clean.py", tmp_path / "clean.py")
    shutil.copy(REPO / "clean.ts", tmp_path / "clean.ts")
    res = scan_path(str(tmp_path), table)
    assert res.call_sites == [] and res.findings == [] and res.models_seen == {}
    assert res.files_scanned == 2


def test_no_findings_on_clean_files_in_full_repo(result):
    assert not [f for f in result.findings if f.file in ("clean.py", "clean.ts")]


# ---- walking, pricing, fallbacks --------------------------------------------------------

CALL = (
    "import anthropic\nc = anthropic.Anthropic()\n"
    'c.messages.create(model="test-large", max_tokens=5)\n'
)


def test_skipped_directories(tmp_path):
    for d in (
        "node_modules",
        ".git",
        ".venv",
        "venv",
        "dist",
        "build",
        "__pycache__",
        "sub/node_modules",
    ):
        p = tmp_path / d
        p.mkdir(parents=True)
        (p / "x.py").write_text(CALL)
    (tmp_path / "keep.py").write_text(CALL)
    res = scan_path(str(tmp_path))
    assert [c.file for c in res.call_sites] == ["keep.py"]
    assert res.files_scanned == 1


def test_big_files_skipped_with_warning(tmp_path):
    (tmp_path / "big.py").write_text(CALL + "#" * 1_100_000)
    (tmp_path / "ok.py").write_text(CALL)
    res = scan_path(str(tmp_path))
    assert [c.file for c in res.call_sites] == ["ok.py"]
    assert any("1 MB" in w for w in res.warnings)


def test_other_extensions_ignored(tmp_path):
    (tmp_path / "notes.txt").write_text(CALL)
    (tmp_path / "types.d.ts").write_text("client.messages.create({ model: 'a' })")
    assert scan_path(str(tmp_path)).files_scanned == 0


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        scan_path(str(tmp_path / "nope"))


def test_single_file(tmp_path):
    f = tmp_path / "one.py"
    f.write_text(CALL)
    res = scan_path(str(f))
    assert [(c.file, c.line) for c in res.call_sites] == [("one.py", 3)]


def test_pricing_none_works(tmp_path):
    res = scan_path(str(REPO))
    assert len(res.call_sites) == 23
    assert not any("large-model" in c.flags for c in res.call_sites)
    assert _rule(res, "large-model-call") == set()
    md = render_scan_markdown(res)
    assert "Cost per 1,000 calls" not in md


def test_unpriced_large_model_still_flagged_by_tier(tmp_path):
    table_path = tmp_path / "p.json"
    table_path.write_text(
        json.dumps(
            {
                "as_of": "x",
                "currency": "USD",
                "notes": "",
                "models": [
                    {
                        "model": "claude-opus-5-5",
                        "provider": "anthropic",
                        "tier": "large",
                        "input_per_mtok": None,
                        "output_per_mtok": None,
                        "cache_read_per_mtok": None,
                        "cache_write_per_mtok": None,
                        "batch_discount": None,
                        "min_cacheable_tokens": None,
                        "cache_ttl_seconds": None,
                        "downshift_to": "claude-sonnet-5-5",
                        "aliases": [],
                        "source_url": None,
                        "verified": False,
                    }
                ],
            }
        )
    )
    res = scan_path(str(REPO), _load(str(table_path)))
    c = find(res, "py_anthropic_cached.py", "cached")
    assert "large-model" in c.flags
    md = render_scan_markdown(res, _load(str(table_path)))
    assert "Cost per 1,000 calls" in md
    assert "No verified price on file" in md
    assert "$" not in md.split("## Cost per 1,000 calls")[1].split("## Limits")[0]


def test_syntax_error_falls_back_to_regex(tmp_path):
    (tmp_path / "broken.py").write_text(
        "import anthropic\nc = anthropic.Anthropic()\n"
        "def broken(:\n    pass\n"
        "for x in range(3):\n"
        '    c.messages.create(model="test-medium", max_tokens=5)\n'
        "def later():\n"
        '    c.messages.create(model="test-large", max_tokens=5)\n'
    )
    res = scan_path(str(tmp_path))
    assert [(c.line, c.model, "in-loop" in c.flags) for c in res.call_sites] == [
        (6, "test-medium", True),
        (8, "test-large", False),
    ]
    assert any("regex fallback" in w for w in res.warnings)


def test_call_in_nested_function_in_loop_is_not_in_loop(tmp_path):
    (tmp_path / "a.py").write_text(
        "import anthropic\nc = anthropic.Anthropic()\n"
        "for x in range(3):\n"
        "    def f():\n"
        '        return c.messages.create(model="test-medium", max_tokens=5)\n'
    )
    assert scan_path(str(tmp_path)).call_sites[0].flags == ["no-cache-control"]


def test_js_loops_and_masking(tmp_path):
    (tmp_path / "a.js").write_text(
        'import OpenAI from "openai";\n'
        "const MODEL = 'test-oai';\n"
        "for (const x of xs) await o.chat.completions.create({ model: MODEL, max_tokens: 1 });\n"
        "do { n++; } while (n < 3);\n"
        "o.chat.completions.create({ model: `test-oai-${suffix}` });\n"
        "/* o.chat.completions.create({ model: 'zzz' }) */\n"
    )
    res = scan_path(str(tmp_path))
    assert [(c.line, c.model, c.flags) for c in res.call_sites] == [
        (3, "test-oai", ["in-loop"]),
        (5, None, ["no-max-tokens"]),
    ]


def test_model_with_spaces_is_rejected(tmp_path):
    (tmp_path / "a.py").write_text(
        "from openai import OpenAI\nc = OpenAI()\n"
        'c.chat.completions.create(model="you are a helpful bot", max_tokens=3)\n'
    )
    assert scan_path(str(tmp_path)).call_sites[0].model is None


def test_generic_method_names_need_provider_hint(tmp_path):
    (tmp_path / "a.py").write_text("slack.messages.create(text='hi')\nx.responses.create(1)\n")
    assert scan_path(str(tmp_path)).call_sites == []


# ---- rendering --------------------------------------------------------------------------


def test_cost_per_1000_by_hand(table):
    # 2,000 input + 300 output tokens per call, fake prices per MTok:
    # test-large : (2000*10 + 300*50) / 1e6 * 1000 = 35.00
    # test-medium: (2000*2 + 300*10) / 1e6 * 1000 = 7.00
    # test-oai   : (2000*1 + 300*4) / 1e6 * 1000 = 3.20
    # test-oai-mini: (2000*0.2 + 300*0.8) / 1e6 * 1000 = 0.64
    assert cost_per_1000(table.models["test-large"]) == pytest.approx(35.0)
    assert cost_per_1000(table.models["test-medium"]) == pytest.approx(7.0)
    assert cost_per_1000(table.models["test-oai"]) == pytest.approx(3.2)
    assert cost_per_1000(table.models["test-oai-mini"]) == pytest.approx(0.64)


def test_markdown_cost_table_only_priced_models(result, table):
    md = render_scan_markdown(result, table)
    section = md.split("## Cost per 1,000 calls")[1].split("## Limits")[0]
    assert "2,000 input and 300 output tokens" in section
    assert "| test-large | $35.00 | test-medium | $7.00 | $28.00 |" in section
    assert "| test-medium | $7.00 | test-small | " in section
    assert "| test-oai | $3.20 | test-oai-mini | $0.64 | $2.56 |" in section
    # unpriced models are listed as such and get no row
    assert "No verified price on file" in section
    for unpriced in ("claude-opus-5-5", "gpt-5-mini", "gemini-2.5-flash", "gemini-2.5-pro"):
        assert f"| {unpriced} |" not in section
        assert f"`{unpriced}`" in section


def test_markdown_lists_locations_as_file_line(result, table):
    md = render_scan_markdown(result, table)
    assert f"py_anthropic.py:{mark('py_anthropic.py', 'anth_loop')}" in md
    assert "### llm-call-in-loop (warn, 5)" in md
    assert "Static analysis only" in md


def test_terminal_render(result):
    plain = render_scan_terminal(result, color=False)
    assert "\033[" not in plain
    assert "WARN" in plain and "llm-call-in-loop" in plain
    colored = render_scan_terminal(result, color=True)
    assert "\033[" in colored


def test_empty_scan_renders(tmp_path):
    res = scan_path(str(tmp_path))
    assert "No LLM call-sites" in render_scan_markdown(res)
    assert "No LLM call-sites" in render_scan_terminal(res, color=False)


def test_no_source_text_in_any_output(result, table):
    # sentinels sit in prompts, docstrings and system text inside the fixtures
    assert any(SENTINEL in p.read_text() for p in REPO.iterdir())
    outputs = [
        render_scan_markdown(result, table),
        render_scan_markdown(result),
        render_scan_terminal(result, color=False),
        render_scan_terminal(result, color=True),
        json.dumps(result.to_dict()),
    ]
    for out in outputs:
        assert SENTINEL not in out
        assert "helpful assistant" not in out
        assert "you are" not in out.lower()


def test_root_printed_as_name_only(tmp_path):
    d = tmp_path / "secret-parent" / "myrepo"
    d.mkdir(parents=True)
    md = render_scan_markdown(scan_path(str(d)))
    assert "myrepo" in md and "secret-parent" not in md
