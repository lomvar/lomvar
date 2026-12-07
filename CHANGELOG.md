# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-07

The model-tier escalation ladder (for the planned hosted product) lives on the
`experimental/ladder` branch until replay needs it.

### Changed

- Renamed from the working codename Rightcall to **lomvar**: package, CLI command
  (`lomvar`), import path and docs. Repository: https://github.com/lomvar/lomvar

### Added

- `audit` command with 8 detectors: prompt caching (exact replay with prefix hashes, plus a
  low-confidence check without them), model rightsizing, batch, output caps, context growth,
  retries, agent loops and duplicate requests.
- Savings split into billing-only fixes and fixes that need a quality test; a data
  completeness section ("What your logs let us check").
- HTML, Markdown, JSON and terminal reports. The HTML report is one self-contained file with
  no JavaScript; sample data carries a "Sample data, not a real audit" banner.
- Packaged prices for 8 Anthropic and OpenAI models as of 2026-12-04, including prompt-length
  pricing for Claude Haiku 5.5. `lomvar pricing` shows them; `--pricing` overrides them.
- `scan` command for static analysis of LLM call-sites (file and line only, never source).
- `sample` command: a deterministic, fictional 14-day log of about 38,000 rows.
- `langfuse` importer: Langfuse observation exports (public API v1/v2 JSON and JSONL,
  blob-storage `observations_v2` JSONL/JSON/CSV, UI CSV). Only generations become calls;
  usage keys are read as Langfuse stores them (exclusive), and Langfuse's own cost fields
  are ignored so every format is priced from the same table. Single-generation traces are
  not treated as agent runs.
- `openai-usage` importer: the OpenAI Usage API completions export (page, bucket or JSONL).
  Each result is one aggregated row (`requests`, `bucket_seconds`). On usage totals only the
  smaller-model and batch checks run, smaller-model findings stay low confidence, and every
  report carries a "Usage totals, not per-call logs" banner plus `"granularity": "totals"`
  in the JSON. Usage totals and per-call logs cannot be mixed in one audit (exit code 1).
- `.json` input files (a list, or the `data` list of an API page) and Langfuse CSV
  detection by header. Top-level JSON arrays are streamed item by item: a 371 MB,
  100,000-row array now peaks at 136 MB instead of 984 MB.

### Changed

- `LLMCall` uses `slots`, and model, provider, call-site and trace ids are interned:
  about 10% less memory per call (measured on 100,000 Langfuse rows).
- README: the retries and duplicate-request rows now match what the checks do.
- `scan`: retry loops no longer get the in-loop flag. A call inside `for attempt in
  range(n)`, `while answer is None: try:`, tenacity's `AsyncRetrying`, or a JS loop whose
  header names a retry repeats only on failure, so it is not one call per item. Found by
  scanning 30 open-source LLM apps, where retry loops made up most in-loop flags.
- `scan`: prompt caching is judged across the scanned project. If any non-test file sets up
  caching, call-sites in other files are listed in a note instead of a no-prompt-caching
  finding (caching is usually set up in one shared wrapper). The AI SDK spelling
  `cacheControl` is now recognized. In the 30-app study, 11 of 15 apps calling Anthropic
  cached somewhere, but per-file checks flagged 13.
- Wording: the tool no longer claims to keep quality or to replay requests. Findings that
  can change outputs say "test quality before shipping"; replay is planned for v0.2.
- The sdist leaves out `.github/` and `scripts/` (internal backlog and repo plumbing).
- `scan` is faster on large repos: files that cannot contain a known call-site pattern are
  read but not parsed. A 25,000-file TypeScript repo now scans in about 17 seconds.
