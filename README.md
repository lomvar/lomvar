# Lomvar

**Find where your LLM bill goes and what to cut.** A private, local audit of your LLM usage logs and code.

Lomvar reads the usage logs your app already produces, prices every call, and shows where the money goes and where it is wasted: prompts that should be cached, large models doing easy work, jobs that could run at batch prices, runaway agent loops and more. Every estimate shows its working.

- **Runs on your machine.** Zero runtime dependencies. No network calls, and a test proves it (`tests/test_no_network.py`).
- **Never writes prompt or response text** to any report, file or terminal. Reports hold counts, hashes and dollars.
- **Not a proxy or gateway.** Nothing sits between your app and your model provider.

> Status: v0.1, early. Estimates, not guarantees. Findings that could change your outputs are marked "test quality before shipping"; the tool does not test quality itself yet (replay is planned for v0.2).

## Quick start

```bash
pip install lomvar            # or: pipx install lomvar
lomvar sample                 # writes lomvar-sample.jsonl (synthetic data)
lomvar audit lomvar-sample.jsonl
open lomvar-report.html       # one self-contained file, works offline
```

The sample is a fictional company (about $17,000 a month of AI spend) and its report carries a
"Sample data, not a real audit" banner. Every report splits savings into **billing-only** fixes
(caching, batch, retries, and duplicate requests sent at temperature 0: no change to outputs) and fixes that **need a
quality test** (smaller models, output caps, step limits), billing-only first.

Run it on your own logs:

```bash
lomvar audit logs.jsonl --json report.json --md report.md   # or a folder of .jsonl/.csv files
```

The report also says which checks your logs allow: caching needs `prefix_hash`/`prefix_tokens`,
agent checks need `trace_id`, retries and duplicates need `prompt_hash` (see "What your logs let
us check" in the report).

From source: `git clone <repo-url> && cd <repo> && pip install -e '.[dev]' && pytest` (`<repo-url>` is a placeholder: the public repository is not set up yet).

## What it finds

| Waste | How Lomvar spots it | Typical fix |
| --- | --- | --- |
| Repeated prompts not cached | The same long system prompt sent again within the cache window (exact with prefix hashes; a low-confidence estimate without them) | Cache the stable part of the prompt |
| Oversized models | A large model producing short, simple outputs | Test the next smaller model on real requests first |
| Jobs nobody waits for | Background or night-time calls billed at live prices | Move them to batch processing |
| Unbounded answers | No output limit and a long tail of very long answers | Cap output length |
| Growing agent context | Each agent step resends a longer history | Cache or compact the history |
| Retries | A request repeated within a minute after an earlier attempt, or failed calls that still billed (needs at least 3 such events per call-site) | Fix the retry logic |
| Runaway agent loops | Agent runs past 25 steps | Add a step cap |
| Duplicate requests | Identical requests repeated during the day (billing-only only at temperature 0; otherwise needs a quality test) | Cache responses |

How each estimate is calculated: [docs/detectors.md](docs/detectors.md).

## Scan your code

```bash
lomvar scan ./your-repo --md scan.md
```

Finds LLM call-sites in Python and TypeScript (Anthropic, OpenAI, Gemini, LiteLLM) and flags large models, calls inside loops, missing output limits and missing prompt caching. It reports file and line numbers only, never source lines. Static analysis cannot see your traffic, so scan results are patterns, not spend. Details: [docs/scan.md](docs/scan.md).

## Log formats

`lomvar audit` reads:

- `lomvar` JSONL: one call per line (`timestamp`, `provider`, `model`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_write_tokens`, `call_site`, and optional fields).
- CSV with the same columns.
- `anthropic-raw` and `openai-raw`: JSONL of raw request and response pairs. Any prompt text in them is hashed and dropped on read.
- `langfuse`: Langfuse observation exports (public API JSON or JSONL, blob-storage `observations_v2` JSONL/JSON/CSV, UI CSV). One row per call, so every check runs.
- `openai-usage`: the OpenAI Usage API completions export, grouped by model. These are usage totals per time bucket, not per-call logs, so only the smaller-model and batch checks run, and the report says so.

Full schema and examples: [docs/log-format.md](docs/log-format.md).

## Prices

Prices live in a versioned table (as of 2026-12-04, each model verified against the provider's pricing page, with its source link). See them with `lomvar pricing`. Models priced by prompt length (Claude Haiku 5.5 over 100,000 input tokens) are priced per call. Bring your own (for discounts or other models) with `--pricing my-prices.json`; unknown keys are ignored. Models without a price show as "Not priced" in the report, never guessed.

## Use it in CI

```bash
lomvar audit logs.jsonl --fail-over 500 --quiet
```

Exits with code 3 when the estimated monthly savings exceed $500, so new waste fails the build.

## Exit codes

`0` success, `1` bad input or usage, `2` no calls could be read, `3` `--fail-over` threshold exceeded.

## Roadmap

- **v0.2:** local replay. Re-run a sample of real requests on the cheaper setup with your own API key and score quality before you change anything.
- **Later:** a hosted service that opens pull requests with the evidence attached. A person on your team always merges.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Licensed under [Apache-2.0](LICENSE).
