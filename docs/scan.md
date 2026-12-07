# `lomvar scan`: static scan of a code repository

```
lomvar scan ./repo [--md report.md] [--json scan.json] [--pricing FILE] [--no-color]
```

Reads source files, finds LLM API call-sites and risky patterns, and prints `file:line` and
metadata only. It never prints source lines (they can contain prompt text), never runs your code
and makes no network calls. The scanned directory is shown by its folder name, not its full path.

## What it detects

Files: `.py`, `.ts`, `.tsx`, `.js`, `.mjs`, `.cjs`. Skipped: `node_modules`, `.git`, `.venv`,
`venv`, `dist`, `build`, `__pycache__`, `site-packages`, `.tox`, `.next`, tool caches, `*.d.ts`,
`*.min.js`, symlinks and files over 1 MB.

| Provider | Calls matched |
| --- | --- |
| Anthropic | `messages.create`, `messages.stream`, `messages.batches.create` |
| OpenAI | `chat.completions.create`, `responses.create`, `batches.create` |
| Google | `generate_content`, `models.generate_content` (also `generateContent` in JS/TS) |
| LiteLLM | `litellm.completion` / `acompletion`, or the bare names imported from `litellm` (Python) |

Python uses `ast`; if a file does not parse it falls back to regexes and says so in the warnings.
TypeScript and JavaScript use regexes over source with comments and string contents blanked, so a
call mentioned inside a string or comment is ignored. Generic method names such as
`messages.create` only count if the file mentions the provider or passes a `model` argument.

The model is a string literal in `model=` / `model:`, or a module-level constant it names
(`const MODEL = "..."`). For the legacy Google SDK, `GenerativeModel("...")` assigned to a
variable is followed. Anything else (config lookups, environment variables, function arguments)
is reported as `unknown`.

### Flags (per call-site)

| Flag | Meaning |
| --- | --- |
| `large-model` | Pricing table lists the model as tier `large` (needs pricing; works for unpriced models too) |
| `in-loop` | Inside `for` / `while` (Python also: comprehensions; JS/TS: `for` / `while` only, not `.map` or `.forEach`) |
| `no-max-tokens` | OpenAI or LiteLLM call without `max_tokens`, `max_completion_tokens` or `max_output_tokens`; not set when the call spreads `**kwargs` / `...opts` |
| `no-cache-control` | Anthropic call (not batch creation) in a file that never mentions `cache_control` |
| `streaming` | `stream=True` / `stream: true`, or `messages.stream` |
| `uses-batch` | A batch-creation call |

### Findings

| Rule | Severity | Fires when |
| --- | --- | --- |
| `large-model-call` | info | `large-model` flag; suggests testing the downshift model on real examples |
| `llm-call-in-loop` | warn | `in-loop` flag (not for batch creation) |
| `unbounded-output` | info | `no-max-tokens` flag |
| `no-prompt-caching` | info | Repo has an Anthropic call; reported once per file at its first uncached call |
| `no-batch-usage` | info | Once per repo, if some calls are in loops and no batch call exists anywhere |

The Markdown report adds a table of cost per 1,000 calls for each model seen, assuming 2,000
input and 300 output tokens per call, no caching and no batch discount, next to the downshift
model. Models with no price on file get no row and are listed as unpriced.

## Limits

- Static analysis cannot see volumes. A call in a loop may run 3 times or 3 million times; a
  call with no loop may run on every request.
- It cannot see runtime values: models chosen from config, environment, a database or a
  function argument show as `unknown`; token sizes and whether output is capped by other means
  are invisible.
- Wrappers hide calls. If the repo calls its own `llm.generate()` helper, only the helper's
  inner call is found, once, however many places use the helper.
- Other clients (Bedrock, Vertex, Azure wrappers with different method names, LangChain, the
  Vercel AI SDK, raw HTTP) are not detected in v0.1.
- `in-loop` ignores concurrency, early exits and loop size. JS/TS loop detection is approximate.
- `no-cache-control` only checks whether the word appears in the file; caching may be applied
  elsewhere, and short prompts are below the provider's minimum cacheable size anyway.
- Test, example and mock files are scanned like any other code. Look at the file paths before
  quoting a count.
- Prices come from the pricing table (check its `as_of` date). The cost table is illustrative.

Treat every finding as a question to check, not a verdict.

## Using it for a public teardown

1. Clone the repo at a pinned commit and note the commit hash.
2. `lomvar scan ./repo --md teardown.md --pricing pricing.json`
3. Open each flagged `file:line` yourself and confirm before publishing; delete findings that
   are test code, examples, or already handled elsewhere.
4. Write what you verified: number of call-sites, models used, which patterns hold up after
   your manual check. Say that volumes are unknown and no savings figure is claimed.
5. Do not quote prompts or source lines in the post; the report contains none, keep it that way.
6. Tell the maintainers before or when you publish, and link to the scan's limits above.

The scan runs entirely on your machine, so prospects can run it on private code and share only
the Markdown if they choose.
