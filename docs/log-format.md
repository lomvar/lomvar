# Log formats

`lomvar audit` reads usage logs and turns each record into one normalized `LLMCall`
(see `src/lomvar/schema.py`). Prompt and response text is hashed and then dropped while
reading; it is never stored, printed or written to a report.

## Normalized schema (the `lomvar` format)

One JSON object per line (JSONL). A CSV file with the same column names also works
(`metadata` may be a JSON string).

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `timestamp` | ISO 8601 string (`Z` allowed) or epoch seconds/ms | yes | When the call happened. Naive times are read as UTC. |
| `model` | string | yes | Model id as sent, e.g. `claude-sonnet-5-5`. Dated ids match by prefix. |
| `input_tokens` | int | yes | ALL input tokens, including cache reads and cache writes. |
| `output_tokens` | int | yes | Output tokens. |
| `provider` | string | no | `anthropic`, `openai`, `google` or `other` (default `other`). |
| `cache_read_tokens` | int | no | Part of `input_tokens` served from the prompt cache. |
| `cache_write_tokens` | int | no | Part of `input_tokens` written to the cache on this call. |
| `call_site` | string | no | Name of the code path, e.g. `support.classify_ticket` (default `unknown`). |
| `id` | string | no | Request id. |
| `latency_ms` | int | no | Latency. |
| `status` | `ok` or `error` | no | Error calls that billed tokens are counted by `retries`. |
| `stream` | bool | no | Streaming calls are never suggested for batch. |
| `max_tokens` | int | no | The cap that was sent (empty = none). |
| `temperature` | float | no | Used for duplicate-call confidence. |
| `prefix_hash` | string | no | Hash of the stable prefix (system prompt + tools). |
| `prefix_tokens` | int | no | Tokens in that prefix. |
| `prompt_hash` | string | no | Hash of the full request. |
| `trace_id`, `step` | string, int | no | Groups the steps of one agent run; `step` starts at 1. |
| `batch` | bool | no | The call already went through a batch API. |
| `user_facing` | bool | no | `false` = nobody waits on this call. |
| `cost_usd` | float | no | Cost reported by the source. When set it is the truth for current cost. |
| `metadata` | object | no | Short scalar values only, e.g. `{"task_type": "classification"}`. |

Uncached input = `input_tokens - cache_read_tokens - cache_write_tokens` (never negative).

Metadata keys that can hold text (`prompt`, `messages`, `system`, `response`, `content`,
`text` and similar), keys that name a credential (`api_key`, `token`, `authorization` and
similar), values that look like a credential (`sk-...`, `Bearer ...`), nested objects, and
strings over 64 characters or containing spaces are dropped on read. Keep metadata to
label-like values such as `"classification"` or `"acme-corp"`.
Helpful `task_type` values for rightsizing: `classification`, `extraction`, `routing`,
`tagging`, `moderation`, `scoring`. Set `metadata.job` to `true` for background jobs.

Example row:

```json
{"timestamp":"2026-11-01T02:13:05Z","provider":"anthropic","model":"claude-sonnet-5-5","call_site":"nightly.summarize_tickets","input_tokens":3200,"output_tokens":410,"cache_read_tokens":0,"max_tokens":1024,"user_facing":false,"prompt_hash":"9f2c0d41aa7b3e55"}
```

If a row contains `system`, `tools`, `messages`, `prompt` or `input`, Lomvar computes
`prefix_hash` and `prompt_hash` from them and drops the text. If `prefix_tokens` is missing
but a system text exists it is estimated as `ceil(characters / 4)` and
`metadata.prefix_tokens_estimated` is set (the caching finding then has medium confidence).

Hashes: `prefix_hash` = first 16 hex characters of sha256 over the system and tools JSON;
`prompt_hash` = the same over model, system, tools, messages, temperature and max_tokens.

## Raw provider formats

Both raw formats are JSONL with an envelope around the real request and response:
`{"timestamp", "call_site"?, "latency_ms"?, "request": {...}, "response": {...}}`.
The envelope may also carry `trace_id`, `step`, `user_facing`, `batch`, `cost_usd`, `id`
and `metadata`.

### `anthropic-raw` (Messages API)

Total input = `usage.input_tokens + usage.cache_creation_input_tokens +
usage.cache_read_input_tokens`; cache write = `cache_creation_input_tokens`; cache read =
`cache_read_input_tokens`.

```json
{"timestamp":"2026-11-01T10:00:00Z","call_site":"support.reply","request":{"model":"claude-sonnet-5-5","max_tokens":512,"system":"...","messages":[{"role":"user","content":"..."}]},"response":{"id":"msg_1","type":"message","usage":{"input_tokens":100,"cache_creation_input_tokens":200,"cache_read_input_tokens":300,"output_tokens":50}}}
```

That row becomes `input_tokens=600`, `cache_write_tokens=200`, `cache_read_tokens=300`,
`output_tokens=50`. A `{"type": "error"}` response without usage is kept as an error call
with zero tokens.

### `openai-raw` (Chat Completions or Responses API)

Chat Completions usage: `prompt_tokens`, `completion_tokens`,
`prompt_tokens_details.cached_tokens`. Responses API usage: `input_tokens`,
`output_tokens`, `input_tokens_details.cached_tokens`. Total input is the prompt/input
tokens as reported (cached tokens are already included); cache read = `cached_tokens`;
cache write = 0. Leading `system`/`developer` messages (or `instructions`) form the prefix.

```json
{"timestamp":"2026-11-01T10:00:00Z","call_site":"chat","request":{"model":"gpt-x","max_completion_tokens":300,"messages":[{"role":"system","content":"..."},{"role":"user","content":"..."}]},"response":{"object":"chat.completion","usage":{"prompt_tokens":1000,"completion_tokens":200,"prompt_tokens_details":{"cached_tokens":400}}}}
```

## Langfuse exports (`langfuse`)

Per-call data from [Langfuse](https://langfuse.com), so every check can run. Accepted
shapes:

- the public API (`GET /api/public/observations` or `/api/public/v2/observations`), saved as
  JSONL or as the `.json` page (`{"data": [...], "meta": {...}}`);
- a blob-storage export of `observations_v2` as JSONL, JSON or CSV (snake_case names such as
  `trace_id`, `start_time`, `usage_details`);
- a CSV export from the Langfuse UI (cells holding JSON are parsed).

Only `GENERATION` observations become calls; spans, events and other types are skipped and
counted in one warning per file. Field mapping:

| LLMCall field | Langfuse field |
| --- | --- |
| `timestamp` | `startTime` / `start_time` |
| `model` | `model`, else `providedModelName` / `provided_model_name` |
| `provider` | guessed from the model id (`claude` → anthropic; `gpt-`, `o1`, `o3`, `o4` → openai; `gemini` → google; a `provider/` prefix wins) |
| `call_site` | `name`; when it is an integration default (`OpenAI-generation`, `ChatOpenAI`, `ChatAnthropic`, `litellm-completion`...), `promptName`, then `traceName` |
| `trace_id` | `traceId` / `trace_id`, cleared when the trace holds only one generation in the file (a single call is not an agent run) |
| `max_tokens`, `temperature` | `modelParameters` / `model_parameters` (`max_tokens`, `max_completion_tokens`, `max_output_tokens`) |
| `status` | `error` when `level` is `ERROR` |
| `latency_ms` | `latency` (seconds) × 1000, else end minus start |
| prompt hashes | from `input` (leading system/developer messages form the prefix); `output` is never read |

Tokens: Langfuse stores usage keys exclusively (each token counted once, `total` is their
sum). Total input = `total - output` when `total` is present, otherwise `input` plus every
`input_*` and `cache_*` key. Cache read = `input_cached_tokens + cache_read_input_tokens`;
cache write = `cache_creation_input_tokens` (or `input_cache_write_tokens`). Output =
`output` plus every `output_*` key. Older exports with `usage {input, output}` or
`promptTokens`/`completionTokens` are read too. Langfuse's own cost fields are ignored:
every format is priced from the same packaged table.

```json
{"id":"obs_1","traceId":"tr_1","type":"GENERATION","name":"classify-ticket","startTime":"2026-11-01T10:00:00Z","model":"gpt-x","modelParameters":{"max_tokens":50},"input":[{"role":"system","content":"..."},{"role":"user","content":"..."}],"usageDetails":{"input":86,"input_cached_tokens":17817,"output":4,"total":17907}}
```

That row becomes `input_tokens=17903`, `cache_read_tokens=17817`, `output_tokens=4`.

## OpenAI usage export (`openai-usage`): usage totals

The output of the OpenAI Usage API, `GET /v1/organization/usage/completions`, saved as JSON:
a page (`{"object": "page", "data": [buckets]}`), a single bucket, or JSONL of either.
Export it with `group_by=model` (add `project_id` and, if useful, `api_key_id`); a result
without a model cannot be priced and is skipped as a bad row. The dashboard's CSV export is
not supported yet: its column names are not documented.

Each result is one aggregated row: `requests` = `num_model_requests`, `bucket_seconds` =
`end_time - start_time`, `input_tokens` as reported (OpenAI already includes cached and
cache-write tokens), cache read = `input_cached_tokens`, cache write =
`input_cache_write_tokens`, `batch` as reported, `call_site` = `project:<id>` (plus
`/key:<id>`). The audit period runs to the end of the last bucket.

These are **usage totals, not per-call logs**, so only two checks can run: smaller model
(on each bucket's average output per request, so those findings stay low confidence) and
batch (which needs a project or call-site name such as `nightly` or `batch` to recognize
background work). Prompt caching, retries, duplicate requests, output caps, agent loops and
context growth need per-call logs. Every report says so in a banner, and the JSON report
carries `"granularity": "totals"`. Usage totals and per-call logs cannot be audited
together: the same spend would be counted twice.

```json
{"object":"page","data":[{"object":"bucket","start_time":1764547200,"end_time":1764633600,"results":[{"object":"organization.usage.completions.result","input_tokens":1000,"input_cached_tokens":400,"input_cache_write_tokens":100,"output_tokens":500,"num_model_requests":5,"project_id":"proj_x","model":"gpt-x","batch":false}]}],"has_more":false,"next_page":null}
```

## Format detection and bad rows

`--format auto` (default): a `.csv` file is a Langfuse export when its header has Langfuse
columns (`trace_id`/`traceId` or `usage_details`/`usageDetails` with `type` or
`start_time`), else the `lomvar` csv format. A `.json` file is read whole (a top-level
list, or the `data` list of a page). Otherwise the first rows decide: an envelope with
`request`/`response` is a raw format (OpenAI if the usage uses `prompt_tokens`,
`completion_tokens` or `*_tokens_details`, else Anthropic); a row with `traceId`/`trace_id`
is Langfuse; a usage page, bucket or result is `openai-usage`; anything else is the
`lomvar` format. Directories are expanded to their `.jsonl`, `.ndjson`, `.json` and `.csv`
files. Rows that cannot be parsed are skipped and counted in one warning per file; one bad
row never stops the audit.

## Sample data

`lomvar sample` writes rows in this format for a fictional company (`--days`, `--seed`;
deterministic). Every row carries `metadata: {"sample": true}`; any input containing such a row
gets a "Sample data, not a real audit" banner in every report and `data_label: "sample"` in
the JSON.
