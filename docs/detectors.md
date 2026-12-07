# Detectors

All detectors are deterministic. Prices are USD per million tokens. Every savings figure is
**per 30 days**: period savings multiplied by `monthly_factor = 30 / max(period_days, 1.0)`,
where `period_days` is the time between the first and last call (minimum 1.0). Models with a
null input or output price are skipped (the audit lists them as unpriced). Where a call has
`cost_usd`, that is the current cost (used by batch, retries, loops, duplicates); price-based
comparisons always use the computed cost.

Percentiles use linear interpolation: position = q/100 x (n - 1) on the sorted values.
A call-site name "matches" a keyword when any alphanumeric token of the name starts with it.
Defaults live in `src/lomvar/config.py` and can be overridden per detector.

Cost of a call: `uncached*in + cache_write*(write or in) + cache_read*(read or in) +
output*out`, divided by 1e6, times `(1 - batch_discount)` for batch calls. Models priced by
prompt length (`long_prompt_threshold_tokens`, `long_prompt_prices`; Claude Haiku 5.5 in the
packaged table) use the long-prompt prices for any call whose total input (uncached + cache
read + cache write) is over the threshold, in the cost and in every detector.

**Billing-only vs needs a quality test.** A finding with `needs_replay` false and risk `low`
changes billing, not outputs (caching, batch, retries, duplicates at temperature 0). The rest
(rightsizing, output caps, step limits, duplicates at other temperatures) need a quality test.
The report shows the two ranges separately, billing-only first; per call-site the quality
range gets the headroom left after the billing-only one, so the two optimistic figures add up
to the total.

**Data completeness.** Every audit records the share of calls carrying `call_site`,
`prefix_hash`/`prefix_tokens`, `trace_id`, `user_facing`, `max_tokens` and `prompt_hash`, and
the report says which checks a missing field hides ("What your logs let us check").

## caching

- **Trigger:** group by (call_site, model, prefix_hash), batch calls excluded; at least 20 calls;
  median `prefix_tokens` of the group >= the model's `min_cacheable_tokens` (1024 if unknown);
  the model has a cache-read price; existing cache reads are under 50% of prefix tokens sent.
- **Formula:** replay in time order. A call is a hit if the previous call in the group was at
  most TTL seconds earlier (model TTL, default 300), else a write (the first call is a write).
  With `p` = min(group prefix, call input) per call: current = (sum p - existing reads) x in
  + existing reads x read; new = hit tokens x read + write tokens x (write or in);
  savings = max(0, current - new).
- **Assumptions:** the prefix is byte-identical and the replay of timing is representative.
- **Confidence / risk:** high if prefix tokens were measured, medium if estimated; low risk.
- **Act on it:** Anthropic: add a `cache_control` breakpoint on the last block of the stable
  system prompt and tools, before the per-request messages. OpenAI: keep the stable prefix
  first and byte-identical so automatic caching applies.
- **No prefix hash ("Prompt likely not cached").** For (call_site, model) groups of calls with
  no `prefix_hash`: at least 20 calls, median input >= the model's minimum cacheable size,
  zero cache reads, and a median gap between calls within the TTL. Savings assume half of the
  median input is a stable prefix (the assumed prefix must itself be cacheable), replayed as
  above. Low confidence, low risk; log `prefix_hash` and `prefix_tokens` for an exact figure.

## rightsizing

- **Trigger:** the model has a priced `downshift_to`; at least 50 calls in (call_site, model);
  p90 output <= 300 tokens, or at least half of the calls have `metadata.task_type` in
  classification, extraction, routing, tagging, moderation, scoring. Agent steps (calls with
  `trace_id` or `step`) are left out unless their `task_type` is one of those simple types:
  short tool-call outputs are not simple tasks.
- **Formula:** sum over calls of cost on the current model minus cost of the same token counts
  on the downshift model (one step only).
- **Assumptions:** quality is untested; token counts would not change.
- **Confidence / risk:** medium if the task type is simple or the call-site name matches
  classif/extract/label/tag/route/detect/score/moderat, else low; risk medium; needs replay.
- **Act on it:** replay a sample of the calls on the cheaper model, compare quality, switch.

## batch

- **Trigger:** at least 50 calls; under 10% already batch; no call streams; non-interactive:
  at least 90% have `user_facing == false`, or at least 90% have `metadata.job` true, or the
  name matches cron/batch/nightly/job/etl/backfill/offline/report **and** under 10% of calls
  are explicitly user-facing (conservative addition).
- **Formula:** current cost of the non-batch calls x `batch_discount`.
- **Assumptions:** the whole current cost would be discounted; results can take up to the
  provider's batch window to return.
- **Confidence / risk:** high if `user_facing` is explicitly false, else medium; low risk.
- **Act on it:** send these calls through the provider's batch API.

## output_cap

- **Trigger:** at least 50 calls; at least 50% have no `max_tokens`; p50 > 0 and p99 output
  >= 4 x p50 output.
- **Formula:** sum over calls of max(0, output - p95) x output price / 1e6 (batch calls get
  the batch discount).
- **Assumptions:** tokens beyond p95 would not have been generated.
- **Confidence / risk:** low confidence, medium risk; needs replay.
- **Act on it:** set `max_tokens` near the p95 and ask for concise answers; check truncation.

## context_growth

- **Trigger:** per `trace_id` (steps in `step` order, else time): at least 6 steps; last input
  >= 3 x first; the input rose in at least 80% of the step-to-step transitions (steps 2..n
  compared with the step before); the model has caching. Findings are grouped by (call_site, model) of the
  first step of each trace.
- **Formula:** re-sent tokens = sum over steps >= 2 of max(0, min(input_i, input_{i-1}) -
  cache_reads_i); savings = re-sent x (in - read) / 1e6 x 0.8.
- **Assumptions:** an 80% cache hit rate on the re-sent context.
- **Confidence / risk:** low / low; no replay needed.
- **Act on it:** cache the growing conversation prefix and trim or summarize old tool output.

## retries

- **Trigger:** same (call_site, model, prompt_hash) within 60 s of the previous call of that
  group, when an earlier call in that chain of quick repeats succeeded (a retry after a
  failure is needed, so it is not counted; the failure is); plus `status == "error"` calls
  that billed tokens. A call that is both counts once. A call-site needs at least 3 such calls (conservative
  addition, not in the original contract).
- **Formula:** current cost of those calls.
- **Assumptions:** every repeat of a request that already succeeded, and every billed error,
  is avoidable.
- **Confidence / risk:** medium / low.
- **Act on it:** stop re-sending requests that already succeeded (client timeouts, double
  submits); retry failures with exponential backoff and a cap of 2 to 3 attempts.

## loops

- **Trigger:** traces with more than 25 steps.
- **Formula:** current cost of the steps beyond the 25th, in step order.
- **Assumptions:** all steps beyond the limit are avoidable.
- **Confidence / risk:** low / medium.
- **Act on it:** set a hard step limit and a no-progress stop condition; read the longest runs.

## duplicates

- **Trigger:** key (model, prompt_hash) with at least 10 repeats. Within a key, a 24 h window
  starts at its first call; a later call in the window that is more than 60 s after the
  previous call of the key is a repeat (quicker ones belong to `retries`). The first call
  after the window ends opens a new window.
- **Formula:** current cost of every repeat, summed per (call_site, model).
- **Assumptions:** a response cache would answer each repeat.
- **Confidence / risk:** medium / low if all repeats ran at temperature 0, else low / medium.
- **Act on it:** cache responses keyed on the request hash, with an expiry that fits the data.

## Savings range (analyze)

Per call-site: conservative = the largest single finding; optimistic = min(0.9 x the
call-site's monthly cost, sum of its findings). Conservative is capped at optimistic in the
rare case one finding exceeds 90% of the call-site cost. Totals are sums across call-sites.
Findings of different detectors can overlap, which is why only the optimistic figure adds
them and why it is capped.
