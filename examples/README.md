# Examples

## Run the sample audit

```bash
lomvar sample --out lomvar-sample.jsonl     # fictional "Acme Support AI", 14 days, ~38,000 rows
lomvar audit lomvar-sample.jsonl --out lomvar-report.html
```

With the packaged prices (as of 2026-12-04) the sample spends about $17,000 a month; the
report shows $3,963 a month of billing-only savings, $925 that needs a quality test, and
$3,992 to $4,887 together (23% to 29%). Every row carries `metadata.sample = true`, so the
report shows a "Sample data, not a real audit" banner. Token sizes are realistic: Opus agent
steps with 25,000 to 190,000 tokens of context, an 8,000-token support prompt, classification
inputs of 2,000 to 5,000 tokens and nightly documents of 80,000 to 190,000 tokens.

Each call-site fires exactly the detectors it was built for:

| Call-site | Detectors |
| --- | --- |
| `support.classify_ticket` | rightsizing |
| `support.draft_reply` | caching |
| `nightly.summarize_tickets` | batch |
| `billing.explain_invoice` | output_cap |
| `agent.research` | context_growth, loops |
| `search.rerank` | duplicates, retries |
| `onboarding.welcome_email` | none |

## `tiny.jsonl`: 30 rows you can check by hand

Every row carries `cost_usd`, so it audits without a price table
(`lomvar audit examples/tiny.jsonl`). All calls use `claude-haiku-5-5`.

| Call-site | Rows | What it is | Cost per call |
| --- | --- | --- | --- |
| `demo.lookup` | 12 | identical request every 10 minutes, temperature 0 | $0.01 |
| `demo.flaky` | 4 | identical request 30 seconds apart | $0.02 |
| `demo.welcome` | 14 | unique requests | $0.005 |

Expected result (the logs span under one day, so the monthly factor is 30):

- Spend: 12 x 0.01 + 4 x 0.02 + 14 x 0.005 = $0.27, so $8.10 a month.
- `duplicates` on `demo.lookup`: 11 repeats x $0.01 = $0.11, times 30 = $3.30 a month.
- `retries` on `demo.flaky`: 3 repeats x $0.02 = $0.06, times 30 = $1.80 a month.
- Optimistic savings: `demo.lookup` is capped at 0.9 x its $3.60 monthly cost = $3.24;
  `demo.flaky` is under its cap at $1.80. Total $5.04. Conservative (largest single finding per
  call-site, capped the same way) is also $5.04.
- A "short sample" warning appears because the logs cover less than 7 days.
