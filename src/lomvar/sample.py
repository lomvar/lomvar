"""Deterministic, fictional sample logs for "Acme Support AI" (no real company or data).

Each call-site is built to trigger exactly the detectors named in ``INTENDED_DETECTORS``;
``onboarding.welcome_email`` is clean and triggers nothing. Token sizes are realistic for a
support-automation product (long agent contexts, an 8,000-token support prompt, long nightly
documents), so the packaged prices give a monthly spend in the tens of thousands of dollars.

Every row carries ``metadata["sample"] = True`` so reports can label the data as synthetic.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from typing import Any

START = datetime(2026, 11, 1, tzinfo=timezone.utc)
OPUS = "claude-opus-5-5"
SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"

INTENDED_DETECTORS: dict[str, set[str]] = {
    "support.classify_ticket": {"rightsizing"},
    "support.draft_reply": {"caching"},
    "nightly.summarize_tickets": {"batch"},
    "billing.explain_invoice": {"output_cap"},
    "agent.research": {"context_growth", "loops"},
    "search.rerank": {"duplicates", "retries"},
    "onboarding.welcome_email": set(),
}

# Daily volumes and token sizes (see docs/log-format.md, "Sample data").
CLASSIFY_PER_DAY = 200
DRAFT_PER_DAY = 300
DRAFT_PREFIX_TOKENS = 8_000
NIGHTLY_PER_DAY = 300
BILLING_PER_DAY = 80
AGENT_TRACES_PER_DAY = 125
AGENT_SYSTEM_TOKENS = 18_000  # cached system prompt + tools
AGENT_HISTORY_CACHED_SHARE = 0.65  # runs on the newer agent also cache the growing history
AGENT_LONG_RUN_EVERY = 20  # every 20th run loops for 32-40 steps (5%)
AGENT_MAX_CONTEXT = 190_000
# Short system prompts that Acme already caches on its other call-sites (tokens read from
# the prompt cache on each call). Only the draft-reply prompt and the agent history are not.
CACHED_SYSTEM_TOKENS = {
    "support.classify_ticket": 1_500,
    "nightly.summarize_tickets": 2_000,
    "billing.explain_invoice": 1_200,
    "search.rerank": 1_000,
}
RERANK_PER_DAY = 160
RERANK_REQUESTS = 12
WELCOME_PER_DAY = 8


def _hash(*parts: object) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _iso(ts: datetime) -> str:
    return ts.replace(microsecond=0).isoformat().replace("+00:00", "Z")


class _Builder:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.rows: list[tuple[datetime, dict[str, Any]]] = []
        self.n = 0

    def add(
        self,
        ts: datetime,
        site: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        *,
        prompt_hash: str | None = None,
        metadata: dict[str, Any] | None = None,
        **fields: Any,
    ) -> None:
        self.n += 1
        row: dict[str, Any] = {
            "timestamp": _iso(ts),
            "provider": "anthropic",
            "model": model,
            "call_site": site,
            "id": f"acme-{self.n:07d}",
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "status": "ok",
            "max_tokens": None,
            "temperature": None,
            "user_facing": True,
            "prefix_hash": None,
            "prefix_tokens": None,
            "prompt_hash": prompt_hash or _hash(self.seed, site, self.n),
            "metadata": {"sample": True, **(metadata or {})},
        }
        row.update(fields)
        self.rows.append((ts, row))

    def at(self, day: int, seconds: float) -> datetime:
        return START + timedelta(days=day, seconds=seconds)


def generate(seed: int = 7, days: int = 14) -> list[dict[str, Any]]:
    """Rows in the Lomvar JSONL format, sorted by time. Same seed, same rows."""
    b = _Builder(seed)
    rng = b.rng
    prefix_hash = _hash("acme-draft-reply-system-prompt-v1")
    rerank_hashes = [_hash("acme-rerank-query", k) for k in range(RERANK_REQUESTS)]
    # The same request always has the same size: 50 candidate passages plus the query.
    rerank_tokens = [rng.randint(20_000, 30_000) for _ in range(RERANK_REQUESTS)]
    billing_i = 0
    trace_i = 0
    for day in range(days):
        # support.classify_ticket: Opus labels each ticket (a few thousand input tokens,
        # a one-word answer). Rightsizing: a smaller model usually does this as well.
        for _ in range(CLASSIFY_PER_DAY):
            b.add(
                b.at(day, rng.uniform(0, 86399)),
                "support.classify_ticket",
                OPUS,
                rng.randint(2_000, 5_000),
                rng.randint(4, 40),
                cache_read_tokens=CACHED_SYSTEM_TOKENS["support.classify_ticket"],
                max_tokens=50,
                temperature=0.0,
                metadata={"task_type": "classification"},
            )
        # support.draft_reply: 8,000-token support prompt (identical prefix, never cached)
        # plus the ticket thread, about once a minute in office hours (09:00-18:00 UTC).
        for k in range(DRAFT_PER_DAY):
            offset = 9 * 3600 + 9 * 3600 * k / DRAFT_PER_DAY + rng.uniform(-20, 20)
            b.add(
                b.at(day, max(offset, 9 * 3600)),
                "support.draft_reply",
                SONNET,
                DRAFT_PREFIX_TOKENS + rng.randint(2_000, 9_000),
                rng.randint(250, 700),
                max_tokens=1024,
                temperature=0.3,
                prefix_hash=prefix_hash,
                prefix_tokens=DRAFT_PREFIX_TOKENS,
            )
        # nightly.summarize_tickets: long documents (the day's threads and call
        # transcripts) summarized 02:00-03:00 UTC; nobody waits on them.
        for _ in range(NIGHTLY_PER_DAY):
            b.add(
                b.at(day, 2 * 3600 + rng.uniform(0, 3599)),
                "nightly.summarize_tickets",
                SONNET,
                rng.randint(80_000, 190_000),
                rng.randint(800, 2_000),
                cache_read_tokens=CACHED_SYSTEM_TOKENS["nightly.summarize_tickets"],
                max_tokens=4096,
                temperature=0.2,
                user_facing=False,
            )
        # billing.explain_invoice: no max_tokens; every 25th answer runs very long.
        for _ in range(BILLING_PER_DAY):
            billing_i += 1
            tail = billing_i % 25 == 0
            b.add(
                b.at(day, rng.uniform(8 * 3600, 20 * 3600)),
                "billing.explain_invoice",
                SONNET,
                rng.randint(3_000, 9_000),
                rng.randint(3_000, 8_000) if tail else rng.randint(250, 700),
                cache_read_tokens=CACHED_SYSTEM_TOKENS["billing.explain_invoice"],
                temperature=0.0,
            )
        # agent.research: Opus agent runs. Every run caches the system prompt and tools.
        # Runs on the newer agent (about half) also move a cache breakpoint to the latest
        # message, so the history is read from the cache; older runs re-send it uncached at
        # every step. Every 20th run loops for 32-40 steps.
        for _ in range(AGENT_TRACES_PER_DAY):
            trace_i += 1
            long_run = trace_i % AGENT_LONG_RUN_EVERY == 0
            steps = rng.randint(32, 40) if long_run else rng.randint(8, 16)
            history_cached = rng.random() < AGENT_HISTORY_CACHED_SHARE
            ts = b.at(day, rng.uniform(6 * 3600, 22 * 3600))
            context = AGENT_SYSTEM_TOKENS + rng.randint(6_000, 16_000)
            previous = 0
            for step in range(1, steps + 1):
                if step == 1:
                    read, write = 0, context if history_cached else AGENT_SYSTEM_TOKENS
                elif history_cached:
                    read, write = previous, context - previous
                else:
                    read, write = AGENT_SYSTEM_TOKENS, 0
                b.add(
                    ts,
                    "agent.research",
                    OPUS,
                    context,
                    rng.randint(3_000, 10_000),  # extended thinking plus the answer
                    cache_read_tokens=read,
                    cache_write_tokens=write,
                    max_tokens=16_000,
                    temperature=0.5,
                    trace_id=f"run-{trace_i:05d}",
                    step=step,
                )
                previous = context
                context = min(context + rng.randint(6_000, 13_000), AGENT_MAX_CONTEXT)
                ts += timedelta(seconds=rng.randint(15, 45))
        # search.rerank: 12 distinct requests repeated all day (duplicates). About 8% fail
        # after billing their input and are retried within seconds, and about 4% are sent
        # twice by a client timeout although the first call succeeded (retries).
        for _ in range(RERANK_PER_DAY):
            ts = b.at(day, rng.uniform(0, 86000))
            key = rng.randrange(RERANK_REQUESTS)
            tokens_in = rerank_tokens[key]
            common = {
                "max_tokens": 64,
                "temperature": 0.0,
                "prompt_hash": rerank_hashes[key],
                "cache_read_tokens": CACHED_SYSTEM_TOKENS["search.rerank"],
            }
            roll = rng.random()
            if roll < 0.08:
                b.add(ts, "search.rerank", HAIKU, tokens_in, 0, status="error", **common)
                ts += timedelta(seconds=rng.randint(3, 30))
            elif roll < 0.12:
                b.add(ts, "search.rerank", HAIKU, tokens_in, rng.randint(30, 80), **common)
                ts += timedelta(seconds=rng.randint(2, 8))
            b.add(ts, "search.rerank", HAIKU, tokens_in, rng.randint(30, 80), **common)
        # onboarding.welcome_email: low volume, capped, clean.
        for _ in range(WELCOME_PER_DAY):
            b.add(
                b.at(day, rng.uniform(8 * 3600, 20 * 3600)),
                "onboarding.welcome_email",
                HAIKU,
                rng.randint(600, 1_500),
                rng.randint(150, 300),
                max_tokens=400,
                temperature=0.7,
            )
    b.rows.sort(key=lambda item: (item[0], item[1]["id"]))
    return [row for _, row in b.rows]


def write_jsonl(path: str, seed: int = 7, days: int = 14) -> int:
    """Write ``generate(seed, days)`` as JSONL to ``path``; returns the number of rows."""
    rows = generate(seed, days)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return len(rows)
