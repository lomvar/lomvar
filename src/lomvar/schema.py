"""Core data types shared by every Lomvar module.

Owned by the orchestrator. Do not rename or remove fields without updating every adapter,
detector and report that reads them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

CONFIDENCE_LEVELS = ("high", "medium", "low")
RISK_LEVELS = ("low", "medium", "high")
PROVIDERS = ("anthropic", "openai", "google", "other")


@dataclass(slots=True)  # slots: less memory per call (about 10% measured on 100k rows)
class LLMCall:
    """One model API call, normalized to a single token convention for every provider.

    - ``input_tokens``: ALL input tokens of the request, including tokens read from the
      prompt cache and tokens written to it.
    - ``cache_read_tokens``: the part of ``input_tokens`` served from the cache.
    - ``cache_write_tokens``: the part of ``input_tokens`` written to the cache on this call.
    - Uncached input = input_tokens - cache_read_tokens - cache_write_tokens (never negative).

    Ingest adapters convert each provider's usage format into this convention.
    """

    timestamp: datetime  # timezone-aware, UTC
    provider: str  # one of PROVIDERS
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    call_site: str = "unknown"
    id: str | None = None
    latency_ms: int | None = None
    status: str = "ok"  # "ok" | "error"
    stream: bool | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    prefix_hash: str | None = None  # hash of the stable prefix (system prompt + tools)
    prefix_tokens: int | None = None  # tokens in that prefix, if known
    prompt_hash: str | None = None  # hash of the full request (model, prefix, messages, params)
    trace_id: str | None = None  # groups the steps of one agent run or session
    step: int | None = None  # step index inside a trace, starting at 1
    batch: bool = False  # True if the call already went through a batch API
    user_facing: bool | None = None  # False = nobody waits on this call
    cost_usd: float | None = None  # as reported by the source, if any
    metadata: dict[str, Any] = field(default_factory=dict)
    # Aggregated rows (e.g. the OpenAI Usage API's daily buckets) stand for many requests:
    # token counts are the bucket's totals, ``requests`` is how many API requests they
    # cover, and ``bucket_seconds`` is the length of the bucket. Per-call rows keep the
    # defaults (1 request, no bucket).
    requests: int = 1
    bucket_seconds: int | None = None

    @property
    def aggregated(self) -> bool:
        """True for a row that sums many requests (a usage-export bucket)."""
        return self.bucket_seconds is not None

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cache_read_tokens - self.cache_write_tokens)


@dataclass
class Finding:
    """One piece of waste found by a detector, with a monthly savings estimate."""

    # One of: caching, rightsizing, batch, output_cap, context_growth, retries, loops, duplicates
    detector: str
    title: str  # short, plain-English
    call_site: str
    model: str
    est_monthly_savings_usd: float  # point estimate, already normalized to 30 days
    confidence: str  # one of CONFIDENCE_LEVELS
    risk: str  # one of RISK_LEVELS: chance the change hurts quality or latency
    summary: str  # one sentence a non-engineer can read
    recommendation: str  # what to change
    evidence: dict[str, Any] = field(default_factory=dict)  # numbers and assumptions used
    needs_replay: bool = False  # True if quality must be tested before adopting


@dataclass
class CallSiteStats:
    call_site: str
    models: list[str]
    calls: int
    errors: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float  # cost over the analyzed period
    monthly_cost_usd: float  # normalized to 30 days
    p50_output_tokens: float
    p95_output_tokens: float

    @property
    def cache_hit_ratio(self) -> float:
        return self.cache_read_tokens / self.input_tokens if self.input_tokens else 0.0


@dataclass
class AuditResult:
    generated_at: datetime
    period_start: datetime
    period_end: datetime
    period_days: float
    total_calls: int
    total_cost_usd: float
    monthly_cost_usd: float
    call_sites: list[CallSiteStats]  # sorted by monthly_cost_usd, highest first
    findings: list[Finding]  # sorted by est_monthly_savings_usd, highest first
    savings_conservative_monthly_usd: float
    savings_optimistic_monthly_usd: float
    unpriced_models: list[str]
    warnings: list[str]
    pricing_as_of: str
    tool_version: str
    # "sample" when the input contains rows from ``lomvar sample`` (synthetic data); the
    # reports then show a "Sample data, not a real audit" banner. None for real logs.
    data_label: str | None = None
    # Savings split. "Billing-only" findings (needs_replay False and risk "low") change how
    # calls are billed, not what the model outputs: caching, batch, retries, deterministic
    # duplicates. The rest (smaller models, output caps, step limits) need a quality test.
    # Same per-call-site range rules as the totals; billing + quality optimistic = total.
    savings_billing_conservative_monthly_usd: float = 0.0
    savings_billing_optimistic_monthly_usd: float = 0.0
    savings_quality_conservative_monthly_usd: float = 0.0
    savings_quality_optimistic_monthly_usd: float = 0.0
    # Share of calls (0..1) carrying each field the detectors depend on; see
    # lomvar.analyze.COMPLETENESS_FIELDS.
    data_completeness: dict[str, float] = field(default_factory=dict)
    # "per_call" for request-level logs; "totals" for aggregated usage exports (daily or
    # hourly totals), where only the rightsizing and batch checks can run.
    granularity: str = "per_call"

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly dict (datetimes become ISO 8601 strings)."""
        return _jsonable(asdict(self))


# ---- static code scan types -------------------------------------------------------------


@dataclass
class CodeCallSite:
    """A place in source code that calls an LLM API."""

    file: str  # path relative to the scanned root
    line: int
    language: str  # "python" | "typescript" | "javascript"
    provider: str  # "anthropic" | "openai" | "google" | "litellm" | "unknown"
    api: str  # e.g. "messages.create", "chat.completions.create", "responses.create"
    model: str | None  # model id if written as a literal nearby, else None
    flags: list[str] = field(default_factory=list)  # e.g. "no-max-tokens", "in-loop", "large-model"


@dataclass
class ScanFinding:
    rule: str  # stable rule id, e.g. "large-model-on-simple-task"
    title: str
    file: str
    line: int
    severity: str  # "info" | "warn"
    message: str
    recommendation: str


@dataclass
class ScanResult:
    root: str
    files_scanned: int
    call_sites: list[CodeCallSite]
    findings: list[ScanFinding]
    models_seen: dict[str, int]  # model id -> number of call-sites using it
    warnings: list[str]
    tool_version: str

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value
