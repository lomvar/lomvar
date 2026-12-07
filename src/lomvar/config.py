"""Default detector thresholds. Every number here is documented in docs/detectors.md.

Callers may override any key by passing ``thresholds={"detector": {"key": value}}`` to
``run_audit``; keys that are not overridden keep these defaults.
"""

from __future__ import annotations

from typing import Any

# A call-site name "matches" a keyword list when any alphanumeric token of the name
# (split on ".", "_", "-", "/" and spaces, lower-cased) starts with one of the keywords.
SIMPLE_TASK_TYPES = ["classification", "extraction", "routing", "tagging", "moderation", "scoring"]
SIMPLE_NAME_KEYWORDS = ["classif", "extract", "label", "tag", "route", "detect", "score", "moderat"]
BATCH_NAME_KEYWORDS = [
    "cron",
    "batch",
    "nightly",
    "job",
    "etl",
    "backfill",
    "offline",
    "report",
]

DEFAULT_THRESHOLDS: dict[str, dict[str, Any]] = {
    "caching": {
        "min_calls": 20,
        "default_min_cacheable_tokens": 1024,
        "default_ttl_seconds": 300,
        "max_existing_read_ratio": 0.5,
        "assumed_prefix_share": 0.5,  # no-hash heuristic only
    },
    "rightsizing": {
        "min_calls": 50,
        "max_p90_output_tokens": 300,
        "simple_task_types": SIMPLE_TASK_TYPES,
        "name_keywords": SIMPLE_NAME_KEYWORDS,
        "min_simple_task_share": 0.5,
    },
    "batch": {
        "min_calls": 50,
        "max_batch_share": 0.10,
        "min_non_user_facing_share": 0.90,
        "max_user_facing_share_for_name_match": 0.10,
        "name_keywords": BATCH_NAME_KEYWORDS,
    },
    "output_cap": {
        "min_calls": 50,
        "min_uncapped_share": 0.5,
        "min_p99_to_p50_ratio": 4.0,
        "cap_percentile": 95,
    },
    "context_growth": {
        "min_steps": 6,
        "min_growth_ratio": 3.0,
        "min_rising_share": 0.8,
        "assumed_hit_rate": 0.8,
    },
    "retries": {
        "window_seconds": 60,
        "min_events": 3,
    },
    "loops": {
        "max_steps": 25,
    },
    "duplicates": {
        "min_gap_seconds": 60,
        "horizon_seconds": 86400,
        "min_repeats": 10,
    },
}
