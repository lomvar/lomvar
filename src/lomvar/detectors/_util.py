"""Small helpers shared by detectors."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable
from typing import TypeVar

from lomvar.pricing import PricingTable
from lomvar.schema import LLMCall

T = TypeVar("T")
_TOKEN_SPLIT = re.compile(r"[^a-z0-9]+")


def percentile(values: list[float], q: float) -> float:
    """Percentile ``q`` (0-100) by linear interpolation between closest ranks.

    position = q/100 * (n - 1) on the sorted values (the same as numpy's default).
    Returns 0.0 for an empty list.
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = q / 100.0 * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return float(ordered[low] + (ordered[high] - ordered[low]) * frac)


def group_by(items: Iterable[T], key: Callable[[T], Hashable]) -> dict[Hashable, list[T]]:
    """Single-pass grouping that preserves input order inside each group."""
    groups: dict[Hashable, list[T]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def current_cost(call: LLMCall, pricing: PricingTable) -> float | None:
    """What the call cost: the source's ``cost_usd`` if present, else the computed price."""
    if call.cost_usd is not None:
        return call.cost_usd
    return pricing.cost(call)


def name_matches(call_site: str, keywords: list[str]) -> bool:
    """True if any alphanumeric token of the call-site name starts with a keyword."""
    tokens = [t for t in _TOKEN_SPLIT.split(call_site.lower()) if t]
    return any(token.startswith(kw.lower()) for token in tokens for kw in keywords)


def by_time(calls: list[LLMCall]) -> list[LLMCall]:
    """Calls sorted by timestamp (stable)."""
    return sorted(calls, key=lambda c: c.timestamp)


def trace_order(calls: list[LLMCall]) -> list[LLMCall]:
    """Calls of one trace in step order (by ``step`` if all have it, else by timestamp)."""
    if all(c.step is not None for c in calls):
        return sorted(calls, key=lambda c: (c.step, c.timestamp))
    return by_time(calls)
