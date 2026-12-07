"""Deterministic waste detectors. Each module exposes ``detect(calls, pricing, ctx)``."""

from __future__ import annotations

from collections.abc import Callable

from lomvar.detectors import (
    batch,
    caching,
    context_growth,
    duplicates,
    loops,
    output_cap,
    retries,
    rightsizing,
)
from lomvar.detectors._base import DetectorContext
from lomvar.pricing import PricingTable
from lomvar.schema import Finding, LLMCall

DetectFn = Callable[[list[LLMCall], PricingTable, DetectorContext], list[Finding]]

ALL_DETECTORS: list[tuple[str, DetectFn]] = [
    ("caching", caching.detect),
    ("rightsizing", rightsizing.detect),
    ("batch", batch.detect),
    ("output_cap", output_cap.detect),
    ("context_growth", context_growth.detect),
    ("retries", retries.detect),
    ("loops", loops.detect),
    ("duplicates", duplicates.detect),
]

__all__ = ["ALL_DETECTORS", "DetectFn", "DetectorContext"]
