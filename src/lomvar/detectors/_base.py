"""DetectorContext: settings shared by every detector in one audit run."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from lomvar.config import DEFAULT_THRESHOLDS


@dataclass
class DetectorContext:
    """Period length, monthly normalization factor and thresholds for detectors.

    ``monthly_factor`` = 30 / max(period_days, 1.0). Savings are multiplied by it.
    ``thresholds`` may be partial; missing keys fall back to ``DEFAULT_THRESHOLDS``.
    """

    period_days: float = 30.0
    monthly_factor: float = 1.0
    thresholds: dict[str, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_THRESHOLDS)
    )

    @classmethod
    def for_period(
        cls, period_days: float, thresholds: dict[str, dict[str, Any]] | None = None
    ) -> DetectorContext:
        """Build a context from a period length, merging ``thresholds`` over the defaults."""
        merged = copy.deepcopy(DEFAULT_THRESHOLDS)
        for name, values in (thresholds or {}).items():
            merged.setdefault(name, {}).update(values)
        days = max(period_days, 1.0)
        return cls(period_days=days, monthly_factor=30.0 / days, thresholds=merged)

    def get(self, detector: str, key: str) -> Any:
        """Threshold ``key`` for ``detector`` with fallback to the defaults."""
        own = self.thresholds.get(detector, {})
        if key in own:
            return own[key]
        return DEFAULT_THRESHOLDS[detector][key]
