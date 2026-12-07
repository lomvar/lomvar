"""Shared test fixtures. Owned by the orchestrator; add new fixtures in your own test modules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from lomvar.schema import LLMCall

FIXTURES = Path(__file__).parent / "fixtures"
BASE_TIME = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def pricing_path() -> str:
    """Path to the FAKE pricing table used by tests (round numbers)."""
    return str(FIXTURES / "pricing_test.json")


@pytest.fixture
def pricing(pricing_path):
    from lomvar.pricing import PricingTable

    return PricingTable.load(pricing_path)


@pytest.fixture
def make_call():
    """Factory for LLMCall objects with sensible defaults.

    ``minutes`` offsets the timestamp from BASE_TIME. Any LLMCall field can be overridden.
    """

    def _make(minutes: float = 0, **overrides) -> LLMCall:
        fields = {
            "timestamp": BASE_TIME + timedelta(minutes=minutes),
            "provider": "anthropic",
            "model": "test-medium",
            "input_tokens": 1000,
            "output_tokens": 100,
        }
        fields.update(overrides)
        return LLMCall(**fields)

    return _make
