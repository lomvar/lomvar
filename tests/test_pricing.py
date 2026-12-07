"""Pricing table: lookup rules, packaged data, and the cost formula (fake prices)."""

from __future__ import annotations

import json
import re

import pytest

from lomvar.pricing import ModelPrice, PricingTable


def test_load_fixture(pricing):
    assert pricing.as_of == "test"
    assert set(pricing.models) == {
        "test-large",
        "test-medium",
        "test-small",
        "test-oai",
        "test-oai-mini",
    }
    assert pricing.models["test-large"].aliases == ("test-large-latest",)
    assert pricing.models["test-large"].verified is True


def test_get_exact_alias_and_case(pricing):
    assert pricing.get("test-medium").model == "test-medium"
    assert pricing.get("TEST-Medium").model == "test-medium"
    assert pricing.get("test-large-latest").model == "test-large"
    assert pricing.get("nope") is None


def test_get_longest_prefix_wins(pricing):
    assert pricing.get("test-medium-20261001").model == "test-medium"
    # "test-oai-mini-2" starts with both "test-oai" and "test-oai-mini": the longest wins.
    assert pricing.get("test-oai-mini-2").model == "test-oai-mini"
    assert pricing.get("test-oai-2").model == "test-oai"


def test_packaged_pricing_is_verified_with_sources():
    """The packaged table carries fact-checked prices: every model verified, sourced, dated."""
    table = PricingTable.load()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", table.as_of)
    assert table.currency == "USD"
    assert {"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"} <= set(table.models)
    for price in table.models.values():
        assert price.verified is True, price.model
        assert price.source_url and price.source_url.startswith("https://"), price.model
        assert price.is_priced, price.model
        assert price.provider in ("anthropic", "openai"), price.model
        if price.downshift_to is not None:
            assert price.downshift_to in table.models, price.model  # target is in the table
    assert table.models["claude-opus-5-5"].tier == "large"
    assert table.models["claude-opus-5-5"].downshift_to == "claude-sonnet-5-5"
    assert table.models["claude-sonnet-5-5"].downshift_to == "claude-haiku-5-5"
    assert table.models["claude-haiku-5-5"].downshift_to is None
    assert table.get("claude-sonnet-5-5-20261001").model == "claude-sonnet-5-5"
    assert table.downshift("claude-opus-5-5").model == "claude-sonnet-5-5"


def test_cost_plain(pricing, make_call):
    call = make_call(input_tokens=1000, output_tokens=100)
    # medium: (1000*2.0 + 100*10.0) / 1e6 = 3000 / 1e6
    assert pricing.cost(call) == pytest.approx(0.003)


def test_cost_with_cache_fields(pricing, make_call):
    call = make_call(
        input_tokens=1000, output_tokens=100, cache_read_tokens=600, cache_write_tokens=100
    )
    # uncached = 1000 - 600 - 100 = 300
    # 300*2.0 + 100*2.5 (write) + 600*0.2 (read) + 100*10.0 = 600+250+120+1000 = 1970
    assert pricing.cost(call) == pytest.approx(0.00197)


def test_cost_batch_discount(pricing, make_call):
    call = make_call(input_tokens=1000, output_tokens=100, batch=True)
    # 3000 / 1e6 * (1 - 0.5)
    assert pricing.cost(call) == pytest.approx(0.0015)


def test_cost_on_other_model(pricing, make_call):
    call = make_call(model="test-large", input_tokens=1000, output_tokens=100)
    # large: (1000*10 + 100*50)/1e6 = 0.015 ; on small: (1000*0.5 + 100*2.5)/1e6 = 0.00075
    assert pricing.cost(call) == pytest.approx(0.015)
    assert pricing.cost(call, "test-small") == pytest.approx(0.00075)


def test_cost_unpriced_is_none(pricing, make_call):
    assert pricing.cost(make_call(model="mystery")) is None


def test_cost_ignores_reported_cost(pricing, make_call):
    call = make_call(input_tokens=1000, output_tokens=100, cost_usd=99.0)
    assert pricing.cost(call) == pytest.approx(0.003)


def test_missing_write_price_means_input_price_and_missing_read_means_input_price(make_call):
    table = PricingTable(
        {
            "m": ModelPrice(
                model="m",
                input_per_mtok=2.0,
                output_per_mtok=10.0,
                cache_read_per_mtok=None,
                cache_write_per_mtok=None,
            )
        }
    )
    call = make_call(
        model="m", input_tokens=1000, output_tokens=0, cache_read_tokens=500, cache_write_tokens=200
    )
    # every input token costs 2.0: 1000*2.0/1e6
    assert table.cost(call) == pytest.approx(0.002)


def test_downshift(pricing):
    assert pricing.downshift("test-large").model == "test-medium"
    assert pricing.downshift("test-small") is None
    assert pricing.downshift("nope") is None


def test_load_custom_file_and_unknown_keys(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(
        json.dumps(
            {
                "as_of": "2026-01-01",
                "models": [
                    {"model": "x", "input_per_mtok": 1, "output_per_mtok": 2, "extra": "ignored"}
                ],
            }
        )
    )
    table = PricingTable.load(str(path))
    assert table.as_of == "2026-01-01"
    assert table.get("x").input_per_mtok == 1
