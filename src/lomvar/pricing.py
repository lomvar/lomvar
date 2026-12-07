"""Model price table and the single cost formula used everywhere in Lomvar.

Prices are USD per million tokens ("per MTok"). A model whose input or output price is
null is *unpriced*: ``PricingTable.get`` returns ``None`` for it and detectors skip it.

Some models are priced by prompt length (``long_prompt_threshold_tokens`` plus
``long_prompt_prices``): a call whose total input tokens (uncached + cache read + cache
write) exceed the threshold pays the long-prompt prices for the whole call.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from importlib import resources
from typing import Any

from lomvar.schema import LLMCall

_FIELDS = (
    "model",
    "provider",
    "tier",
    "input_per_mtok",
    "output_per_mtok",
    "cache_read_per_mtok",
    "cache_write_per_mtok",
    "batch_discount",
    "min_cacheable_tokens",
    "cache_ttl_seconds",
    "downshift_to",
    "aliases",
    "source_url",
    "verified",
)
_RATE_FIELDS = (
    "input_per_mtok",
    "output_per_mtok",
    "cache_read_per_mtok",
    "cache_write_per_mtok",
)
_FLOAT_FIELDS = (*_RATE_FIELDS, "batch_discount")
_INT_FIELDS = ("min_cacheable_tokens", "cache_ttl_seconds", "long_prompt_threshold_tokens")


def _number(value: Any, where: str, kind: type) -> Any:
    """Coerce a JSON number (or None) to ``kind``; raise ValueError for anything else."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number or null, got {value!r}")
    if math.isnan(value) or math.isinf(value) or value < 0:
        raise ValueError(f"{where} must be a finite, non-negative number, got {value!r}")
    return kind(value)


@dataclass(frozen=True)
class LongPromptPrices:
    """Per-MTok prices that replace the base ones for calls over the prompt-length threshold.

    A price left out (``None``) keeps the model's base price for that token type.
    """

    input_per_mtok: float | None = None
    output_per_mtok: float | None = None
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None


@dataclass(frozen=True)
class ModelPrice:
    """Price and caching facts for one model. ``None`` means unknown / not applicable.

    ``cache_write_per_mtok=None`` means cache writes cost the normal input price.
    ``cache_read_per_mtok=None`` means the model has no prompt caching.
    """

    model: str
    provider: str = "other"
    tier: str = "medium"
    input_per_mtok: float | None = None
    output_per_mtok: float | None = None
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None
    batch_discount: float | None = None
    min_cacheable_tokens: int | None = None
    cache_ttl_seconds: int | None = None
    downshift_to: str | None = None
    aliases: tuple[str, ...] = ()
    source_url: str | None = None
    verified: bool = False
    long_prompt_threshold_tokens: int | None = None
    long_prompt_prices: LongPromptPrices | None = None

    @property
    def is_priced(self) -> bool:
        """True when both the input and the output price are known."""
        return self.input_per_mtok is not None and self.output_per_mtok is not None

    def at(self, input_tokens: int) -> ModelPrice:
        """Effective prices for a call with ``input_tokens`` total input tokens.

        Returns ``self`` unless the model is priced by prompt length and the call is over
        the threshold; then a copy carrying the long-prompt prices (base price kept for any
        long-prompt price left out).
        """
        threshold = self.long_prompt_threshold_tokens
        long = self.long_prompt_prices
        if threshold is None or long is None or input_tokens <= threshold:
            return self
        changes = {
            name: getattr(long, name)
            for name in _RATE_FIELDS
            if getattr(long, name) is not None
        }
        return replace(self, long_prompt_threshold_tokens=None, long_prompt_prices=None, **changes)

    @classmethod
    def from_dict(cls, data: dict[str, Any], where: str = "model entry") -> ModelPrice:
        """Build from one entry of the pricing JSON (unknown keys are ignored).

        Raises ``ValueError`` with a readable message for a missing model id or a price
        that is not a number.
        """
        if not isinstance(data, dict):
            raise ValueError(f"{where} must be a JSON object")
        model = data.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"{where} has no \"model\" id")
        where = f"{where} ({model})"
        values: dict[str, Any] = {k: data[k] for k in _FIELDS if k in data}
        for key in _FLOAT_FIELDS:
            if key in values:
                values[key] = _number(values[key], f"{where}: {key}", float)
        for key in _INT_FIELDS:
            if key in data:
                values[key] = _number(data[key], f"{where}: {key}", int)
        aliases = values.get("aliases") or ()
        if isinstance(aliases, str):
            aliases = (aliases,)
        values["aliases"] = tuple(str(a) for a in aliases)
        values["verified"] = bool(values.get("verified", False))
        for key in ("provider", "tier"):
            if key in values:
                values[key] = str(values[key]) if values[key] is not None else None
        for key in ("downshift_to", "source_url"):
            if values.get(key) is not None:
                values[key] = str(values[key])
        long = data.get("long_prompt_prices")
        if long is not None:
            if not isinstance(long, dict):
                raise ValueError(f"{where}: long_prompt_prices must be a JSON object")
            values["long_prompt_prices"] = LongPromptPrices(
                **{
                    k: _number(long.get(k), f"{where}: long_prompt_prices.{k}", float)
                    for k in _RATE_FIELDS
                }
            )
        for key in ("provider", "tier"):
            if values.get(key) is None:
                values.pop(key, None)
        return cls(model=model.strip(), **{k: v for k, v in values.items() if k != "model"})


class PricingTable:
    """Lookup of model prices plus cost computation for a call."""

    def __init__(
        self,
        models: dict[str, ModelPrice],
        as_of: str = "unknown",
        currency: str = "USD",
        notes: str = "",
    ) -> None:
        self.models = models
        self.as_of = as_of
        self.currency = currency
        self.notes = notes
        self._names: dict[str, ModelPrice] = {}
        for price in models.values():
            self._names[price.model.lower()] = price
            for alias in price.aliases:
                self._names.setdefault(alias.lower(), price)
        # Longest first so the longest matching prefix wins.
        self._by_length = sorted(self._names, key=len, reverse=True)
        self._cache: dict[str, ModelPrice | None] = {}

    @classmethod
    def load(cls, path: str | None = None) -> PricingTable:
        """Load a pricing JSON file; ``None`` loads the table packaged with Lomvar."""
        if path is None:
            text = resources.files("lomvar").joinpath("pricing_data.json").read_text("utf-8")
            label = "packaged pricing_data.json"
        else:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            label = str(path)
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"{label}: not valid JSON ({exc})") from None
        if not isinstance(data, dict) or not isinstance(data.get("models", []), list):
            raise ValueError(f'{label}: expected an object with a "models" list')
        models = {}
        for i, entry in enumerate(data.get("models", []), start=1):
            price = ModelPrice.from_dict(entry, where=f"{label}: model entry {i}")
            models[price.model] = price
        return cls(
            models,
            as_of=str(data.get("as_of", "unknown")),
            currency=str(data.get("currency", "USD")),
            notes=str(data.get("notes", "")),
        )

    def get(self, model: str) -> ModelPrice | None:
        """Price for ``model`` (case-insensitive exact id/alias, else longest prefix).

        Returns ``None`` when nothing matches or when the match is unpriced.
        """
        if model in self._cache:
            return self._cache[model]
        key = model.strip().lower()
        found = self._names.get(key)
        if found is None:
            for name in self._by_length:
                if key.startswith(name):
                    found = self._names[name]
                    break
        if found is not None and not found.is_priced:
            found = None
        self._cache[model] = found
        return found

    def downshift(self, model: str) -> ModelPrice | None:
        """The priced cheaper model that ``model`` points to, or ``None``."""
        price = self.get(model)
        if price is None or not price.downshift_to:
            return None
        return self.get(price.downshift_to)

    def price_for(self, call: LLMCall, model: str | None = None) -> ModelPrice | None:
        """Effective prices for ``call`` on ``model`` (default: its own model), including
        long-prompt pricing when the call's total input is over the model's threshold.

        For an aggregated row the threshold is compared with the average input per request
        (an approximation: a bucket mixing short and long prompts is priced at one tier)."""
        price = self.get(model if model is not None else call.model)
        if price is None:
            return None
        return price.at(call.input_tokens // max(call.requests, 1))

    def cost(self, call: LLMCall, model: str | None = None) -> float | None:
        """USD cost of the call's token counts priced on ``model`` (default: its own model).

        Formula: uncached*in + cache_write*(write or in) + cache_read*(read or in)
        + output*out, divided by 1e6, times (1 - batch_discount) if ``call.batch``.
        Long-prompt prices apply when the call's total input tokens exceed the model's
        ``long_prompt_threshold_tokens``. Returns ``None`` if the model is unpriced.
        Ignores ``call.cost_usd``.
        """
        price = self.price_for(call, model)
        if price is None:
            return None
        assert price.input_per_mtok is not None and price.output_per_mtok is not None
        rate_in = price.input_per_mtok
        write = price.cache_write_per_mtok if price.cache_write_per_mtok is not None else rate_in
        read = price.cache_read_per_mtok if price.cache_read_per_mtok is not None else rate_in
        total = (
            call.uncached_input_tokens * rate_in
            + call.cache_write_tokens * write
            + call.cache_read_tokens * read
            + call.output_tokens * price.output_per_mtok
        ) / 1_000_000
        if call.batch and price.batch_discount is not None:
            total *= 1 - price.batch_discount
        return total
