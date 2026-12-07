"""Sample data: deterministic, fictional, and each call-site fires exactly its detectors."""

from __future__ import annotations

import json

import pytest

from lomvar import sample
from lomvar.analyze import run_audit
from lomvar.ingest import load_calls
from lomvar.pricing import PricingTable

RENAME = {
    "test-large": "claude-opus-5-5",
    "test-medium": "claude-sonnet-5-5",
    "test-small": "claude-haiku-5-5",
}


@pytest.fixture(scope="module")
def mapped_pricing(
    tmp_path_factory,
):
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures" / "pricing_test.json"
    data = json.loads(fixture.read_text())
    models = []
    for entry in data["models"]:
        if entry["model"] not in RENAME:
            continue
        entry = dict(entry)
        entry["model"] = RENAME[entry["model"]]
        if entry["downshift_to"]:
            entry["downshift_to"] = RENAME[entry["downshift_to"]]
        models.append(entry)
    data["models"] = models
    path = tmp_path_factory.mktemp("pricing") / "pricing.json"
    path.write_text(json.dumps(data))
    return PricingTable.load(str(path))


@pytest.fixture(scope="module")
def sample_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("sample") / "sample.jsonl"
    count = sample.write_jsonl(str(path))
    return str(path), count


def test_generate_is_deterministic():
    assert sample.generate(7, 2) == sample.generate(7, 2)
    assert sample.generate(7, 2) != sample.generate(8, 2)


def test_volume_and_shape():
    rows = sample.generate()
    assert 30_000 <= len(rows) < 40_000  # realistic sizes, still fast to audit
    stamps = [r["timestamp"] for r in rows]
    assert stamps == sorted(stamps)
    assert {r["call_site"] for r in rows} == set(sample.INTENDED_DETECTORS)
    assert {r["model"] for r in rows} == {
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    }
    forbidden = {"system", "messages", "prompt", "input", "tools", "response", "cost_usd"}
    assert all(not (forbidden & set(r)) for r in rows)
    assert all(r["metadata"]["sample"] is True for r in rows)  # drives the report banner


def test_realistic_token_sizes():
    rows = sample.generate()

    def sizes(site):
        return [r["input_tokens"] for r in rows if r["call_site"] == site]

    assert max(sizes("agent.research")) >= 100_000  # agent steps reach long contexts
    assert {r["prefix_tokens"] for r in rows if r["call_site"] == "support.draft_reply"} == {8000}
    assert 2_000 <= min(sizes("support.classify_ticket")) <= max(sizes("support.classify_ticket"))
    assert max(sizes("support.classify_ticket")) <= 5_000
    assert min(sizes("nightly.summarize_tickets")) >= 50_000  # long documents


def test_roundtrip_through_ingest(sample_path):
    path, count = sample_path
    calls, warnings = load_calls([path])
    assert warnings == [] and len(calls) == count


def test_long_agent_traces_are_about_five_percent():
    rows = [r for r in sample.generate() if r["call_site"] == "agent.research"]
    steps: dict[str, int] = {}
    for row in rows:
        steps[row["trace_id"]] = steps.get(row["trace_id"], 0) + 1
    long_share = sum(1 for n in steps.values() if n > 30) / len(steps)
    assert 0.03 <= long_share <= 0.08


def test_each_call_site_triggers_exactly_its_detectors(sample_path, mapped_pricing):
    calls, _ = load_calls([sample_path[0]])
    result = run_audit(calls, mapped_pricing)
    fired: dict[str, set[str]] = {site: set() for site in sample.INTENDED_DETECTORS}
    for finding in result.findings:
        fired[finding.call_site].add(finding.detector)
    assert fired == sample.INTENDED_DETECTORS
    assert fired["support.classify_ticket"] == {"rightsizing"}
    assert fired["support.draft_reply"] == {"caching"}
    assert fired["nightly.summarize_tickets"] == {"batch"}
    assert fired["billing.explain_invoice"] == {"output_cap"}
    assert fired["agent.research"] == {"context_growth", "loops"}
    assert fired["search.rerank"] == {"duplicates", "retries"}
    assert fired["onboarding.welcome_email"] == set()
    assert result.unpriced_models == []
    assert result.savings_optimistic_monthly_usd >= result.savings_conservative_monthly_usd > 0


def test_packaged_prices_give_a_realistic_demo(sample_path):
    """With the verified packaged prices the sample looks like a real mid-size AI product."""
    calls, _ = load_calls([sample_path[0]])
    result = run_audit(calls, PricingTable.load())
    assert result.unpriced_models == []
    assert 15_000 <= result.monthly_cost_usd <= 30_000
    fired: dict[str, set[str]] = {site: set() for site in sample.INTENDED_DETECTORS}
    for finding in result.findings:
        fired[finding.call_site].add(finding.detector)
    assert fired == sample.INTENDED_DETECTORS
    # every finding clears the CLI's default --min-savings of $1/month
    assert min(f.est_monthly_savings_usd for f in result.findings) >= 1.0
    assert result.data_label == "sample"
    assert not any("Short sample" in w for w in result.warnings)


def test_one_day_sample_still_works():
    assert len(sample.generate(days=1)) > 500
