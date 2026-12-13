"""End-to-end offline agent run over synthetic fixture data (no LLM, no network)."""

from __future__ import annotations

import csv
import json

import pytest

from earnings_bench.agent import datastore
from earnings_bench.agent.datastore import DataStore, parse_period
from earnings_bench.agent.graph import detect_tickers
from earnings_bench.reconciliation.tier_a import TIER_A_COLUMNS

# Synthetic fixture numbers — not real company results.
TRANSCRIPT = (
    "Operator: Welcome to the Example Corp call.\n\n"
    "Jane Doe: Total revenue was $12.5 billion, up 8% year over year. "
    "Cloud revenue grew 20% to $4.0 billion on strong enterprise demand.\n\n"
    "Operator: We will now begin the question-and-answer session.\n\n"
    "John Roe: On AI, we see demand outpacing supply and expect that to continue."
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    tdir, gdir = tmp_path / "t", tmp_path / "g"
    tdir.mkdir()
    gdir.mkdir()
    (tdir / "MSFT_2025_Q3.json").write_text(json.dumps({
        "ticker": "MSFT", "fiscal_year": 2025, "fiscal_quarter": 3, "call_date": "2025-04-30",
        "raw_text": TRANSCRIPT, "source": "fixture"}))

    def row(**kw):
        return {c: kw.get(c, "") for c in TIER_A_COLUMNS}

    with (gdir / "MSFT_2025_Q3.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TIER_A_COLUMNS)
        w.writeheader()
        w.writerow(row(record_type="headline", ticker="MSFT", fiscal_year=2025, fiscal_quarter=3,
                       metric_or_topic="revenue",
                       value="12.5", currency="USD", unit="billions", yoy_change_pct="8",
                       source_quote="Total revenue was $12.5 billion, up 8% year over year."))
        w.writerow(row(record_type="headline", ticker="MSFT", fiscal_year=2024, fiscal_quarter=3,
                       metric_or_topic="revenue",
                       value="11.574", currency="USD", unit="billions", source_quote="(prior year)"))
    s = DataStore(transcripts_dir=tdir, ground_truth_dir=gdir)
    monkeypatch.setattr(datastore, "default_store", lambda: s)
    monkeypatch.setenv("AGENT_OFFLINE", "1")
    return s


def test_parse_period() -> None:
    assert parse_period("Q3 FY2025") == (2025, 3)
    assert parse_period("2025Q3") == (2025, 3)
    assert parse_period("Q2'24") == (2024, 2)
    assert parse_period("no period") is None


def test_detect_tickers() -> None:
    assert detect_tickers("Compare cloud revenue across MSFT, GOOGL, and AMZN") == ["MSFT", "GOOGL", "AMZN"]
    assert "JPM" in detect_tickers("What is JPMorgan's net interest income?")


def test_tools_use_store(store) -> None:
    from earnings_bench.agent.toolbelt import get_tool

    facts = get_tool("get_extracted_facts").func(ticker="MSFT", period="Q3 FY2025")
    assert [f["value"] for f in facts] == ["12.5"]
    yoy = get_tool("compute_yoy_change").func(ticker="MSFT", metric="revenue")
    assert yoy["series"][0]["yoy_change_pct"] == pytest.approx(8.0, abs=0.01)
    hits = get_tool("search_transcripts").func(query="cloud revenue growth", ticker="MSFT")
    assert hits and "Cloud revenue" in hits[0]["text"]
    assert get_tool("verify_claim").func(claim="Revenue was $12.5 billion", evidence=[TRANSCRIPT])["ok"]
    assert not get_tool("verify_claim").func(claim="Revenue was $99.9 billion", evidence=[TRANSCRIPT])["ok"]


def test_graph_offline_end_to_end(store) -> None:
    pytest.importorskip("langgraph")
    from earnings_bench.agent.graph import build_graph
    from earnings_bench.agent.state import AgentState

    final = build_graph().invoke(AgentState(question="What was Microsoft's Q3 FY2025 revenue?"))
    assert "12.5" in final["final_answer"]
    assert "Unverified" not in final["final_answer"]
    tools = [c["tool"] for c in final["tool_calls"]]
    assert "get_extracted_facts" in tools and "verify_claim" in tools
    assert final["citations"] and final["citations"][0]["ticker"] == "MSFT"
