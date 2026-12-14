"""Regression tests for the PR review fixes: Ollama context/output limits, the
tool-augmented loop, unit-aware scoring, the made-up-figure check, the output
normaliser and the agent's metric matching. No network: Ollama is stubbed."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from earnings_bench.agent.datastore import best_metric_rows, metric_match_rank
from earnings_bench.evals import extractor
from earnings_bench.evals.scoring import _same_unit_or_close, is_fabricated
from earnings_bench.models import ollama_client
from earnings_bench.models.registry import get_model
from earnings_bench.prompts.base import _normalize
from earnings_bench.prompts.tool_augmented import ToolAugmentedPrompt, retrieve_passage
from earnings_bench.schemas import HeadlineNumber, Period, Unit

# Synthetic text — not a real company's results.
TRANSCRIPT = (
    "CEO: Total revenue was $12.5 billion, up 8% year over year.\n\n"
    "CFO: Cloud revenue grew 20% to $4.0 billion. Operating margin was 41%.\n\n"
    "CFO: For next quarter we expect revenue between $13 billion and $13.4 billion.\n\n"
    "Analyst: Can you talk about hiring? CEO: We added 2 new offices."
)
PERIOD = Period(fiscal_year=2025, fiscal_quarter=3)


# -- Ollama client -------------------------------------------------------------

def test_num_ctx_fits_prompt_plus_answer(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    ctx = ollama_client.num_ctx(15_900, num_predict=6_144, max_ctx=32_768)
    assert ctx >= 15_900 + 6_144
    assert ctx % 4096 == 0
    with pytest.raises(ollama_client.ContextOverflowError):
        ollama_client.num_ctx(30_000, num_predict=6_144, max_ctx=32_768)


def _fake_post(response: dict, seen: list):
    def post(url, json=None, timeout=None):  # noqa: A002 — mirrors httpx.post
        seen.append(json)
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: response)
    return post


def test_chat_sends_output_cap_and_flags_truncation(monkeypatch) -> None:
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    seen: list = []
    monkeypatch.setattr(ollama_client.httpx, "post", _fake_post(
        {"message": {"content": "{\"a\": "}, "done_reason": "length", "prompt_eval_count": 100}, seen))
    with pytest.raises(ollama_client.OutputTruncatedError):
        ollama_client.chat("ollama/x", [{"role": "user", "content": "hi"}], num_predict=512)
    assert seen[0]["options"]["num_predict"] == 512


def test_chat_flags_truncated_prompt(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_NUM_CTX", "8192")
    monkeypatch.setattr(ollama_client.httpx, "post", _fake_post(
        {"message": {"content": "{}"}, "done_reason": "stop", "prompt_eval_count": 8190}, []))
    with pytest.raises(ollama_client.ContextOverflowError):
        ollama_client.chat("ollama/x", [{"role": "user", "content": "hi"}])


def test_has_model(monkeypatch) -> None:
    tags = {"models": [{"name": "qwen2.5:3b", "model": "qwen2.5:3b"}]}
    monkeypatch.setattr(ollama_client.httpx, "get", lambda url, timeout=None: SimpleNamespace(json=lambda: tags))
    assert ollama_client.has_model("ollama/qwen2.5:3b")
    assert not ollama_client.has_model("ollama/llama3.2:3b")


# -- Tool-augmented loop ---------------------------------------------------------

def test_retrieve_passage_ranks_and_floors() -> None:
    hits = retrieve_passage(TRANSCRIPT, "cloud revenue", max_results=1)
    assert "Cloud revenue grew 20%" in hits[0]
    assert len(hits) == 3  # asked for 1, floor is 3 (three passages mention revenue)
    assert retrieve_passage(TRANSCRIPT, "revenue", max_results="3.5")  # odd model input doesn't crash
    assert retrieve_passage(TRANSCRIPT, "revenue", max_results="all")


def _call(name: str, args) -> SimpleNamespace:
    return SimpleNamespace(id="c0", function=SimpleNamespace(name=name, arguments=args))


def test_tool_loop_feeds_passages_and_survives_bad_calls(monkeypatch) -> None:
    replies = [
        ollama_client.ChatResult("", 10, 5, [_call("retrieve_passage", "not json"),
                                             _call("retrieve_passage", json.dumps({"query": "cloud revenue",
                                                                                   "max_results": "x"}))]),
        ollama_client.ChatResult("", 10, 5, []),
        ollama_client.ChatResult('{"headline_numbers": []}', 10, 5, []),
    ]
    sent: list = []

    def fake_chat(model_id, messages, **kw):
        sent.append([dict(m) for m in messages])
        return replies[len(sent) - 1]

    monkeypatch.setattr(ollama_client, "chat", fake_chat)
    raw, in_tok, out_tok = extractor._run_tool_loop(
        get_model("qwen2.5-3b"), ToolAugmentedPrompt(), ToolAugmentedPrompt().build_messages("", "MSFT"), TRANSCRIPT)
    assert raw == '{"headline_numbers": []}'
    assert (in_tok, out_tok) == (30, 15)
    tool_msgs = [m["content"] for m in sent[1] if m["role"] == "tool"]
    assert tool_msgs[0].startswith("Tool error")            # bad JSON reported back, not raised
    assert "Cloud revenue grew 20%" in tool_msgs[1]         # good call got real passages


def test_model_without_tools_gets_fixed_retrieval(monkeypatch) -> None:
    sent: list = []

    def fake_chat(model_id, messages, **kw):
        sent.append(messages)
        assert "tools" not in kw
        return ollama_client.ChatResult("{}", 1, 1, [])

    monkeypatch.setattr(ollama_client, "chat", fake_chat)
    extractor._run_tool_loop(get_model("qwen2.5vl-7b"), ToolAugmentedPrompt(),
                             ToolAugmentedPrompt().build_messages("", "MSFT"), TRANSCRIPT)
    assert len(sent) == 1
    assert any("Total revenue was $12.5 billion" in m["content"] for m in sent[0])


def test_hosted_tool_augmented_is_refused() -> None:
    res = extractor.run_extraction(get_model("gpt-4o"), ToolAugmentedPrompt(), TRANSCRIPT, "MSFT", 2025, 3,
                                   date(2025, 4, 30)) if extractor.completion is not None else None
    if res is None:
        pytest.skip("litellm not installed")
    assert res.error and "only implemented for local" in res.error


# -- Scoring -----------------------------------------------------------------------

def test_stated_wrong_unit_does_not_match() -> None:
    assert not _same_unit_or_close(Decimal("94"), Decimal("94"), Unit.BILLIONS, Unit.MILLIONS)
    assert _same_unit_or_close(Decimal("94"), Decimal("94"), Unit.BILLIONS, Unit.ABSOLUTE)  # unit omitted
    assert _same_unit_or_close(Decimal("94"), Decimal("94000"), Unit.BILLIONS, Unit.MILLIONS)


def _headline(metric: str, value: str, unit: Unit = Unit.BILLIONS) -> HeadlineNumber:
    return HeadlineNumber(metric=metric, value=Decimal(value), unit=unit, period=PERIOD, source_quote="q")


def test_fabricated_needs_number_near_its_metric() -> None:
    assert not is_fabricated(_headline("revenue", "12.5"), TRANSCRIPT)
    assert not is_fabricated(_headline("operating_margin", "41", Unit.ABSOLUTE), TRANSCRIPT)
    assert not is_fabricated(_headline("revenue", "12500000000", Unit.ABSOLUTE), TRANSCRIPT)  # raw dollars
    # "2" occurs in the text, but nowhere near anything about free cash flow
    assert is_fabricated(_headline("free_cash_flow", "2"), TRANSCRIPT + "\n\n" + "x " * 400)
    assert is_fabricated(_headline("revenue", "12"), TRANSCRIPT)  # 12 ≠ 12.5


# -- Normaliser --------------------------------------------------------------------

def test_normalize_only_rescales_raw_counts() -> None:
    raw = _normalize({"value": "94000000000", "unit": "Billion", "source_quote": "revenue of $94 billion"})
    assert raw["value"] == "94"
    real = _normalize({"value": "1500", "unit": "thousands", "source_quote": "1,500 thousand subscribers"})
    assert real["value"] == "1500"
    assert _normalize({"value": "1500", "unit": "thousands"})["value"] == "1500"


# -- Agent metric matching ------------------------------------------------------------

def test_best_metric_rows_prefers_exact_then_whole_word() -> None:
    rows = [{"metric": "operating_income", "value": "5"}, {"metric": "net_income", "value": "3"},
            {"metric": "income", "value": "9"}]
    assert [r["value"] for r in best_metric_rows("income", rows)] == ["9"]
    assert [r["value"] for r in best_metric_rows("net income", rows)] == ["3"]
    seg = [{"metric": "revenue", "segment_name": "Cloud", "value": "4"},
           {"metric": "gross_margin", "segment_name": "Cloud", "value": "70"}]
    assert metric_match_rank("cloud", seg[0]) == 1
    assert [r["value"] for r in best_metric_rows("cloud", seg)] == ["4"]  # shortest key wins ties
