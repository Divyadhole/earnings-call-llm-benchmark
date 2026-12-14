"""Tests for prompt strategies."""

from earnings_bench.prompts import STRATEGIES


def test_strategies_registered() -> None:
    assert set(STRATEGIES) == {"zero_shot", "few_shot", "tool_augmented"}


def test_zero_shot_builds_messages() -> None:
    s = STRATEGIES["zero_shot"]()
    msgs = s.build_messages("Revenue was $94.9B", "AAPL")
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert "AAPL" in msgs[-1]["content"]
    assert "Revenue was $94.9B" in msgs[-1]["content"]


def test_few_shot_includes_examples() -> None:
    s = STRATEGIES["few_shot"]()
    msgs = s.build_messages("test", "NVDA")
    roles = [m["role"] for m in msgs]
    # Expect: system, (user, assistant)*, user
    assert roles[0] == "system"
    assert "assistant" in roles
    assert roles[-1] == "user"


def test_tool_augmented_has_tool_spec() -> None:
    from earnings_bench.prompts.tool_augmented import ToolAugmentedPrompt

    tools = ToolAugmentedPrompt.tools()
    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "retrieve_passage"


def test_few_shot_examples_are_valid_and_grounded() -> None:
    import json
    from pathlib import Path

    from earnings_bench.prompts.few_shot import GOLD_EXAMPLES
    from earnings_bench.schemas import ExtractionRecord

    assert len(GOLD_EXAMPLES) == 3
    held_out = Path("data/transcripts/GOOGL_2025_Q3.json")
    transcript = json.loads(held_out.read_text())["raw_text"] if held_out.exists() else None
    for ex in GOLD_EXAMPLES:
        rec = ExtractionRecord.model_validate_json(ex["json"])
        quotes = [f.source_quote for f in (*rec.headline_numbers, *rec.guidance, *rec.segments)]
        assert quotes and all(q in ex["excerpt"] for q in quotes)
        if transcript is not None:
            assert all(part in transcript for part in ex["excerpt"].split(" … "))
    # the held-out ticker must never appear in the scored ground truth
    assert not list(Path("data/ground_truth").glob("GOOGL_*.csv"))


def test_lenient_parse_keeps_good_rows() -> None:
    from datetime import date

    raw = """```json
{"headline_numbers": [
   {"metric": "revenue", "value": "94", "unit": "billions", "source_quote": "Revenue was $94 billion."},
   {"metric": "eps", "value": "not a number", "source_quote": "x"}
 ],
 "guidance": "none"}
```"""
    rec = STRATEGIES["zero_shot"]().parse(raw, "AAPL", date(2025, 7, 31), {"fiscal_year": 2025, "fiscal_quarter": 3})
    assert [h.metric for h in rec.headline_numbers] == ["revenue"]
    assert rec.headline_numbers[0].period.fiscal_quarter == 3
