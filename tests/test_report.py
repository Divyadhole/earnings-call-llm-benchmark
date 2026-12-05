"""Tests for the markdown report generator."""

from __future__ import annotations

import pandas as pd

from earnings_bench.evals.report import summarize, to_markdown


def _sample_runs() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"model": "GPT-4o", "prompt_strategy": "zero_shot", "ticker": "AAPL",
             "accuracy": 0.90, "hallucination_rate": 0.05, "cost_per_correct": 0.002,
             "cost_usd": 0.10},
            {"model": "GPT-4o", "prompt_strategy": "few_shot", "ticker": "AAPL",
             "accuracy": 0.95, "hallucination_rate": 0.02, "cost_per_correct": 0.0025,
             "cost_usd": 0.12},
            {"model": "Claude 3.5 Sonnet", "prompt_strategy": "zero_shot", "ticker": "AAPL",
             "accuracy": 0.92, "hallucination_rate": 0.04, "cost_per_correct": 0.003,
             "cost_usd": 0.15},
            {"model": "Gemini 1.5 Flash", "prompt_strategy": "zero_shot", "ticker": "MSFT",
             "accuracy": 0.80, "hallucination_rate": 0.10, "cost_per_correct": 0.0005,
             "cost_usd": 0.02},
        ]
    )


def test_summarize_picks_best_accuracy() -> None:
    board = summarize(_sample_runs())
    # GPT-4o few_shot had 0.95 accuracy
    assert board.best_accuracy[0] == "GPT-4o"
    assert board.best_accuracy[1] == "few_shot"
    assert board.best_accuracy[2] == 0.95


def test_summarize_picks_best_cost() -> None:
    board = summarize(_sample_runs())
    # Gemini 1.5 Flash had the cheapest cost_per_correct at $0.0005
    assert board.best_cost[0] == "Gemini 1.5 Flash"


def test_markdown_renders_tables() -> None:
    board = summarize(_sample_runs())
    md = to_markdown(board, n_transcripts=2)
    assert "# Benchmark Results" in md
    assert "Overall leaderboard" in md
    assert "| Model |" in md
    assert "GPT-4o" in md
    assert "95.0%" in md  # formatted percent
