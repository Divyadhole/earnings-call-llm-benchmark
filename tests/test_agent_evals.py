"""Tests for the agent eval scoring."""

from __future__ import annotations

from pathlib import Path

from earnings_bench.agent.evals import (
    AgentRunResult,
    GoldQuestion,
    aggregate_report,
    load_gold_questions,
    score_agent_run,
)

GOLD = Path("data/agent_eval/questions.jsonl")


def test_gold_questions_loadable() -> None:
    questions = load_gold_questions(GOLD)
    assert len(questions) >= 1
    assert all(q.id for q in questions)
    assert all(q.question for q in questions)


def test_score_perfect_run() -> None:
    gold = GoldQuestion(
        id="q1",
        question="What was Apple revenue?",
        answer="Apple revenue was 94.9 billion",
        expected_tools=["get_extracted_facts"],
        expected_citations=[],
    )
    result = AgentRunResult(
        question_id="q1",
        answer="Apple revenue was 94.9 billion",
        tools_called=["get_extracted_facts"],
        citations=[{"claim": "94.9", "source_quote": "Revenue was $94.9 billion"}],
        trajectory_length=4,
        latency_ms=1234.0,
        cost_usd=0.015,
    )
    score = score_agent_run(gold, result)
    assert score["success"] is True
    assert score["tool_accuracy"] == 1.0
    assert score["citation_accuracy"] == 1.0
    assert score["groundedness"] == 1.0


def test_aggregate_report_empty() -> None:
    rep = aggregate_report([])
    assert rep.n == 0
    assert rep.task_success_rate == 0.0


def test_aggregate_report_mixed() -> None:
    rows = [
        {"question_id": "q1", "success": True, "tool_accuracy": 1.0,
         "citation_accuracy": 1.0, "groundedness": 1.0,
         "trajectory_length": 4, "latency_ms": 1000.0, "cost_usd": 0.01},
        {"question_id": "q2", "success": False, "tool_accuracy": 0.5,
         "citation_accuracy": 0.5, "groundedness": 0.5,
         "trajectory_length": 6, "latency_ms": 2000.0, "cost_usd": 0.02},
    ]
    rep = aggregate_report(rows)
    assert rep.n == 2
    assert rep.task_success_rate == 0.5
    assert rep.tool_selection_accuracy == 0.75
    assert rep.median_trajectory_length == 5
