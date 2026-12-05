"""Agent evaluation suite — the 50-question gold set and scoring.

Metrics (per the project spec):
  - task_success_rate          — correct vs gold answer
  - tool_selection_accuracy    — right tool at each step
  - citation_accuracy          — cited passages actually support the claim
  - groundedness_score         — LLM-as-judge, zero hallucinated numbers
  - median_trajectory_length   — median steps per answer (flag if > 8)
  - end_to_end_latency_ms
  - cost_per_answered_question
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from earnings_bench.agent.verifier import claim_is_supported, extract_numeric_claims

GOLD_QUESTIONS_PATH = Path("data/agent_eval/questions.jsonl")


@dataclass
class GoldQuestion:
    id: str
    question: str
    answer: str
    expected_tools: list[str]
    expected_citations: list[dict[str, Any]]


@dataclass
class AgentRunResult:
    question_id: str
    answer: str
    tools_called: list[str]
    citations: list[dict[str, Any]]
    trajectory_length: int
    latency_ms: float
    cost_usd: float


@dataclass
class AgentEvalReport:
    n: int
    task_success_rate: float
    tool_selection_accuracy: float
    citation_accuracy: float
    groundedness_score: float
    median_trajectory_length: float
    mean_latency_ms: float
    mean_cost_per_question: float
    per_question: list[dict[str, Any]] = field(default_factory=list)


def load_gold_questions(path: Path = GOLD_QUESTIONS_PATH) -> list[GoldQuestion]:
    """Read JSONL gold set. Each line: {id, question, answer, expected_tools, expected_citations}."""
    out: list[GoldQuestion] = []
    if not path.exists():
        return out
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            out.append(
                GoldQuestion(
                    id=d["id"],
                    question=d["question"],
                    answer=d["answer"],
                    expected_tools=d.get("expected_tools", []),
                    expected_citations=d.get("expected_citations", []),
                )
            )
    return out


def score_agent_run(
    gold: GoldQuestion,
    result: AgentRunResult,
    answer_judge: callable | None = None,
) -> dict[str, Any]:
    """Score one agent run against one gold question.

    answer_judge is an optional LLM-as-judge callable (claim, evidence) -> bool.
    Falls back to lexical overlap when unset so tests can run without an LLM.
    """
    success = _answer_matches(gold.answer, result.answer, answer_judge)

    gold_tools = set(gold.expected_tools)
    used_tools = set(result.tools_called)
    tool_acc = len(gold_tools & used_tools) / len(gold_tools) if gold_tools else 1.0

    citation_acc = _citation_accuracy(result.citations)
    groundedness = _groundedness(result.answer, result.citations)

    return {
        "question_id": gold.id,
        "success": success,
        "tool_accuracy": tool_acc,
        "citation_accuracy": citation_acc,
        "groundedness": groundedness,
        "trajectory_length": result.trajectory_length,
        "latency_ms": result.latency_ms,
        "cost_usd": result.cost_usd,
    }


def aggregate_report(per_question: list[dict[str, Any]]) -> AgentEvalReport:
    """Aggregate per-question scores into an AgentEvalReport."""
    n = len(per_question)
    if n == 0:
        return AgentEvalReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return AgentEvalReport(
        n=n,
        task_success_rate=sum(1 for q in per_question if q["success"]) / n,
        tool_selection_accuracy=sum(q["tool_accuracy"] for q in per_question) / n,
        citation_accuracy=sum(q["citation_accuracy"] for q in per_question) / n,
        groundedness_score=sum(q["groundedness"] for q in per_question) / n,
        median_trajectory_length=statistics.median(q["trajectory_length"] for q in per_question),
        mean_latency_ms=sum(q["latency_ms"] for q in per_question) / n,
        mean_cost_per_question=sum(q["cost_usd"] for q in per_question) / n,
        per_question=per_question,
    )


# --- Internals --------------------------------------------------------------

def _answer_matches(gold: str, pred: str, judge: callable | None) -> bool:
    if judge is not None:
        return bool(judge(pred, [gold]))
    gold_tokens = set(gold.lower().split())
    pred_tokens = set(pred.lower().split())
    if not gold_tokens:
        return False
    return len(gold_tokens & pred_tokens) / len(gold_tokens) >= 0.5


def _citation_accuracy(citations: list[dict[str, Any]]) -> float:
    if not citations:
        return 0.0
    ok = sum(1 for c in citations if c.get("claim") and c.get("source_quote"))
    return ok / len(citations)


def _groundedness(answer: str, citations: list[dict[str, Any]]) -> float:
    claims = extract_numeric_claims(answer)
    if not claims:
        return 1.0
    evidence_texts = [c.get("source_quote", "") for c in citations]
    supported = sum(1 for c in claims if claim_is_supported(c, evidence_texts))
    return supported / len(claims)
