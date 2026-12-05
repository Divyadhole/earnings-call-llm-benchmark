"""Agent state — carried between nodes of the LangGraph state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypedDict


class ToolCall(TypedDict):
    tool: str
    arguments: dict[str, Any]
    result: Any


class Citation(TypedDict):
    claim: str
    source_quote: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int


@dataclass
class AgentState:
    """Carried between every node of the LangGraph state machine.

    Flow:
        plan -> gather -> reason -> cite -> verify -> respond
    Verify may loop back to gather if a claim fails verification.
    """

    question: str
    plan: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    retrieved_facts: list[dict[str, Any]] = field(default_factory=list)
    retrieved_passages: list[dict[str, Any]] = field(default_factory=list)
    draft_answer: str = ""
    citations: list[Citation] = field(default_factory=list)
    verification_passes: int = 0
    verifier_failures: list[str] = field(default_factory=list)
    final_answer: str = ""
    trajectory_length: int = 0
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
