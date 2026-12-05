"""The 6-tool belt — capped per the project's scope guardrails.

Each tool is a plain Python function with a JSON-schema spec for the LLM.
The toolbelt is model-agnostic; LangGraph binds these to the LLM in graph.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]


def _search_transcripts(query: str, ticker: str | None = None, period: str | None = None,
                        k: int = 5) -> list[dict[str, Any]]:
    """Vector RAG over transcript chunks. Runtime wiring in graph.py attaches
    a Snowflake Cortex Search or pgvector client; this stub returns empty."""
    return []


def _get_extracted_facts(ticker: str, period: str | None = None,
                         fact_type: str | None = None) -> list[dict[str, Any]]:
    """Structured lookup against fct_extraction_ground_truth."""
    return []


def _compute_yoy_change(ticker: str, metric: str, periods: int = 4) -> dict[str, Any]:
    """SQL aggregation over Snowflake marts."""
    return {"ticker": ticker, "metric": metric, "series": []}


def _compare_peers(tickers: list[str], metric: str, period: str) -> list[dict[str, Any]]:
    """Peer-benchmark comparison across tickers for one metric and period."""
    return []


def _verify_claim(claim: str, evidence: list[str]) -> dict[str, Any]:
    """LLM-as-judge verifier called just before output. Checks that the
    numeric content of `claim` is supported by at least one row in `evidence`."""
    return {"ok": True, "reason": ""}


def _retrieve_management_quote(ticker: str, topic: str, k: int = 3) -> list[dict[str, Any]]:
    """Keyword + semantic search for management commentary on a topic."""
    return []


TOOLS: list[Tool] = [
    Tool(
        name="search_transcripts",
        description="Vector RAG over transcript chunks.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "ticker": {"type": "string"},
                "period": {"type": "string", "description": "e.g. 'Q3 FY2025'"},
                "k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
        func=_search_transcripts,
    ),
    Tool(
        name="get_extracted_facts",
        description="Structured lookup against fct_extraction_ground_truth.",
        parameters={
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "period": {"type": "string"},
                "fact_type": {
                    "type": "string",
                    "enum": ["headline", "guidance", "segment", "commentary"],
                },
            },
            "required": ["ticker"],
        },
        func=_get_extracted_facts,
    ),
    Tool(
        name="compute_yoy_change",
        description="Year-over-year change for a metric across N most recent periods.",
        parameters={
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "metric": {"type": "string"},
                "periods": {"type": "integer", "default": 4},
            },
            "required": ["ticker", "metric"],
        },
        func=_compute_yoy_change,
    ),
    Tool(
        name="compare_peers",
        description="Compare one metric across multiple tickers for a single period.",
        parameters={
            "type": "object",
            "properties": {
                "tickers": {"type": "array", "items": {"type": "string"}},
                "metric": {"type": "string"},
                "period": {"type": "string"},
            },
            "required": ["tickers", "metric", "period"],
        },
        func=_compare_peers,
    ),
    Tool(
        name="verify_claim",
        description="LLM-as-judge: does the evidence support the claim? Must be called before responding.",
        parameters={
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "evidence": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["claim", "evidence"],
        },
        func=_verify_claim,
    ),
    Tool(
        name="retrieve_management_quote",
        description="Keyword + semantic search for management commentary on a topic.",
        parameters={
            "type": "object",
            "properties": {
                "ticker": {"type": "string"},
                "topic": {"type": "string"},
                "k": {"type": "integer", "default": 3},
            },
            "required": ["ticker", "topic"],
        },
        func=_retrieve_management_quote,
    ),
]


def get_tool(name: str) -> Tool:
    for t in TOOLS:
        if t.name == name:
            return t
    raise KeyError(f"Unknown tool: {name!r}")


def tool_specs() -> list[dict[str, Any]]:
    """OpenAI / LiteLLM tool-call JSON specs for every tool."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in TOOLS
    ]
