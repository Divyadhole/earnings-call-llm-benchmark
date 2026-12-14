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


def _store():
    from earnings_bench.agent.datastore import default_store

    return default_store()


def _period(p: str | None):
    from earnings_bench.agent.datastore import parse_period

    return parse_period(p)


def _to_float(v: Any) -> float | None:
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def _search_transcripts(query: str, ticker: str | None = None, period: str | None = None,
                        k: int = 5) -> list[dict[str, Any]]:
    """Lexical (BM25) RAG over cached transcript chunks."""
    return _store().search(query, ticker=ticker, period=_period(period), k=k)


def _get_extracted_facts(ticker: str, period: str | None = None,
                         fact_type: str | None = None) -> list[dict[str, Any]]:
    """Structured lookup against the Tier-A fact rows."""
    return _store().find_facts(ticker=ticker, period=_period(period), fact_type=fact_type)


def _compute_yoy_change(ticker: str, metric: str, periods: int = 4) -> dict[str, Any]:
    """YoY % change for each of the most recent `periods` quarters that have a prior-year value."""
    from earnings_bench.agent.datastore import best_metric_rows

    rows = [r for r in _store().find_facts(ticker=ticker, metric=metric)
            if r["record_type"] in ("headline", "segment") and _to_float(r.get("value")) is not None]
    if any(r["record_type"] == "headline" for r in rows):  # don't mix segment values into a company series
        rows = [r for r in rows if r["record_type"] == "headline"]
    rows = best_metric_rows(metric, rows)  # one metric only: 'income' must not mix net and operating income
    by_period: dict[tuple[int, int], dict[str, Any]] = {}
    for r in rows:
        by_period.setdefault((r["fiscal_year"], r["fiscal_quarter"]), r)
    series = []
    for (fy, fq) in sorted(by_period, reverse=True):
        cur = by_period[(fy, fq)]
        prev = by_period.get((fy - 1, fq))
        cur_v = _to_float(cur["value"])
        prev_v = _to_float(prev["value"]) if prev else None
        reported = _to_float(cur.get("yoy_change_pct"))
        yoy = round((cur_v - prev_v) / prev_v * 100, 2) if cur_v is not None and prev_v else reported
        series.append({"fiscal_year": fy, "fiscal_quarter": fq, "value": cur_v, "unit": cur.get("unit"),
                       "yoy_change_pct": yoy, "source_quote": cur.get("source_quote", "")})
        if len(series) >= periods:
            break
    return {"ticker": ticker.upper(), "metric": metric, "series": series}


def _compare_peers(tickers: list[str], metric: str, period: str) -> list[dict[str, Any]]:
    """Peer-benchmark comparison across tickers for one metric and period."""
    from earnings_bench.agent.datastore import best_metric_rows

    p = _period(period)
    out = []
    for t in tickers:
        rows = best_metric_rows(metric, _store().find_facts(ticker=t, period=p, metric=metric))
        # company-level figure first, then the most recent period (matters when `period` didn't parse)
        rows.sort(key=lambda r: (r["record_type"] != "headline", -r["fiscal_year"], -r["fiscal_quarter"]))
        if rows:
            r = rows[0]
            out.append({"ticker": t.upper(), "metric": r.get("metric") or metric,
                        "segment_name": r.get("segment_name") or None,
                        "fiscal_year": r["fiscal_year"], "fiscal_quarter": r["fiscal_quarter"],
                        "value": _to_float(r.get("value")),
                        "unit": r.get("unit"), "yoy_change_pct": _to_float(r.get("yoy_change_pct")),
                        "source_quote": r.get("source_quote", "")})
        else:
            out.append({"ticker": t.upper(), "metric": metric, "value": None, "note": "no fact found"})
    return out


def _verify_claim(claim: str, evidence: list[str]) -> dict[str, Any]:
    """Check that every number in `claim` appears in at least one evidence passage."""
    from earnings_bench.agent.verifier import verify_text

    unsupported = verify_text(claim, evidence)
    return {"ok": not unsupported, "unsupported": unsupported,
            "reason": "" if not unsupported else f"unsupported numbers: {', '.join(unsupported)}"}


def _retrieve_management_quote(ticker: str, topic: str, k: int = 3) -> list[dict[str, Any]]:
    """Tier-A commentary rows on the topic first, then best-matching transcript passages."""
    words = {w for w in topic.lower().split() if len(w) > 2}
    out: list[dict[str, Any]] = []
    for r in _store().find_facts(ticker=ticker, fact_type="commentary"):
        text = f"{r.get('metric', '')} {r.get('source_quote', '')}".lower()
        if any(w in text for w in words):
            out.append({"ticker": r["ticker"], "fiscal_year": r["fiscal_year"], "fiscal_quarter": r["fiscal_quarter"],
                        "speaker": r.get("speaker_role"), "text": r.get("source_quote", "")})
    if len(out) < k:
        out.extend(_store().search(topic, ticker=ticker, k=k - len(out)))
    return out[:k]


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
