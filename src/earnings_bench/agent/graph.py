"""LangGraph state machine for the agentic analyst.

Nodes:
    plan     — decompose the question into retrieval steps
    gather   — call tools to fetch facts and passages
    reason   — draft an answer referencing retrieved material
    cite     — attach a Citation for every numeric claim
    verify   — LLM-as-judge every numeric claim against fetched facts
    respond  — emit the final answer

Edges:
    plan -> gather -> reason -> cite -> verify
    verify -> gather    (if verification fails and we're under the retry cap)
    verify -> respond   (if everything checks out OR retry cap hit)
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

try:
    from langgraph.graph import END, StateGraph
except ImportError:
    StateGraph = END = None  # type: ignore[assignment]

from earnings_bench.agent.datastore import parse_period
from earnings_bench.agent.state import AgentState, Citation, ToolCall
from earnings_bench.agent.toolbelt import get_tool, tool_specs
from earnings_bench.agent.verifier import verify_text
from earnings_bench.ingest.universe import get_universe

MAX_VERIFY_RETRIES = 2
MAX_TRAJECTORY_LENGTH = 8  # guardrail from the project spec
MAX_TOOL_ROUNDS = 4

AGENT_MODEL_ENV = "AGENT_MODEL"
DEFAULT_AGENT_MODEL = "ollama/qwen2.5:3b"  # free, local; override with AGENT_MODEL
_KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY")

SYSTEM_PROMPT = """You are an equity research analyst answering questions about company earnings calls.
Use ONLY facts returned by the tools. Never use outside knowledge for numbers.
Every number in your answer must appear in a tool result. If the tools return nothing relevant,
say you could not find it. Name the ticker and fiscal period for each figure."""

_NAME_SUFFIX = re.compile(r"\b(inc|corp|corporation|co|company|plc|ltd|group|holdings|platforms|\.com)\b\.?", re.I)
_GENERIC_FIRST = {"the", "bank", "eli", "home", "united", "general", "american", "procter", "johnson"}


# --- LLM plumbing -------------------------------------------------------------

def _llm_enabled() -> bool:
    """LLM mode: a local Ollama model (default) when the server is up, else litellm plus a provider key."""
    if os.environ.get("AGENT_OFFLINE"):
        return False
    if _agent_model().startswith("ollama/"):
        from earnings_bench.models import ollama_client

        # The model must be pulled too: a running server without it would 404 mid-question.
        return ollama_client.is_running() and ollama_client.has_model(_agent_model())
    try:
        import litellm  # noqa: F401
    except ImportError:
        return False
    return bool(os.environ.get(AGENT_MODEL_ENV)) or any(os.environ.get(k) for k in _KEY_VARS)


def _agent_model() -> str:
    return os.environ.get(AGENT_MODEL_ENV, DEFAULT_AGENT_MODEL)


def _chat(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> tuple[Any, float]:
    if _agent_model().startswith("ollama/"):
        from types import SimpleNamespace

        from earnings_bench.models import ollama_client

        out = ollama_client.chat(_agent_model(), messages, tools=tools)
        msg = SimpleNamespace(content=out.content, tool_calls=out.tool_calls)
        msg.model_dump = lambda: {  # type: ignore[attr-defined]
            "role": "assistant", "content": out.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in out.tool_calls],
        }
        return msg, 0.0

    from litellm import completion, completion_cost

    resp = completion(model=_agent_model(), messages=messages,
                      tools=tools, temperature=0)
    try:
        cost = float(completion_cost(completion_response=resp))
    except Exception:  # pricing table may not know the model
        cost = 0.0
    return resp.choices[0].message, cost


# --- Helpers -----------------------------------------------------------------

def detect_tickers(question: str) -> list[str]:
    """Find universe tickers mentioned by symbol or company name, in order of appearance."""
    hits: list[tuple[int, str]] = []
    for c in get_universe():
        m = re.search(rf"\b{re.escape(c.ticker)}\b", question)
        pos = m.start() if m else -1
        base = _NAME_SUFFIX.sub("", c.name).replace(",", "").strip()
        aliases = {base.lower()}
        first = base.split()[0].lower()
        if len(first) > 3 and first not in _GENERIC_FIRST:
            aliases.add(first)
        ql = question.lower()
        for al in aliases:
            i = re.search(rf"\b{re.escape(al)}('s)?\b", ql)
            if i and (pos < 0 or i.start() < pos):
                pos = i.start()
        if pos >= 0:
            hits.append((pos, c.ticker))
    return [t for _, t in sorted(hits)]


def _run_tool(state: AgentState, name: str, args: dict[str, Any]) -> Any:
    try:
        result = get_tool(name).func(**args)
    except Exception as e:  # bad args from the model shouldn't kill the run
        result = {"error": f"{type(e).__name__}: {e}"}
    state.tool_calls.append(ToolCall(tool=name, arguments=args, result=result))
    _absorb(state, result)
    return result


def _absorb(state: AgentState, result: Any) -> None:
    """Sort tool output into facts (structured rows) vs passages (transcript text)."""
    items = result.get("series", []) if isinstance(result, dict) else result
    if isinstance(result, dict) and "series" in result:
        items = [{**row, "ticker": result["ticker"], "metric": result["metric"]} for row in items]
    if not isinstance(items, list):
        return
    for it in items:
        if not isinstance(it, dict):
            continue
        if "text" in it:
            state.retrieved_passages.append(it)
        elif any(it.get(k) not in (None, "") for k in ("value", "value_low", "value_high")):
            state.retrieved_facts.append(it)


def _fact_text(f: dict[str, Any]) -> str:
    period = f"Q{f.get('fiscal_quarter', '?')} FY{f.get('fiscal_year', '?')}"
    seg = f"{f['segment_name']} " if f.get("segment_name") else ""
    yoy = f", {f['yoy_change_pct']}% YoY" if f.get("yoy_change_pct") not in (None, "") else ""
    unit = {"billions": " billion", "millions": " million", "thousands": " thousand"}.get(f.get("unit") or "", "")
    low_high = (f"{f['value_low']}–{f['value_high']}{unit}"
                if f.get("value_low") not in (None, "") and f.get("value_high") not in (None, "") else "")
    kind = "guidance " if f.get("record_type") == "guidance" else ""
    has_value = f.get("value") not in (None, "")
    shown = f"{f['value']}{unit}" if has_value else low_high
    if has_value and low_high:
        shown += f" (range {low_high})"
    return (f"{f.get('ticker', '')} {period} {kind}{seg}{f.get('metric', '')}: {shown}"
            f"{yoy}. Quote: {f.get('source_quote', '')}").strip()


def _relevance(f: dict[str, Any], question: str) -> float:
    """Rank facts for the offline answer: term overlap, with guidance boosted for forward-looking questions."""
    q = set(re.findall(r"[a-z]+", question.lower()))
    text = " ".join(str(f.get(k) or "") for k in ("metric", "segment_name", "source_quote")).lower()
    score = sum(1 for w in q if len(w) > 3 and w in text)
    forward = bool(q & {"guidance", "guide", "outlook", "expect", "next", "forecast"})
    if f.get("record_type") == "guidance":
        score += 3 if forward else -1
    return score


def _evidence(state: AgentState) -> list[str]:
    return [_fact_text(f) for f in state.retrieved_facts] + [p["text"] for p in state.retrieved_passages]


def _heuristic_plan(question: str) -> list[tuple[str, dict[str, Any]]]:
    q = question.lower()
    tickers = detect_tickers(question) or [None]
    period = parse_period(question)
    pstr = f"Q{period[1]} FY{period[0]}" if period else None
    steps: list[tuple[str, dict[str, Any]]] = []
    if len([t for t in tickers if t]) > 1 and any(w in q for w in ("compare", "versus", " vs", "across")):
        steps.append(("compare_peers", {"tickers": tickers, "metric": _guess_metric(q), "period": pstr or ""}))
    for t in tickers:
        if t is None:
            steps.append(("search_transcripts", {"query": question, "k": 5}))
            continue
        if any(w in q for w in ("trend", "over the last", "year-over-year", "yoy", "grow")):
            steps.append(("compute_yoy_change", {"ticker": t, "metric": _guess_metric(q)}))
        steps.append(("get_extracted_facts", {"ticker": t, **({"period": pstr} if pstr else {})}))
        if any(w in q for w in ("say", "said", "comment", "highlight", "outlook", "tone", "management", "why")):
            steps.append(("retrieve_management_quote", {"ticker": t, "topic": question}))
        else:
            steps.append(("search_transcripts", {"query": question, "ticker": t, "period": pstr, "k": 3}))
    return steps


def _guess_metric(q: str) -> str:
    for m in ("data center", "net interest income", "same-store", "comparable", "cloud", "services",
              "gross margin", "operating margin", "eps", "capex", "free cash flow", "revenue"):
        if m in q:
            return m.replace("-", "_").replace(" ", "_")
    return "revenue"


# --- Node implementations ---------------------------------------------------

def plan_node(state: AgentState) -> dict[str, Any]:
    """Decompose the question into ordered retrieval steps."""
    steps = _heuristic_plan(state.question)
    state.plan = [f"{name}({json.dumps(args, default=str)})" for name, args in steps]
    state.trajectory_length += 1
    return {"plan": state.plan, "trajectory_length": state.trajectory_length}


def gather_node(state: AgentState) -> dict[str, Any]:
    """Call tools to pull facts and passages. LLM picks tools when available, else run the heuristic plan."""
    t0 = time.perf_counter()
    if state.verification_passes == 0:
        # Deterministic retrieval first: small local models are unreliable at choosing tools,
        # so the LLM adds calls on top of a baseline instead of replacing it.
        for name, args in _heuristic_plan(state.question):
            _run_tool(state, name, args)
    if _llm_enabled():
        hint = ""
        if state.verifier_failures:
            hint = ("\nYour previous draft had numbers with no supporting evidence: "
                    f"{', '.join(state.verifier_failures)}. Fetch evidence for them or drop them.")
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {state.question}\nSuggested plan: {state.plan}{hint}\n"
                                        f"Already retrieved {len(state.retrieved_facts)} facts and "
                                        f"{len(state.retrieved_passages)} passages. Call more tools only if "
                                        "something is missing; otherwise reply 'DONE'."},
        ]
        for _ in range(MAX_TOOL_ROUNDS):
            msg, cost = _chat(msgs, tools=tool_specs())
            state.total_cost_usd += cost
            calls = getattr(msg, "tool_calls", None) or []
            if not calls:
                break
            msgs.append(msg.model_dump() if hasattr(msg, "model_dump") else dict(msg))
            for c in calls:
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = _run_tool(state, c.function.name, args)
                msgs.append({"role": "tool", "tool_call_id": c.id,
                             "content": json.dumps(result, default=str)[:6000]})
    state.trajectory_length += 1
    state.total_latency_ms += (time.perf_counter() - t0) * 1000
    return {
        "tool_calls": state.tool_calls,
        "retrieved_facts": state.retrieved_facts,
        "retrieved_passages": state.retrieved_passages,
        "trajectory_length": state.trajectory_length,
        "total_cost_usd": state.total_cost_usd,
        "total_latency_ms": state.total_latency_ms,
    }


def reason_node(state: AgentState) -> dict[str, Any]:
    """Draft an answer using only what gather pulled. No external knowledge."""
    evidence = _evidence(state)
    ranked_facts = sorted(state.retrieved_facts, key=lambda f: _relevance(f, state.question), reverse=True)
    if not evidence:
        state.draft_answer = "I could not find any transcript evidence or extracted facts for this question."
    elif _llm_enabled():
        ordered = [_fact_text(f) for f in ranked_facts[:12]] + [p["text"] for p in state.retrieved_passages[:5]]
        ev = "\n".join(f"[{i}] {e[:1200]}" for i, e in enumerate(ordered))
        failures = (f"\nDo NOT repeat these unsupported numbers: {', '.join(state.verifier_failures)}."
                    if state.verifier_failures else "")
        msg, cost = _chat([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {state.question}\n\nEvidence:\n{ev}\n\n"
                                        f"Answer in 2-5 sentences using only the evidence.{failures}"},
        ])
        state.total_cost_usd += cost
        state.draft_answer = (msg.content or "").strip()
    else:
        seen: set[str] = set()
        ranked = sorted(state.retrieved_facts, key=lambda f: _relevance(f, state.question), reverse=True)
        lines = []
        for f in ranked:
            line = _fact_text(f).split(" Quote:")[0]
            if line not in seen:
                seen.add(line)
                lines.append(line)
            if len(lines) >= 4:
                break
        if not lines and state.retrieved_passages:
            p = state.retrieved_passages[0]
            lines = [f"{p['ticker']} Q{p['fiscal_quarter']} FY{p['fiscal_year']} call: \"{p['text'][:400]}\""]
        state.draft_answer = " ".join(lines)
    state.trajectory_length += 1
    return {"draft_answer": state.draft_answer, "trajectory_length": state.trajectory_length,
            "total_cost_usd": state.total_cost_usd}


def cite_node(state: AgentState) -> dict[str, Any]:
    """Attach a Citation to every sentence of the draft that carries a number found in the evidence."""
    sources = [(f, _fact_text(f), f.get("source_quote") or _fact_text(f)) for f in state.retrieved_facts]
    sources += [(p, p["text"], p["text"][:500]) for p in state.retrieved_passages]
    citations: list[Citation] = []
    for sent in re.split(r"(?<=[.!?])\s+", state.draft_answer):
        nums = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", sent)
        nums = [n for n in nums if "." in n or (len(n) > 1 and not (len(n) == 4 and n.startswith("20")))]
        if not nums:
            continue
        for src, haystack, quote in sources:
            flat = haystack.replace(",", "")
            if any(n.replace(",", "") in flat for n in nums):
                citations.append(Citation(claim=sent.strip(), source_quote=quote, ticker=src.get("ticker", ""),
                                          fiscal_year=int(src.get("fiscal_year") or 0),
                                          fiscal_quarter=int(src.get("fiscal_quarter") or 0)))
                break
    state.citations = citations
    state.trajectory_length += 1
    return {"citations": state.citations, "trajectory_length": state.trajectory_length}


def verify_node(state: AgentState) -> dict[str, Any]:
    """Every numeric claim must trace back to fetched evidence.
    Sets `verifier_failures` to the claims that couldn't be verified."""
    evidence = _evidence(state)
    result = get_tool("verify_claim").func(claim=state.draft_answer, evidence=evidence)
    state.tool_calls.append(ToolCall(tool="verify_claim", arguments={"claim": state.draft_answer[:200]},
                                     result=result))
    state.verifier_failures = verify_text(state.draft_answer, evidence)
    state.verification_passes += 1
    state.trajectory_length += 1
    return {
        "tool_calls": state.tool_calls,
        "verification_passes": state.verification_passes,
        "verifier_failures": state.verifier_failures,
        "trajectory_length": state.trajectory_length,
    }


def respond_node(state: AgentState) -> dict[str, Any]:
    """Emit the final answer and terminate. Flags anything the verifier could not support."""
    answer = state.draft_answer
    if state.verifier_failures:
        answer += f"\n\n(Unverified figures: {', '.join(state.verifier_failures)})"
    state.final_answer = answer
    return {"final_answer": state.final_answer}


# --- Edge routers -----------------------------------------------------------

def route_from_verify(state: AgentState) -> str:
    """After verify: loop back to gather if there are failures and we're
    under the retry cap AND under the trajectory-length guardrail."""
    if (
        state.verifier_failures
        and state.verification_passes <= MAX_VERIFY_RETRIES
        and state.trajectory_length < MAX_TRAJECTORY_LENGTH
    ):
        return "gather"
    return "respond"


# --- Compiler ---------------------------------------------------------------

def build_graph():
    """Compile the LangGraph state machine. Returns a runnable graph."""
    if StateGraph is None:
        raise ImportError("Install the `agent` extra to get langgraph")

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("gather", gather_node)
    graph.add_node("reason", reason_node)
    graph.add_node("cite", cite_node)
    graph.add_node("verify", verify_node)
    graph.add_node("respond", respond_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "gather")
    graph.add_edge("gather", "reason")
    graph.add_edge("reason", "cite")
    graph.add_edge("cite", "verify")
    graph.add_conditional_edges("verify", route_from_verify, {
        "gather": "gather",
        "respond": "respond",
    })
    graph.add_edge("respond", END)
    return graph.compile()
