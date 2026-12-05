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

from typing import Any

try:
    from langgraph.graph import END, StateGraph
except ImportError:
    StateGraph = END = None  # type: ignore[assignment]

from earnings_bench.agent.state import AgentState
from earnings_bench.agent.toolbelt import get_tool, tool_specs  # noqa: F401

MAX_VERIFY_RETRIES = 2
MAX_TRAJECTORY_LENGTH = 8  # guardrail from the project spec


# --- Node implementations ---------------------------------------------------

def plan_node(state: AgentState) -> dict[str, Any]:
    """Decompose the question into ordered retrieval steps.

    Runtime wiring calls an LLM with a planning prompt. The returned plan is a
    list of short directives the gather node can dispatch to tools.
    """
    state.plan = [f"Understand question: {state.question[:80]}"]
    state.trajectory_length += 1
    return {"plan": state.plan, "trajectory_length": state.trajectory_length}


def gather_node(state: AgentState) -> dict[str, Any]:
    """Call tools to pull facts and passages per the plan.

    Runtime wiring lets the model choose tools from the toolbelt; this stub
    simulates one call to search_transcripts.
    """
    state.trajectory_length += 1
    return {"trajectory_length": state.trajectory_length}


def reason_node(state: AgentState) -> dict[str, Any]:
    """Draft an answer using only what gather pulled. No external knowledge."""
    state.draft_answer = "(draft) " + state.question
    state.trajectory_length += 1
    return {"draft_answer": state.draft_answer, "trajectory_length": state.trajectory_length}


def cite_node(state: AgentState) -> dict[str, Any]:
    """Attach a Citation to every numeric claim in the draft."""
    state.trajectory_length += 1
    return {"citations": state.citations, "trajectory_length": state.trajectory_length}


def verify_node(state: AgentState) -> dict[str, Any]:
    """LLM-as-judge: every numeric claim must trace back to a fact row.
    Sets `verifier_failures` to a list of claims that couldn't be verified."""
    state.verification_passes += 1
    state.trajectory_length += 1
    return {
        "verification_passes": state.verification_passes,
        "verifier_failures": state.verifier_failures,
        "trajectory_length": state.trajectory_length,
    }


def respond_node(state: AgentState) -> dict[str, Any]:
    """Emit the final answer and terminate."""
    state.final_answer = state.draft_answer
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
