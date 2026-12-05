"""Tests for the agent state dataclass + verifier claim extraction."""

from __future__ import annotations

from earnings_bench.agent.state import AgentState
from earnings_bench.agent.verifier import claim_is_supported, extract_numeric_claims


def test_agent_state_defaults() -> None:
    s = AgentState(question="What was AAPL revenue?")
    assert s.question == "What was AAPL revenue?"
    assert s.plan == []
    assert s.tool_calls == []
    assert s.citations == []
    assert s.verification_passes == 0
    assert s.trajectory_length == 0


def test_extract_numeric_claims_simple() -> None:
    text = "Revenue was $94.9 billion, up 6% YoY."
    claims = extract_numeric_claims(text)
    assert len(claims) >= 1
    # One of them should capture 94.9
    assert any("94.9" in c.value_text for c in claims)


def test_claim_is_supported() -> None:
    claims = extract_numeric_claims("Services grew to $25.0 billion")
    evidence = ["Services revenue grew 14% to $25.0 billion"]
    assert any(claim_is_supported(c, evidence) for c in claims)


def test_claim_not_supported() -> None:
    claims = extract_numeric_claims("Revenue was $200 billion")
    evidence = ["Revenue was $94.9 billion"]
    # The wrong number should NOT be marked supported
    assert not any(claim_is_supported(c, evidence) for c in claims)
