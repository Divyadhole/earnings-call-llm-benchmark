"""Tests for the agent toolbelt."""

from __future__ import annotations

import pytest

from earnings_bench.agent.toolbelt import TOOLS, get_tool, tool_specs


def test_six_tools() -> None:
    assert len(TOOLS) == 6


def test_names_unique() -> None:
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names))


def test_specs_valid_shape() -> None:
    for s in tool_specs():
        assert s["type"] == "function"
        fn = s["function"]
        assert fn["name"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"


def test_get_tool() -> None:
    t = get_tool("search_transcripts")
    assert t.name == "search_transcripts"
    with pytest.raises(KeyError):
        get_tool("does_not_exist")
