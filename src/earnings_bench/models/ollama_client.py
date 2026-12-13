"""Minimal client for a local Ollama server (no API key, no extra dependency).

    OLLAMA_HOST     default http://localhost:11434
    OLLAMA_NUM_CTX  context window in tokens, default 16384. Ollama's own
                    default (2-4k) would cut a ~12k-token transcript short.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_NUM_CTX = 16_384


def host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")


def num_ctx() -> int:
    return int(os.environ.get("OLLAMA_NUM_CTX", DEFAULT_NUM_CTX))


def strip_prefix(model_id: str) -> str:
    return model_id.split("/", 1)[1] if model_id.startswith("ollama/") else model_id


def is_running(timeout: float = 1.0) -> bool:
    try:
        return httpx.get(f"{host()}/api/version", timeout=timeout).status_code == 200
    except httpx.HTTPError:
        return False


@dataclass
class ChatResult:
    content: str
    input_tokens: int
    output_tokens: int
    tool_calls: list[Any] = field(default_factory=list)


def chat(
    model_id: str,
    messages: list[dict[str, Any]],
    *,
    json_mode: bool = False,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    timeout: float = 1800.0,
) -> ChatResult:
    payload: dict[str, Any] = {
        "model": strip_prefix(model_id),
        "messages": [_to_ollama(m) for m in messages],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": num_ctx(), "seed": 42},
    }
    if json_mode:
        payload["format"] = "json"
    if tools:
        payload["tools"] = tools
    resp = httpx.post(f"{host()}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    msg = data.get("message", {})
    calls = [
        SimpleNamespace(
            id=f"call_{i}",
            function=SimpleNamespace(name=c["function"]["name"],
                                     arguments=json.dumps(c["function"].get("arguments") or {})),
        )
        for i, c in enumerate(msg.get("tool_calls") or [])
    ]
    return ChatResult(
        content=msg.get("content", "") or "",
        input_tokens=int(data.get("prompt_eval_count") or 0),
        output_tokens=int(data.get("eval_count") or 0),
        tool_calls=calls,
    )


def _to_ollama(m: dict[str, Any]) -> dict[str, Any]:
    """Ollama wants tool-call arguments as objects, not JSON strings."""
    out = {"role": m["role"], "content": m.get("content") or ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [
            {"function": {"name": c["function"]["name"],
                          "arguments": json.loads(c["function"]["arguments"] or "{}")
                          if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]}}
            for c in m["tool_calls"]
        ]
    return out
