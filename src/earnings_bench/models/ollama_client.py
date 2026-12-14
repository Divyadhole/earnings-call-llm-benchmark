"""Minimal client for a local Ollama server (no API key, no extra dependency).

    OLLAMA_HOST     default http://localhost:11434
    OLLAMA_NUM_CTX  fixed context window in tokens. Unset (the default), each
                    call gets a window sized to its prompt plus the output
                    budget, so a long prompt never squeezes out the answer.
                    Ollama's own default (2-4k) would cut a transcript short.

The context window holds the prompt *and* the answer. A call whose prompt plus
output budget doesn't fit raises ContextOverflowError instead of letting Ollama
silently drop the start of the prompt. Output is capped at `num_predict`
tokens; hitting the cap raises OutputTruncatedError rather than returning cut-off
JSON after a long runaway generation.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx

DEFAULT_HOST = "http://localhost:11434"
MIN_NUM_CTX = 8_192
DEFAULT_MAX_CTX = 32_768
DEFAULT_NUM_PREDICT = 6_144  # longest successful extraction so far was ~5.6k tokens
CHARS_PER_TOKEN = 3.0  # conservative: English prose is ~4 chars/token


class ContextOverflowError(RuntimeError):
    """Prompt + output budget exceeds the model's context window."""


class OutputTruncatedError(RuntimeError):
    """The model hit the output-token cap before finishing."""


def host() -> str:
    return os.environ.get("OLLAMA_HOST", DEFAULT_HOST).rstrip("/")


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    chars = sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) for m in messages)
    return int(chars / CHARS_PER_TOKEN) + 64 * len(messages)


def num_ctx(prompt_tokens: int = 0, num_predict: int = DEFAULT_NUM_PREDICT,
            max_ctx: int = DEFAULT_MAX_CTX) -> int:
    """Context window for one call: OLLAMA_NUM_CTX if set, else prompt + output budget rounded up."""
    if os.environ.get("OLLAMA_NUM_CTX"):
        return int(os.environ["OLLAMA_NUM_CTX"])
    need = prompt_tokens + num_predict
    ctx = max(MIN_NUM_CTX, -(-need // 4096) * 4096)
    if need > max_ctx:
        raise ContextOverflowError(f"prompt (~{prompt_tokens} tokens) + output budget ({num_predict}) "
                              f"exceeds the {max_ctx}-token context window")
    return min(ctx, max_ctx)


def strip_prefix(model_id: str) -> str:
    return model_id.split("/", 1)[1] if model_id.startswith("ollama/") else model_id


def has_model(model_id: str, timeout: float = 2.0) -> bool:
    """Is this model pulled on the local server? ('qwen2.5:3b' also matches 'qwen2.5:3b-instruct'.)"""
    name = strip_prefix(model_id)
    try:
        tags = httpx.get(f"{host()}/api/tags", timeout=timeout).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return False
    names = {t.get("name", "") for t in tags} | {t.get("model", "") for t in tags}
    want = name if ":" in name else f"{name}:latest"
    return want in names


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
    num_predict: int = DEFAULT_NUM_PREDICT,
    max_ctx: int = DEFAULT_MAX_CTX,
) -> ChatResult:
    ctx = num_ctx(estimate_tokens(messages) + (500 if tools else 0), num_predict, max_ctx)
    payload: dict[str, Any] = {
        "model": strip_prefix(model_id),
        "messages": [_to_ollama(m) for m in messages],
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": ctx, "num_predict": num_predict, "seed": 42},
    }
    if json_mode:
        payload["format"] = "json"
    if tools:
        payload["tools"] = tools
    resp = httpx.post(f"{host()}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    prompt_tokens = int(data.get("prompt_eval_count") or 0)
    if prompt_tokens >= ctx - 16:  # Ollama truncated the prompt to fit
        raise ContextOverflowError(f"prompt filled the {ctx}-token context window and was truncated")
    if data.get("done_reason") == "length":
        raise OutputTruncatedError(f"answer cut off: output cap {num_predict}, context {ctx}, prompt {prompt_tokens}")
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
        input_tokens=prompt_tokens,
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
