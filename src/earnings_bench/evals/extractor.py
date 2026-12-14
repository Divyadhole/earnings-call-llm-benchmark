"""Run one (model, prompt_strategy, transcript) → ExtractionRecord."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

try:
    from litellm import completion
except ImportError:
    completion = None  # type: ignore[assignment]

from earnings_bench.models.registry import ModelSpec, cost_usd
from earnings_bench.prompts.base import PromptStrategy
from earnings_bench.schemas import ExtractionRecord


@dataclass
class ExtractionResult:
    model_slug: str
    prompt_strategy: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    record: ExtractionRecord | None
    raw_response: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def run_extraction(
    model: ModelSpec,
    strategy: PromptStrategy,
    transcript_text: str,
    ticker: str,
    fiscal_year: int,
    fiscal_quarter: int,
    call_date: date,
) -> ExtractionResult:
    """Call one LLM once with one prompt strategy. Returns a typed result."""
    if completion is None and not model.is_local:
        raise ImportError("Install the `llm` extra to get litellm")

    messages = strategy.build_messages(transcript_text, ticker)
    start = time.perf_counter()
    error: str | None = None
    record: ExtractionRecord | None = None
    raw: str = ""
    in_tok = out_tok = 0

    try:
        if model.is_local:
            from earnings_bench.models import ollama_client

            if strategy.name == "tool_augmented":
                raw, in_tok, out_tok = _run_tool_loop(model, strategy, messages, transcript_text)
            else:
                out = ollama_client.chat(model.id, messages, json_mode=True, max_ctx=_max_ctx(model))
                raw, in_tok, out_tok = out.content, out.input_tokens, out.output_tokens
        elif strategy.name == "tool_augmented":
            # The hosted path has no tool loop yet; without one the model would see
            # neither the transcript nor a tool and could only invent figures.
            raise NotImplementedError("tool_augmented is only implemented for local (Ollama) models")
        else:
            resp = completion(
                model=model.id,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.0,
            )
            raw = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            if usage:
                in_tok = usage.prompt_tokens
                out_tok = usage.completion_tokens
        record = strategy.parse(raw, ticker, call_date,
                                {"fiscal_year": fiscal_year, "fiscal_quarter": fiscal_quarter})
    except Exception as e:  # noqa: BLE001 — surface any model/parse error
        error = f"{type(e).__name__}: {e}"

    latency_ms = (time.perf_counter() - start) * 1000.0
    return ExtractionResult(
        model_slug=model.display_name,
        prompt_strategy=strategy.name,
        ticker=ticker,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        record=record,
        raw_response=raw,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost_usd(model, in_tok, out_tok),
        latency_ms=latency_ms,
        error=error,
    )


MAX_TOOL_ROUNDS = 6
LOCAL_CTX_CAP = 32_768  # keeps a 7B model's KV cache within a 16 GB laptop


def _max_ctx(model: ModelSpec) -> int:
    return min(model.context_window, LOCAL_CTX_CAP)


def _call_tool(transcript_text: str, call: Any) -> str:
    """Run one retrieve_passage call. Bad arguments become an error message for the
    model, not an exception that would throw away the whole extraction."""
    import json

    from earnings_bench.prompts.tool_augmented import retrieve_passage

    try:
        args = json.loads(call.function.arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        if call.function.name != "retrieve_passage":
            raise ValueError(f"unknown tool {call.function.name!r}; use retrieve_passage")
        hits = retrieve_passage(transcript_text, str(args.get("query") or ""), args.get("max_results", 3))
    except Exception as e:  # noqa: BLE001 — report back to the model and keep going
        return f"Tool error: {type(e).__name__}: {e}"
    return "\n\n".join(hits) or "No matching passage."


def _run_tool_loop(
    model: ModelSpec, strategy: PromptStrategy, messages: list[dict], transcript_text: str
) -> tuple[str, int, int]:
    """Let a local model call retrieve_passage, then ask for the final JSON.

    The model never sees the whole transcript: only what it retrieves.
    """
    from earnings_bench.models import ollama_client
    from earnings_bench.prompts.tool_augmented import retrieve_passage

    max_ctx = _max_ctx(model)
    msgs: list[dict] = list(messages)
    in_tok = out_tok = 0
    for _ in range(MAX_TOOL_ROUNDS if model.supports_tools else 0):
        out = ollama_client.chat(model.id, msgs, tools=strategy.tools(),  # type: ignore[attr-defined]
                                 max_ctx=max_ctx)
        in_tok += out.input_tokens
        out_tok += out.output_tokens
        if not out.tool_calls:
            break
        msgs.append({"role": "assistant", "content": out.content, "tool_calls": [
            {"function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in out.tool_calls]})
        for c in out.tool_calls:
            msgs.append({"role": "tool", "content": _call_tool(transcript_text, c)})
    if not model.supports_tools:
        # No tool calling: retrieve once per section of the schema instead.
        hits = []
        for q in ("revenue net income earnings per share", "segment revenue growth",
                  "guidance outlook expect next quarter"):
            hits += [h for h in retrieve_passage(transcript_text, q, 3) if h not in hits]
        msgs.append({"role": "user", "content": "Retrieved passages:\n\n" + "\n\n".join(hits)})
    msgs.append({"role": "user", "content": "Now return the final JSON object only, using only "
                                            "figures from the retrieved passages."})
    out = ollama_client.chat(model.id, msgs, json_mode=True, max_ctx=max_ctx)
    return out.content, in_tok + out.input_tokens, out_tok + out.output_tokens
