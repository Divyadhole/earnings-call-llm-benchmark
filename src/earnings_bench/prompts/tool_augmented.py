"""Tool-augmented — the model can call retrieve_passage(topic) during extraction.

This strategy swaps the full transcript in the prompt for a smaller 10-Q excerpt,
then lets the model call a retrieval tool to pull transcript passages on demand.
Hypothesis H3: this cuts hallucination rate by >50% vs zero-shot.
"""

from __future__ import annotations

from earnings_bench.prompts.base import SYSTEM_PROMPT, PromptStrategy

TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "retrieve_passage",
        "description": "Retrieve a transcript passage relevant to a topic or metric.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Topic or metric to search for"},
                "max_results": {"type": "integer", "default": 3},
            },
            "required": ["query"],
        },
    },
}


class ToolAugmentedPrompt(PromptStrategy):
    name = "tool_augmented"

    def build_messages(self, transcript_text: str, ticker: str) -> list[dict[str, str]]:
        # The runner handles tool calls in a loop; this just seeds the conversation.
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Extract financial facts from the {ticker} earnings call. "
                    "You have access to a `retrieve_passage` tool — call it to pull "
                    "transcript snippets by topic. Return the final JSON object only."
                ),
            },
        ]

    @staticmethod
    def tools() -> list[dict]:
        return [TOOL_SPEC]


def retrieve_passage(transcript_text: str, query: str, max_results: int = 3) -> list[str]:
    """BM25 over this transcript's chunks; the tool the model calls."""
    import math
    from collections import Counter

    from earnings_bench.agent.datastore import _tokens
    from earnings_bench.agent.rag import chunk_transcript

    chunks = chunk_transcript(transcript_text)
    if not chunks:
        return []
    tfs = [Counter(_tokens(c.text)) for c in chunks]
    df: Counter[str] = Counter()
    for tf in tfs:
        df.update(tf.keys())
    n = len(chunks)
    avg = sum(sum(tf.values()) for tf in tfs) / n or 1.0
    q = _tokens(query)
    scored = []
    for c, tf in zip(chunks, tfs, strict=True):
        length = sum(tf.values()) or 1
        s = 0.0
        for t in q:
            f = tf.get(t, 0)
            if f:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * length / avg))
        if s > 0:
            scored.append((s, c.position, c.text))
    scored.sort(key=lambda x: (-x[0], x[1]))
    try:
        k = int(float(max_results))
    except (TypeError, ValueError):
        k = 3
    k = max(3, min(k, 6))
    return [text for _, _, text in scored[:k]]
