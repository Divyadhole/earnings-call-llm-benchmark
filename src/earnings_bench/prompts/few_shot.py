"""Few-shot — 3 gold examples from a held-out call (never scored)."""

from __future__ import annotations

from earnings_bench.prompts.base import SYSTEM_PROMPT, PromptStrategy

# Held-out slice: Alphabet (GOOGL) Q3 2025. GOOGL has no Tier-A file and is
# never scored, so these examples cannot leak answers into the benchmark.
# Excerpts are verbatim from the call (" … " joins non-adjacent sentences);
# tests/test_prompts.py checks they parse and are grounded.
GOLD_EXAMPLES = [
    {
        "excerpt": (
            "Consolidated revenue reached $102.3 billion, a 16% year-over-year increase or 15% in constant "
            "currency. … Net income increased 33% to $35 billion, and earnings per share increased 35% to $2.87."
        ),
        "json": """{
  "ticker": "GOOGL",
  "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
  "call_date": "2025-10-29",
  "headline_numbers": [
    {"metric": "revenue", "value": "102.3", "currency": "USD", "unit": "billions", "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
     "source_quote": "Consolidated revenue reached $102.3 billion, a 16% year-over-year increase or 15% in constant currency."},
    {"metric": "net_income", "value": "35", "currency": "USD", "unit": "billions", "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
     "source_quote": "Net income increased 33% to $35 billion, and earnings per share increased 35% to $2.87."},
    {"metric": "eps_diluted", "value": "2.87", "currency": "USD", "unit": "absolute", "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
     "source_quote": "Net income increased 33% to $35 billion, and earnings per share increased 35% to $2.87."}
  ],
  "guidance": [], "segments": [], "commentary": []
}""",
    },
    {
        "excerpt": (
            "YouTube advertising revenues increased 15% to $10.3 billion driven by direct response advertising, "
            "followed by brand. Network advertising revenues of $7.4 billion were down 3%."
        ),
        "json": """{
  "ticker": "GOOGL",
  "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
  "call_date": "2025-10-29",
  "headline_numbers": [],
  "guidance": [],
  "segments": [
    {"segment_name": "YouTube advertising", "metric": "revenue", "value": "10.3", "yoy_change_pct": "15",
     "direction": "up", "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
     "source_quote": "YouTube advertising revenues increased 15% to $10.3 billion driven by direct response advertising, followed by brand."},
    {"segment_name": "Network advertising", "metric": "revenue", "value": "7.4", "yoy_change_pct": "-3",
     "direction": "down", "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
     "source_quote": "Network advertising revenues of $7.4 billion were down 3%."}
  ],
  "commentary": []
}""",
    },
    {
        "excerpt": (
            "We now expect CapEx to be in the range of $91 billion to $93 billion in 2025, up from our previous "
            "estimate of $85 billion, keeping in mind that the timing of cash payments can cause variability in "
            "the reported CapEx number."
        ),
        "json": """{
  "ticker": "GOOGL",
  "period": {"fiscal_year": 2025, "fiscal_quarter": 3},
  "call_date": "2025-10-29",
  "headline_numbers": [],
  "guidance": [
    {"metric": "capex", "low": "91", "high": "93", "currency": "USD", "unit": "billions",
     "target_period": {"fiscal_year": 2025, "fiscal_quarter": 4},
     "hedge_phrases": ["in the range of"],
     "source_quote": "We now expect CapEx to be in the range of $91 billion to $93 billion in 2025, up from our previous estimate of $85 billion, keeping in mind that the timing of cash payments can cause variability in the reported CapEx number."}
  ],
  "segments": [], "commentary": []
}""",
    },
]


class FewShotPrompt(PromptStrategy):
    name = "few_shot"

    def build_messages(self, transcript_text: str, ticker: str) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for ex in GOLD_EXAMPLES:
            msgs.append({"role": "user", "content": f"<transcript>\n{ex['excerpt']}\n</transcript>"})
            msgs.append({"role": "assistant", "content": ex["json"]})
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"Now extract all facts from this {ticker} earnings call transcript. "
                    "Return ONLY the JSON object.\n\n"
                    f"<transcript>\n{transcript_text}\n</transcript>"
                ),
            }
        )
        return msgs
