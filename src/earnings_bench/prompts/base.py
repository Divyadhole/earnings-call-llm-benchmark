"""Shared prompt-strategy protocol."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

from pydantic import ValidationError

from earnings_bench.schemas import (
    ExtractionRecord,
    GuidanceRange,
    HeadlineNumber,
    ManagementCommentary,
    SegmentResult,
)

SYSTEM_PROMPT = """You extract structured financial facts from earnings call transcripts.

You MUST return a JSON object conforming to the ExtractionRecord schema:
- ticker (string, uppercase)
- period: {fiscal_year: int, fiscal_quarter: int}
- call_date (ISO date)
- headline_numbers: list of {metric, value, currency, unit, period, is_gaap, source_quote}
- guidance: list of {metric, low, high, point, currency, unit, target_period, hedge_phrases, source_quote}
- segments: list of {segment_name, metric, value, yoy_change_pct, direction, period, source_quote}
- commentary: list of {topic, sentiment (up|down|flat), speaker_role, source_quote}

Hard rules:
- Every row must have a source_quote that appears VERBATIM in the transcript.
- Do not fabricate numbers. If a value is not stated, omit the row.
- Numbers stay in the units stated on the call (billions, millions, absolute).
- GAAP vs non-GAAP: fill is_gaap only if the speaker says so.
"""


class PromptStrategy(ABC):
    """A strategy that turns a transcript into an LLM request."""

    name: str

    @abstractmethod
    def build_messages(self, transcript_text: str, ticker: str) -> list[dict[str, str]]:
        """Return the messages array for the chat completion request."""

    def parse(self, raw_json: str, ticker: str, call_date, period: dict | None = None) -> ExtractionRecord:
        """Parse the model's JSON leniently, row by row.

        Small models often get the envelope slightly wrong (missing call_date,
        a malformed row). We fill the envelope from what we already know and
        drop only the rows that fail validation, so one bad row doesn't zero
        out the whole extraction. Raises ValueError if the text isn't JSON.
        """
        data = _normalize(json.loads(_strip_fences(raw_json)))
        if not isinstance(data, dict):
            raise ValueError("model did not return a JSON object")
        rec_period = period or data.get("period") or {"fiscal_year": 2000, "fiscal_quarter": 1}
        if not isinstance(rec_period, dict):
            rec_period = {"fiscal_year": 2000, "fiscal_quarter": 1}
        rows: dict[str, list] = {}
        for key, model, period_key in _ROW_TYPES:
            kept = []
            for item in data.get(key) or []:
                if not isinstance(item, dict):
                    continue
                if period_key and not isinstance(item.get(period_key), dict):
                    item = {**item, period_key: rec_period}
                try:
                    kept.append(model.model_validate(item))
                except ValidationError:
                    continue
            rows[key] = kept
        return ExtractionRecord(ticker=ticker, period=rec_period, call_date=call_date, **rows)


_NUMERIC_KEYS = {"value", "low", "high", "point", "yoy_change_pct"}
_UNIT_ALIASES = {"billion": "billions", "bn": "billions", "b": "billions", "million": "millions", "mm": "millions",
                 "m": "millions", "thousand": "thousands", "k": "thousands", "": "absolute", "%": "absolute",
                 "percent": "absolute", "usd": "absolute", "$": "absolute", "dollars": "absolute"}
_UNIT_DIVISOR = {"billions": 10**9, "millions": 10**6, "thousands": 10**3}
_KEY_ALIASES = {"coyoy_change_pct": "yoy_change_pct", "yoy": "yoy_change_pct", "yoy_change": "yoy_change_pct",
                "segment": "segment_name", "headlines": "headline_numbers", "headline": "headline_numbers"}


def _normalize(obj):
    """Fix formatting only, never content: key case/aliases, '94,000' -> '94000', '46.5%' -> '46.5',
    'Billion' -> 'billions', '$' -> 'USD', and a raw dollar count paired with a unit word is scaled back."""
    if isinstance(obj, list):
        return [_normalize(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        key = _KEY_ALIASES.get(str(k).strip().lower().replace(" ", "_"), str(k).strip().lower().replace(" ", "_"))
        if key in _NUMERIC_KEYS and isinstance(v, str):
            v = v.replace(",", "").replace("$", "").replace("%", "").strip() or None
        elif key == "unit" and isinstance(v, str):
            v = _UNIT_ALIASES.get(v.strip().lower(), v.strip().lower())
        elif key == "currency" and isinstance(v, str):
            v = {"$": "USD", "usd": "USD", "us$": "USD"}.get(v.strip().lower(), v.strip().upper() or None)
            if v not in {"USD", "EUR", "GBP", "JPY", "CNY"}:
                v = None
        elif key == "direction" and isinstance(v, str):
            v = v.strip().lower() or None
        elif key == "sentiment" and isinstance(v, str):
            v = {"positive": "up", "negative": "down", "neutral": "flat"}.get(v.strip().lower(), v.strip().lower())
        out[key] = _normalize(v)
    div = _UNIT_DIVISOR.get(out.get("unit") or "")
    if div:
        quote = str(out.get("source_quote") or "").replace(",", "")
        for nk in ("value", "low", "high", "point"):
            try:
                n = float(out.get(nk))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if _is_raw_count(n, div, quote):
                out[nk] = f"{n / div:g}"
    for pk in ("period", "target_period"):
        if pk in out and not isinstance(out[pk], dict):
            del out[pk]
    return out


def _is_raw_count(n: float, div: int, quote: str) -> bool:
    """Did the model write a raw count ('94000000000') next to a unit word ('billions')?

    Only then is dividing a formatting fix. A large value can be legitimate
    (1,500 thousand subscribers), so when the quote is available it decides:
    rescale only if the quote has the scaled number and not the raw one.
    Without a quote, rescale only values of a million or more, which are
    almost never meant as "N thousands/millions/billions".
    """
    if n < div:
        return False
    scaled = f"{n / div:g}"
    raw = f"{n:.0f}" if n == int(n) else f"{n:g}"
    if quote:
        def has(x: str) -> bool:
            return bool(x) and re.search(rf"(?<![\d.]){re.escape(x)}(?![\d]|\.\d)", quote) is not None
        return has(scaled) and not has(raw)
    return n >= 1e6


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.rsplit("```", 1)[0]
    return t


_ROW_TYPES = (
    ("headline_numbers", HeadlineNumber, "period"),
    ("guidance", GuidanceRange, "target_period"),
    ("segments", SegmentResult, "period"),
    ("commentary", ManagementCommentary, None),
)
