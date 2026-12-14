"""Alpha Vantage earnings-call transcripts (free key, ~25 requests/day).

    https://www.alphavantage.co/query?function=EARNINGS_CALL_TRANSCRIPT&symbol=AAPL&quarter=2025Q3

The `quarter` parameter is the company's *fiscal* quarter. Alpha Vantage does
not return the call date, so it is looked up from Yahoo Finance earnings dates:
the first earnings date 0–75 days after the fiscal quarter's end.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

import earnings_bench.config  # noqa: F401  (side effect: loads .env)
from earnings_bench.ingest.fmp import FetchedTranscript

BASE_URL = "https://www.alphavantage.co/query"


class AlphaVantageError(RuntimeError):
    pass


def segments_to_text(segments: list[dict[str, Any]]) -> str:
    """'Speaker: content' paragraphs — the shape rag.chunk_transcript expects."""
    return "\n\n".join(f"{s.get('speaker', 'Unknown')}: {str(s.get('content', '')).strip()}" for s in segments)


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    return date(d.year + y, m + 1, 1)


def quarter_end(fiscal_year: int, fiscal_quarter: int, fy_end_month: int) -> date:
    """Approximate last month-start of a fiscal quarter, given the fiscal-year-end month.

    Convention: a fiscal year is named for the calendar year it ends in
    (Apple FY2025 ends Sep 2025; NVIDIA FY2026 ends Jan 2026).
    """
    fy_end = date(fiscal_year, fy_end_month, 1)
    return _add_months(fy_end, -3 * (4 - fiscal_quarter))


def lookup_call_date(ticker: str, fiscal_year: int, fiscal_quarter: int) -> date | None:
    try:
        import yfinance as yf
    except ImportError:
        return None
    t = yf.Ticker(ticker)
    fye_ts = (t.info or {}).get("lastFiscalYearEnd")
    fy_end_month = datetime.utcfromtimestamp(fye_ts).month if fye_ts else 12
    q_end = quarter_end(fiscal_year, fiscal_quarter, fy_end_month)
    try:
        dates = sorted(ts.date() for ts in t.get_earnings_dates(limit=40).index)
    except Exception:
        return None
    for d in dates:
        if q_end <= d <= q_end + timedelta(days=105):  # month-start approximation + 75-day window
            return d
    return None


class AlphaVantageClient:
    def __init__(self, api_key: str | None = None, timeout: float = 60.0) -> None:
        key = api_key or os.environ.get("ALPHA_VANTAGE_API_KEY")
        if not key:
            raise AlphaVantageError("Set ALPHA_VANTAGE_API_KEY in .env")
        self._key = key
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> AlphaVantageClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20), reraise=True)
    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.get(BASE_URL, params={**params, "apikey": self._key})
        resp.raise_for_status()
        return resp.json()

    def fetch_transcript(self, ticker: str, fiscal_year: int, fiscal_quarter: int) -> FetchedTranscript | None:
        data = self._get({"function": "EARNINGS_CALL_TRANSCRIPT", "symbol": ticker.upper(),
                          "quarter": f"{fiscal_year}Q{fiscal_quarter}"})
        for k in ("Note", "Information", "Error Message"):
            if k in data:  # rate limit / bad key / bad symbol — never echo the key
                raise AlphaVantageError(f"{k}: {str(data[k])[:200]}")
        segments = data.get("transcript") or []
        if not segments:
            return None
        call_date = lookup_call_date(ticker, fiscal_year, fiscal_quarter)
        if call_date is None:
            raise AlphaVantageError(f"Could not determine call date for {ticker} FY{fiscal_year} Q{fiscal_quarter}")
        return FetchedTranscript(
            ticker=ticker.upper(),
            fiscal_year=fiscal_year,
            fiscal_quarter=fiscal_quarter,
            call_date=call_date,
            raw_text=segments_to_text(segments),
            source="alphavantage",
        )
