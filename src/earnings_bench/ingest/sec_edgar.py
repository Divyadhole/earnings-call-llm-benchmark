"""SEC EDGAR 10-Q / 10-K fetcher — free, no API key required.

Use this to cross-check the headline numbers on every Tier-A reconciliation
against the official filing. The hand-reconciliation guide requires that
headline numbers match the 10-Q press release; this client is how we pull
the press release.

Note: SEC EDGAR does NOT host earnings-call transcripts (those are produced
by third parties like FMP). This client is for filings only.

Docs: https://www.sec.gov/edgar/sec-api-documentation
Rate limit: 10 requests/second. The client throttles automatically.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

# SEC requires a descriptive User-Agent with contact info.
USER_AGENT = "earnings-call-llm-benchmark research (Divyadhole on GitHub)"
BASE = "https://data.sec.gov"
SUBMISSIONS = f"{BASE}/submissions"


@dataclass(frozen=True)
class Filing:
    cik: str
    ticker: str
    form: str            # "10-Q" | "10-K" | "8-K"
    filing_date: date
    accession_number: str
    primary_document: str
    url: str


class SECEdgarClient:
    """Thin wrapper around SEC EDGAR's submissions + document endpoints."""

    MIN_REQUEST_INTERVAL_SEC = 0.11  # ~9 req/sec, under the 10 req/sec limit

    def __init__(self, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
            follow_redirects=True,
        )
        self._last_request_ts = 0.0

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> SECEdgarClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.MIN_REQUEST_INTERVAL_SEC:
            time.sleep(self.MIN_REQUEST_INTERVAL_SEC - elapsed)
        self._last_request_ts = time.monotonic()

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30), reraise=True)
    def list_filings(self, cik: str, forms: tuple[str, ...] = ("10-Q", "10-K")) -> list[Filing]:
        """Return all recent filings of the given form types for one CIK."""
        self._throttle()
        padded = cik.zfill(10)
        resp = self._client.get(f"{SUBMISSIONS}/CIK{padded}.json")
        resp.raise_for_status()
        data = resp.json()
        ticker = (data.get("tickers") or [""])[0]
        recent = data.get("filings", {}).get("recent", {})
        out: list[Filing] = []
        for i, form in enumerate(recent.get("form", [])):
            if form not in forms:
                continue
            accession = recent["accessionNumber"][i]
            out.append(
                Filing(
                    cik=padded,
                    ticker=ticker,
                    form=form,
                    filing_date=date.fromisoformat(recent["filingDate"][i]),
                    accession_number=accession,
                    primary_document=recent["primaryDocument"][i],
                    url=self._filing_url(padded, accession, recent["primaryDocument"][i]),
                )
            )
        return out

    @staticmethod
    def _filing_url(cik: str, accession: str, document: str) -> str:
        clean_acc = accession.replace("-", "")
        return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{clean_acc}/{document}"

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=30), reraise=True)
    def fetch_filing(self, filing: Filing) -> str:
        """Fetch the raw HTML/text of a filing. Use for cross-checking Tier-A."""
        self._throttle()
        resp = self._client.get(filing.url)
        resp.raise_for_status()
        return resp.text

    def latest_filing(
        self, cik: str, form: str = "10-Q", before: date | None = None
    ) -> Filing | None:
        """Return the most recent filing of `form` type, optionally on or before a date."""
        filings = self.list_filings(cik, forms=(form,))
        if before:
            filings = [f for f in filings if f.filing_date <= before]
        return filings[0] if filings else None
