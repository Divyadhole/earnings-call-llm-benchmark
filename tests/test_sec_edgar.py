"""Unit tests for the SEC EDGAR client — pure logic only, no network."""

from __future__ import annotations

from earnings_bench.ingest.sec_edgar import SECEdgarClient


def test_filing_url_builds_correctly() -> None:
    url = SECEdgarClient._filing_url(
        cik="0000320193",
        accession="0000320193-25-000073",
        document="aapl-20250628.htm",
    )
    assert url == "https://www.sec.gov/Archives/edgar/data/320193/000032019325000073/aapl-20250628.htm"


def test_filing_url_handles_integer_padding() -> None:
    url = SECEdgarClient._filing_url(
        cik="0000019617",
        accession="0000019617-25-000001",
        document="jpm.htm",
    )
    # CIK leading zeros stripped from path
    assert "/data/19617/" in url
