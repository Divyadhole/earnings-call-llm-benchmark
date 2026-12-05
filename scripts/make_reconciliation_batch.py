#!/usr/bin/env python
"""Emit blank Tier-A reconciliation CSVs for the W1 batch of 20 calls.

Usage:
    python scripts/make_reconciliation_batch.py                 # defaults to the W1 stratified pick
    python scripts/make_reconciliation_batch.py --year 2025 --quarter 3

Writes one CSV per (ticker, period) under data/ground_truth/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from earnings_bench.reconciliation.tier_a import make_reconciliation_template  # noqa: E402
from earnings_bench.schemas import Period  # noqa: E402

# Stratified W1 pick (documented in docs/reconciliation_guide.md).
# 6 Tech, 3 Financials, 2 Healthcare, 3 Consumer, 2 Energy, 2 Industrials, 2 Communication = 20
W1_TICKERS: list[str] = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMD",
    "JPM", "GS", "V",
    "UNH", "LLY",
    "AMZN", "WMT", "COST",
    "XOM", "CVX",
    "CAT", "BA",
    "NFLX", "DIS",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025, help="Fiscal year")
    parser.add_argument("--quarter", type=int, default=3, help="Fiscal quarter (1-4)")
    parser.add_argument("--tickers", nargs="*", default=W1_TICKERS,
                        help="Ticker list (defaults to the W1 batch of 20)")
    parser.add_argument("--out-dir", type=Path, default=Path("data/ground_truth"),
                        help="Output directory")
    args = parser.parse_args()

    period = Period(fiscal_year=args.year, fiscal_quarter=args.quarter)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    skipped: list[str] = []
    for ticker in args.tickers:
        ticker = ticker.upper()
        path = args.out_dir / f"{ticker}_{period.fiscal_year}_Q{period.fiscal_quarter}.csv"
        if path.exists():
            skipped.append(ticker)
            continue
        written.append(make_reconciliation_template(ticker, period, out_dir=args.out_dir))

    print(f"Period: {period}")
    print(f"Wrote {len(written)} templates to {args.out_dir}")
    for p in written:
        print(f"  + {p.name}")
    if skipped:
        print(f"Skipped {len(skipped)} (already exist): {', '.join(skipped)}")
    print(f"\nNext: fill in each CSV while reading the transcript + 10-Q.")
    print("     See docs/reconciliation_guide.md for the row rules.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
