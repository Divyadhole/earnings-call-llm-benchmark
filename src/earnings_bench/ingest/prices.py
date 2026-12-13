"""Stock price fetcher + next-day return label builder.

Powers the Model 1 price-direction classifier (W3): fetches daily OHLC for a
ticker and computes the next-trading-day return after each earnings-call date.
Uses yfinance — free, no API key.

Label definitions:
    up    — return > +FLAT_THRESHOLD
    down  — return < -FLAT_THRESHOLD
    flat  — abs(return) <= FLAT_THRESHOLD   (default: 0.5%)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    yf = None  # type: ignore[assignment]

FLAT_THRESHOLD = 0.005  # 50 bps


@dataclass
class PriceReturn:
    ticker: str
    event_date: date      # typically the earnings-call date
    next_close_date: date
    event_close: float
    next_close: float
    return_pct: float
    direction_label: str  # "up" | "down" | "flat"


def classify_return(return_pct: float, flat_threshold: float = FLAT_THRESHOLD) -> str:
    """Bucket a decimal return (e.g. 0.023 for +2.3%) into up/down/flat."""
    if return_pct > flat_threshold:
        return "up"
    if return_pct < -flat_threshold:
        return "down"
    return "flat"


def fetch_daily_ohlc(
    ticker: str,
    start: date,
    end: date,
) -> pd.DataFrame:
    """Download daily OHLC for one ticker. Returns a DataFrame indexed by date."""
    if yf is None:
        raise ImportError("Install yfinance: pip install yfinance")
    t = yf.Ticker(ticker)
    df = t.history(start=start.isoformat(), end=end.isoformat(), auto_adjust=False)
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.index = pd.to_datetime(df.index).date
    return df[["Open", "High", "Low", "Close", "Volume"]]


def next_trading_day_return(
    prices: pd.DataFrame,
    event_date: date,
) -> tuple[date | None, float | None, float | None]:
    """Find the (next_date, event_close, next_close) relative to event_date.

    Assumes `prices` is indexed by trading-day date (as from fetch_daily_ohlc).
    `event_date` may be a non-trading day (e.g. an earnings call after market
    close) — in that case we use the closest prior trading day as the baseline.
    """
    if prices.empty:
        return None, None, None
    before = prices[prices.index <= event_date]
    after = prices[prices.index > event_date]
    if before.empty or after.empty:
        return None, None, None
    event_close = float(before["Close"].iloc[-1])
    next_date = after.index[0]
    next_close = float(after["Close"].iloc[0])
    return next_date, event_close, next_close


def build_price_labels(
    events: pd.DataFrame,
    price_window_days: int = 7,
) -> pd.DataFrame:
    """Build price-direction labels for a batch of (ticker, event_date) rows.

    `events` must have columns: ticker, event_date (ISO date string or date).
    Returns one PriceReturn-shaped row per input event (missing-data rows dropped).
    """
    out: list[PriceReturn] = []
    for ticker, group in events.groupby("ticker"):
        dates = pd.to_datetime(group["event_date"]).dt.date.tolist()
        if not dates:
            continue
        start = min(dates) - timedelta(days=price_window_days)
        end = max(dates) + timedelta(days=price_window_days)
        prices = fetch_daily_ohlc(ticker, start, end)
        if prices.empty:
            continue
        for ev in dates:
            next_date, ev_close, nx_close = next_trading_day_return(prices, ev)
            if next_date is None or ev_close is None or nx_close is None:
                continue
            ret = (nx_close - ev_close) / ev_close
            out.append(
                PriceReturn(
                    ticker=ticker,
                    event_date=ev,
                    next_close_date=next_date,
                    event_close=ev_close,
                    next_close=nx_close,
                    return_pct=ret,
                    direction_label=classify_return(ret),
                )
            )
    return pd.DataFrame([r.__dict__ for r in out])
