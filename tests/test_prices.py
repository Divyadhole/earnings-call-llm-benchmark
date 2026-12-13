"""Tests for the price-return label builder (no network)."""

from __future__ import annotations

from datetime import date

import pandas as pd

from earnings_bench.ingest.prices import (
    FLAT_THRESHOLD,
    classify_return,
    next_trading_day_return,
)


def test_classify_up_down_flat() -> None:
    assert classify_return(0.02) == "up"
    assert classify_return(-0.02) == "down"
    assert classify_return(0.001) == "flat"
    assert classify_return(FLAT_THRESHOLD) == "flat"
    assert classify_return(FLAT_THRESHOLD + 0.001) == "up"


def _mock_prices() -> pd.DataFrame:
    idx = [date(2025, 10, 28), date(2025, 10, 29), date(2025, 10, 30), date(2025, 10, 31)]
    return pd.DataFrame(
        {"Close": [220.0, 222.0, 225.0, 230.0]},
        index=idx,
    )


def test_next_trading_day_return_after_close_event() -> None:
    # Call on Oct 30 after close → baseline = Oct 30, next = Oct 31
    nd, ev_close, nx_close = next_trading_day_return(_mock_prices(), date(2025, 10, 30))
    assert nd == date(2025, 10, 31)
    assert ev_close == 225.0
    assert nx_close == 230.0


def test_next_trading_day_return_on_weekend() -> None:
    # Event Saturday Nov 1: baseline is the prior trading day (Oct 31), no next.
    # Our mock ends Oct 31, so there's no "after" row → returns None.
    nd, ev_close, nx_close = next_trading_day_return(
        _mock_prices(), date(2025, 11, 1)
    )
    assert ev_close is None
    assert nx_close is None


def test_next_trading_day_return_before_coverage() -> None:
    # Event before our earliest row → nothing to use as baseline
    nd, ev_close, nx_close = next_trading_day_return(
        _mock_prices(), date(2025, 10, 20)
    )
    assert nd is None
    assert ev_close is None
