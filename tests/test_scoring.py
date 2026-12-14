"""Tests for the scoring module — accuracy, hallucination rate, bootstrap CIs."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from earnings_bench.evals.scoring import score_extraction
from earnings_bench.schemas import (
    Currency,
    Direction,
    ExtractionRecord,
    HeadlineNumber,
    ManagementCommentary,
    Period,
    SegmentResult,
    Unit,
)


def _make_record(n_headline: int, n_segments: int) -> ExtractionRecord:
    period = Period(fiscal_year=2025, fiscal_quarter=3)
    return ExtractionRecord(
        ticker="AAPL",
        period=period,
        call_date=date(2025, 10, 30),
        headline_numbers=[
            HeadlineNumber(
                metric=f"metric_{i}",
                value=Decimal(str(10 + i)),
                currency=Currency.USD,
                unit=Unit.BILLIONS,
                period=period,
                source_quote=f"Quote for metric_{i}",
            )
            for i in range(n_headline)
        ],
        segments=[
            SegmentResult(
                segment_name=f"Seg{i}",
                metric="revenue",
                value=Decimal("5"),
                yoy_change_pct=Decimal("10"),
                direction=Direction.UP,
                period=period,
                source_quote=f"Segment {i} quote",
            )
            for i in range(n_segments)
        ],
        commentary=[
            ManagementCommentary(
                topic="ai",
                sentiment=Direction.UP,
                source_quote="We are bullish on AI",
            )
        ],
    )


def test_perfect_match() -> None:
    gt = _make_record(3, 2)
    pred = _make_record(3, 2)
    result = score_extraction(pred, gt, total_cost_usd=0.10)
    assert result.n_correct == result.n_ground_truth
    assert result.accuracy == 1.0
    assert result.hallucination_rate == 0.0


def test_partial_match() -> None:
    gt = _make_record(3, 2)
    pred = _make_record(2, 2)  # missing one headline
    result = score_extraction(pred, gt, total_cost_usd=0.10)
    assert result.n_correct == result.n_ground_truth - 1
    assert 0.5 < result.accuracy < 1.0


def test_hallucination() -> None:
    gt = _make_record(2, 1)
    pred = _make_record(4, 1)  # 2 extra fabricated headlines
    result = score_extraction(pred, gt, total_cost_usd=0.10)
    assert result.hallucination_rate > 0.0


def test_no_prediction() -> None:
    gt = _make_record(3, 2)
    result = score_extraction(None, gt, total_cost_usd=0.0)
    assert result.n_predicted == 0
    assert result.accuracy == 0.0
    assert result.hallucination_rate == 0.0
    assert result.cost_per_correct == float("inf")


def test_ci_bounds_reasonable() -> None:
    gt = _make_record(5, 3)
    pred = _make_record(4, 3)
    result = score_extraction(pred, gt, total_cost_usd=0.1, bootstrap_n=200)
    lo, hi = result.accuracy_ci
    assert 0.0 <= lo <= result.accuracy <= hi <= 1.0


# --- Content-based matching over the real AAPL Tier-A file -------------------

def _aapl_gt():
    import json
    from pathlib import Path

    from earnings_bench.reconciliation.tier_a import load_reconciliation

    p = Path("data/ground_truth/AAPL_2025_Q3.csv")
    t = json.loads(Path("data/transcripts/AAPL_2025_Q3.json").read_text()) if Path(
        "data/transcripts/AAPL_2025_Q3.json").exists() else None
    return load_reconciliation(p, "AAPL", Period(fiscal_year=2025, fiscal_quarter=3), date(2025, 7, 31)), t


def test_rephrased_metric_and_unit_still_match() -> None:
    gt, _ = _aapl_gt()
    period = gt.period
    pred = ExtractionRecord(
        ticker="AAPL", period=period, call_date=gt.call_date,
        headline_numbers=[
            HeadlineNumber(metric="total_revenue", value=Decimal("94000"), currency=Currency.USD,
                           unit=Unit.MILLIONS, period=period, source_quote="different wording"),
            HeadlineNumber(metric="diluted EPS", value=Decimal("1.57"), period=period, source_quote="x"),
        ],
    )
    r = score_extraction(pred, gt, total_cost_usd=0.01)
    assert r.n_correct == 2
    assert r.unmatched_rate == 0.0


def test_fabricated_number_detected_with_transcript() -> None:
    import pytest

    gt, t = _aapl_gt()
    if t is None:
        pytest.skip("transcript cache not present (it is gitignored)")
    period = gt.period
    pred = ExtractionRecord(
        ticker="AAPL", period=period, call_date=gt.call_date,
        headline_numbers=[
            HeadlineNumber(metric="revenue", value=Decimal("94"), unit=Unit.BILLIONS, period=period, source_quote="a"),
            HeadlineNumber(metric="revenue", value=Decimal("97.3"), unit=Unit.BILLIONS, period=period,
                           source_quote="b"),
        ],
    )
    r = score_extraction(pred, gt, total_cost_usd=0.01, transcript_text=t["raw_text"])
    assert r.n_correct == 1
    assert r.hallucination_rate == 0.5
