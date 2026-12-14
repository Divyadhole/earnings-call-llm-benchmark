"""Local file cache for transcripts + Tier-A ground truth.

Lets the benchmark run without Snowflake:
    data/transcripts/{TICKER}_{FY}_Q{Q}.json   — written by `earnings-bench fetch`
    data/ground_truth/{TICKER}_{FY}_Q{Q}.csv   — hand-reconciled Tier-A rows
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from earnings_bench.ingest.fmp import FetchedTranscript
from earnings_bench.reconciliation.tier_a import GROUND_TRUTH_DIR, load_reconciliation
from earnings_bench.schemas import ExtractionRecord, Period

TRANSCRIPTS_DIR = Path("data/transcripts")
_NAME_RE = re.compile(r"^(?P<ticker>[A-Z.\-]+)_(?P<fy>\d{4})_Q(?P<fq>[1-4])$")


def _stem(ticker: str, fy: int, fq: int) -> str:
    return f"{ticker}_{fy}_Q{fq}"


def save_transcript(t: FetchedTranscript, out_dir: Path = TRANSCRIPTS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_stem(t.ticker, t.fiscal_year, t.fiscal_quarter)}.json"
    path.write_text(
        json.dumps(
            {
                "ticker": t.ticker,
                "fiscal_year": t.fiscal_year,
                "fiscal_quarter": t.fiscal_quarter,
                "call_date": t.call_date.isoformat(),
                "raw_text": t.raw_text,
                "source": t.source,
            }
        )
    )
    return path


def iter_transcripts(src_dir: Path = TRANSCRIPTS_DIR) -> Iterator[tuple[str, int, int, str, date]]:
    """Yield (ticker, fy, fq, text, call_date) for every cached transcript."""
    for path in sorted(src_dir.glob("*.json")):
        d = json.loads(path.read_text())
        yield d["ticker"], int(d["fiscal_year"]), int(d["fiscal_quarter"]), d["raw_text"], date.fromisoformat(
            d["call_date"]
        )


def load_ground_truth(
    call_dates: dict[tuple[str, int, int], date],
    gt_dir: Path = GROUND_TRUTH_DIR,
) -> dict[tuple[str, int, int], ExtractionRecord]:
    """Load every Tier-A CSV that has a matching transcript (call_date comes from it)."""
    out: dict[tuple[str, int, int], ExtractionRecord] = {}
    for path in sorted(gt_dir.glob("*.csv")):
        m = _NAME_RE.match(path.stem)
        if not m:
            continue
        key = (m["ticker"], int(m["fy"]), int(m["fq"]))
        if key not in call_dates:
            continue
        period = Period(fiscal_year=key[1], fiscal_quarter=key[2])
        out[key] = load_reconciliation(path, key[0], period, call_dates[key])
    return out
