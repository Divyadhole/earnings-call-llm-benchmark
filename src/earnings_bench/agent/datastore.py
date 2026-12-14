"""Data backend for the agent's tools.

Reads the same local files the benchmark uses:
    data/transcripts/*.json      — cached transcripts (search + quotes)
    data/ground_truth/*.csv      — Tier-A fact rows (structured lookups)

Swap in Snowflake / Cortex Search later by giving the toolbelt a different
DataStore; the tools only depend on the methods below.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from earnings_bench.agent.rag import Chunk, chunk_transcript
from earnings_bench.ingest.local_store import TRANSCRIPTS_DIR, iter_transcripts
from earnings_bench.reconciliation.tier_a import GROUND_TRUTH_DIR

_PERIOD_RES = (
    re.compile(r"Q(?P<q>[1-4])\s*(?:FY)?\s*'?(?P<y>\d{2,4})", re.IGNORECASE),   # Q3 FY2025, Q3 2025, Q3'25
    re.compile(r"(?P<y>\d{4})\s*[-_ ]?Q(?P<q>[1-4])", re.IGNORECASE),           # 2025Q3, 2025_Q3
)
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = frozenset(
    ["the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "was", "were",
     "what", "how", "did", "does", "with", "by", "at", "as", "it", "its"]
)


def parse_period(text: str | None) -> tuple[int, int] | None:
    """'Q3 FY2025' / '2025Q3' / "Q3'25" -> (2025, 3)."""
    if not text:
        return None
    for rx in _PERIOD_RES:
        m = rx.search(text)
        if m:
            y = int(m["y"])
            return (2000 + y if y < 100 else y), int(m["q"])
    return None


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


@dataclass
class _IndexedChunk:
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    chunk: Chunk
    tf: Counter = field(default_factory=Counter)


@dataclass
class DataStore:
    transcripts_dir: Path = TRANSCRIPTS_DIR
    ground_truth_dir: Path = GROUND_TRUTH_DIR
    _facts: list[dict[str, Any]] | None = None
    _chunks: list[_IndexedChunk] | None = None
    _df: Counter | None = None

    # -- facts ---------------------------------------------------------------

    @property
    def facts(self) -> list[dict[str, Any]]:
        if self._facts is None:
            rows: list[dict[str, Any]] = []
            for path in sorted(self.ground_truth_dir.glob("*.csv")):
                with path.open(newline="") as f:
                    for r in csv.DictReader(f):
                        if not r.get("ticker") or not r.get("record_type"):
                            continue
                        r["ticker"] = r["ticker"].upper()
                        r["metric"] = r.get("metric_or_topic", "")
                        r["fiscal_year"] = int(r["fiscal_year"])
                        r["fiscal_quarter"] = int(r["fiscal_quarter"])
                        rows.append(r)
            self._facts = rows
        return self._facts

    def find_facts(
        self,
        ticker: str | None = None,
        period: tuple[int, int] | None = None,
        fact_type: str | None = None,
        metric: str | None = None,
    ) -> list[dict[str, Any]]:
        out = []
        for r in self.facts:
            if ticker and r["ticker"] != ticker.upper():
                continue
            if period and (r["fiscal_year"], r["fiscal_quarter"]) != period:
                continue
            if fact_type and r["record_type"] != fact_type:
                continue
            if metric and not _metric_matches(metric, r):
                continue
            out.append(r)
        return out

    # -- transcript search ---------------------------------------------------

    def _ensure_index(self) -> None:
        if self._chunks is not None:
            return
        chunks: list[_IndexedChunk] = []
        df: Counter = Counter()
        for ticker, fy, fq, text, _ in iter_transcripts(self.transcripts_dir):
            for c in chunk_transcript(text):
                tf = Counter(_tokens(c.text))
                df.update(tf.keys())
                chunks.append(_IndexedChunk(ticker, fy, fq, c, tf))
        self._chunks, self._df = chunks, df

    def search(
        self,
        query: str,
        ticker: str | None = None,
        period: tuple[int, int] | None = None,
        k: int = 5,
        section: str | None = None,
    ) -> list[dict[str, Any]]:
        """BM25-style lexical ranking over transcript chunks."""
        self._ensure_index()
        assert self._chunks is not None and self._df is not None
        q = _tokens(query)
        n = max(len(self._chunks), 1)
        avg_len = sum(sum(c.tf.values()) for c in self._chunks) / n if self._chunks else 1.0
        scored = []
        for ic in self._chunks:
            if ticker and ic.ticker != ticker.upper():
                continue
            if period and (ic.fiscal_year, ic.fiscal_quarter) != period:
                continue
            if section and ic.chunk.section != section:
                continue
            length = sum(ic.tf.values()) or 1
            s = 0.0
            for t in q:
                f = ic.tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                s += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * length / avg_len))
            if s > 0:
                scored.append((s, ic))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "ticker": ic.ticker,
                "fiscal_year": ic.fiscal_year,
                "fiscal_quarter": ic.fiscal_quarter,
                "speaker": ic.chunk.speaker,
                "section": ic.chunk.section,
                "text": ic.chunk.text,
                "score": round(s, 3),
            }
            for s, ic in scored[:k]
        ]


def _norm(text: str) -> str:
    return text.lower().replace("-", "_").replace(" ", "_")


def metric_key(row: dict[str, Any]) -> str:
    """The row's full metric name: 'services_revenue' for a segment row, 'net_income' for a headline."""
    have = _norm(row.get("metric") or "")
    seg = _norm(row.get("segment_name") or "")
    return f"{seg}_{have}" if seg else have


def metric_match_rank(metric: str, row: dict[str, Any]) -> int | None:
    """How well a row fits the requested metric: 0 exact, 1 whole-word part, 2 substring, None no match.

    'income' is only a part of 'net_income' and 'operating_income', so callers
    that need one series should keep the best-ranked metric_key, not any match.
    """
    want = _norm(metric)
    have = _norm(row.get("metric") or "")
    key = metric_key(row)
    if want in (have, key):
        return 0
    if re.search(rf"(^|_){re.escape(want)}(_|$)", key):
        return 1
    if want in key:
        return 2
    return None


def best_metric_rows(metric: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only rows of the single best-matching metric_key.

    Ties go to the shortest key ('revenue' over 'services_revenue'), then
    alphabetically, so the choice is deterministic.
    """
    ranked = [(metric_match_rank(metric, r), metric_key(r), r) for r in rows]
    ranked = [x for x in ranked if x[0] is not None]
    if not ranked:
        return []
    _, best_key, _ = min(ranked, key=lambda x: (x[0], len(x[1]), x[1]))
    return [r for _, k, r in ranked if k == best_key]


def _metric_matches(metric: str, row: dict[str, Any]) -> bool:
    return metric_match_rank(metric, row) is not None


@lru_cache(maxsize=1)
def default_store() -> DataStore:
    return DataStore()
