"""Snowflake Cortex Search — production backing for the search_transcripts tool.

The agent toolbelt's search_transcripts function is wired to this in production.
Dev/testing uses the in-memory cosine_topk path from agent/rag.py; production
delegates to Snowflake Cortex Search, which runs server-side over a VECTOR column
and keeps the embeddings near the data.

Docs: https://docs.snowflake.com/en/user-guide/snowflake-cortex/cortex-search/
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from earnings_bench.config import SnowflakeConfig
from earnings_bench.ingest.snowflake_io import get_connection


@dataclass(frozen=True)
class CortexHit:
    chunk_id: str
    text: str
    ticker: str
    fiscal_year: int
    fiscal_quarter: int
    speaker: str | None
    section: str | None
    score: float


CREATE_SERVICE_SQL = """
CREATE CORTEX SEARCH SERVICE IF NOT EXISTS {service}
    ON text
    ATTRIBUTES ticker, fiscal_year, fiscal_quarter, speaker, section
    WAREHOUSE = {warehouse}
    TARGET_LAG = '24 hours'
    AS (
        SELECT
            chunk_id,
            text,
            ticker,
            fiscal_year,
            fiscal_quarter,
            speaker,
            section
        FROM {source_table}
    );
"""


def ensure_service(
    service_name: str,
    source_table: str,
    config: SnowflakeConfig | None = None,
) -> None:
    """CREATE the Cortex Search service if it doesn't exist. Idempotent."""
    cfg = config or SnowflakeConfig.from_env()
    sql = CREATE_SERVICE_SQL.format(
        service=service_name,
        warehouse=cfg.warehouse,
        source_table=source_table,
    )
    with get_connection(cfg) as conn:
        cur = conn.cursor()
        try:
            cur.execute(sql)
        finally:
            cur.close()


def search(
    service_name: str,
    query: str,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    fiscal_quarter: int | None = None,
    k: int = 5,
    config: SnowflakeConfig | None = None,
) -> list[CortexHit]:
    """Query a Cortex Search service. Optional attribute filters narrow the search."""
    filters: dict[str, Any] = {}
    if ticker:
        filters["@eq"] = {"ticker": ticker.upper()}
    if fiscal_year:
        filters.setdefault("@eq", {})["fiscal_year"] = fiscal_year
    if fiscal_quarter:
        filters.setdefault("@eq", {})["fiscal_quarter"] = fiscal_quarter

    search_sql = """
    SELECT PARSE_JSON(
        SNOWFLAKE.CORTEX.SEARCH_PREVIEW(
            %s,
            OBJECT_CONSTRUCT(
                'query', %s,
                'columns', ['chunk_id','text','ticker','fiscal_year','fiscal_quarter','speaker','section'],
                'limit', %s,
                'filter', PARSE_JSON(%s)
            )::VARCHAR
        )
    ) AS result
    """
    import json

    with get_connection(config) as conn:
        cur = conn.cursor()
        try:
            cur.execute(search_sql, (service_name, query, k, json.dumps(filters)))
            row = cur.fetchone()
        finally:
            cur.close()

    if not row or not row[0]:
        return []
    payload = row[0] if isinstance(row[0], dict) else json.loads(row[0])
    results = payload.get("results", []) if isinstance(payload, dict) else []

    out: list[CortexHit] = []
    for r in results:
        out.append(
            CortexHit(
                chunk_id=str(r.get("chunk_id", "")),
                text=str(r.get("text", "")),
                ticker=str(r.get("ticker", "")),
                fiscal_year=int(r.get("fiscal_year", 0) or 0),
                fiscal_quarter=int(r.get("fiscal_quarter", 0) or 0),
                speaker=r.get("speaker"),
                section=r.get("section"),
                score=float(r.get("score", r.get("_score", 0.0)) or 0.0),
            )
        )
    return out
