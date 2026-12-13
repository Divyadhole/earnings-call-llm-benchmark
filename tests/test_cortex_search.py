"""Tests for the Cortex Search wrapper — SQL shape only, no Snowflake."""

from __future__ import annotations

from earnings_bench.agent.cortex_search import CREATE_SERVICE_SQL, CortexHit


def test_create_service_sql_renders() -> None:
    sql = CREATE_SERVICE_SQL.format(
        service="MY_SEARCH",
        warehouse="COMPUTE_WH",
        source_table="MARTS.FCT_TRANSCRIPT_CHUNKS",
    )
    assert "CREATE CORTEX SEARCH SERVICE IF NOT EXISTS MY_SEARCH" in sql
    assert "WAREHOUSE = COMPUTE_WH" in sql
    assert "FROM MARTS.FCT_TRANSCRIPT_CHUNKS" in sql
    assert "ATTRIBUTES ticker, fiscal_year, fiscal_quarter, speaker, section" in sql


def test_cortex_hit_dataclass() -> None:
    hit = CortexHit(
        chunk_id="c1",
        text="Revenue was $94.9 billion",
        ticker="AAPL",
        fiscal_year=2025,
        fiscal_quarter=3,
        speaker="Tim Cook",
        section="prepared_remarks",
        score=0.93,
    )
    assert hit.ticker == "AAPL"
    assert hit.score == 0.93
