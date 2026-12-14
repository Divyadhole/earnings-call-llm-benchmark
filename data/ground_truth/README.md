# Tier-A ground truth (v1)

10 earnings calls, fiscal Q3 2025, 78 rows: AAPL, MSFT, NVDA, JPM, WMT, JNJ, CAT, MCD, PG, V.

- **Scope:** headline numbers, segment results, and forward guidance. No commentary rows yet,
  so the scorer skips commentary when grading against these files.
- **Source:** Alpha Vantage `EARNINGS_CALL_TRANSCRIPT`; fetch with
  `earnings-bench fetch --ticker AAPL --year 2025 --quarter 3`. Transcripts are cached in
  `data/transcripts/` (gitignored) and must be re-fetched locally.
- **Every `source_quote` is verbatim** from the transcript. The values were drafted by Claude from
  those quotes and need a human spot-check before results are published.
- **Guidance rows** use the *target* period (usually Q4 FY2025). Full-year guidance is filed under Q4.
- **Known transcript error:** MSFT says "revenue was $70.1 million"; the row records $70.1 billion.
- **Held out:** GOOGL Q3 2025 supplies the few-shot examples and must never get a CSV here.
  XOM and NFLX were fetched but not labeled, because their calls state almost no figures.
