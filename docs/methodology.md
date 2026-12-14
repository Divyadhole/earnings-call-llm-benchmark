# Methodology

## Pre-registered hypotheses (Layer A)

To avoid HARKing (hypothesizing after the results are known), the benchmark
committed to these hypotheses **before** running any model. They are kept
as written; the status column records what the first run (10 transcripts,
3 local models, December 2026) found.

| | Hypothesis | Status |
|---|---|---|
| **H1** | Models hallucinate more on hedged guidance language than on reported headline numbers. | Not yet tested: results are not yet broken down by fact type. |
| **H2** | Chain-of-thought prompting trades off latency and cost for a modest (but measurable) accuracy gain on segment-level extractions. | Not tested: there is no chain-of-thought strategy yet. |
| **H3** | Tool-augmented prompts (giving the model a retrieval tool) cut hallucination rate by more than half vs zero-shot. | **Not supported** for small local models. At 7B the rate was about the same (5.3% zero-shot, 5.0% tool-augmented); Qwen 2.5 3B went from 2.9% to 55%. |
| **H4** | Cost-per-correct extraction is dominated by output-token cost, not input-token cost. | Not testable yet: every model run so far was local and free. |

## Data

- **Transcripts:** Q3 2025 calls for AAPL, MSFT, NVDA, JPM, WMT, JNJ, CAT,
  MCD, PG and V, from Alpha Vantage's `EARNINGS_CALL_TRANSCRIPT` endpoint
  (free tier). They are cached in `data/transcripts/` and not committed.
- **Ground truth (Tier A):** 78 hand-checked rows in `data/ground_truth/`:
  headline numbers, segment results and guidance. Every `source_quote` was
  checked to appear word for word in the transcript. Guidance rows use the
  period being guided (usually FY2025 Q4). There are no commentary rows yet,
  so sentiment and hedging are not scored.
- **Held out:** GOOGL Q3 2025 supplies the few-shot examples and is never
  scored.

## Grading

Each model × prompt × transcript extraction is scored against Tier A. Only
record types that the ground truth contains are scored (a model is not
penalised for, say, commentary rows when the ground truth has none).

**Matching.** Matching is by content, not wording. A predicted row matches
a ground-truth row of the same type when:

- its numbers agree within **0.5% relative**, after converting units
  (billions, millions, percent). A value given with no unit also matches
  as a bare number or at the right scale, but a value that *states* a
  different unit (94 millions for 94 billions) does not;
- its metric or segment name shares at least one meaningful word with the
  ground truth's, after common synonyms ("sales" ↔ "revenue", "EPS" ↔
  "earnings per share") and dropping filler words;
- a missing year-over-year change, or a segment row without a number, is
  neutral rather than a mismatch.

Rows are matched greedily, one to one, so a single prediction cannot count
twice.

| Metric | What it measures | How |
|---|---|---|
| Accuracy (recall) | Share of ground-truth rows the model recovered | `n_correct / n_ground_truth` |
| Hallucination rate | Share of predicted rows containing a number that the transcript does not support | Each predicted number (or the same amount rescaled by thousands/millions/billions) must appear within 400 characters of a word from the row's metric or segment name. All 78 ground-truth rows pass this check |
| Unmatched rate | Share of predicted rows that matched no ground-truth row | Reported separately: a true figure the labels don't cover is unmatched, not hallucinated |
| Cost per correct | $USD per correctly extracted fact | `total_api_cost / n_correct`; reported only when some runs cost money |

A run that fails (timeout, unparseable output) scores zero and is counted in
the report's "Failed runs" column.

**Confidence intervals.** `score_extraction` computes 95% bootstrap
intervals (1000 resamples) for accuracy and hallucination rate per run.
They are not yet shown in the report; with about 8 facts per transcript,
per-run intervals are wide, so read differences of a few points with care.

## Prompt strategies

- **Zero-shot**: JSON schema and instructions only, full transcript in the
  prompt.
- **Few-shot**: the same, plus 3 gold examples (headline, segment,
  guidance) from the held-out GOOGL transcript.
- **Tool-augmented**: the model does **not** see the transcript. It calls
  `retrieve_passage(query, max_results)`, which runs BM25 over the
  transcript's speaker-aware chunks and returns at least 3 passages, for up
  to 6 rounds, then writes the final JSON. Models without tool calling
  (Qwen 2.5-VL) get one fixed retrieval round instead (headline figures,
  segments, guidance).

Model output is parsed leniently: code fences are stripped, key and unit
spellings are normalised (`"Billion"` → `billions`), and invalid rows are
dropped one at a time rather than failing the whole extraction. A raw count
next to a unit word (`94000000000` with `billions`) is scaled to 94 only
when the row's quote shows the scaled number, so a real 1,500 thousand is
left alone.

## Models

Default grid, all run locally through Ollama at $0:

| Slug | Ollama model | Tool calling |
|---|---|---|
| `qwen2.5-3b` | `qwen2.5:3b` | yes |
| `llama3.2-3b` | `llama3.2:3b` | yes |
| `qwen2.5vl-7b` | `qwen2.5vl:7b` | no |

Hosted models (GPT, Claude, Gemini) are in the registry with pinned versions
and prices and run through LiteLLM; see [configuration.md](configuration.md).

## Reproducibility

- Local runs use temperature 0 and seed 42. Each call's context window is
  sized to its prompt plus a 6,144-token answer budget (at most 32,768
  tokens), and output is capped at 6,144 tokens. A prompt that would not
  fit, or an answer cut off at the cap, is recorded as a failed run rather
  than silently truncated.
- Hosted model IDs are pinned with release dates.
- ML model seeds are frozen; cross-validation is walk-forward by time.
- `make reproduce` runs the benchmark, writes the report and runs the agent
  eval. Transcripts must be fetched first (`earnings-bench fetch`), since
  they are not redistributed.
- Scored results are committed in `data/benchmark_runs/latest.csv`; raw
  model outputs stay local because they quote transcript text.
