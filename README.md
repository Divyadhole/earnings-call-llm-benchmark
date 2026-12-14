# Earnings Call LLM Benchmark & Agentic Analyst

How reliably can language models pull financial facts out of earnings call transcripts, and how often do they make numbers up? This repo is a benchmark for that question, plus a LangGraph analyst agent and classical ML models built on the same data.

Everything runs **free and locally** by default: open models through [Ollama](https://ollama.com), and transcripts from the free tier of Alpha Vantage. Paid hosted models (GPT, Claude, Gemini) are optional.

## Results

10 Q3 2025 transcripts (AAPL, MSFT, NVDA, JPM, WMT, JNJ, CAT, MCD, PG, V), 78 hand-checked facts, 3 local models × 3 prompt strategies = 90 runs on an Apple M3 laptop. Full table: [docs/benchmark_results.md](docs/benchmark_results.md).

| Model | Strategy | Accuracy | Made-up rate | Seconds / run | Failed runs |
| --- | --- | --- | --- | --- | --- |
| Qwen 2.5-VL 7B | zero-shot | **24.5%** | 5.3% | 698 | 3 |
| Qwen 2.5-VL 7B | tool-augmented | 22.2% | 5.0% | 251 | 0 |
| Llama 3.2 3B | zero-shot | 12.9% | 5.7% | 179 | 0 |
| Qwen 2.5-VL 7B | few-shot | 10.6% | 11.0% | 726 | 3 |
| Qwen 2.5 3B | few-shot | 8.4% | 14.4% | 445 | 7 |
| Llama 3.2 3B | few-shot | 8.1% | 15.0% | 132 | 0 |
| Qwen 2.5 3B | tool-augmented | 3.6% | 54.8% | 88 | 0 |
| Qwen 2.5 3B | zero-shot | 3.6% | 2.9% | 470 | 7 |
| Llama 3.2 3B | tool-augmented | 2.6% | 5.0% | 122 | 0 |

What it shows:

- **Size matters most.** The 7B model finds about twice as many facts as either 3B model. On the 7 calls where it finished, zero-shot Qwen-VL 7B found 35% of the facts.
- **Tool-augmented retrieval only pays off at 7B.** It keeps nearly the same accuracy, runs about 3× faster and never fails, because its prompts are short. The 3B models search badly (e.g. just "AAPL"); Qwen 3B then makes up over half its figures.
- **Few-shot examples hurt every model.** This holds even now that every prompt has room for the answer, so it is not a context-size artefact.
- **Small models often never finish.** 19 of 90 runs kept generating until the 6,144-token output cap, and 1 returned broken JSON; Qwen 2.5 3B failed 14 of its 20 transcript-in-prompt runs this way. Failed runs count as zero.
- Hypothesis H3 ("tool use cuts hallucination by more than half") does **not** hold for these small local models.

Accuracy here is recall against the hand-checked facts. Matching is by content, not wording: numbers must agree within 0.5% (unit-aware), and metric names must overlap. A figure counts as made up when the number does not appear in the transcript near a word from its metric's name. See [docs/methodology.md](docs/methodology.md).

## Three layers

| Layer | Focus | Stack |
|-------|-------|-------|
| **A**: Extraction benchmark | LLM evals, ground truth | Pydantic, Ollama (LiteLLM for hosted models), dbt/Snowflake optional |
| **B**: Agentic analyst | Agent, retrieval, tool use, self-verification | LangGraph, BM25 over transcripts |
| **C**: ML modeling + drift | Classical ML + MLOps | scikit-learn, XGBoost, BERTopic, MLflow, Evidently |

## Quick start (free, no API keys for models)

```bash
# 1. Install
pip install -e ".[dev]"

# 2. Local models
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
ollama pull qwen2.5vl:7b
ollama serve            # if it isn't already running

# 3. Transcripts: free Alpha Vantage key in .env
echo "ALPHA_VANTAGE_API_KEY=..." >> .env
earnings-bench fetch --ticker AAPL --year 2025 --quarter 3

# 4. Benchmark and report
earnings-bench run-benchmark
earnings-bench report
```

Transcripts are cached in `data/transcripts/` and not committed (they belong to the data provider). Alpha Vantage's free tier allows about 25 requests a day. The full grid takes several hours on a laptop; use `--models` and `--strategies` to run part of it.

Configuration, including hosted models and Snowflake: [docs/configuration.md](docs/configuration.md).

## Commands

| Command | What it does |
| --- | --- |
| `earnings-bench fetch` | Fetch and cache one transcript (Alpha Vantage, or FMP with a paid key) |
| `earnings-bench run-benchmark` | Run models × strategies over cached transcripts; writes `data/benchmark_runs/latest.csv` |
| `earnings-bench report` | Write `docs/benchmark_results.md` from a run |
| `earnings-bench run-agent --question "..."` | Ask the analyst agent one question |
| `earnings-bench eval-agent` | Score the agent on `data/agent_eval/questions.jsonl` |
| `earnings-bench template` / `validate` | Make and check a ground-truth CSV |
| `earnings-bench train-price-direction` / `train-hedge` / `fit-topics` | ML layer |
| `earnings-bench drift-report` | Evidently drift report between two feature files |
| `earnings-bench dashboard` | Streamlit dashboard |

The agent works offline (rule-based retrieval and answers) and uses a local model through Ollama when one is running. Set `AGENT_OFFLINE=1` to force offline mode.

## Ground truth

`data/ground_truth/` holds one CSV per transcript: headline numbers, segment results and guidance, 78 rows in all. Every `source_quote` was checked to appear word for word in the transcript. The few-shot examples come from GOOGL Q3 2025, which is held out of scoring. Details and known transcript errors: [data/ground_truth/README.md](data/ground_truth/README.md); how to add more: [docs/reconciliation_guide.md](docs/reconciliation_guide.md).

## Repo structure

```
.
├── dbt_project/              # Optional Snowflake warehouse models (staging → marts)
├── src/earnings_bench/
│   ├── ingest/               # Alpha Vantage / FMP fetchers, local cache, Snowflake IO
│   ├── schemas/              # Pydantic extraction schemas
│   ├── reconciliation/       # Ground-truth CSV workflow
│   ├── prompts/              # Zero-shot, few-shot, tool-augmented
│   ├── models/               # Model registry + Ollama client
│   ├── evals/                # Runner, content-based scoring, report
│   ├── ml/                   # XGBoost, ridge, BERTopic, MLflow, Evidently
│   ├── agent/                # LangGraph graph, 6 tools, data store, verifier
│   └── dashboard/            # Streamlit pages
├── data/ground_truth/        # Hand-checked CSVs
├── data/benchmark_runs/      # Scored results
├── docs/                     # Results, methodology, configuration
└── tests/                    # pytest
```

## Limitations

- 10 transcripts from one quarter; results will move with more data.
- Only small local models have been run. Hosted models are supported but not yet benchmarked.
- Ground truth has no management-commentary rows, so sentiment and hedging aren't scored yet.
- Only 2 of the 50 agent-eval gold answers have been hand-checked so far.
- The ML layer (price direction, hedging, topic drift) has not yet been run on real price data in this repo.

## License

MIT — see [LICENSE](LICENSE).
