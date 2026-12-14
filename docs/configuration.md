# Configuration

Create a `.env` file in the repo root with the following variables.

## Snowflake

```
SNOWFLAKE_ACCOUNT=your_account_locator
SNOWFLAKE_USER=your_user
SNOWFLAKE_PASSWORD=your_password
SNOWFLAKE_ROLE=TRANSFORMER
SNOWFLAKE_WAREHOUSE=COMPUTE_WH
SNOWFLAKE_DATABASE=EARNINGS_BENCH
SNOWFLAKE_SCHEMA=RAW
```

## Transcript source (W2)

Financial Modeling Prep. Free tier covers ~250 requests/day.

```
FMP_API_KEY=your_fmp_api_key
TRANSCRIPT_SOURCE=fmp
```

## Local models (default, free)

The default benchmark grid and the agent run on local models served by
[Ollama](https://ollama.com). No API key and no cost.

```
ollama serve                 # start the local server
ollama pull qwen2.5:3b       # only if not already installed
ollama pull llama3.2:3b
ollama pull qwen2.5vl:7b
```

Optional settings:

```
OLLAMA_HOST=http://localhost:11434
# OLLAMA_NUM_CTX=24576        # optional fixed context window; by default each call is sized to
                              # its prompt + a 6,144-token answer budget (max 32,768)
AGENT_MODEL=ollama/qwen2.5:3b
```

A full run (10 calls x 3 models x 3 prompts) takes several hours on a 16 GB
Apple-silicon Mac.

## Transcript source

Alpha Vantage (free key, ~25 requests/day) is the default:

```
ALPHA_VANTAGE_API_KEY=your_key
```

## LLM providers (optional, paid)

Hosted models live in `HOSTED` in `models/registry.py`; run them with
`earnings-bench run-benchmark --models gpt-4o`.

At least one is required. LiteLLM uses whichever keys are present.

```
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=
GROQ_API_KEY=
```

## Tracing (W4)

```
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=earnings-bench
```

## MLflow (W3)

Defaults to a local `mlruns/` folder. Set `MLFLOW_TRACKING_URI` to point at a
remote server.

```
MLFLOW_TRACKING_URI=file:./mlruns
MLFLOW_EXPERIMENT_NAME=earnings-bench
```
