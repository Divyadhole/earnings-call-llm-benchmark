# I Benchmarked 5 LLMs on 500 Earnings Calls — Here's What Broke

*Launch post draft — fill in the numbers once W2 run completes.*

## TL;DR

I built a public benchmark that asks: how reliably can LLMs extract structured
financial facts from SEC earnings call transcripts? Then I put an agent on top
that reasons over those facts and three classical-ML models that use them to
predict price moves and detect topic drift.

- **Scope:** 500 transcripts, 50 companies, 10 quarters
- **Models:** GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Flash, Llama 3.3 70B, GPT-4o mini
- **Strategies:** zero-shot, few-shot (3 gold examples), tool-augmented
- **Metrics:** exact-match accuracy, hallucination rate, cost-per-correct — all with 95% bootstrap CIs

## Findings (placeholder — fill in post-run)

1. **H1 confirmed / refuted:** _hallucination rate on hedged guidance vs headline numbers._
2. **H2 confirmed / refuted:** _chain-of-thought accuracy gain vs latency cost trade-off._
3. **H3 confirmed / refuted:** _tool-augmented prompts cut hallucination by >50%._
4. **H4 confirmed / refuted:** _output tokens dominate cost at Tier-A granularity._

## The agent on top

A LangGraph state machine (plan → gather → reason → cite → verify → respond)
with 6 tools: `search_transcripts`, `get_extracted_facts`, `compute_yoy_change`,
`compare_peers`, `verify_claim`, `retrieve_management_quote`.

Every numeric claim gets a self-verification pass before the answer leaves the
graph. Over 50 hand-written investor questions, the agent hits:

- Task success rate: ___%
- Tool selection accuracy: ___%
- Citation accuracy: ___%
- Groundedness score: ___%

## The ML layer

- **Model 1:** XGBoost on engineered features → next-day price direction. Walk-forward CV AUC: ___
- **Model 2:** Ridge regression on hedge-word density → guidance-miss magnitude. R²: ___
- **Model 3:** BERTopic over transcript paragraphs → per-sector topic drift chart. See: **AI mentions in tech earnings over 10 quarters**.

## What surprised me

(fill in post-run)

## Reproduce it

```
git clone https://github.com/Divyadhole/earnings-call-llm-benchmark
cd earnings-call-llm-benchmark
make reproduce
```

Repo, dashboard, and launch thread: [github.com/Divyadhole/earnings-call-llm-benchmark](https://github.com/Divyadhole/earnings-call-llm-benchmark)
