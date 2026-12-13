# Benchmark Results

_Auto-generated from `data/benchmark_runs/latest.csv`. Do not edit by hand._

- **Transcripts evaluated:** 10
- **Best accuracy:** Qwen 2.5-VL 7B (local) (zero_shot) — 24.5%
- **Cost:** every model ran locally, so all runs cost $0

## Overall leaderboard

| Model | Strategy | Accuracy | Halluc. rate | Avg seconds / run | Failed runs | N runs |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5-VL 7B (local) | zero_shot | 24.5% | 1.4% | 622 | 3 | 10 |
| Qwen 2.5-VL 7B (local) | tool_augmented | 21.9% | 5.0% | 257 | 0 | 10 |
| Llama 3.2 3B (local) | zero_shot | 12.9% | 0.0% | 181 | 0 | 10 |
| Qwen 2.5 3B (local) | few_shot | 8.4% | 15.8% | 1000 | 6 | 10 |
| Llama 3.2 3B (local) | few_shot | 8.1% | 15.0% | 137 | 0 | 10 |
| Qwen 2.5-VL 7B (local) | few_shot | 7.2% | 0.0% | 582 | 5 | 10 |
| Qwen 2.5 3B (local) | zero_shot | 4.5% | 2.9% | 1309 | 7 | 10 |
| Qwen 2.5 3B (local) | tool_augmented | 3.6% | 54.0% | 86 | 0 | 10 |
| Llama 3.2 3B (local) | tool_augmented | 2.6% | 0.0% | 120 | 0 | 10 |

## By prompt strategy

| Strategy | Accuracy | Halluc. rate |
| --- | --- | --- |
| zero_shot | 14.0% | 1.4% |
| tool_augmented | 9.4% | 19.7% |
| few_shot | 7.9% | 10.3% |
