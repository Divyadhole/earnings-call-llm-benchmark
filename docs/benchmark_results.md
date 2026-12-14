# Benchmark Results

_Auto-generated from `data/benchmark_runs/latest.csv`. Do not edit by hand._

- **Transcripts evaluated:** 10
- **Best accuracy:** Qwen 2.5-VL 7B (local) (zero_shot) — 24.5%
- **Cost:** every model ran locally, so all runs cost $0

## Overall leaderboard

| Model | Strategy | Accuracy | Halluc. rate | Avg seconds / run | Failed runs | N runs |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen 2.5-VL 7B (local) | zero_shot | 24.5% | 5.3% | 698 | 3 | 10 |
| Qwen 2.5-VL 7B (local) | tool_augmented | 22.2% | 5.0% | 251 | 0 | 10 |
| Llama 3.2 3B (local) | zero_shot | 12.9% | 5.7% | 179 | 0 | 10 |
| Qwen 2.5-VL 7B (local) | few_shot | 10.6% | 11.0% | 726 | 3 | 10 |
| Qwen 2.5 3B (local) | few_shot | 8.4% | 14.4% | 445 | 7 | 10 |
| Llama 3.2 3B (local) | few_shot | 8.1% | 15.0% | 132 | 0 | 10 |
| Qwen 2.5 3B (local) | tool_augmented | 3.6% | 54.8% | 88 | 0 | 10 |
| Qwen 2.5 3B (local) | zero_shot | 3.6% | 2.9% | 470 | 7 | 10 |
| Llama 3.2 3B (local) | tool_augmented | 2.6% | 5.0% | 122 | 0 | 10 |

## By prompt strategy

| Strategy | Accuracy | Halluc. rate |
| --- | --- | --- |
| zero_shot | 13.7% | 4.6% |
| tool_augmented | 9.5% | 21.6% |
| few_shot | 9.0% | 13.5% |
