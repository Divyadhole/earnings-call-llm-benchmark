"""Generate a markdown benchmark summary from data/benchmark_runs/latest.csv.

Produces docs/benchmark_results.md — the table you paste into the blog post
once a real run exists. Keeps the hand-authored narrative sections in
docs/blog_post.md intact.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RUNS_CSV = Path("data/benchmark_runs/latest.csv")
OUT_PATH = Path("docs/benchmark_results.md")


@dataclass
class Leaderboard:
    overall: pd.DataFrame
    by_strategy: pd.DataFrame
    best_accuracy: tuple[str, str, float]
    best_cost: tuple[str, str, float]


def summarize(runs: pd.DataFrame) -> Leaderboard:
    runs = runs.copy()
    runs["failed"] = runs["error"].notna() if "error" in runs else False
    runs["latency_s"] = runs["latency_ms"] / 1000.0 if "latency_ms" in runs else float("nan")
    overall = (
        runs.groupby(["model", "prompt_strategy"])
        .agg(
            accuracy=("accuracy", "mean"),
            hallucination=("hallucination_rate", "mean"),
            cost_per_correct=("cost_per_correct", "mean"),
            cost_usd=("cost_usd", "sum"),
            latency_s=("latency_s", "mean"),
            failed=("failed", "sum"),
            n=("ticker", "count"),
        )
        .reset_index()
        .sort_values("accuracy", ascending=False)
    )

    by_strategy = (
        runs.groupby("prompt_strategy")
        .agg(
            accuracy=("accuracy", "mean"),
            hallucination=("hallucination_rate", "mean"),
            cost_per_correct=("cost_per_correct", "mean"),
        )
        .reset_index()
        .sort_values("accuracy", ascending=False)
    )

    best_acc_row = overall.iloc[0]
    sorted_by_cost = overall[overall["cost_per_correct"] < float("inf")].sort_values("cost_per_correct")
    best_cost_row = sorted_by_cost.iloc[0] if not sorted_by_cost.empty else best_acc_row

    return Leaderboard(
        overall=overall,
        by_strategy=by_strategy,
        best_accuracy=(best_acc_row["model"], best_acc_row["prompt_strategy"], float(best_acc_row["accuracy"])),
        best_cost=(best_cost_row["model"], best_cost_row["prompt_strategy"], float(best_cost_row["cost_per_correct"])),
    )


def to_markdown(board: Leaderboard, n_transcripts: int) -> str:
    free = float(board.overall["cost_usd"].sum()) == 0.0
    if free:
        cost_line = "- **Cost:** every model ran locally, so all runs cost $0"
        overall_cols = {"model": "Model", "prompt_strategy": "Strategy", "accuracy": "Accuracy",
                        "hallucination": "Halluc. rate", "latency_s": "Avg seconds / run",
                        "failed": "Failed runs", "n": "N runs"}
        strat_cols = {"prompt_strategy": "Strategy", "accuracy": "Accuracy",
                      "hallucination": "Halluc. rate"}
    else:
        cost_line = (f"- **Best cost-per-correct:** {board.best_cost[0]} ({board.best_cost[1]}) — "
                     f"${board.best_cost[2]:.4f}")
        overall_cols = {"model": "Model", "prompt_strategy": "Strategy", "accuracy": "Accuracy",
                        "hallucination": "Halluc. rate", "cost_per_correct": "$ / correct",
                        "cost_usd": "Total $", "n": "N runs"}
        strat_cols = {"prompt_strategy": "Strategy", "accuracy": "Accuracy",
                      "hallucination": "Halluc. rate", "cost_per_correct": "$ / correct"}
    lines = [
        "# Benchmark Results",
        "",
        "_Auto-generated from `data/benchmark_runs/latest.csv`. Do not edit by hand._",
        "",
        f"- **Transcripts evaluated:** {n_transcripts}",
        f"- **Best accuracy:** {board.best_accuracy[0]} ({board.best_accuracy[1]}) — "
        f"{board.best_accuracy[2]:.1%}",
        cost_line,
        "",
        "## Overall leaderboard",
        "",
        _df_to_md(
            board.overall,
            overall_cols,
            fmt={
                "accuracy": "{:.1%}",
                "hallucination": "{:.1%}",
                "cost_per_correct": "${:.4f}",
                "cost_usd": "${:.2f}",
                "latency_s": "{:.0f}",
            },
        ),
        "",
        "## By prompt strategy",
        "",
        _df_to_md(
            board.by_strategy,
            strat_cols,
            fmt={
                "accuracy": "{:.1%}",
                "hallucination": "{:.1%}",
                "cost_per_correct": "${:.4f}",
            },
        ),
        "",
    ]
    return "\n".join(lines)


def _df_to_md(df: pd.DataFrame, headers: dict[str, str], fmt: dict[str, str] | None = None) -> str:
    cols = list(headers.keys())
    fmt = fmt or {}
    head = "| " + " | ".join(headers[c] for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if c in fmt and pd.notna(v):
                try:
                    cells.append(fmt[c].format(v))
                except (TypeError, ValueError):
                    cells.append(str(v))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])


def generate(runs_csv: Path = RUNS_CSV, out: Path = OUT_PATH) -> Path:
    """Read runs CSV, build the leaderboard, write the markdown report."""
    if not runs_csv.exists():
        raise FileNotFoundError(f"No run CSV at {runs_csv}. Run earnings-bench run-benchmark first.")
    df = pd.read_csv(runs_csv)
    board = summarize(df)
    out.parent.mkdir(parents=True, exist_ok=True)
    md = to_markdown(board, n_transcripts=df["ticker"].nunique())
    out.write_text(md)
    return out
