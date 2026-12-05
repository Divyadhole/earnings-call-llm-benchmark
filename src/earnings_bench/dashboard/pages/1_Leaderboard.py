"""Page: Leaderboard — model × prompt × tier metrics, cost-per-correct, bootstrap CIs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

RUN_PATH = Path("data/benchmark_runs/latest.csv")

st.title("Leaderboard")
st.caption("Model × prompt-strategy metrics with 95% bootstrap confidence intervals.")

if not RUN_PATH.exists():
    st.info("No benchmark run yet. Produce one with `earnings-bench run-benchmark`.")
    st.stop()

df = pd.read_csv(RUN_PATH)
agg = (
    df.groupby(["model", "prompt_strategy"])
    .agg(
        accuracy=("accuracy", "mean"),
        hallucination=("hallucination_rate", "mean"),
        cost_per_correct=("cost_per_correct", "mean"),
        n_runs=("ticker", "count"),
    )
    .reset_index()
    .sort_values("accuracy", ascending=False)
)

st.dataframe(agg, use_container_width=True)

st.subheader("Accuracy by model")
st.bar_chart(agg.groupby("model")["accuracy"].mean().sort_values(ascending=False))

st.subheader("Cost per correct extraction")
st.bar_chart(agg.groupby("model")["cost_per_correct"].mean().sort_values())
