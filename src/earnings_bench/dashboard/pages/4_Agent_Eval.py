"""Page: Agent Eval — the 50-question metrics (task success, tool, citations)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

REPORT_PATH = Path("data/agent_eval/latest_report.csv")

st.title("Agent Eval")
st.caption("Task success, tool selection, citation accuracy, groundedness — over the 50-question gold set.")

if not REPORT_PATH.exists():
    st.info("No agent eval report yet. Run the agent over data/agent_eval/questions.jsonl.")
    st.stop()

df = pd.read_csv(REPORT_PATH)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Task success rate", f"{df['success'].mean():.0%}")
col2.metric("Tool selection accuracy", f"{df['tool_accuracy'].mean():.0%}")
col3.metric("Citation accuracy", f"{df['citation_accuracy'].mean():.0%}")
col4.metric("Groundedness", f"{df['groundedness'].mean():.0%}")

st.subheader("Per-question detail")
st.dataframe(df, use_container_width=True)
