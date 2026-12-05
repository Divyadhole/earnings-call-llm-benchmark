"""Streamlit multi-page dashboard — launches the 8 pages from the project spec.

Run with:
    streamlit run src/earnings_bench/dashboard/app.py

Pages are auto-loaded from src/earnings_bench/dashboard/pages/ using Streamlit's
multipage convention (filenames become sidebar entries in sorted order).
"""

from __future__ import annotations

from pathlib import Path

try:
    import streamlit as st
except ImportError:
    st = None  # type: ignore[assignment]

DASH_DIR = Path(__file__).resolve().parent


def main() -> None:
    if st is None:
        raise ImportError("Install streamlit: pip install streamlit")
    st.set_page_config(
        page_title="Earnings Call LLM Benchmark",
        page_icon="📈",
        layout="wide",
    )
    st.title("Earnings Call LLM Benchmark & Agentic Analyst")
    st.caption("Public benchmark of LLM extraction on SEC earnings calls — pick a page from the sidebar.")

    st.markdown("""
    ### What this is

    - **Layer A** — 500 transcripts × 5 LLMs × 3 prompt strategies, scored for accuracy,
      hallucination rate, and cost-per-correct with 95% bootstrap CIs.
    - **Layer B** — a LangGraph agent that answers natural-language investor questions
      grounded in the extracted facts.
    - **Layer C** — classical ML on top: price-direction, hedge-intensity, topic drift.

    All data refreshes quarterly via GitHub Actions.
    """)

    st.divider()
    st.markdown("**Source:** [github.com/Divyadhole/earnings-call-llm-benchmark]"
                "(https://github.com/Divyadhole/earnings-call-llm-benchmark)")


if __name__ == "__main__":
    main()
