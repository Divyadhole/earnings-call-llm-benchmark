"""Page: Hallucination Gallery — fabricated extractions side-by-side with truth."""

from __future__ import annotations

import streamlit as st

st.title("Hallucination Gallery")
st.caption("Fabricated extractions by model, with the transcript passage and the Tier-A truth.")
st.info("Populated from data/benchmark_runs/latest.csv once a run exists. "
        "Each card shows: model, prompt, the hallucinated row, the real row, the quote.")
