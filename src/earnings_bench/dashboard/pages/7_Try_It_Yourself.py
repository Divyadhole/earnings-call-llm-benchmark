"""Page: Try It Yourself — paste a transcript, see every model's extraction + agent answer."""

from __future__ import annotations

import streamlit as st

st.title("Try It Yourself")
st.caption("Paste any earnings call transcript. See each model's extraction and the agent's answer.")

transcript = st.text_area("Paste transcript", height=300, placeholder="Paste the full call transcript here…")
ticker = st.text_input("Ticker", value="AAPL")
run = st.button("Extract", disabled=not transcript.strip())

if run:
    st.info("Runs the extraction grid on your pasted text. Wiring lands with W5.")
    st.write(f"Would call extractor for {ticker} across 5 models × 3 strategies.")
