"""Page: Methodology — hypotheses, baselines, reconciliation rules, reproducibility."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.title("Methodology")

methodology_md = Path("docs/methodology.md")
reconciliation_md = Path("docs/reconciliation_guide.md")

tab1, tab2 = st.tabs(["Methodology", "Reconciliation guide"])

with tab1:
    if methodology_md.exists():
        st.markdown(methodology_md.read_text())
    else:
        st.info("docs/methodology.md not found.")

with tab2:
    if reconciliation_md.exists():
        st.markdown(reconciliation_md.read_text())
    else:
        st.info("docs/reconciliation_guide.md not found.")
