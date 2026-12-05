"""Page: Drift Monitor — Evidently reports across quarters."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

REPORTS_DIR = Path("reports/evidently")

st.title("Drift Monitor")
st.caption("Data drift + topic drift across the last 10 quarters.")

if not REPORTS_DIR.exists():
    st.info("No Evidently reports yet. Generate via "
            "`earnings_bench.ml.evidently_reports.quarterly_drift_report`.")
    st.stop()

reports = sorted(REPORTS_DIR.glob("*.html"))
if not reports:
    st.info("Reports directory is empty.")
else:
    pick = st.selectbox("Report", [p.name for p in reports])
    html = (REPORTS_DIR / pick).read_text()
    st.components.v1.html(html, height=800, scrolling=True)
