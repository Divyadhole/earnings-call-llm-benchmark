"""Page: ML Models — AUC, SHAP summaries, hedge-score regressions, calibration."""

from __future__ import annotations

import streamlit as st

st.title("ML Models")
st.caption("Price-direction AUC, SHAP summaries, hedge-score regressions, calibration curves.")

st.subheader("Model 1 — Post-earnings price direction")
st.info("Reads metrics from MLflow. Runs on push via GitHub Actions.")

st.subheader("Model 2 — Guidance-hedge intensity")
st.info("Ridge regression coefficients + MAE / R² across walk-forward folds.")

st.subheader("Model 3 — Transcript topic drift")
st.info("BERTopic sector × quarter prevalence matrix.")
