"""Page: Ask the Analyst — chat UI backed by the LangGraph agent, traces per turn."""

from __future__ import annotations

import streamlit as st

st.title("Ask the Analyst")
st.caption("Natural-language questions grounded in the extracted facts. Traces viewable per turn.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

q = st.chat_input("Ask about Apple's Services growth, NVDA's data center, etc.")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("assistant"):
        st.markdown("_Agent wiring arrives once W4 agent is live. "
                    "Build the graph via `earnings_bench.agent.graph.build_graph()`._")
    st.session_state.messages.append(
        {"role": "assistant", "content": "(agent not yet connected in dashboard)"}
    )
