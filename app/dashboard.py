"""
dashboard.py
Interactive dashboard for the Federated Graph Fraud Detection project.

    streamlit run app/dashboard.py

Pages (app/views/):
  Overview     - a real fraud ring split across banks, headline findings, the dataset
  Train        - configure banks, attackers and privacy, then train with live curves
  Benchmarks   - the committed 81-run sweep, explorable by study and metric
  Investigate  - pick a suspicious transaction and see why the model flagged it
  Privacy      - how noise, rounds and number of banks translate into epsilon
"""

import os
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import ui  # noqa: E402

st.set_page_config(
    page_title="Fraud Consortium",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed",
)
ui.inject_css()

with st.sidebar:
    st.markdown("### Dataset")
    sources = {"synthetic": "Synthetic network"}
    if ui.has_real_data():
        sources = {"elliptic": "Elliptic CSVs in data/", **sources}
    st.radio("Source", list(sources), format_func=sources.get, key="data_source")
    if st.session_state.get("data_source", "synthetic") == "synthetic":
        st.select_slider("Transactions", options=[3000, 6000, 12000, 20000], value=6000,
                         key="num_nodes")
    data, _, key = ui.dataset()
    st.session_state["dataset_key"] = key
    n_illicit = int((data.y == 1).sum())
    st.caption(
        f"{data.num_nodes:,} transactions, {data.edge_index.shape[1] // 2:,} payments, "
        f"{n_illicit:,} known illicit."
    )

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/hub:", default=True),
    st.Page("views/train.py", title="Train a model", icon=":material/model_training:"),
    st.Page("views/benchmarks.py", title="Benchmarks", icon=":material/leaderboard:"),
    st.Page("views/investigate.py", title="Investigate", icon=":material/policy:"),
    st.Page("views/privacy.py", title="Privacy", icon=":material/shield_lock:"),
]
st.navigation(pages, position="top").run()
