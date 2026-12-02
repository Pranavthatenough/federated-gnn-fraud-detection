"""
ui.py
Shared building blocks for the dashboard: colour tokens for light and dark
mode, page styling, Plotly helpers, cached data loading, the fraud-ring
finder used on the overview page, and a training wrapper shared by the
"Train a model" and "Investigate" pages.

Colour rules (validated for colour-blind readers with the dataviz palette checker):
- crimson always means fraud: an illicit transaction or a malicious bank
- steel blue means licit, neutral grey means unlabelled
- series colours follow the entity in a fixed order, never their rank
"""

import os
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from src.config import Config, get_config
from src.data_loader import build_graph, partition_clients
from src.generate_sample_data import generate
from src.pipeline import run_experiment

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_CSV = os.path.join(ROOT, "results", "sweep_results.csv")
REAL_DATA_DIR = os.path.join(ROOT, "data")
DEMO_DATA_DIR = os.path.join(ROOT, "data", "dashboard")

BANK_NAMES = [f"Bank {chr(ord('A') + i)}" for i in range(26)]
FONT = "Archivo, 'Helvetica Neue', Arial, sans-serif"

# ---------------------------------------------------------------------------
# Colour tokens
# ---------------------------------------------------------------------------

TOKENS = {
    "light": dict(
        paper="#F2F5F1", panel="#E3EAE4", ink="#16302A", muted="#5A6E66", rule="#C5D2CA",
        series=["#0B7F62", "#C9862C", "#4F6BC0"],
        illicit="#C21F3A", licit="#4F6BC0", unlabelled="#949F9A",
        ramp=["#6FB496", "#3E9473", "#1D7254", "#0D4A36"],
        grid="rgba(22,48,42,0.10)", edge="rgba(22,48,42,0.30)",
        band="rgba(11,127,98,0.08)", future="rgba(79,107,192,0.08)",
    ),
    "dark": dict(
        paper="#101A17", panel="#18251F", ink="#E3ECE6", muted="#9AABA3", rule="#2B3B34",
        series=["#22A57A", "#C4782A", "#6E90DA"],
        illicit="#F0697A", licit="#6E90DA", unlabelled="#4F5A55",
        ramp=["#2E6B55", "#3F9677", "#5CC49D", "#9BE3C6"],
        grid="rgba(227,236,230,0.10)", edge="rgba(227,236,230,0.32)",
        band="rgba(34,165,122,0.10)", future="rgba(110,144,218,0.10)",
    ),
}


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def tokens() -> Dict:
    return TOKENS[mode()]


# ---------------------------------------------------------------------------
# Page styling
# ---------------------------------------------------------------------------

CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 3.2rem; }
h1, h2, h3, h4 { font-stretch: 118%; letter-spacing: -0.01em; }
h1 { font-size: 2.6rem !important; line-height: 1.08 !important; max-width: 22ch; }
[data-testid="stMetricValue"], .num, table, [data-testid="stDataFrame"] {
  font-variant-numeric: tabular-nums;
}
[data-testid="stMetricValue"] { font-stretch: 112%; }
.lede { font-size: 1.12rem; line-height: 1.55; max-width: 66ch; opacity: 0.88; margin: 0.2rem 0 0.6rem; }
.note { font-size: 0.92rem; line-height: 1.5; max-width: 72ch; opacity: 0.78; }
.finding { border-left: 2px solid var(--rule); padding: 0.1rem 0 0.2rem 1rem; }
.finding .num { font-size: 2.15rem; font-weight: 700; font-stretch: 118%; line-height: 1.1; }
.finding .num.bad { color: var(--illicit); }
.finding p { margin: 0.35rem 0 0; font-size: 0.95rem; line-height: 1.45; max-width: 34ch; }
.verdict { border-left: 3px solid var(--accent); padding: 0.2rem 0 0.3rem 0.9rem; margin: 0.3rem 0 0.8rem; }
.verdict.flagged { border-left-color: var(--illicit); }
.verdict strong { font-stretch: 112%; }
.eps { font-size: 3.4rem; font-weight: 750; font-stretch: 118%; line-height: 1; }
@media (max-width: 640px) {
  h1 { font-size: 2rem !important; }
  .finding .num { font-size: 1.7rem; }
}
</style>
"""


def inject_css() -> None:
    t = tokens()
    variables = (
        f"<style>:root {{ --rule: {t['rule']}; --illicit: {t['illicit']}; "
        f"--accent: {t['series'][0]}; }}</style>"
    )
    st.html(variables + CSS)


def lede(text: str) -> None:
    st.markdown(f'<p class="lede">{text}</p>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly helpers
# ---------------------------------------------------------------------------

def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    """Apply the dashboard's chart styling: recessive grid, readable type,
    transparent background so the page surface shows through."""
    t = tokens()
    fig.update_layout(
        height=height,
        margin=dict(l=64, r=16, t=40 if legend else 16, b=56),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=t["ink"]),
        hoverlabel=dict(font=dict(family=FONT, size=13), bgcolor=t["paper"],
                        bordercolor=t["rule"], font_color=t["ink"]),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=t["ink"]), bgcolor="rgba(0,0,0,0)", title_text=""),
        bargap=0.28, bargroupgap=0.08,
    )
    axis = dict(gridcolor=t["grid"], zeroline=False, linecolor=t["rule"],
                tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"], size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def reference_line(fig: go.Figure, y: float, name: str, emphasis: bool = False) -> None:
    """A horizontal reference drawn as a legend entry, so its label never
    collides with the data."""
    t = tokens()
    line = (dict(color=t["ink"], width=1.4, dash="dash") if emphasis
            else dict(color=t["muted"], width=1.2, dash="dot"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, line=line))
    fig.add_hline(y=y, line=line)


def show(fig: go.Figure, key: Optional[str] = None, **kwargs):
    return st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False}, **kwargs)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def has_real_data() -> bool:
    names = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")
    return all(os.path.exists(os.path.join(REAL_DATA_DIR, n)) for n in names)


@st.cache_resource(show_spinner="Generating a synthetic transaction network...")
def _load(source: str, num_nodes: int):
    if source == "synthetic":
        data_dir = os.path.join(DEMO_DATA_DIR, str(num_nodes))
        generate(data_dir=data_dir, num_nodes=num_nodes, seed=42, verbose=False)
    else:
        data_dir = REAL_DATA_DIR
    cfg = get_config(data_dir=data_dir, output_dir=os.path.join(ROOT, "outputs"))
    return build_graph(cfg), data_dir


def dataset():
    """The dataset chosen in the sidebar: (graph, data_dir, cache key)."""
    source = st.session_state.get("data_source", "synthetic")
    num_nodes = st.session_state.get("num_nodes", 6000)
    data, data_dir = _load(source, num_nodes)
    return data, data_dir, f"{source}-{num_nodes}"


def base_config(data_dir: str) -> Config:
    return get_config(data_dir=data_dir, output_dir=os.path.join(ROOT, "outputs"))


def bank_windows(cfg: Config, data) -> List[Dict]:
    """Time-step ranges for each bank (default time-based split), plus the
    validation and test periods."""
    train_steps = torch.unique(data.time_step[data.train_mask], sorted=True).numpy()
    chunks = np.array_split(train_steps, cfg.data.num_clients)
    windows = [
        dict(name=BANK_NAMES[i], start=int(c.min()), end=int(c.max()), kind="bank")
        for i, c in enumerate(chunks) if len(c)
    ]
    train_end = cfg.data.train_time_steps
    val_end = train_end + cfg.data.val_time_steps
    last = int(data.time_step.max())
    windows.append(dict(name="Validation", start=train_end + 1, end=val_end, kind="val"))
    windows.append(dict(name="Test (future)", start=val_end + 1, end=last, kind="test"))
    return windows


def window_of(step: int, windows: List[Dict]) -> str:
    for w in windows:
        if w["start"] <= step <= w["end"]:
            return w["name"]
    return ""


def label_name(y: int) -> str:
    return {1: "illicit", 0: "licit"}.get(int(y), "unlabelled")


@st.cache_data(show_spinner=False)
def load_benchmarks() -> Optional[pd.DataFrame]:
    if not os.path.exists(RESULTS_CSV):
        return None
    return pd.read_csv(RESULTS_CSV)


# ---------------------------------------------------------------------------
# Fraud-ring finder (overview hero)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def find_fraud_ring(_data, key: str, max_nodes: int = 42) -> Optional[Dict]:
    """
    Find a cluster of illicit transactions in the training period whose
    members fall in more than one bank's window, so no single bank holds
    the whole pattern. Returns nodes, edges and a 2-D layout where the x
    position is the transaction's time step.
    """
    data = _data
    cfg = get_config()
    windows = bank_windows(cfg, data)
    y = data.y.numpy()
    t = data.time_step.numpy()
    src, dst = data.edge_index.numpy()
    neighbours = [[] for _ in range(len(y))]
    for a, b in zip(src, dst):
        neighbours[a].append(b)

    def two_hop(n):
        first = set(neighbours[n])
        second = {m for f in first for m in neighbours[f]}
        return {n} | first | second

    best, best_score = None, -1
    candidates = np.where((y == 1) & (t <= cfg.data.train_time_steps))[0]
    for seed in candidates:
        hood = two_hop(seed)
        if len(hood) > 90:
            continue
        illicit = [n for n in hood if y[n] == 1]
        banks = {window_of(int(t[n]), windows) for n in illicit}
        banks = {b for b in banks if b.startswith("Bank")}
        score = (len(banks) >= 2) * 1000 + len(illicit) * 10 - len(hood) * 0.1
        if score > best_score:
            best, best_score = (seed, hood), score
    if best is None:
        return None

    seed, hood = best
    hood = list(hood)
    if len(hood) > max_nodes:
        keep = {seed} | {n for n in hood if y[n] == 1} | set(neighbours[seed])
        others = sorted((n for n in hood if n not in keep), key=lambda n: -len(neighbours[n]))
        hood = list(keep) + others[: max(0, max_nodes - len(keep))]
    hood_set = set(hood)

    G = nx.Graph()
    G.add_nodes_from(hood)
    edges = {(min(a, b), max(a, b)) for a, b in zip(src, dst) if a in hood_set and b in hood_set and a != b}
    G.add_edges_from(edges)
    G.remove_nodes_from([n for n in list(G.nodes) if G.degree(n) == 0 and n != seed])

    pos = nx.spring_layout(G, seed=7, k=0.9)
    xs = np.array([p[0] for p in pos.values()])
    span = (xs.max() - xs.min()) or 1.0
    nodes = []
    for n, (px, py) in pos.items():
        step = int(t[n])
        nodes.append(dict(
            id=int(n), step=step, label=label_name(y[n]), window=window_of(step, windows),
            x=step + 0.36 * (2 * (px - xs.min()) / span - 1), y=float(py), seed=n == seed,
        ))
    illicit_banks = sorted({nd["window"] for nd in nodes
                            if nd["label"] == "illicit" and nd["window"].startswith("Bank")})
    return dict(
        nodes=nodes,
        edges=[(int(a), int(b)) for a, b in G.edges],
        windows=windows,
        banks=illicit_banks,
        n_illicit=sum(nd["label"] == "illicit" for nd in nodes),
        steps=(min(nd["step"] for nd in nodes), max(nd["step"] for nd in nodes)),
    )


# ---------------------------------------------------------------------------
# Training (shared by "Train a model" and "Investigate")
# ---------------------------------------------------------------------------

def train(cfg: Config, mode_: str, data, progress_callback=None) -> Dict:
    """Run an experiment and keep what the other pages need in session state."""
    out = run_experiment(cfg, mode=mode_, data=data, explain=False,
                         progress_callback=progress_callback)
    model_name = "federated" if "federated" in out["models"] else "centralized"
    probs = {}
    for name, model in out["models"].items():
        model.eval()
        with torch.no_grad():
            probs[name] = torch.sigmoid(model(data.x, data.edge_index)).numpy()
    run = dict(
        results=out["results"], histories=out["histories"], privacy=out.get("privacy"),
        client_sizes=out.get("client_sizes"), probs=probs, model_name=model_name,
        model=out["models"][model_name], arch=cfg.model.architecture, cfg=cfg,
        dataset=st.session_state.get("dataset_key"), explanations={},
    )
    st.session_state["run"] = run
    return run


def current_run() -> Optional[Dict]:
    """The last trained run, if it was trained on the dataset now selected."""
    run = st.session_state.get("run")
    if run and run.get("dataset") == st.session_state.get("dataset_key"):
        return run
    return None


def bank_roster(cfg: Config, data) -> pd.DataFrame:
    """Labelled training transactions held by each bank under `cfg`."""
    masks = partition_clients(data, cfg)
    rows = []
    for i, m in enumerate(masks):
        y = data.y[m]
        rows.append(dict(
            bank=BANK_NAMES[i], licit=int((y == 0).sum()), illicit=int((y == 1).sum()),
            malicious=i < cfg.attack.num_malicious,
        ))
    return pd.DataFrame(rows)


def fmt_eps(eps: Optional[float]) -> str:
    if eps is None:
        return "n/a"
    if eps == float("inf"):
        return "∞"
    return f"{eps:,.0f}" if eps >= 100 else f"{eps:.2f}"
